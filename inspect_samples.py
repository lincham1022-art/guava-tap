"""Inspect paired samples and export candidate short sound events.

Run: py inspect_samples.py            (searches measurements/)
     py inspect_samples.py --root sample\\G01
Candidates include touch/camera sounds; they are not automatically fruit taps.
"""
import argparse
import csv
import json
from pathlib import Path
import wave

import numpy as np
from PIL import Image, ImageFilter
from scipy.signal import butter, find_peaks, sosfilt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
ROOT = BASE / "measurements"
RATE = 16000
HOP_MS = 5
FRAME_MS = 10
BEFORE_S = 0.05
AFTER_S = 0.50
FEATURE_SOS = butter(4, 200, btype="highpass", fs=RATE, output="sos")
ALIGN_MS = 30
MAX_TAP_DECAY_MS = 20.0
# 3.4-3.9 kHz holds a constant interference line in these recordings, so the
# spectral features use 200-3400 Hz only.
BANDS = [(200, 500), (500, 1000), (1000, 2000), (2000, 3400)]
FEATURE_RANGE = (200, 3400)
META_FIELDS = ["fruit_id", "support", "tap_method"]


def read_wav(path):
    with wave.open(str(path), "rb") as f:
        if (f.getnchannels(), f.getsampwidth(), f.getframerate(), f.getcomptype()) != (
            1, 2, RATE, "NONE"
        ):
            raise ValueError("Expected mono 16-bit PCM at 16000 Hz")
        data = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").copy()
    return data.astype(np.float64) / 32768.0


def write_wav(path, audio):
    pcm = np.round(np.clip(audio, -1, 32767 / 32768) * 32768).astype("<i2")
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes(pcm.tobytes())


def frame_rms(audio):
    frame = RATE * FRAME_MS // 1000
    hop = RATE * HOP_MS // 1000
    if len(audio) < frame:
        return np.array([]), np.array([])
    starts = np.arange(0, len(audio) - frame + 1, hop, dtype=int)
    # Prefix sums avoid making a huge overlapping-frame array.
    squares = np.concatenate(([0.0], np.cumsum(audio * audio)))
    energy = (squares[starts + frame] - squares[starts]) / frame
    times = (starts + frame / 2) / RATE
    return times, np.sqrt(np.maximum(energy, 0))


MIN_GAP_S = 0.15     # finger taps can be ~0.28 s apart; the old 0.30 s merged them
ENV_MS = 2


def detect_events(audio, threshold, max_events):
    """Find taps on a 2 ms peak envelope of the high-passed signal.

    The old 10 ms RMS detector smeared short clicks and required 0.30 s between
    events, so quick taps were missed. Returns [(time_s, envelope)], noise level.
    """
    if len(audio) < RATE // 2:
        return [], 0.0
    filtered = np.abs(sosfilt(FEATURE_SOS, audio - np.mean(audio)))
    n = RATE * ENV_MS // 1000
    env = filtered[: len(filtered) // n * n].reshape(-1, n).max(axis=1)
    if not len(env):
        return [], 0.0
    floor = float(np.median(env))
    level = max(floor * threshold, 0.0003)
    peaks, _ = find_peaks(env, height=level, distance=max(1, int(MIN_GAP_S * 1000 / ENV_MS)))
    times = (peaks * n + n / 2) / RATE
    valid = [(float(t), float(env[p])) for t, p in zip(times, peaks)
             if 0.25 <= t <= len(audio) / RATE - 0.10]
    return valid[:max_events], floor


def image_metrics(path):
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        size = rgb.size
        rgb.thumbnail((640, 640))
        gray = np.asarray(rgb.convert("L"), dtype=np.float64)
        pixels = np.asarray(rgb, dtype=np.float64)
        h, w = pixels.shape[:2]
        center = pixels[h // 4:3 * h // 4, w // 4:3 * w // 4]
        channels = np.median(center, axis=(0, 1))
        # The number is relative: compare images of the same scene and distance.
        edges = np.asarray(rgb.convert("L").filter(ImageFilter.FIND_EDGES), dtype=np.float64)
        return {
            "width": size[0], "height": size[1],
            "median_brightness": round(float(np.median(gray)), 2),
            "dark_fraction": round(float(np.mean(gray < 16)), 4),
            "bright_fraction": round(float(np.mean(gray > 245)), 4),
            "edge_variance": round(float(np.var(edges)), 2),
            "center_r": round(float(channels[0]), 1),
            "center_g": round(float(channels[1]), 1),
            "center_b": round(float(channels[2]), 1),
            "center_rgb_spread": round(float(np.ptp(channels)), 1),
        }


def align_to_peak(audio, time_s):
    """RMS frames are smoothed, so snap the event time to the real sample peak."""
    hp = sosfilt(FEATURE_SOS, audio - np.mean(audio))
    c = int(time_s * RATE); w = int(ALIGN_MS / 1000 * RATE)
    lo, hi = max(0, c - w), min(len(audio), c + w)
    return (lo + int(np.argmax(np.abs(hp[lo:hi])))) / RATE


def clip_features(audio):
    # High-pass first: DC and low-frequency hum/handling noise otherwise dominate.
    centered = sosfilt(FEATURE_SOS, audio - np.mean(audio))
    window = np.hanning(len(centered))
    spectrum = np.abs(np.fft.rfft(centered * window))
    freq = np.fft.rfftfreq(len(centered), 1 / RATE)
    usable = (freq >= FEATURE_RANGE[0]) & (freq <= FEATURE_RANGE[1])
    selected = spectrum[usable]
    hz = freq[usable]
    return {
        "peak": round(float(np.max(np.abs(centered))), 6),
        "rms": round(float(np.sqrt(np.mean(centered ** 2))), 6),
        "dominant_hz": round(float(hz[np.argmax(selected)]), 1),
        "centroid_hz": round(float(np.sum(hz * selected) / (np.sum(selected) + 1e-12)), 1),
        "decay_ms": decay_ms(centered),
        **band_ratios(spectrum, freq),
    }


def band_ratios(spectrum, freq):
    power = spectrum ** 2
    total = power[(freq >= FEATURE_RANGE[0]) & (freq < FEATURE_RANGE[1])].sum() + 1e-20
    return {f"band_{lo}_{hi}": round(float(power[(freq >= lo) & (freq < hi)].sum() / total), 4)
            for lo, hi in BANDS}


def read_meta(sample):
    path = sample / "meta.json"
    if not path.exists():
        return {key: "" for key in META_FIELDS}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    return {key: str(data.get(key, "")) for key in META_FIELDS}


def decay_ms(x, ratio=0.2):
    """Time from the peak until the 2 ms envelope last exceeds ratio x peak."""
    env = np.abs(x)
    p = int(np.argmax(env))
    env = env[: p + int(0.06 * RATE)]  # look 60 ms ahead only, never into another tap
    win = max(1, RATE * 2 // 1000)
    smooth = np.convolve(env[p:], np.ones(win) / win, mode="same")
    above = np.where(smooth > env[p] * ratio)[0]
    return round(float(above[-1]) / RATE * 1000, 1) if len(above) else 0.0


def draw_overview(sample, audio, events):
    fig, ax = plt.subplots(figsize=(13, 3.6))
    step = max(1, len(audio) // 30000)
    indexes = np.arange(0, len(audio), step)
    ax.plot(indexes / RATE, audio[indexes], linewidth=0.5, color="#315f91")
    for number, (time_s, _) in enumerate(events, 1):
        ax.axvline(time_s, color="#d85a37", linewidth=1, alpha=0.8)
        ax.text(time_s, 0.96, str(number), transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=8, color="#b43d22")
    ax.set(xlim=(0, len(audio) / RATE), xlabel="Time (s)",
           ylabel="Raw amplitude", title="Candidate events (verify by listening)")
    fig.tight_layout()
    fig.savefig(sample / "candidate_overview.png", dpi=130)
    plt.close(fig)


def inspect(sample, threshold, max_events):
    audio = read_wav(sample / "audio.wav")
    if not len(audio):
        raise ValueError("Empty WAV")
    centered_audio = audio - np.mean(audio)
    image = image_metrics(sample / "image.jpg") if (sample / "image.jpg").exists() else {}
    meta = read_meta(sample)
    events, floor = detect_events(audio, threshold, max_events)
    draw_overview(sample, audio, events)
    denoised_file = sample / "audio_denoised.wav"
    denoised = read_wav(denoised_file) if denoised_file.exists() else None
    if denoised is not None and len(denoised) != len(audio):
        print(f"  {sample.name}: denoised duration differs; skipping denoised clips")
        denoised = None
    output = sample / "candidate_events"
    output.mkdir(exist_ok=True)
    for stale in output.glob("event_*.wav"):
        stale.unlink()  # This directory contains only generated candidate clips.
    rows = []
    peaks = [align_to_peak(audio, t) for t, _ in events]
    for number, ((_, strength), time_s) in enumerate(zip(events, peaks), 1):
        start = max(0, int((time_s - BEFORE_S) * RATE))
        end = min(len(audio), int((time_s + AFTER_S) * RATE))
        if number < len(peaks):  # never let a clip run into the next tap
            end = min(end, int((peaks[number] - BEFORE_S) * RATE))
        clip = audio[start:end]
        name = f"event_{number:02d}"
        write_wav(output / f"{name}.wav", clip)
        if denoised is not None:
            write_wav(output / f"{name}_denoised.wav", denoised[start:end])
        features = clip_features(clip)
        is_tap = features["decay_ms"] <= MAX_TAP_DECAY_MS
        rows.append({
            "sample": sample.name, **meta, "event": name, "time_s": round(time_s, 3),
            "start_s": round(start / RATE, 3), "end_s": round(end / RATE, 3),
            "relative_strength": round(strength / (floor + 1e-12), 2),
            **features,
            "likely_tap": int(is_tap),
            "note": "" if is_tap else f"decay > {MAX_TAP_DECAY_MS:g} ms; probably not a tap",
        })
    quality = {
        "sample": sample.name, **meta,
        "duration_s": round(len(audio) / RATE, 3),
        "audio_peak": round(float(np.max(np.abs(centered_audio))), 6),
        "audio_rms": round(float(np.sqrt(np.mean(centered_audio ** 2))), 6),
        "dc_offset": round(float(np.mean(audio)), 6),
        "clipped_fraction": round(float(np.mean(np.abs(audio) >= 0.99)), 6),
        "quiet_floor_rms": round(float(floor), 6),
        "candidate_count": len(rows),
        **image,
    }
    print(f"{sample.name}: {quality['duration_s']} s, {len(rows)} candidate events")
    return quality, rows


def save_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


SUMMARY_FEATURES = ["centroid_hz", "dominant_hz", "peak", "decay_ms"] + [
    f"band_{lo}_{hi}" for lo, hi in BANDS]


def summarize(rows):
    """Mean / SD / CV per (fruit, support, method). Without meta.json, per sample."""
    groups = {}
    for row in rows:
        if not row["likely_tap"]:
            continue
        key = tuple(row[k] for k in META_FIELDS)
        if not any(key):
            key = ("(no meta) " + row["sample"], "", "")
        groups.setdefault(key, []).append(row)
    out = []
    for key, items in sorted(groups.items()):
        entry = dict(zip(META_FIELDS, key))
        entry["samples"] = len({r["sample"] for r in items})
        entry["taps"] = len(items)
        for feat in SUMMARY_FEATURES:
            values = np.array([float(r[feat]) for r in items])
            mean = float(values.mean())
            sd = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            entry[f"{feat}_mean"] = round(mean, 4)
            entry[f"{feat}_sd"] = round(sd, 4)
            entry[f"{feat}_cv%"] = round(sd / mean * 100, 1) if mean else ""
        out.append(entry)
    return out or [{"note": "no likely taps found"}]


def main():
    global ROOT, MAX_TAP_DECAY_MS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold", type=float, default=6.0,
                        help="tap threshold, multiple of the median 2 ms envelope; default 6")
    parser.add_argument("--max-events", type=int, default=30)
    parser.add_argument("--root", help="sample folder; default measurements")
    parser.add_argument("--max-decay-ms", type=float, default=MAX_TAP_DECAY_MS,
                        help="events decaying slower than this are flagged as non-taps")
    args = parser.parse_args()
    MAX_TAP_DECAY_MS = args.max_decay_ms
    if args.root:
        ROOT = Path(args.root) if Path(args.root).is_absolute() else BASE / args.root
    print(f"Searching: {ROOT}")
    if args.threshold <= 0 or args.max_events < 1:
        parser.error("threshold and max-events must be positive")
    paths = sorted(ROOT.rglob("audio.wav")) if ROOT.exists() else []
    if not paths:
        print(f"No audio.wav found under {ROOT}. Check the path or use --root.")
        return
    quality_rows, event_rows = [], []
    for path in paths:
        if not (path.parent / "image.jpg").exists():
            print(f"Warning: missing image.jpg in {path.parent}")
        try:
            quality, events = inspect(path.parent, args.threshold, args.max_events)
            quality_rows.append(quality)
            event_rows.extend(events)
        except (OSError, ValueError) as exc:
            print(f"Skipped {path.parent.name}: {exc}")
    if quality_rows:
        fields = list(dict.fromkeys(key for row in quality_rows for key in row))
        save_csv(ROOT / "quality.csv", quality_rows, fields)
        if event_rows:
            save_csv(ROOT / "candidate_events.csv", event_rows, list(event_rows[0]))
            summary = summarize(event_rows)
            save_csv(ROOT / "summary.csv", summary, list(summary[0]))
            print(f"Saved {ROOT / 'summary.csv'} (likely taps only, grouped by fruit/support/method)")
        print(f"Saved {ROOT / 'quality.csv'} and {ROOT / 'candidate_events.csv'}")
        print("Listen to candidate_events/*.wav; touch and camera sounds can appear here.")


if __name__ == "__main__":
    main()
