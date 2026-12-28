"""整段錄音的波形 / FFT / 頻譜圖比較。用法：
    py analyze.py                      # 預設找 measurements/
    py analyze.py --root sample\\G01
沒有 audio_denoised.wav 也能跑（只畫原始錄音）。
注意：整段錄音大部分是背景雜音，這裡的 FFT 適合看雜訊在哪些頻率；
每次敲擊的特徵請看 inspect_samples.py 產生的 candidate_events.csv。
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import soundfile as sf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import spectrogram

BASE = Path(__file__).resolve().parent
EPS = 1e-12


def resolve_root(arg):
    if arg:
        root = Path(arg)
        return root if root.is_absolute() else BASE / root
    return BASE / "measurements"


def load_audio(path):
    audio, sr = sf.read(str(path), dtype="float32")
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    return audio.astype(np.float64), sr


def calculate_features(audio, sr):
    if len(audio) == 0:
        raise ValueError("Empty audio file")
    audio = audio - np.mean(audio)
    spectrum = np.abs(np.fft.rfft(audio * np.hanning(len(audio))))
    freqs = np.fft.rfftfreq(len(audio), 1 / sr)
    use = freqs >= 80  # 避開直流與極低頻
    return {
        "rms": float(np.sqrt(np.mean(audio ** 2))),
        "peak": float(np.max(np.abs(audio))),
        "centroid_hz": float(np.sum(freqs[use] * spectrum[use]) / (np.sum(spectrum[use]) + EPS)),
        "dominant_hz": float(freqs[use][np.argmax(spectrum[use])]),
    }


def draw(signals, sr, output_file):
    cols = len(signals)
    fig, axes = plt.subplots(3, cols, figsize=(7 * cols, 10), squeeze=False)
    for col, (title, audio) in enumerate(signals):
        x = audio - np.mean(audio)
        t = np.arange(len(x)) / sr
        axes[0, col].plot(t, x, linewidth=0.6)
        axes[0, col].set(title=f"{title} waveform", xlabel="Time (s)", ylabel="Amplitude")
        fft = np.abs(np.fft.rfft(x * np.hanning(len(x))))
        freqs = np.fft.rfftfreq(len(x), 1 / sr)
        axes[1, col].plot(freqs, 20 * np.log10(fft + EPS), linewidth=0.7)
        axes[1, col].set(xlim=(0, sr / 2), title=f"{title} FFT",
                         xlabel="Frequency (Hz)", ylabel="Magnitude (dB, relative)")
        nperseg = min(1024, len(x))
        f, ts, sxx = spectrogram(x, fs=sr, nperseg=nperseg, noverlap=nperseg * 3 // 4)
        db = 10 * np.log10(sxx + EPS)
        # 色階依資料自動決定，避免訊號太小時整張圖一片暗
        axes[2, col].pcolormesh(ts, f, db, shading="auto", cmap="viridis",
                                vmin=np.percentile(db, 5), vmax=db.max())
        axes[2, col].set(ylim=(0, sr / 2), title=f"{title} spectrogram",
                         xlabel="Time (s)", ylabel="Frequency (Hz)")
    fig.tight_layout()
    fig.savefig(output_file, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", help="放樣本的資料夾，預設 measurements")
    args = parser.parse_args()
    root = resolve_root(args.root)
    print(f"搜尋資料夾：{root}")
    if not root.exists():
        print("這個資料夾不存在。請確認路徑，或用 --root 指定。")
        return
    files = sorted(root.rglob("audio.wav"))
    if not files:
        print("底下沒有 audio.wav")
        return

    results = []
    for file in files:
        try:
            original, sr = load_audio(file)
            signals = [("Original", original)]
            versions = [("original", file.name, original)]
            denoised_file = file.parent / "audio_denoised.wav"
            if denoised_file.exists():
                processed, sr2 = load_audio(denoised_file)
                if sr2 == sr:
                    signals.append(("Denoised", processed))
                    versions.append(("denoised", denoised_file.name, processed))
            draw(signals, sr, file.parent / "analysis.png")
            for version, name, audio in versions:
                results.append({
                    "sample": str(file.parent.relative_to(root)) if file.parent != root else file.parent.name,
                    "filename": name, "version": version, "sample_rate": sr,
                    **calculate_features(audio, sr),
                })
            print(f"完成分析：{file.parent.name} -> analysis.png")
        except Exception as e:
            print(f"分析失敗：{file.parent.name}: {e}")

    if results:
        csv_path = root / "features.csv"
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
        print(f"分析完成：{csv_path}")


if __name__ == "__main__":
    main()
