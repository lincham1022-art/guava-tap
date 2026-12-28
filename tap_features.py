"""
tap_features.py - 敲擊特徵 + 跨筆平均 (2026-12-01 v2: 加形狀檢查)

用法:
    python tap_features.py measurements
    python tap_features.py measurements --out results --min-snr 8 --max-tail 1.0

會在資料夾裡 (含子資料夾) 找所有同時有 audio.wav 和 meta.json 的樣本資料夾，
輸出三個 CSV 到 --out 資料夾 (預設 tap_results):
    tap_features.csv       每一下敲擊一列 (含被剔除的，kept=0 並寫原因)
    recording_summary.csv  每筆錄音一列 (用該筆可用敲擊的中位數)
    fruit_summary.csv      每顆芭樂 + 擺放 + 敲法一列 (跨筆平均)

不會修改原始資料，也不依賴 inspect_samples.py。
需要: numpy, scipy
"""

import argparse
import csv
import json
import math
import os
import wave
from collections import defaultdict

import numpy as np
from scipy.signal import butter, sosfiltfilt

# ---------- 參數 (和 inspect_samples.py 一致的部分) ----------
HIGHPASS_HZ = 200          # 高通，去掉低頻晃動
BAND = (200, 3400)         # 特徵只算這個頻帶 (排除 3.6 kHz 固定干擾)
ENV_BLOCK_S = 0.002        # 2 ms 峰值包絡
THRESH_X_MEDIAN = 6.0      # 門檻 = 6 倍包絡中位數
MIN_GAP_S = 0.15           # 兩下之間最短間隔
SKIP_START_S = 0.2         # 開頭 0.2 s 不算 (錄音啟動聲)
PRE_NOISE_S = (0.12, 0.01) # 局部雜訊: 峰值前 120 ms 到前 10 ms
NFFT = 4096

# 特徵視窗 (相對峰值，秒)
WINDOWS = {
    "c10": (-0.002, 0.008),
    "c30": (-0.005, 0.025),   # 主要特徵
    "c50": (-0.005, 0.045),
}
TAIL = (0.005, 0.050)         # 喀聲之後的餘振 (果實本身的反應)
HEAD = (-0.001, 0.005)        # 喀聲本身


def load_wav(path):
    with wave.open(path, "rb") as w:
        fs = w.getframerate()
        ch = w.getnchannels()
        sw = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sw != 2:
        raise ValueError(f"只支援 16-bit wav: {path}")
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x, fs


def seg(y, fs, p, win):
    a = max(0, p + int(round(win[0] * fs)))
    b = min(len(y), p + int(round(win[1] * fs)))
    return y[a:b]


def centroid(s, fs):
    if len(s) < 16:
        return float("nan")
    s = s * np.hanning(len(s))
    S = np.abs(np.fft.rfft(s, NFFT)) ** 2
    f = np.fft.rfftfreq(NFFT, 1.0 / fs)
    m = (f >= BAND[0]) & (f <= BAND[1])
    tot = S[m].sum()
    return float((f[m] * S[m]).sum() / tot) if tot > 0 else float("nan")


def decay_ms(y, fs, p):
    """峰值之後包絡 (1 ms 平滑) 掉到峰值 10% 所需時間，最多 50 ms"""
    e = np.abs(y[p:p + int(0.05 * fs)])
    if len(e) < 16:
        return float("nan")
    k = max(1, int(0.001 * fs))
    sm = np.convolve(e, np.ones(k) / k, mode="same")
    below = np.where(sm < 0.1 * sm.max())[0]
    return float(below[0] / fs * 1000) if len(below) else 50.0


def detect_taps(y, fs):
    n = max(1, int(ENV_BLOCK_S * fs))
    nb = len(y) // n
    env = np.abs(y[: nb * n]).reshape(nb, n).max(axis=1)
    med = float(np.median(env))
    thr = THRESH_X_MEDIAN * med
    peaks, last = [], -1e18
    for i in np.where(env > thr)[0]:
        start = i * n
        if start - last > MIN_GAP_S * fs:
            look = y[start:start + int(0.01 * fs)]
            peaks.append(start + int(np.argmax(np.abs(look))))
            last = start
    return peaks, med


def analyze_sample(folder, min_snr, max_tail):
    with open(os.path.join(folder, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    x, fs = load_wav(os.path.join(folder, "audio.wav"))
    x = x - x.mean()
    y = sosfiltfilt(butter(4, HIGHPASS_HZ, "hp", fs=fs, output="sos"), x)
    peaks, med = detect_taps(y, fs)

    rows = []
    for k, p in enumerate(peaks, 1):
        pk = float(abs(y[p]))
        pre = seg(y, fs, p, (-PRE_NOISE_S[0], -PRE_NOISE_S[1]))
        noise = float(np.sqrt(np.mean(pre ** 2))) if len(pre) > 100 else float("nan")
        snr = pk / noise if noise and noise > 0 else float("nan")

        head = seg(y, fs, p, HEAD)
        tail = seg(y, fs, p, TAIL)
        e_head = float(np.sum(head ** 2))
        e_tail = float(np.sum(tail ** 2))
        tail_ratio = e_tail / e_head if e_head > 0 else float("nan")
        full_tail = len(tail) >= int((TAIL[1] - TAIL[0]) * fs) - 1

        reason = ""
        if p < SKIP_START_S * fs:
            reason = "start"
        elif not full_tail:
            reason = "end"
        elif not (snr >= min_snr):
            reason = "low_snr"
        elif not (tail_ratio < max_tail):
            reason = "shape"   # 喀聲後還有一大段聲音 -> 環境雜訊，不是乾淨的敲擊

        r = {
            "sample": os.path.basename(folder),
            "fruit_id": meta.get("fruit_id", ""),
            "support": meta.get("support", ""),
            "tap_method": meta.get("tap_method", ""),
            "saved_at": meta.get("saved_at", ""),
            "tap": k,
            "t_s": round(p / fs, 4),
            "peak": round(pk, 5),
            "local_snr": round(snr, 1),
            "kept": 0 if reason else 1,
            "reason": reason,
        }
        for name, win in WINDOWS.items():
            r[name] = round(centroid(seg(y, fs, p, win), fs), 1)
        r["tail_c"] = round(centroid(tail, fs), 1)
        r["tail_ratio"] = round(tail_ratio, 4)
        r["decay_ms"] = round(decay_ms(y, fs, p), 2)
        rows.append(r)
    return rows


FEATS = ["c10", "c30", "c50", "tail_c", "tail_ratio", "decay_ms", "peak"]


def cv(v):
    v = [a for a in v if not math.isnan(a)]
    if len(v) < 2:
        return float("nan")
    m = np.mean(v)
    return float(np.std(v, ddof=1) / m * 100) if m else float("nan")


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def r1(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    return round(v, 5) if abs(v) < 1 else round(v, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="measurements 資料夾")
    ap.add_argument("--out", default="tap_results")
    ap.add_argument("--min-snr", type=float, default=8.0,
                    help="局部訊噪比門檻 (峰值 / 前 110 ms 雜訊 RMS)")
    ap.add_argument("--max-tail", type=float, default=1.0,
                    help="形狀檢查: 喀聲後 5-50 ms 能量 / 喀聲本身能量 要小於這個值")
    args = ap.parse_args()

    folders = []
    for d, _, files in os.walk(args.root):
        if "audio.wav" in files and "meta.json" in files:
            folders.append(d)
    folders.sort()
    if not folders:
        print("找不到含 audio.wav + meta.json 的資料夾")
        return

    taps = []
    for d in folders:
        try:
            taps += analyze_sample(d, args.min_snr, args.max_tail)
        except Exception as e:
            print(f"[跳過] {d}: {e}")

    os.makedirs(args.out, exist_ok=True)
    tap_fields = ["sample", "fruit_id", "support", "tap_method", "saved_at", "tap",
                  "t_s", "peak", "local_snr", "kept", "reason",
                  "c10", "c30", "c50", "tail_c", "tail_ratio", "decay_ms"]
    write_csv(os.path.join(args.out, "tap_features.csv"), taps, tap_fields)

    # ---- 每筆錄音: 可用敲擊的中位數 ----
    by_rec = defaultdict(list)
    for t in taps:
        if t["kept"]:
            by_rec[t["sample"]].append(t)
    recs = []
    for s, ts in sorted(by_rec.items()):
        r = {k: ts[0][k] for k in ("sample", "fruit_id", "support", "tap_method", "saved_at")}
        r["n_taps"] = len(ts)
        r["n_detected"] = sum(1 for t in taps if t["sample"] == s)
        for f in FEATS:
            v = [t[f] for t in ts]
            r[f] = r1(float(np.nanmedian(v)))
            r[f + "_cv"] = r1(cv(v))
        recs.append(r)
    rec_fields = ["sample", "fruit_id", "support", "tap_method", "saved_at",
                  "n_detected", "n_taps"] + [x for f in FEATS for x in (f, f + "_cv")]
    write_csv(os.path.join(args.out, "recording_summary.csv"), recs, rec_fields)

    # ---- 每顆芭樂 (同擺放、同敲法): 跨筆平均 ----
    by_fruit = defaultdict(list)
    for r in recs:
        by_fruit[(r["fruit_id"], r["support"], r["tap_method"])].append(r)
    fruits = []
    for (fid, sup, meth), rs in sorted(by_fruit.items()):
        ts = [t for t in taps if t["kept"] and t["sample"] in {r["sample"] for r in rs}]
        out = {"fruit_id": fid, "support": sup, "tap_method": meth,
               "n_recordings": len(rs), "n_taps": len(ts)}
        pk = [t["peak"] for t in ts]
        c3 = [t["c30"] for t in ts]
        out["peak_c30_r"] = round(float(np.corrcoef(pk, c3)[0, 1]), 2) if len(ts) >= 5 else ""
        for f in ["c30", "c50", "tail_c", "decay_ms"]:
            meds = [float(r[f]) for r in rs if r[f] != ""]
            mean = float(np.mean(meds)) if meds else float("nan")
            out[f + "_mean"] = r1(mean)
            if len(meds) >= 2:
                sd = float(np.std(meds, ddof=1))
                out[f + "_between_cv"] = r1(sd / mean * 100)
                out[f + "_se_pct"] = r1(sd / math.sqrt(len(meds)) / mean * 100)
            else:
                out[f + "_between_cv"] = ""
                out[f + "_se_pct"] = ""
            # 同一筆內合併 CV
            groups = defaultdict(list)
            for t in ts:
                if not math.isnan(t[f]):
                    groups[t["sample"]].append(t[f])
            ss = sum(sum((a - np.mean(g)) ** 2 for a in g) for g in groups.values())
            dof = sum(len(g) for g in groups.values()) - len(groups)
            out[f + "_within_cv"] = r1(math.sqrt(ss / dof) / mean * 100) if dof > 0 else ""
        fruits.append(out)
    fr_fields = ["fruit_id", "support", "tap_method", "n_recordings", "n_taps", "peak_c30_r"] + [
        x for f in ["c30", "c50", "tail_c", "decay_ms"]
        for x in (f + "_mean", f + "_within_cv", f + "_between_cv", f + "_se_pct")]
    write_csv(os.path.join(args.out, "fruit_summary.csv"), fruits, fr_fields)

    # ---- 螢幕摘要 ----
    kept = sum(t["kept"] for t in taps)
    print(f"樣本資料夾 {len(folders)} 個，偵測 {len(taps)} 下，可用 {kept} 下")
    cnt = defaultdict(int)
    for t in taps:
        if t["reason"]:
            cnt[t["reason"]] += 1
    if cnt:
        names = {"start": "開頭", "end": "結尾", "low_snr": "太弱", "shape": "形狀像雜訊"}
        print("剔除: " + "，".join(f"{names.get(k, k)} {v}" for k, v in cnt.items()))
    print(f"{'芭樂':<8}{'擺放':<7}{'敲法':<14}{'筆數':>4}{'下數':>5}"
          f"{'c30平均':>9}{'筆內CV%':>9}{'筆間CV%':>9}{'平均誤差%':>10}{'力道r':>7}")
    for f in fruits:
        print(f"{f['fruit_id']:<8}{f['support']:<7}{f['tap_method'] or '-':<14}"
              f"{f['n_recordings']:>4}{f['n_taps']:>5}{str(f['c30_mean']):>9}"
              f"{str(f['c30_within_cv']):>9}{str(f['c30_between_cv']):>9}"
              f"{str(f['c30_se_pct']):>10}{str(f['peak_c30_r']):>7}")
    print(f"輸出到 {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
