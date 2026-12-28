r"""
capture_auto.py (12/11 加 --blind 盲測模式) - 聲音自動觸發錄音 + 品質門檻 (2026-12-03)

搭配韌體 fruit_stream/fruit_stream.ino (不需要觸控模組)。
板子一直把麥克風聲音傳過來，這支程式自己判斷：
  安靜 -> 偵測到敲擊 -> 開始一筆 -> 最後一下後安靜 1.2 秒 -> 這筆結束
  -> 品質檢查 -> 合格存到 measurements\，不合格存到 measurements_rejected\

用法:
  py capture_auto.py --port COM4
  py capture_auto.py --port COM4 --fruit G04 --support hand --method knuckle_back
  py capture_auto.py --port COM4 --fruit G21 --support hand --method knuckle_back --blind
  py capture_auto.py --replay sample\G02     (不用板子，拿舊錄音測試門檻)

需要: pyserial, numpy, scipy；同一個資料夾要有 tap_features.py
"""

import argparse
import json
import math
import struct
import sys
import time
import wave
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi, sosfiltfilt

import tap_features as tf

HERE = Path(__file__).resolve().parent
RATE = 16000
BLOCK = int(tf.ENV_BLOCK_S * RATE)          # 2 ms 包絡
SUPPORTS = ("hand", "pad", "table")


# ---------------------------------------------------------------- 參數
def get_args():
    ap = argparse.ArgumentParser(description="聲音自動觸發錄音 + 品質門檻")
    ap.add_argument("--port", help="序列埠，例如 COM4")
    ap.add_argument("--replay", nargs="+",
                    help="不接板子，把舊的 wav (或含 audio.wav 的資料夾) 當成輸入測試")
    ap.add_argument("--fruit")
    ap.add_argument("--support", choices=SUPPORTS)
    ap.add_argument("--method")
    ap.add_argument("--note")
    ap.add_argument("--out", default=str(HERE / "measurements"))
    ap.add_argument("--photo", action="store_true", help="每筆合格後拍一張照片")
    # 觸發
    ap.add_argument("--trigger-x", type=float, default=tf.THRESH_X_MEDIAN,
                    help="觸發門檻 = 背景雜訊的幾倍 (預設 6)")
    ap.add_argument("--gap", type=float, default=1.2,
                    help="最後一下之後安靜幾秒就結束這一筆")
    ap.add_argument("--max-seconds", type=float, default=8.0, help="一筆最長幾秒")
    ap.add_argument("--pre", type=float, default=0.8, help="第一下之前保留幾秒")
    # 品質門檻
    ap.add_argument("--min-taps", type=int, default=3, help="至少幾下乾淨的敲擊")
    ap.add_argument("--max-taps", type=int, default=6, help="最多幾下 (太多可能是雜訊)")
    ap.add_argument("--max-noise", type=int, default=1,
                    help="最多允許幾個被判成雜訊或太弱的候選")
    ap.add_argument("--max-peak-cv", type=float, default=40.0,
                    help="同一筆的峰值 (力道) CV 上限 %%")
    ap.add_argument("--max-c30-cv", type=float, default=20.0,
                    help="同一筆的 c30 CV 上限 %%")
    ap.add_argument("--peak-range", type=float, default=2.0,
                    help="峰值中位數要在本次基準的 1/N ~ N 倍之內 (抓距離或敲法改變)")
    ap.add_argument("--min-snr", type=float, default=8.0)
    ap.add_argument("--max-tail", type=float, default=1.0)
    ap.add_argument("--blind", action="store_true",
                    help="盲測模式：畫面不顯示 c30 和平均值，存到 measurements_blind\\")
    ap.add_argument("--target-n", type=int, default=12,
                    help="盲測模式：合格幾筆後提示換下一顆")
    ap.add_argument("--target-se", type=float, default=3.0,
                    help="跨筆平均誤差 %% 低於這個值就提示可以換下一顆")
    return ap.parse_args()


def ask(prompt, default=""):
    text = input(f"{prompt}" + (f" [{default}]" if default else "") + ": ").strip()
    return text or default


def session_meta(args):
    if args.replay:
        return {"fruit_id": args.fruit or "REPLAY", "support": args.support or "hand",
                "tap_method": args.method or "", "note": args.note or ""}
    fruit = args.fruit or ask("芭樂編號 (例如 G04，桌面基準用 CTRL03)")
    while not fruit:
        fruit = ask("編號不可空白")
    support = args.support or ask("擺放方式 hand=手持 / pad=軟墊 / table=桌面", "hand")
    while support not in SUPPORTS:
        support = ask("請輸入 hand、pad 或 table", "hand")
    method = args.method or ask("敲法 (knuckle_back=指背第二節 / knuckle_pad=指腹側)",
                                "knuckle_back")
    note = args.note if args.note is not None else ask("備註 (可空白)")
    return {"fruit_id": fruit, "support": support, "tap_method": method, "note": note}


# ---------------------------------------------------------------- 封包
MAGICS = {b"AUD0": 8192, b"JPG0": 4_000_000, b"TXT0": 512}


class FrameParser:
    """板子送來的 bytes -> (類型, 內容)。遇到亂碼會自動重新對齊。"""

    def __init__(self):
        self.buf = bytearray()

    def feed(self, data):
        self.buf.extend(data)
        out = []
        while True:
            if len(self.buf) < 8:
                break
            magic = bytes(self.buf[:4])
            if magic not in MAGICS:
                # 找下一個可能的標頭
                idx = min((i for i in (self.buf.find(m, 1) for m in MAGICS) if i > 0),
                          default=-1)
                if idx < 0:
                    del self.buf[:-3]
                    break
                del self.buf[:idx]
                continue
            n = struct.unpack("<I", self.buf[4:8])[0]
            if n > MAGICS[magic]:
                del self.buf[:1]
                continue
            if len(self.buf) < 8 + n:
                break
            out.append((magic, bytes(self.buf[8:8 + n])))
            del self.buf[:8 + n]
        return out


# ---------------------------------------------------------------- 品質檢查
def analyze_segment(x, args):
    """x: float 音訊 (-1~1)。回傳每個候選的資料，規則和 tap_features.py 相同。"""
    fs = RATE
    x = x - x.mean()
    y = sosfiltfilt(butter(4, tf.HIGHPASS_HZ, "hp", fs=fs, output="sos"), x)
    peaks, _ = tf.detect_taps(y, fs)
    taps = []
    for p in peaks:
        pk = float(abs(y[p]))
        pre = tf.seg(y, fs, p, (-tf.PRE_NOISE_S[0], -tf.PRE_NOISE_S[1]))
        noise = float(np.sqrt(np.mean(pre ** 2))) if len(pre) > 100 else float("nan")
        snr = pk / noise if noise > 0 else float("nan")
        head = tf.seg(y, fs, p, tf.HEAD)
        tail = tf.seg(y, fs, p, tf.TAIL)
        e_head = float(np.sum(head ** 2))
        tail_ratio = float(np.sum(tail ** 2)) / e_head if e_head > 0 else float("nan")
        full_tail = len(tail) >= int((tf.TAIL[1] - tf.TAIL[0]) * fs) - 1
        reason = ""
        if not full_tail:
            reason = "end"
        elif not (snr >= args.min_snr):
            reason = "low_snr"
        elif not (tail_ratio < args.max_tail):
            reason = "shape"
        taps.append({"t_s": round(p / fs, 4), "peak": round(pk, 5),
                     "local_snr": round(snr, 1), "tail_ratio": round(tail_ratio, 4),
                     "c30": round(tf.centroid(tf.seg(y, fs, p, tf.WINDOWS["c30"]), fs), 1),
                     "kept": 0 if reason else 1, "reason": reason})
    return taps


def cv_pct(v):
    v = np.asarray(v, float)
    return float(np.std(v, ddof=1) / np.mean(v) * 100) if len(v) >= 2 else 0.0


def judge(taps, ref_peak, args, gap_in_data):
    kept = [t for t in taps if t["kept"]]
    noisy = [t for t in taps if not t["kept"] and t["reason"] != "end"]
    reasons = []
    if gap_in_data:
        reasons.append("傳輸中斷 (電腦太忙或 USB 不穩)")
    if len(kept) < args.min_taps:
        reasons.append(f"乾淨的敲擊只有 {len(kept)} 下 (至少 {args.min_taps})")
    if len(kept) > args.max_taps:
        reasons.append(f"敲了 {len(kept)} 下，太多 (最多 {args.max_taps})")
    if len(noisy) > args.max_noise:
        reasons.append(f"雜訊或太弱的候選 {len(noisy)} 個 (最多 {args.max_noise})，環境太吵")
    peak_med = float(np.median([t["peak"] for t in kept])) if kept else 0.0
    peak_cv = cv_pct([t["peak"] for t in kept])
    c30_cv = cv_pct([t["c30"] for t in kept])
    c30_med = float(np.median([t["c30"] for t in kept])) if kept else 0.0
    if len(kept) >= 2 and peak_cv > args.max_peak_cv:
        reasons.append(f"力道不一致 (峰值 CV {peak_cv:.0f}% > {args.max_peak_cv:.0f}%)")
    if len(kept) >= 2 and c30_cv > args.max_c30_cv:
        reasons.append(f"聲音不穩 (c30 CV {c30_cv:.0f}% > {args.max_c30_cv:.0f}%)")
    if ref_peak and kept:
        ratio = peak_med / ref_peak
        if ratio > args.peak_range or ratio < 1 / args.peak_range:
            reasons.append(f"音量是本次基準的 {ratio:.1f} 倍 (距離或敲法可能變了)")
    stats = {"n_kept": len(kept), "n_noise": len(noisy), "peak_median": round(peak_med, 5),
             "peak_cv": round(peak_cv, 1), "c30_median": round(c30_med, 1),
             "c30_cv": round(c30_cv, 1)}
    return (not reasons), reasons, stats


# ---------------------------------------------------------------- 存檔
def save_sample(root, pcm16, meta, quality, taps):
    root.mkdir(parents=True, exist_ok=True)
    d = root / f"sample_{datetime.now():%Y%m%d_%H%M%S_%f}"
    d.mkdir()
    with wave.open(str(d / "audio.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm16.astype("<i2").tobytes())
    info = {**meta, "saved_at": datetime.now().isoformat(timespec="seconds"),
            "sample_rate": RATE, "audio_seconds": round(len(pcm16) / RATE, 3),
            "trigger": "audio", **quality, "taps": taps}
    (d / "meta.json").write_text(json.dumps(info, ensure_ascii=False, indent=2),
                                 encoding="utf-8")
    return d


# ---------------------------------------------------------------- 主邏輯
class Recorder:
    def __init__(self, args, meta, send=None):
        self.a = args
        self.meta = meta
        self.send = send or (lambda b: None)
        self.sos = butter(4, tf.HIGHPASS_HZ, "hp", fs=RATE, output="sos")
        self.zi = None
        self.hist = np.zeros(0, np.int16)        # 最近的原始音訊
        self.hist_start = 0                       # hist[0] 的樣本序號
        self.next_seq = None
        self.gaps = []                            # 傳輸中斷的位置
        self.pending = np.zeros(0)                # 還沒湊滿 2 ms 的濾波後樣本
        self.blk = 0                              # 已處理的 2 ms 區塊數 (對應樣本序號)
        self.blk0 = None
        self.noise = deque(maxlen=int(3.0 / tf.ENV_BLOCK_S))
        self.active = False
        self.cooldown_until = 0
        self.ref_peaks = []
        self.passed = []                          # 合格筆的 c30 中位數
        self.n_fail = 0
        self.photo_dir = None
        self.calibrated_msg = False

    # 每收到一段音訊就呼叫
    def feed(self, seq, pcm):
        if self.next_seq is not None and seq != self.next_seq:
            self.gaps.append(seq)
            # 中斷時重設，避免把兩段接在一起
            self.hist = np.zeros(0, np.int16)
            self.hist_start = seq
            self.pending = np.zeros(0)
            self.blk0 = None
            # 區塊計數會從 0 重來，冷卻時間也要歸零，不然會一直卡在冷卻 (不再觸發)
            self.cooldown_until = 0
            if self.active:
                print("  [傳輸中斷，這一筆作廢]\n    已重新就緒，請在同一個點重敲")
                self.active = False
        if self.blk0 is None:
            self.blk0 = seq
            self.blk = 0
            self.hist_start = seq
            self.zi = sosfilt_zi(self.sos) * 0
        self.next_seq = seq + len(pcm)
        self.hist = np.concatenate([self.hist, pcm])
        keep = int((self.a.max_seconds + self.a.pre + 2) * RATE)
        if len(self.hist) > keep:
            cut = len(self.hist) - keep
            self.hist = self.hist[cut:]
            self.hist_start += cut
        y, self.zi = sosfilt(self.sos, pcm.astype(float) / 32768.0, zi=self.zi)
        self.pending = np.concatenate([self.pending, y])
        nb = len(self.pending) // BLOCK
        if nb == 0:
            return
        env = np.abs(self.pending[:nb * BLOCK]).reshape(nb, BLOCK).max(axis=1)
        self.pending = self.pending[nb * BLOCK:]
        for e in env:
            self.on_block(float(e))
            self.blk += 1

    def sample_at(self, blk):
        return self.blk0 + blk * BLOCK

    def on_block(self, e):
        now = self.blk
        per_s = int(1 / tf.ENV_BLOCK_S)
        if not self.active:
            if len(self.noise) < per_s:              # 前 1 秒先量背景
                self.noise.append(e)
                return
            floor = float(np.median(self.noise))
            thr = self.a.trigger_x * floor
            if not self.calibrated_msg:
                self.calibrated_msg = True
                print(f"背景雜訊量好了 (底線 {floor:.5f})。可以開始敲：每個點敲 3-4 下，"
                      f"敲完停 {self.a.gap:.1f} 秒會自動結束一筆。")
            if now < self.cooldown_until:
                self.noise.append(e)
                return
            if e > thr:
                self.active = True
                self.thr = thr
                self.seg_start = max(self.sample_at(now) - int(self.a.pre * RATE),
                                     self.hist_start)
                self.last_hit = now
                self.last_group = now
                self.n_trig = 1
                self.gap_at_start = len(self.gaps)
                print("  偵測到敲擊，錄音中...", end="", flush=True)
            else:
                self.noise.append(e)
            return
        # 錄音中
        if e > self.thr:
            if (now - self.last_group) * tf.ENV_BLOCK_S > tf.MIN_GAP_S:
                self.n_trig += 1
                print(f" {self.n_trig}", end="", flush=True)
            self.last_group = now
            self.last_hit = now
        quiet = (now - self.last_hit) * tf.ENV_BLOCK_S
        length = (self.sample_at(now) - self.seg_start) / RATE
        if quiet >= self.a.gap or length >= self.a.max_seconds:
            self.active = False
            self.cooldown_until = now + int(0.3 / tf.ENV_BLOCK_S)
            print()
            self.finish(self.seg_start, self.sample_at(now))

    def finish(self, s0, s1):
        a = self.a
        i0 = s0 - self.hist_start
        i1 = s1 - self.hist_start
        pcm = self.hist[max(0, i0):max(0, i1)].copy()
        if self.n_trig < 2:
            print("  只有 1 個聲音，當成雜訊略過")
            return
        taps = analyze_segment(pcm.astype(float) / 32768.0, a)
        if not any(t["kept"] for t in taps):
            print("  沒有乾淨的敲擊 (只有雜訊)，略過")
            return
        ref = float(np.median(self.ref_peaks)) if len(self.ref_peaks) >= 3 else None
        ok, reasons, st = judge(taps, ref, a, len(self.gaps) > self.gap_at_start)
        quality = {"quality_pass": ok, "quality_reasons": reasons, **st,
                   "ref_peak": round(ref, 5) if ref else None}
        if a.blind:
            # 盲測：不顯示任何和 c30 有關的數字
            line = f"{st['n_kept']} 下  力道 CV {st['peak_cv']:.0f}%"
            shown_reasons = ["聲音不穩 (數字隱藏)" if r.startswith("聲音不穩") else r
                             for r in reasons]
        else:
            line = (f"{st['n_kept']} 下  c30 {st['c30_median']:.0f} Hz (CV {st['c30_cv']:.0f}%)  "
                    f"峰值 {st['peak_median']:.4f} (CV {st['peak_cv']:.0f}%)")
            shown_reasons = reasons
        if ok:
            d = None if a.dry else save_sample(Path(a.out), pcm, self.meta, quality, taps)
            self.passed.append(st["c30_median"])
            if len(self.ref_peaks) < 5:
                self.ref_peaks.append(st["peak_median"])
            self.send(b"G")
            n = len(self.passed)
            msg = f"  ✔ 合格 第 {n} 筆  {line}"
            if a.blind:
                if n >= a.target_n:
                    msg += f"\n    已經 {n} 筆，可以換下一顆 (Ctrl+C 結束)"
            elif n >= 2:
                v = np.array(self.passed)
                se = float(np.std(v, ddof=1) / math.sqrt(n) / np.mean(v) * 100)
                msg += f"\n    目前 {n} 筆平均 c30 {np.mean(v):.0f} Hz，平均誤差 {se:.1f}%"
                if se <= a.target_se and n >= 6:
                    msg += f"  -> 已低於 {a.target_se:.0f}%，可以換下一顆"
            print(msg + "\n    換下一個敲擊點")
            if a.photo and d:
                self.photo_dir = d
                self.send(b"P")
        else:
            self.n_fail += 1
            if not a.dry:
                save_sample(Path(a.out + "_rejected"), pcm, self.meta, quality, taps)
            self.send(b"B")
            print(f"  ✘ 不合格  {line}\n    原因: " + "；".join(shown_reasons) + "\n    請在同一個點重敲")
            print("\a", end="", flush=True)

    def on_photo(self, jpeg):
        if self.photo_dir is None:
            return
        if jpeg:
            (self.photo_dir / "image.jpg").write_bytes(jpeg)
            info = json.loads((self.photo_dir / "meta.json").read_text(encoding="utf-8"))
            info["jpeg_bytes"] = len(jpeg)
            (self.photo_dir / "meta.json").write_text(
                json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        else:
            print("    (照片拍攝失敗，音訊已存)")
        self.photo_dir = None


# ---------------------------------------------------------------- 執行
def run_serial(args, rec):
    import serial
    from serial.tools import list_ports
    port_name = args.port
    if not port_name:
        ports = list(list_ports.comports())
        if len(ports) == 1:
            port_name = ports[0].device
        else:
            for p in ports:
                print(f"{p.device}: {p.description}")
            raise SystemExit("請加上 --port COM4 (換成實際埠號)")
    print(f"開啟 {port_name} (請先關閉 Arduino 序列監控視窗)")
    with serial.Serial(port_name, 921600, timeout=0.05, write_timeout=2) as port:
        rec.send = lambda b: port.write(b)
        parser = FrameParser()
        time.sleep(0.3)
        port.reset_input_buffer()
        port.write(b"S")
        print("等待板子...（先保持安靜約 1 秒量背景雜訊）  Ctrl+C 結束")
        last_data = time.monotonic()
        try:
            while True:
                data = port.read(8192)
                if data:
                    last_data = time.monotonic()
                elif time.monotonic() - last_data > 3:
                    print("3 秒沒收到資料：確認韌體是 fruit_stream.ino，或按板子 RESET")
                    port.write(b"S")
                    last_data = time.monotonic()
                for kind, body in parser.feed(data):
                    if kind == b"AUD0":
                        seq = struct.unpack("<I", body[:4])[0]
                        rec.feed(seq, np.frombuffer(body[4:], dtype="<i2"))
                    elif kind == b"JPG0":
                        rec.on_photo(body)
                    elif kind == b"TXT0":
                        msg = body.decode("utf-8", "replace")
                        if msg != "STREAMING":
                            print(f"板子: {msg}")
                        if msg.startswith("READY"):
                            port.write(b"S")
        finally:
            try:
                port.write(b"X")
            except Exception:
                pass


def run_replay(args, rec):
    """把舊錄音一段一段餵進去，就像板子傳來的一樣。"""
    files = []
    for p in args.replay:
        p = Path(p)
        files += sorted(p.rglob("audio.wav")) if p.is_dir() else [p]
    seq = 0
    silence = np.zeros(int(1.5 * RATE), np.int16)
    for f in files:
        with wave.open(str(f), "rb") as w:
            pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
        print(f"--- {f.parent.name if f.name == 'audio.wav' else f.name}")
        # 前後補一點背景 (用該檔開頭的安靜段)，讓每個檔案各自結束
        bg = pcm[:int(0.5 * RATE)]
        pad = np.resize(bg, len(silence)) if len(bg) else silence
        for chunk_src in (pad, pcm, pad, pad):
            for i in range(0, len(chunk_src), 512):
                c = chunk_src[i:i + 512]
                rec.feed(seq, c)
                seq += len(c)


def main():
    args = get_args()
    meta = session_meta(args)
    args.dry = bool(args.replay)
    if args.blind and args.out == str(HERE / "measurements"):
        args.out = str(HERE / "measurements_blind")
    print(f"本次樣本記錄為 {meta}")
    if args.dry:
        print("測試模式：只顯示判斷結果，不存檔")
    else:
        print(f"合格存到 {args.out}\\，不合格存到 {args.out}_rejected\\")
    if args.blind:
        print("盲測模式：畫面不顯示 c30。評分完之前，不要打開這個資料夾、不要跑 tap_features。")
    rec = Recorder(args, meta)
    try:
        if args.replay:
            run_replay(args, rec)
        else:
            run_serial(args, rec)
    except KeyboardInterrupt:
        pass
    finally:
        print(f"\n結束：合格 {len(rec.passed)} 筆，不合格 {rec.n_fail} 筆")


if __name__ == "__main__":
    main()
