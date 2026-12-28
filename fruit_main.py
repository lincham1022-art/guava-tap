r"""
fruit_main.py - 錄音 + 自動判斷 主程式 (2026-12-08)

觸控模式 (預設，韌體要燒 firmware\fruit_stream_touch\fruit_stream_touch.ino):
  摸一下  -> 開始錄這一顆
  中間    -> 想敲幾次就敲幾次；每次敲 7 下以內，停 1.2 秒自動分成一筆，每筆各自做品質檢查
  再摸一下 -> 結束這一顆，馬上判斷 (合格不到 3 筆、或正在敲的時候摸到，不會結束；2 秒內連摸兩下 = 強制結束) (2 顆以上會和上一顆比，3 顆以上列排名)
  再摸     -> 開始下一個編號 ...
  (沒有觸控模組或還沒燒新韌體時，在視窗按 Enter 也等於摸一下)

用法:
  py fruit_main.py --port COM4 CTRL08 G18 G19
      依序的編號：CTRL 開頭是桌面基準 (敲桌子)，其他是手持芭樂 (指背敲)
      編號用完會自動往下編 (G19 -> G20 -> G21 ...)
  py fruit_main.py --port COM4 G18 G19             不敲桌面基準 (單顆判斷信心較保守，兩顆比較不受影響)
  py fruit_main.py --port COM4 CTRL08 G18 --no-touch   沒有觸控：每顆錄滿 --n 筆合格自動換下一顆
  py fruit_main.py CTRL09 T15 T16 --replay 資料夾...    不接板子拿舊錄音測試 (編號寫在 --replay 前面；自動用 --no-touch)

建議每顆至少 8 筆合格 (錄到會提示)；少於 3 筆不判斷，編號會保留讓你重錄。
不用另外跑降噪 / 分析 / 切片：tap_features 會自己濾波、找出每一下。
只用「這次執行」錄到的錄音判斷，不會混到以前同編號的舊資料。
Ctrl+C 結束；正在錄的那顆如果有 3 筆以上也會先判斷。
需要: pyserial, numpy, scipy；同一個資料夾要有 capture_auto.py、tap_features.py、texture_judge.py
(單顆分級要先跑過 py texture_judge.py calibrate 產生 texture_model.json；比較兩顆不需要)
"""

import argparse
import contextlib
import io
import os
import re
import struct
import time
from pathlib import Path

import numpy as np

import capture_auto as ca
import tap_features as tf
import texture_judge as tj

HERE = Path(__file__).resolve().parent
SWITCH_PAUSE_S = 3.0      # 無觸控模式換顆時的停頓
TOUCH_IGNORE_S = 0.5      # 摸完後這段時間不收聲音 (避免摸的聲音被當敲擊)
MIN_JUDGE = 3             # 少於這麼多筆合格不判斷 (摸觸控也不會結束)
FORCE_END_S = 2.0         # 這麼短時間內連摸兩下 = 強制結束 / 放棄這顆
QUIET_FLOOR = 0.0002      # 安靜房間的背景雜訊 (12/08 錄音量到的)
NOISY_FLOOR = 0.001       # 超過這個就提醒背景太吵


def get_args():
    ap = argparse.ArgumentParser(description="錄音 + 自動判斷質地")
    ap.add_argument("items", nargs="+", help="依序要錄的編號，例如 CTRL08 G18 G19")
    ap.add_argument("--port", help="序列埠，例如 COM4")
    ap.add_argument("--no-touch", action="store_true", help="沒有觸控：錄滿 --n 筆自動換下一顆")
    ap.add_argument("--replay", nargs="+", help="不接板子，用舊錄音 (含 audio.wav 的資料夾) 測試")
    ap.add_argument("--n", type=int, default=8, help="每顆芭樂建議 / 無觸控時要幾筆合格 (預設 8)")
    ap.add_argument("--n-ctrl", type=int, default=5, help="桌面基準建議 / 無觸控時要幾筆合格 (預設 5)")
    ap.add_argument("--method", default="knuckle_back")
    ap.add_argument("--out", default=str(HERE / "measurements"))
    ap.add_argument("--model", default=str(HERE / "texture_model.json"))
    ap.add_argument("--photo", action="store_true")
    ap.add_argument("--blind", action="store_true",
                    help="盲測 / 收資料用：不顯示 c30 數值和判斷結果，避免影響試吃評分")
    # 以下和 capture_auto.py 一樣 (只有 --max-taps 改成 7)
    ap.add_argument("--trigger-x", type=float, default=tf.THRESH_X_MEDIAN)
    ap.add_argument("--gap", type=float, default=1.2)
    ap.add_argument("--max-seconds", type=float, default=8.0)
    ap.add_argument("--pre", type=float, default=0.8)
    ap.add_argument("--min-taps", type=int, default=3)
    ap.add_argument("--max-taps", type=int, default=7)
    ap.add_argument("--max-noise", type=int, default=1)
    ap.add_argument("--max-peak-cv", type=float, default=40.0)
    ap.add_argument("--max-c30-cv", type=float, default=20.0)
    ap.add_argument("--peak-range", type=float, default=2.0)
    ap.add_argument("--min-snr", type=float, default=8.0)
    ap.add_argument("--max-tail", type=float, default=1.0)
    ap.add_argument("--target-se", type=float, default=3.0)
    a = ap.parse_args()
    a.dry = False
    if a.replay:
        a.no_touch = True
    return a


def is_ctrl(fid):
    return fid.upper().startswith("CTRL")


def next_id(fid):
    """G19 -> G20，CTRL08 -> CTRL09 (保留位數)"""
    m = re.match(r"^(.*?)(\d+)$", fid)
    if not m:
        return fid + "_2"
    return f"{m.group(1)}{int(m.group(2)) + 1:0{len(m.group(2))}d}"


# capture_auto 存檔後記下資料夾，主程式才知道這一輪錄了哪些
_saved = []
_orig_save = ca.save_sample


def _save_and_remember(root, pcm16, meta, quality, taps):
    d = _orig_save(root, pcm16, meta, quality, taps)
    if quality.get("quality_pass"):
        _saved.append((meta["fruit_id"], str(d)))
    return d


ca.save_sample = _save_and_remember


class Session(ca.Recorder):
    """觸控開始 / 結束一顆；中間每次敲擊各自是一筆"""

    def __init__(self, args):
        self.a = args
        self.items = list(args.items)
        self.idx = 0
        super().__init__(args, self.meta_for(self.items[0]))
        self.model = tj.load_model(args.model) if os.path.exists(args.model) else None
        self.done = []
        self.recording = args.no_touch      # 觸控模式要先摸一下才開始
        self.hinted = False
        self.idle_msg = False
        self.last_touch = -1e9
        if args.no_touch:
            self.announce()
        else:
            print(f"\n準備好了。摸一下觸控開始錄 {self.cur()}"
                  f" ({'桌面基準，敲桌子' if is_ctrl(self.cur()) else '手持芭樂，用指背敲'})")

    def cur(self):
        while self.idx >= len(self.items):
            self.items.append(next_id(self.items[-1]))
        return self.items[self.idx]

    def meta_for(self, fid):
        return {"fruit_id": fid, "support": "table" if is_ctrl(fid) else "hand",
                "tap_method": self.a.method, "note": "fruit_main"}

    def target(self):
        return self.a.n_ctrl if is_ctrl(self.cur()) else self.a.n

    def announce(self):
        fid = self.cur()
        where = "敲桌子 (桌面基準)" if is_ctrl(fid) else "手持芭樂，用指背敲"
        if self.a.no_touch:
            print(f"\n===== {fid}：{where}，要 {self.target()} 筆合格 =====")
        else:
            print(f"\n===== 開始錄 {fid}：{where} =====\n"
                  f"  每次敲 7 下以內，停 {self.a.gap:.1f} 秒自動分筆；建議 {self.target()} 筆合格以上\n"
                  f"  錄夠了再摸一下觸控結束這顆")

    def start_item(self):
        fid = self.cur()
        old = [x for x in _saved if x[0] == fid]
        if old:                                # 重錄：上一次沒判斷的那幾筆不算 (檔案還在 measurements\ 裡)
            _saved[:] = [x for x in _saved if x[0] != fid]
            print(f"  (重錄 {fid}：上次那 {len(old)} 筆不算進這次判斷)")
        self.meta = self.meta_for(fid)
        self.passed, self.ref_peaks, self.n_fail = [], [], 0   # 桌面和手持音量差很多，基準要重設
        self.hinted = False
        self.recording = True
        self.cooldown_until = self.blk + int(TOUCH_IGNORE_S / tf.ENV_BLOCK_S)
        self.announce()

    # 沒在錄的時候只更新背景雜訊，不觸發
    def on_block(self, e):
        if not self.recording:
            self.noise.append(e)
            if not self.idle_msg and len(self.noise) >= int(1 / tf.ENV_BLOCK_S):
                self.idle_msg = True
                floor = float(np.median(self.noise))
                print(f"板子連上了，有收到聲音 (背景雜訊 {floor:.5f})。")
                if floor > NOISY_FLOOR:
                    print(f"  ⚠ 背景比平常吵約 {floor / QUIET_FLOOR:.0f} 倍：程式照樣會跑，但觸發門檻會跟著變高，"
                          "敲太小聲不會被偵測，雜訊多的筆也會被判不合格")
                print("  等你摸觸控 (沒有觸控模組的話，按 Enter 也可以當成摸一下)")
            return
        super().on_block(e)

    def finish(self, s0, s1):
        before = len(self.passed)
        if self.a.blind:                      # 把 c30 數字藏起來再印
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                super().finish(s0, s1)
            text = re.sub(r"c30 \d+ Hz \(CV \d+%\)\s*", "", buf.getvalue())
            text = re.sub(r"平均 c30 \d+ Hz，", "", text)
            print(text, end="", flush=True)
        else:
            super().finish(s0, s1)
        if len(self.passed) == before:
            return
        n = len(self.passed)
        if self.a.no_touch:
            if n >= self.target():
                self.end_item()
        elif n >= self.target() and not self.hinted:
            self.hinted = True
            print(f"  >> 已經 {n} 筆合格，夠了的話摸一下觸控結束 {self.cur()}")

    def on_touch(self):
        now = time.monotonic()
        double = now - self.last_touch < FORCE_END_S
        self.last_touch = now
        if not self.recording:
            self.start_item()
            return
        if not double:
            if self.active:
                # 敲擊途中摸到觸控 (常是敲的時候手碰到模組)：不打斷這筆
                print("\n  (敲擊中摸到觸控，先不結束；這筆敲完停下來後再摸一下)")
                return
            if len(self.passed) < MIN_JUDGE:
                print(f"\n  (現在只有 {len(self.passed)} 筆合格，至少要 {MIN_JUDGE} 筆才結束；繼續敲。"
                      f"真的要放棄這顆就 {FORCE_END_S:.0f} 秒內連摸兩下)")
                return
        if self.active:                       # 正在錄的那筆先收尾
            self.active = False
            print()
            self.finish(self.seg_start, self.sample_at(self.blk))
        self.end_item()

    def end_item(self):
        fid = self.cur()
        self.recording = False
        n = len(self.passed)
        if n < MIN_JUDGE:
            print(f"\n{fid} 只有 {n} 筆合格 (至少 {MIN_JUDGE})，不判斷。"
                  f"摸一下觸控重錄 {fid}" if not self.a.no_touch else f"\n{fid} 合格太少，不判斷")
            if self.a.no_touch:
                self.idx += 1
                self.start_item()
            return
        self.done.append(fid)
        report(self, fid)
        self.idx += 1
        if self.a.no_touch:
            if self.idx >= len(self.a.items):
                print("\n全部錄完了。按 Ctrl+C 結束程式。")
                return
            self.start_item()
            self.cooldown_until = self.blk + int(SWITCH_PAUSE_S / tf.ENV_BLOCK_S)
            print(f"  ({SWITCH_PAUSE_S:.0f} 秒內不收聲音，請換芭樂)")
        else:
            print(f"\n摸一下觸控開始錄 {self.cur()}"
                  f" ({'桌面基準，敲桌子' if is_ctrl(self.cur()) else '手持芭樂，用指背敲'})")


# ---------------------------------------------------------------- 板子
def run_serial(args, rec):
    """和 capture_auto.run_serial 一樣，多處理觸控 ("TOUCH")"""
    try:
        import serial
        from serial.tools import list_ports
    except ImportError:
        import sys
        raise SystemExit("這個 Python 沒有裝 pyserial。請執行：\n"
                         f'  "{sys.executable}" -m pip install pyserial\n'
                         "裝好再重跑一次。")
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
    try:
        port = serial.Serial(port_name, 921600, timeout=0.05, write_timeout=2)
    except serial.SerialException as e:
        ports = list(list_ports.comports())
        have = "\n".join(f"  {p.device}: {p.description}" for p in ports) or "  (一個都沒有：板子沒插好，或 USB 線只能充電)"
        why = "被別的程式佔用 (Arduino 序列監控視窗？)" if "Access" in str(e) or "PermissionError" in str(e) else "不存在"
        raise SystemExit(f"打不開 {port_name}：{why}\n目前電腦上的序列埠：\n{have}\n"
                         "換成正確的埠號再跑，例如 --port COM5")
    with port:
        rec.send = lambda b: port.write(b)
        parser = ca.FrameParser()
        time.sleep(0.3)
        port.reset_input_buffer()
        port.write(b"S")
        print("等待板子... (先保持安靜約 1 秒量背景雜訊)  Ctrl+C 結束")
        last_data = time.monotonic()
        got_touch = False
        try:
            import msvcrt                     # Windows：按 Enter 當成摸觸控
        except ImportError:
            msvcrt = None
        try:
            while True:
                if msvcrt and not args.no_touch:
                    while msvcrt.kbhit():
                        if msvcrt.getwch() in "\r\n":
                            print("  [Enter]")
                            rec.on_touch()
                data = port.read(8192)
                if data:
                    last_data = time.monotonic()
                elif time.monotonic() - last_data > 3:
                    print("3 秒沒收到資料：確認韌體是 fruit_stream_touch.ino，或按板子 RESET")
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
                        if msg == "TOUCH":
                            got_touch = True
                            if not args.no_touch:
                                rec.on_touch()
                        elif msg != "STREAMING":
                            print(f"板子: {msg}")
                            if msg.startswith("READY"):
                                port.write(b"S")
                                if not got_touch and not args.no_touch:
                                    print("  (如果摸觸控都沒反應：確認燒的是 fruit_stream_touch.ino、模組接 D2)")
        finally:
            try:
                port.write(b"X")
            except Exception:
                pass


def run_replay(args, rec):
    """不接板子：把舊錄音依序餵進去。
    檔案前後用「該檔自己開頭 / 結尾的安靜段來回鏡像」補 2 秒，接縫不會有喀聲
    (capture_auto 的 replay 是把開頭 0.5 秒直接重複貼上，接縫會被當成敲擊)"""
    import wave
    import numpy as np

    def mirror_pad(quiet, n, start_at_end):
        q = quiet if start_at_end else quiet[::-1]
        loop = np.concatenate([q[::-1], q]) if len(q) else np.zeros(2, "<i2")
        reps = int(np.ceil(n / len(loop)))
        return np.tile(loop, reps)[:n].astype("<i2")

    files = []
    for p in args.replay:
        p = Path(p)
        files += sorted(p.rglob("audio.wav")) if p.is_dir() else [p]
    seq = 0
    n = int(2.0 * ca.RATE)
    q = int(0.3 * ca.RATE)
    for f in files:
        with wave.open(str(f), "rb") as w:
            pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
        head = mirror_pad(pcm[:q], n, False)[::-1]      # 結尾接回 pcm[0]
        tail = mirror_pad(pcm[-q:], n, True)              # 開頭接著 pcm[-1]
        print(f"--- {f.parent.name}")
        for src in (head, pcm, tail):
            for i in range(0, len(src), 512):
                c = src[i:i + 512]
                rec.feed(seq, c)
                seq += len(c)


# ---------------------------------------------------------------- 判斷
def session_stats(fid):
    cache = {}
    recs = [tj.analyze_recording(d, cache) for f, d in _saved if f == fid]
    return tj.fruit_stats(recs, fid) if recs else None


def report(sess, fid):
    print("\n----------------- 判斷 -----------------")
    s = session_stats(fid)
    if not s:
        print(f"{fid}: 沒有可用的錄音")
        return
    if sess.a.blind:
        print(f"{fid} 錄完：{s['n_good']} 筆合格、{s['n_taps']} 下 (盲測模式，不顯示結果)")
        if not is_ctrl(fid):
            print(f"現在就試吃 {fid}，把評分填進 ratings 表，再錄下一顆")
        print("----------------------------------------")
        return
    if is_ctrl(fid):
        print(f"桌面基準 {fid}: c30 {s['c30']:.0f} Hz (平均誤差 ±{s['se']*100:.1f}%)")
        print("----------------------------------------")
        return
    ctrls = [f for f in sess.done if is_ctrl(f)]
    base = session_stats(ctrls[-1])["c30"] if ctrls and session_stats(ctrls[-1]) else None
    if sess.model:
        print(tj.describe(s, sess.model, base)[0])
    else:
        print(f"{fid}: c30 {s['c30']:.0f} Hz (沒有 texture_model.json，先跑 py texture_judge.py calibrate 才有單顆分級)")
    fruits = [f for f in sess.done if not is_ctrl(f)]
    if len(fruits) >= 2:
        prev = session_stats(fruits[-2])
        if prev:
            print("\n和上一顆比：")
            print(tj.compare_text(s, prev))
    if len(fruits) >= 3:
        ranked = sorted((session_stats(f) for f in fruits), key=lambda x: -x["c30"])
        print("\n本輪排名 (硬脆 -> 偏軟)：" + " > ".join(f"{x['fruit_id']} ({x['c30']:.0f})" for x in ranked))
    print("----------------------------------------")
    print("只判斷質地 (硬脆 <-> 偏軟)；甜度、澀度、濃郁度無法從敲擊聲判斷。")


def main():
    args = get_args()
    print("編號順序：" + " -> ".join(args.items) + (" -> (自動往下編)" if not args.no_touch else ""))
    if not any(is_ctrl(f) for f in args.items):
        print("(沒有桌面基準：單顆判斷會把跨天漂移算進去，信心比較保守；兩顆比較不受影響)")
    if not os.path.exists(args.model):
        print("(找不到 texture_model.json：只會做兩顆比較，單顆分級請先跑 calibrate)")
    print(f"合格存到 {args.out}\\，不合格存到 {args.out}_rejected\\")
    sess = Session(args)
    try:
        if args.replay:
            run_replay(args, sess)
        else:
            run_serial(args, sess)
    except KeyboardInterrupt:
        pass
    finally:
        if sess.recording and len(sess.passed) >= MIN_JUDGE:
            fid = sess.cur()
            print(f"\n結束前先判斷正在錄的 {fid} ({len(sess.passed)} 筆)")
            sess.done.append(fid)
            report(sess, fid)
        print("\n結束。")


if __name__ == "__main__":
    main()
