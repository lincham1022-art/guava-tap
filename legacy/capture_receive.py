"""Receive paired JPEG + raw PCM16 audio from fruit_capture.ino."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import struct
import time
import wave

import serial
from serial.tools import list_ports

ROOT = Path(__file__).resolve().parent / "measurements"
RATE = 16000
MAX_AUDIO = RATE * 20 * 2
MAX_JPEG = 2_000_000


def read_exact(port, count, timeout=40):
    out = bytearray()
    deadline = time.monotonic() + timeout
    while len(out) < count:
        if time.monotonic() > deadline:
            raise TimeoutError(f"Received {len(out)}/{count} bytes")
        block = port.read(min(8192, count - len(out)))
        if block:
            out.extend(block)
    return bytes(out)


def choose_port(specified):
    if specified:
        return specified
    ports = list(list_ports.comports())
    if len(ports) == 1:
        return ports[0].device
    for item in ports:
        print(f"{item.device}: {item.description}")
    raise SystemExit("Please specify --port COM4 (use the actual COM port)")


SUPPORTS = ("hand", "pad", "table")


def ask(prompt, default=""):
    text = input(f"{prompt}" + (f" [{default}]" if default else "") + ": ").strip()
    return text or default


def session_meta(args):
    """Ask once per session; every saved sample gets a copy in meta.json."""
    fruit = args.fruit or ask("芭樂編號 (例如 G01)")
    while not fruit:
        fruit = ask("芭樂編號不可空白")
    support = args.support or ask("擺放方式 hand=手持 / pad=軟墊 / table=桌面", "hand")
    while support not in SUPPORTS:
        support = ask("請輸入 hand、pad 或 table", "hand")
    method = args.method or ask("敲法 (例如 中指彈、木棒)", "finger_flick")
    note = args.note if args.note is not None else ask("備註 (可空白)")
    return {"fruit_id": fruit, "support": support, "tap_method": method, "note": note}


def receive_sample(port, meta):
    port.write(b"R")
    port.flush()
    if read_exact(port, 4, 8) != b"MEA0":
        raise ValueError("Invalid sample header; reset the board and restart")
    jpeg_size, audio_size = struct.unpack("<II", read_exact(port, 8, 8))
    if not 100 <= jpeg_size <= MAX_JPEG:
        raise ValueError(f"Invalid JPEG size: {jpeg_size}")
    if not 2 <= audio_size <= MAX_AUDIO or audio_size % 2:
        raise ValueError(f"Invalid audio size: {audio_size}")
    jpeg = read_exact(port, jpeg_size)
    pcm = read_exact(port, audio_size)
    if not jpeg.startswith(b"\xff\xd8") or not jpeg.endswith(b"\xff\xd9"):
        raise ValueError("Incomplete JPEG; reset the board and restart")

    # Only create the sample after both payloads have passed basic checks.
    ROOT.mkdir(parents=True, exist_ok=True)
    sample = ROOT / f"sample_{datetime.now():%Y%m%d_%H%M%S_%f}"
    sample.mkdir()
    try:
        (sample / "image.jpg").write_bytes(jpeg)
        with wave.open(str(sample / "audio.wav"), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(RATE)
            wav.writeframes(pcm)
    except Exception:
        (sample / "image.jpg").unlink(missing_ok=True)
        (sample / "audio.wav").unlink(missing_ok=True)
        sample.rmdir()
        raise
    info = {**meta, "saved_at": datetime.now().isoformat(timespec="seconds"),
            "sample_rate": RATE, "audio_seconds": round(audio_size / (RATE * 2), 3),
            "jpeg_bytes": jpeg_size}
    (sample / "meta.json").write_text(json.dumps(info, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
    print(f"Saved: {sample} ({info['audio_seconds']:.2f} s audio, "
          f"{meta['fruit_id']} / {meta['support']})")


def main():
    parser = argparse.ArgumentParser(description="Receive paired photo and audio samples")
    parser.add_argument("--port", help="Serial port, e.g. COM4")
    parser.add_argument("--fruit", help="fruit id, e.g. G01")
    parser.add_argument("--support", choices=SUPPORTS, help="hand / pad / table")
    parser.add_argument("--method", help="tap method, e.g. finger_flick")
    parser.add_argument("--note", help="free text note")
    args = parser.parse_args()
    meta = session_meta(args)
    print(f"本次所有樣本會記錄為：{meta}（要換芭樂或擺放方式請重新執行）")
    port_name = choose_port(args.port)
    print(f"Opening {port_name}. Close Arduino Serial Monitor first.")
    with serial.Serial(port_name, 921600, timeout=0.5, write_timeout=3) as port:
        print("Touch 1: record; touch 2: photo; touch 3: stop/save. Ctrl+C: quit.")
        while True:
            line = port.readline().decode("ascii", errors="replace").strip()
            if line == "SAMPLE":
                try:
                    receive_sample(port, meta)
                except (TimeoutError, ValueError, OSError, serial.SerialException) as exc:
                    print(f"Receive failed: {exc}. Reset the board and restart this script.")
                    break
            elif line and len(line) < 120:
                print(f"Board: {line}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
