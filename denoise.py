"""去直流 + 降噪。用法：
    py denoise.py                         # 預設找 measurements/
    py denoise.py --root sample\\G01       # 指定其他資料夾
    py denoise.py --root sample\\G01\\sample_20261130_233840_677139   # 單一樣本也可以
"""
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
import noisereduce as nr

BASE_DIR = Path(__file__).resolve().parent


def resolve_root(arg):
    # 相對路徑一律以「腳本所在資料夾」為基準，不受在哪裡執行 py 影響
    if arg:
        root = Path(arg)
        return root if root.is_absolute() else BASE_DIR / root
    return BASE_DIR / "measurements"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", help="放樣本的資料夾，預設 measurements")
    parser.add_argument("--force", action="store_true", help="已處理過也重做")
    args = parser.parse_args()

    root = resolve_root(args.root)
    print(f"搜尋資料夾：{root}")
    if not root.exists():
        print("這個資料夾不存在。請確認路徑，或用 --root 指定。")
        return
    files = sorted(root.rglob("audio.wav"))
    if not files:
        print("底下沒有 audio.wav。")
        return
    print(f"找到 {len(files)} 個錄音檔")

    for file in files:
        centered_file = file.parent / "audio_centered.wav"
        output = file.parent / "audio_denoised.wav"
        if not args.force and centered_file.exists() and output.exists():
            print(f"跳過已處理：{file.parent.name}（要重做請加 --force）")
            continue
        try:
            audio, sr = sf.read(str(file), dtype="float32")
            if audio.ndim != 1 or len(audio) == 0:
                raise ValueError("預期單聲道且非空的 WAV")
            offset = float(np.mean(audio, dtype=np.float64))
            centered = audio - offset
            sf.write(str(centered_file), centered, sr, subtype="PCM_16")
            reduced = nr.reduce_noise(y=centered, sr=sr, stationary=False, prop_decrease=0.8)
            reduced = reduced - np.mean(reduced, dtype=np.float64)
            sf.write(str(output), reduced, sr, subtype="PCM_16")
            print(f"完成：{file.parent.name}（直流偏移 {offset:+.5f}）")
        except Exception as e:
            print(f"處理失敗：{file.parent.name}: {e}")
    print("批次處理結束")


if __name__ == "__main__":
    main()
