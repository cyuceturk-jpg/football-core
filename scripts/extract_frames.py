"""Videodan belirli kareleri JPEG olarak çıkarır (ffmpeg gerektirmez; PyAV + OpenCV).

Kullanım:
    python scripts/extract_frames.py runs/<koşu>/preview.mp4 100 400 650 --out /tmp/kareler
    python scripts/extract_frames.py data/clips/klip.mp4 0 --out /tmp/k --prefix ham
"""
import argparse
from pathlib import Path

import av
import cv2

p = argparse.ArgumentParser()
p.add_argument("video", type=Path)
p.add_argument("frames", type=int, nargs="+")
p.add_argument("--out", type=Path, required=True)
p.add_argument("--prefix", default="")
a = p.parse_args()

a.out.mkdir(parents=True, exist_ok=True)
want = set(a.frames)
last = max(want)
with av.open(str(a.video)) as c:
    for i, fr in enumerate(c.decode(video=0)):
        if i in want:
            img = fr.to_ndarray(format="bgr24")
            name = f"{a.prefix + '_' if a.prefix else ''}{i:05d}.jpg"
            cv2.imwrite(str(a.out / name), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
            print(a.out / name)
        if i >= last:
            break
