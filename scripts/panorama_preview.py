"""Draw boxes from panorama_probe result.json on chosen frames. Usage: panorama_preview.py CLIP RESULT OUT_PREFIX FRAME:cx:cy ..."""
import json, sys
import cv2, numpy as np
clip, res, pre = sys.argv[1:4]
r = json.load(open(res)); x0, y0, x1, y1 = r["crop"]
cap = cv2.VideoCapture(clip)
for spec in sys.argv[4:]:
    f, cx, cy = map(int, spec.split(":"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f); _, im = cap.read(); im = im[y0:y1, x0:x1].copy()
    for tid, b in r["tracks"][f]:
        b = list(map(int, b)); cv2.rectangle(im, b[:2], b[2:], (0, 255, 255), 2); cv2.putText(im, str(tid), (b[0], b[1]-4), 0, 0.7, (0, 255, 255), 2)
    for b in r["balls"][f]:
        c = (int((b[0]+b[2])/2), int((b[1]+b[3])/2)); cv2.circle(im, c, 18, (0, 0, 255), 2); cv2.putText(im, f"{b[4]:.2f}", (c[0]+20, c[1]), 0, 0.7, (0, 0, 255), 2)
    cw, ch = 1100, 560
    xs = min(max(cx - cw//2, 0), im.shape[1]-cw)
    cv2.imwrite(f"{pre}_f{f}.jpg", im[:, xs:xs+cw])
