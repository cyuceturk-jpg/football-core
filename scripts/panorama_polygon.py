"""Derive a pitch polygon (4-6 vertices) from the grass mask of a fixed-camera clip. Usage: panorama_polygon.py CLIP OUT.jpg"""
import sys
import cv2, numpy as np
from futbol.frame_filter import grass_mask
clip, out = sys.argv[1:3]
cap = cv2.VideoCapture(clip); n = int(cap.get(7)); acc = None; K = 4
for i in np.linspace(0, n - 1, 5).astype(int):
    cap.set(1, i); _, im = cap.read()
    sm = cv2.resize(im, None, fx=1 / K, fy=1 / K, interpolation=cv2.INTER_AREA)
    m = grass_mask(cv2.cvtColor(sm, cv2.COLOR_BGR2HSV)).astype(np.uint8)
    acc = m if acc is None else acc + m
mask = (acc >= 3).astype(np.uint8)                      # grass in most sampled frames (players move, grass stays)
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
cnt, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
c = max(cnt, key=cv2.contourArea)
hull = cv2.convexHull(c)
for eps in np.arange(0.002, 0.2, 0.002):
    poly = cv2.approxPolyDP(hull, eps * cv2.arcLength(hull, True), True)
    if len(poly) <= 6: break
P = (poly.reshape(-1, 2) * K).tolist()
print("polygon (panorama px):", P, "area frac", cv2.contourArea(poly) / mask.size)
_, im = cap.read(); cap.set(1, n // 2); _, im = cap.read()
cv2.polylines(im, [np.array(P, np.int32)], True, (0, 0, 255), 4)
cv2.imwrite(out, cv2.resize(im, None, fx=0.5, fy=0.5))
cv2.imwrite(out.replace(".jpg", "_mask.jpg"), cv2.resize(mask * 255, None, fx=2, fy=2))
