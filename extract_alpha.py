#!/usr/bin/env python3
"""단색에 가까운 배경 위 Gemini 워터마크에서 알파 맵을 추출한다.
사용: python extract_alpha.py 어두운배경이미지 alpha_WxH.png [--cx X --cy Y --half 64]
배경은 ROI 외곽 픽셀로 평면(plane) 피팅해 추정하고, 로고 색은 흰색(255)으로 가정한다.
"""
import argparse, cv2, numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("dst")
ap.add_argument("--cx", type=int); ap.add_argument("--cy", type=int)
ap.add_argument("--half", type=int, default=64)
a = ap.parse_args()
img = cv2.imread(a.src).astype(np.float32); h, w = img.shape[:2]
cx = a.cx if a.cx is not None else w - 103
cy = a.cy if a.cy is not None else h - 103
x0, x1, y0, y1 = cx - a.half, cx + a.half, cy - a.half, cy + a.half
roi = img[y0:y1, x0:x1]
yy, xx = np.mgrid[0:roi.shape[0], 0:roi.shape[1]]
A = np.stack([xx.ravel(), yy.ravel(), np.ones(xx.size)], 1)
bg = np.zeros_like(roi); keep = np.ones(xx.size, bool)
for it in range(4):                      # 로고 픽셀을 반복적으로 배제하며 평면 피팅
    for c in range(3):
        coef = np.linalg.lstsq(A[keep], roi[..., c].ravel()[keep], rcond=None)[0]
        bg[..., c] = (A @ coef).reshape(xx.shape)
    res = (roi - bg).mean(2).ravel()
    keep = res < 4
alpha = ((roi - bg) / (255.0 - bg)).mean(2).clip(0, 1)
alpha[alpha < 0.02] = 0
full = np.zeros((h, w), np.float32); full[y0:y1, x0:x1] = alpha
cv2.imwrite(a.dst, (full * 65535).astype(np.uint16))
ys, xs = np.nonzero(full > 0.1)
print(f"alpha max={alpha.max():.3f} bbox x[{xs.min()},{xs.max()}] y[{ys.min()},{ys.max()}] size={xs.max()-xs.min()+1}x{ys.max()-ys.min()+1}")
