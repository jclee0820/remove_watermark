#!/usr/bin/env python3
"""Gemini 생성 이미지 우하단 스파클 워터마크 제거 (인페인팅 방식).

사용:
  python remove_watermark.py in.png out.png                # 자동 크기 추정
  python remove_watermark.py in.png out.png --size 96 --margin 64
  python remove_watermark.py in.png out.png --debug        # 마스크 저장

원리: 우하단 ROI에서 주변보다 밝은(반투명 흰색) 픽셀을 임계값으로 추출해
마스크를 만들고 cv2.inpaint(Telea)로 채운다. 단색/완만한 그라디언트 배경에서는
자연스럽지만, 복잡한 텍스처 위에서는 번짐이 생길 수 있다.
"""
import argparse
import cv2
import numpy as np


def default_geometry(w, h):
    # [확인 필요] 커뮤니티 리버스 엔지니어링 결과 기준 추정치:
    # 긴 변 <=1024 → 48px 로고/32px 여백, 그 이상 → 96px/64px. 공식 문서 아님.
    big = max(w, h) > 1024
    return (96, 64) if big else (48, 32)


def build_mask(img, size, margin, thresh, dilate):
    h, w = img.shape[:2]
    x1, y1 = w - margin, h - margin          # ROI 우하단 모서리 기준
    x0, y0 = max(0, x1 - size), max(0, y1 - size)
    pad = size // 4                           # 위치 오차 흡수용 여유
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    x1, y1 = min(w, x1 + pad), min(h, y1 + pad)
    roi = img[y0:y1, x0:x1]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bg = cv2.medianBlur(gray.astype(np.uint8), 2 * (size // 2) + 1).astype(np.float32)
    m = ((gray - bg) > thresh).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    m = cv2.dilate(m, np.ones((dilate, dilate), np.uint8))
    mask = np.zeros(img.shape[:2], np.uint8)
    mask[y0:y1, x0:x1] = m
    return mask


def reverse_blend(img, alpha_path, radius):
    """observed = a*255 + (1-a)*orig  →  orig = (observed - a*255)/(1-a).
    알파 맵과 이미지 크기가 같아야 한다(워터마크 위치/크기가 해상도에 따라 다르므로).
    손실 압축(JPEG/WebP) 잔여 오차는 알파 경계 1~2px만 얇게 인페인팅해 정리한다."""
    al = cv2.imread(alpha_path, cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535.0
    if al.shape != img.shape[:2]:
        raise SystemExit(f"알파 맵 크기 {al.shape[::-1]} != 이미지 {img.shape[1::-1]}")
    a3 = al[..., None]
    out = (img.astype(np.float32) - a3 * 255.0) / np.maximum(1.0 - a3, 1e-3)
    out = out.clip(0, 255).astype(np.uint8)
    edge = cv2.dilate((al > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) - \
           cv2.erode((al > 0).astype(np.uint8), np.ones((3, 3), np.uint8))
    return cv2.inpaint(out, edge * 255, radius, cv2.INPAINT_TELEA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("dst")
    ap.add_argument("--size", type=int); ap.add_argument("--margin", type=int)
    ap.add_argument("--thresh", type=float, default=6.0, help="배경 대비 밝기 차 임계값")
    ap.add_argument("--dilate", type=int, default=5)
    ap.add_argument("--radius", type=int, default=5)
    ap.add_argument("--alpha", help="extract_alpha.py로 만든 알파 맵(16bit PNG). 지정 시 역합성 사용")
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args()

    img = cv2.imread(a.src, cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"읽기 실패: {a.src}")
    h, w = img.shape[:2]
    if a.alpha:
        out = reverse_blend(img, a.alpha, a.radius)
        cv2.imwrite(a.dst, out)
        return
    ds, dm = default_geometry(w, h)
    size, margin = a.size or ds, a.margin or dm
    mask = build_mask(img, size, margin, a.thresh, a.dilate)
    print(f"{w}x{h} size={size} margin={margin} mask_px={int((mask>0).sum())}")
    out = cv2.inpaint(img, mask, a.radius, cv2.INPAINT_TELEA)
    cv2.imwrite(a.dst, out)
    if a.debug:
        cv2.imwrite(a.dst.rsplit(".", 1)[0] + "_mask.png", mask)


if __name__ == "__main__":
    main()
