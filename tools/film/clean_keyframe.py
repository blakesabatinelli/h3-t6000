#!/usr/bin/env python3
"""Paint out small out-of-palette colour specks in a keyframe that was cut from a render.

Why: the model sometimes invents tiny saturated neon bits (1-2 latent cells) in the far
background. If a frame holding them is reused as a first/last keyframe, the next render
treats them as scene content, paints them through the whole shot and makes them bigger.
One shot went 6 -> 25 -> 123 saturated-green px/frame over three generations.

What it does: finds saturated pixels whose hue falls in a window the scene should not
contain (default 68..200 degrees: yellow-green, green, cyan), takes the red/pink part of
the same little block with it, and inpaints the hole from the surrounding picture. Amber
and yellow lights are never touched. Bit depth is kept (8- or 16-bit PNG). Nothing else is touched.

Run from h3-t6000/:
  uv run --with opencv-python-headless --with numpy tools/film/clean_keyframe.py \
      films/demo/keyframes/s01_2_last.png --out films/demo/keyframes/s01_2_last.png --report

  --hue 68 200     hue window (degrees) that counts as out of palette for this scene
  --max-frac 0.01  refuse if more than this fraction of the frame would be repainted
                   (then it is real scene content, e.g. a neon street, not specks)
"""
import argparse
import sys

import cv2
import numpy as np


def find_mask(bgr8, hue_lo, hue_hi, sat=110, val=90, reach=36, pad=11):
    hsv = cv2.cvtColor(bgr8, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0].astype(np.int32) * 2, hsv[..., 1], hsv[..., 2]
    seed = ((h >= hue_lo) & (h <= hue_hi) & (s > sat) & (v > val))          # saturated colour
    seed |= ((h >= max(hue_lo, 90)) & (h <= hue_hi - 10) & (s > 55) & (v > 170))  # bright pale green/cyan lights (not lamp cores)
    seed = seed.astype(np.uint8)
    seed = cv2.morphologyEx(seed, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))  # drop single-pixel noise
    if not seed.any():
        return seed, seed
    # A speck is usually one small multi-coloured block: take the red/pink part that touches it too.
    # Amber and yellow (20..hue_lo) are left alone, they are the scene's own lamps and windows.
    k = 2 * reach + 1
    near = cv2.dilate(seed, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    redpink = (((h >= 300) | (h <= 20)) & (s > 60) & (v > 80)).astype(np.uint8)
    cand = cv2.morphologyEx((near & (redpink | seed)).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) & near
    n, lab = cv2.connectedComponents(cand)
    keep = np.unique(lab[seed > 0])
    block = np.isin(lab, keep[keep > 0]).astype(np.uint8) | seed
    k = 2 * pad + 1   # cover the glow around each block so the fill is drawn from clean picture
    mask = cv2.dilate(block, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    # A lamp or lit window that merely touches a block stays whole; amber bits inside the block go with it.
    amber = ((h >= 15) & (h < hue_lo) & (s > 90) & (v > 110)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(amber)
    inside = np.bincount(lab[mask > 0], minlength=n)
    keep_ids = [i for i in range(1, n) if inside[i] and inside[i] < 0.6 * st[i, cv2.CC_STAT_AREA]]
    protect = np.isin(lab, keep_ids).astype(np.uint8)
    return seed, mask & (1 - protect)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hue", type=float, nargs=2, default=(68.0, 200.0))
    ap.add_argument("--max-frac", type=float, default=0.01)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()

    img = cv2.imread(a.src, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise SystemExit(f"cannot read {a.src}")
    alpha = img[..., 3:] if img.ndim == 3 and img.shape[2] == 4 else None
    bgr = img[..., :3]
    bgr8 = (bgr / 257).astype(np.uint8) if bgr.dtype == np.uint16 else bgr
    seed, mask = find_mask(bgr8, a.hue[0], a.hue[1])
    frac = float(mask.mean())
    if a.report:
        n = cv2.connectedComponents(mask)[0] - 1
        print(f"{a.src}: {int(seed.sum())} out-of-palette px in {n} block(s), repainting {100 * frac:.3f}% of the frame")
    if not seed.any():
        print("nothing to clean; not writing")
        return
    if frac > a.max_frac:
        raise SystemExit(f"refusing: {100 * frac:.2f}% of the frame is in the hue window, that is scene content, not specks")
    # Fill from the dark picture around each block, not from a lamp that happens to touch it:
    # bright or vivid neighbours are left out as a source, then put back untouched.
    hsv = cv2.cvtColor(bgr8, cv2.COLOR_BGR2HSV)
    lit = (((hsv[..., 1] > 100) & (hsv[..., 2] > 100)) | (hsv[..., 2] > 200)).astype(np.uint8)
    hole = mask | (cv2.dilate(mask, np.ones((27, 27), np.uint8)) & lit)
    out = bgr.copy()
    for c in range(3):  # per channel so 16-bit stays 16-bit
        fill = cv2.inpaint(np.ascontiguousarray(bgr[..., c]), hole, 9, cv2.INPAINT_TELEA)
        out[..., c][mask > 0] = fill[mask > 0]
    if alpha is not None:
        out = np.concatenate([out, alpha], axis=2)
    if not cv2.imwrite(a.out, out):
        raise SystemExit(f"cannot write {a.out}")
    left, _ = find_mask((out[..., :3] / 257).astype(np.uint8) if out.dtype == np.uint16 else out[..., :3], a.hue[0], a.hue[1])
    print(f"wrote {a.out} ({out.dtype}, {out.shape[1]}x{out.shape[0]}); out-of-palette px left: {int(left.sum())}")


if __name__ == "__main__":
    sys.exit(main())
