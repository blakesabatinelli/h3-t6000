#!/usr/bin/env python3
"""
score_gates.py - score each gate render against the dense reference.

    score_gates.py OUT_DIR --width 640 --height 384 [--ref ref] [--report OUT_DIR/report.txt]

OUT_DIR/<name>/ holds what gates_render.py kept: video_latents.bin, audio_latents.bin, video_rgb24.raw, log.txt.
Scores say how close a render is to the dense reference, which is not the same as how good it looks: a gate
that changes the sampling path (coarse steps, fewer steps) can land on a different, equally good clip. Use the
numbers to rank and the MP4s to judge.
"""
import argparse
import os
import re
import sys

import numpy as np

sys.dont_write_bytecode = True


def cos_rel(a: np.ndarray, b: np.ndarray):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float((a * b).sum() / max(na * nb, 1e-300)), float(np.linalg.norm(a - b) / max(nb, 1e-300))


def load(path: str):
    return np.fromfile(path, dtype="<f4") if os.path.exists(path) else None


def luma(frames: np.ndarray) -> np.ndarray:
    f = frames.astype(np.float32)
    return 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]


def ssim_blocks(x: np.ndarray, y: np.ndarray, b: int = 8) -> float:
    """Mean SSIM over non-overlapping b x b luma blocks of one frame pair (standard constants)."""
    h, w = (x.shape[0] // b) * b, (x.shape[1] // b) * b
    xb = x[:h, :w].reshape(h // b, b, w // b, b).transpose(0, 2, 1, 3).reshape(-1, b * b).astype(np.float64)
    yb = y[:h, :w].reshape(h // b, b, w // b, b).transpose(0, 2, 1, 3).reshape(-1, b * b).astype(np.float64)
    mx, my = xb.mean(1), yb.mean(1)
    vx, vy = xb.var(1), yb.var(1)
    cxy = ((xb - mx[:, None]) * (yb - my[:, None])).mean(1)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    return float((((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))).mean())


def pixel_scores(path: str, ref_path: str, w: int, h: int):
    if not (os.path.exists(path) and os.path.exists(ref_path)):
        return None
    fs = w * h * 3
    a = np.memmap(path, dtype=np.uint8, mode="r")
    r = np.memmap(ref_path, dtype=np.uint8, mode="r")
    n = min(a.size, r.size) // fs
    if n == 0:
        return None
    a = a[: n * fs].reshape(n, h, w, 3)
    r = r[: n * fs].reshape(n, h, w, 3)
    psnr, ssim = [], []
    for i in range(n):
        d = a[i].astype(np.float32) - r[i].astype(np.float32)
        mse = float((d * d).mean())
        psnr.append(99.0 if mse == 0 else 10.0 * np.log10(255.0 * 255.0 / mse))
        ssim.append(ssim_blocks(luma(a[i]), luma(r[i])))
    return float(np.mean(psnr)), float(np.mean(ssim)), n


def times(log_path: str):
    out = {"dit": None, "vae": None, "total": None, "steps": []}
    if not os.path.exists(log_path):
        return out
    txt = open(log_path, errors="replace").read()
    m = re.findall(r"Finished \d+ steps in ([0-9.]+) s", txt)
    if m:
        out["dit"] = float(m[-1])
    m = re.findall(r"\[Stage 3A\] Decoded \d+ frames .* in ([0-9.]+)s", txt)
    if m:
        out["vae"] = float(m[-1])
    m = re.findall(r"end-to-end in ([0-9.]+)s", txt)
    if m:
        out["total"] = float(m[-1])
    for step, tokens, topk, sec in re.findall(r"Step (\d+)/\d+ \|[^|]*\| S=\s*(\d+) \(topk=\s*(\d+)\) \|\s*([0-9.]+)s", txt):
        out["steps"].append((int(step), float(sec), int(tokens), int(topk)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=384)
    ap.add_argument("--ref", default="ref")
    ap.add_argument("--order", default="ref,ear25,modeB,sparse12,steps3,modeB12")
    ap.add_argument("--report", default=None)
    ap.add_argument("--only", default=None, help="comma-separated gate names to list (default: every render in OUT_DIR)")
    args = ap.parse_args()

    names = [n for n in args.order.split(",") if os.path.isdir(os.path.join(args.out_dir, n))]
    names += sorted(n for n in os.listdir(args.out_dir) if os.path.isdir(os.path.join(args.out_dir, n)) and n not in names)
    if args.only:
        keep = [n for n in args.only.split(",") if n]
        names = [n for n in keep if n in names]
    ref_dir = os.path.join(args.out_dir, args.ref)
    rv, ra = load(os.path.join(ref_dir, "video_latents.bin")), load(os.path.join(ref_dir, "audio_latents.bin"))
    rt = times(os.path.join(ref_dir, "log.txt"))

    lines = []
    lines.append(f"Gate test vs {'dense reference' if args.ref == 'ref' else 'render'} '{args.ref}' ({args.width}x{args.height}). cos 1.0 / SSIM 1.0 = identical to it.")
    lines.append("")
    lines.append(f"  {'gate':<10} {'DiT s':>7} {'total s':>8} {'speedup':>8} | {'video latent cos':>16} {'rel err':>8} | {'audio cos':>9} | {'PSNR dB':>8} {'SSIM':>7} | per-step seconds (tokens, k = key cubes kept when sparse)")
    for n in names:
        d = os.path.join(args.out_dir, n)
        v, a = load(os.path.join(d, "video_latents.bin")), load(os.path.join(d, "audio_latents.bin"))
        t = times(os.path.join(d, "log.txt"))
        if v is None:
            lines.append(f"  {n:<10} (no latents yet)")
            continue
        bad = int((~np.isfinite(v)).sum())
        cv = cos_rel(v, rv) if rv is not None and rv.size == v.size and bad == 0 else None
        ca = cos_rel(a, ra) if a is not None and ra is not None and ra.size == a.size else None
        px = pixel_scores(os.path.join(d, "video_rgb24.raw"), os.path.join(ref_dir, "video_rgb24.raw"), args.width, args.height)
        sp = f"{rt['total'] / t['total']:.2f}x" if rt["total"] and t["total"] else "-"
        steps = " ".join(f"{sec:.0f}({tok}{',k' + str(k) if k else ''})" for _, sec, tok, k in t["steps"])
        lines.append(
            f"  {n:<10} {t['dit'] if t['dit'] is not None else float('nan'):7.1f} {t['total'] if t['total'] is not None else float('nan'):8.1f} {sp:>8} | "
            + (f"{cv[0]:16.4f} {cv[1]:8.3f}" if cv else f"{'non-finite!' if bad else '-':>16} {'-':>8}") + " | "
            + (f"{ca[0]:9.4f}" if ca else f"{'-':>9}") + " | "
            + (f"{px[0]:8.2f} {px[1]:7.4f}" if px else f"{'-':>8} {'-':>7}") + " | " + steps)
    lines.append("")
    if args.ref == "ref":
        lines.append("  ear25 is the setting already accepted for steps 3-4 (README: video cos 0.9951). A gate that scores at or above")
        lines.append("  ear25 is in the same class. A gate that scores far below it has produced a different clip: judge that one by eye.")
    else:
        lines.append(f"  Scored against '{args.ref}'. For scale, on the Dec 11 dog shot against its exact reference: ear25 scored")
        lines.append("  cos 0.9934 / PSNR 28.2 / SSIM 0.902 and looked the same; the 3-step render scored 0.9743 / 22.8 / 0.782 and was measurably softer.")
    text = "\n".join(lines)
    print(text, flush=True)
    if args.report:
        with open(args.report, "w") as f:
            f.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
