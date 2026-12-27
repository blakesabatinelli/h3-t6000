# managed-by: claude
"""
facecheck.py - is the person in a rendered shot the person on the card?

Two small networks from the OpenCV zoo, both offline: YuNet finds the faces, SFace turns each into 128 numbers that
change little when the light or the angle changes and a lot when the person does. The score is how closely a face in
the clip points the same way as the faces on the card: 1.0 is the same picture.

Measured on the renders of one film: shots made with cards score 0.70 to 0.85, shots of the same characters made
without cards 0.40 to 0.49, two different characters 0.10 to 0.35.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np

GOOD, BAD = 0.60, 0.50
SIDE, BAD_SIDE = 0.11, 0.40     # nose this far off the middle of the eyes (in face heights) = side view; a right one scored 0.45 to 0.55
ZOO = Path(__file__).resolve().parents[1] / "face_detector"
_sface = None


def _faces(im, least=0.07):
    """[(height as a share of the picture's short side, unit vector, how far the head is turned)], largest first"""
    global _sface
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
    if _sface is None:
        m = ZOO / "sface_2021dec_int8.onnx"
        if not m.exists():
            raise SystemExit(f"missing {m}")
        _sface = cv2.FaceRecognizerSF.create(str(m), "")
    found = []
    for side in (640, 1280):                            # the detector likes faces of 10 to 300 px: look at two sizes
        s = side / max(im.shape[:2])
        x = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        r = cv2.FaceDetectorYN.create(str(ZOO / "yunet_2023mar.onnx"), "", (x.shape[1], x.shape[0]), 0.7, 0.3, 50).detect(x)[1]
        for f in r if r is not None else []:
            g = f.copy()
            g[:14] /= s
            found.append(g)
    found.sort(key=lambda g: -g[14])
    kept = []
    for g in found:
        c = g[:2] + g[2:4] / 2
        if g[3] / min(im.shape[:2]) >= least and not any(np.abs(c - (k[:2] + k[2:4] / 2)).max() < 0.5 * max(g[2], k[2]) for k in kept):
            kept.append(g)
    out = []
    for g in kept:
        e = _sface.feature(_sface.alignCrop(im, g.reshape(1, -1).astype(np.float32))).flatten().astype(np.float64)
        out.append((float(g[3]) / min(im.shape[:2]), e / np.linalg.norm(e), abs(float(g[8] - (g[4] + g[6]) / 2)) / float(g[3])))
    return sorted(out, key=lambda t: -t[0])


def person(pictures: list) -> list:
    """The vectors of a card: the largest face in each of its pictures."""
    out = []
    for p in pictures:
        f = _faces(cv2.imread(str(p)), 0.03)
        if f:
            out.append(f[0][1])
    if not out:
        raise SystemExit(f"no face found on the card in {Path(pictures[0]).parent}")
    return out


def _frames(clip, start, seconds, fps=2, width=1280):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x",
                        str(clip)], capture_output=True, text=True).stdout.strip().split("x")
    h = round(int(r[1]) * width / int(r[0]) / 2) * 2
    b = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{seconds:.3f}", "-i", str(clip),
                        "-vf", f"fps={fps},scale={width}:{h}", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"], capture_output=True).stdout
    return np.frombuffer(b, np.uint8).reshape(-1, h, width, 3)


def score(clip, people: dict, start: float, seconds: float) -> dict:
    """{'ANNA': {'mid': median score, 'low': worst, 'turn': head turn}} over two frames a second; None when her face never shows."""
    seen, turn = {k: [] for k in people}, {k: [] for k in people}
    for im in _frames(clip, start, seconds):
        faces = _faces(im)[:6]
        fit = sorted(((max(float(e @ v) for v in vec), k, n) for n, (_, e, _) in enumerate(faces) for k, vec in people.items()),
                     reverse=True)
        who, used = set(), set()
        for v, k, n in fit:                             # best pairs first; one face per person, one person per face
            if k not in who and n not in used:
                seen[k].append(v)
                turn[k].append(faces[n][2])
                who.add(k)
                used.add(n)
    return {k: {"mid": float(np.median(v)), "low": min(v), "turn": float(np.median(turn[k]))} if v else None for k, v in seen.items()}
