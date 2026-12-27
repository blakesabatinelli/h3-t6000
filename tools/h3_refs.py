# managed-by: claude
"""
h3_refs.py - character cards and place pictures for the h3-t6000 pipeline (MiniMax-H3 `ref2va`).

A character card is a folder: one or two pictures of the character plus card.toml, made by this script from stills the
film already has. A place is one picture of a set with nobody recognizable in it.

    films/demo/cards/ANNA/1_face.png  2_body.png  card.toml
    films/demo/cards/places/s03.png

Make them (box = left,top,right,bottom as fractions of the still):

    uv run --with pillow tools/h3_refs.py card films/demo ANNA --face keyframes/s03_closeup.png@.15,0,.53,.62 \\
                                                               --body keyframes/s04_3.png@.38,0,.97,1
    uv run --with pillow --with numpy --with opencv-python-headless \\
        tools/h3_refs.py place films/demo s03 keyframes/s03_closeup.png@.55,0,1,1

Cards are for invented characters. Do not make one from a photo of a real person: this model runs locally with no
content filter, so nothing downstream would stop it from putting that person in any scene. The card command only takes
stills from the film's own folders, the loader only takes cards that command made, and a place picture with a
recognizable face in it is refused (it would also leak that face into the shot).

What the model gets, following the released ref2va recipe (diffusers) with ComfyUI's "match" sizing:
  - each picture scaled down to about the canvas area, sides a multiple of 32, never up
  - once through the video VAE as conditioning rows at t = 0.999, once through the Qwen3-VL vision tower as <Picture n>
  - keyframes come first in the numbering, so <Picture 1> stays the first frame, as FL2VA was trained
  - the prompt in MiniMax's reference layout: subject_definitions, summary, retention_analysis, detailed_description ...
"""
from __future__ import annotations

import argparse
import hashlib
import math
import os
import re
import struct
import sys
from pathlib import Path

H3RF_MAGIC = 0x46523348
MAX_REFS = 9
IMG = (".png", ".jpg", ".jpeg", ".webp")
FROM = ("keyframes", "shots", "drafts", "compare")   # folders of a film a card may be cut from


def pixel_hash(path) -> str:
    """Fingerprint of the picture itself, not of the file: copying or re-saving a PNG does not change it."""
    from PIL import Image
    im = Image.open(path).convert("RGB")
    return hashlib.sha256(repr(im.size).encode() + im.tobytes()).hexdigest()


# ------------------------------------------------------------------ cards on disk
def load_card(folder, pictures: int = 2, check: bool = True) -> dict:
    """{'id', 'name', 'look', 'images'}; name and look are empty when the film's manifest holds them. film.py has no
    Pillow, so it passes check=False; h3_generate.py checks the same card again before anything is rendered."""
    import tomllib
    d = Path(folder)
    if not (d / "card.toml").exists():
        raise SystemExit(f"{d} is not a character card (no card.toml). Make one with: tools/h3_refs.py card")
    c = tomllib.loads((d / "card.toml").read_text())
    images = []
    for p in c.get("picture", []):
        f = d / p["file"]
        if not f.exists():
            raise SystemExit(f"{d.name}: {p['file']} is missing")
        if check and pixel_hash(f) != p.get("pixels"):
            raise SystemExit(f"{d.name}: {p['file']} is not the picture the card command made. Make the card again with tools/h3_refs.py card")
        images.append(f)
    if not images:
        raise SystemExit(f"{d.name}: the card has no pictures")
    return {"id": d.name, "name": c.get("name", ""), "look": c.get("look", ""), "images": images[:pictures]}


def faces(path) -> list:
    """Faces in a picture as (height as a fraction of the picture's short side, confidence), largest first."""
    import cv2
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
    im = cv2.imread(str(path))
    if im is None:
        raise SystemExit(f"cannot read {path}")
    model = str(Path(__file__).resolve().parent / "face_detector" / "yunet_2023mar.onnx")   # OpenCV zoo, MIT license
    if not os.path.exists(model):
        raise SystemExit(f"missing {model}; place pictures are checked for faces before they are used")
    out = []
    for long_side in (320, 640, 1280):      # the detector likes faces of 10 to 300 px: look at three sizes
        s = long_side / max(im.shape[:2])
        x = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        det = cv2.FaceDetectorYN.create(model, "", (x.shape[1], x.shape[0]), 0.6, 0.3, 50)
        for f in (lambda r: r if r is not None else [])(det.detect(x)[1]):
            out.append((float(f[3]) / min(x.shape[:2]), float(f[14])))
    return sorted(out, reverse=True)


def check_place(path):
    """Refuse a place picture with a face big enough to recognize: 6% of the short side or more. On this film's stills
    every real face scores 0.88 or higher and the false alarms (tape reels, a train) 0.82 or lower."""
    f = [x for x in faces(path) if x[0] >= 0.06 and x[1] >= 0.85]
    if f:
        raise SystemExit(f"{path}: there is a recognizable face in this place picture. Crop it out; people belong on cards.")


def _box(spec: str):
    """'path@l,t,r,b' -> (path, box or None)"""
    path, _, b = spec.partition("@")
    if not b:
        return path, None
    v = [float(x) for x in b.split(",")]
    if len(v) != 4 or not (0 <= v[0] < v[2] <= 1 and 0 <= v[1] < v[3] <= 1):
        raise SystemExit(f"bad box in {spec}: want left,top,right,bottom between 0 and 1")
    return path, v


def _cut(film: Path, spec: str, out: Path, places=False):
    from PIL import Image
    rel, b = _box(spec)
    src = (film / rel).resolve()
    if not any(src.is_relative_to((film / d).resolve()) for d in FROM):
        raise SystemExit(f"{rel}: cards are cut from the film's own stills ({', '.join(FROM)}). Put the still in keyframes/ first.")
    im = Image.open(src).convert("RGB")
    if b:
        w, h = im.size
        im = im.crop((round(b[0] * w), round(b[1] * h), round(b[2] * w), round(b[3] * h)))
    w, h = im.size
    if w > 4 * h or h > 4 * w or min(w, h) < 128:
        raise SystemExit(f"{spec}: {w}x{h} is too narrow or too small (1:4 at most, 128 px at least)")
    out.parent.mkdir(parents=True, exist_ok=True)
    im.save(out)
    return {"file": out.name, "source": rel, "box": b or [0, 0, 1, 1], "size": [w, h], "pixels": pixel_hash(out)}


def cmd_card(a):
    film = Path(a.film); d = film / "cards" / a.who
    pics = [_cut(film, s, d / f"{i + 1}_{k}.png") for i, (k, s) in enumerate([("face", a.face)] + ([("body", a.body)] if a.body else []))]
    q = lambda v: '"' + str(v).replace("\\", "\\\\").replace('"', '\\"') + '"'
    t = [f"# {a.who}: made by tools/h3_refs.py card. The written look lives in the film's manifest."]
    if a.name: t.append(f"name = {q(a.name)}")
    if a.look: t.append(f"look = {q(a.look)}")
    for p in pics:
        t += ["", "[[picture]]", f"file = {q(p['file'])}", f"source = {q(p['source'])}", f"box = {p['box']}", f"size = {p['size']}", f"pixels = {q(p['pixels'])}"]
    (d / "card.toml").write_text("\n".join(t) + "\n")
    print(f"{d}: " + ", ".join(f"{p['file']} {p['size'][0]}x{p['size'][1]} from {p['source']}" for p in pics))


def cmd_place(a):
    out = Path(a.film) / "cards" / "places" / f"{a.scene}.png"
    tmp = out.with_name(f"_{a.scene}.png")
    p = _cut(Path(a.film), a.still, tmp)
    try:
        check_place(tmp)
    except BaseException:
        tmp.unlink(); raise
    os.replace(tmp, out)
    print(f"{out}: {p['size'][0]}x{p['size'][1]} from {p['source']}")


# ------------------------------------------------------------------ prompt
def oneline(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


def noun(look: str) -> str:
    m = re.search(r"\b(man|woman|boy|girl|robot|android|creature|dog|cat)\b", look or "", re.I)
    return m.group(1).lower() if m else "character"


def _label_names(text: str, name: str, label: str) -> str:
    """Every mention of the character becomes its <Subject n> label: the full name, then the parts of it people use."""
    parts = [w for w in name.split() if len(w) > 2 and w.lower() not in ("the", "director", "doctor", "captain", "officer", "miss", "mrs")]
    for w in [name] + parts:
        text = re.sub(rf"(?<![\w<]){re.escape(w)}(?!\w)", label, text)
    return text


def compose(chars: list, places: list, anchors: list, style: str, setting: str, visual: str, sound: str,
            others: str = "", lines: list | None = None) -> str:
    """
    MiniMax's reference prompt. chars: [{'name', 'look', 'n'}] with n pictures each, plus 'prop' when it is a thing and
    not a person; places: [text]; anchors: 'first' / 'last' per keyframe. Pictures are numbered in the order the model gets them: keyframes, characters, places.
    """
    pic, defs, keep, labels, subj = 1, [], [], [], 1
    begins = ends = ""
    for k in anchors:
        defs.append(f"<Picture {pic}> is the {k} frame of [Shot 1].")
        if k == "first": begins = f"The shot begins from <Picture {pic}>. "
        else: ends = f" The shot ends on <Picture {pic}>."
        pic += 1
    visual = oneline(visual)
    said = []
    for i, c in enumerate(chars):
        lab = f"<Subject {subj}>"; subj += 1
        src = " and ".join(f"<Picture {pic + j}>" for j in range(c["n"])); pic += c["n"]
        look = _label_names(oneline(c["look"]), c["name"], lab)
        if c.get("prop"):       # a thing, not a person: 'terminal', 'loudspeaker'
            defs.append(f"{lab} is the {c['prop']} in {src}. {look}".strip())
            keep.append(f"{lab} (appears in [Shot 1]): fully_preserved - the same shape, proportions, materials, controls and lamps as in {src}; "
                        "only the angle and lighting follow this shot.")
        else:
            defs.append(f"{lab} is the {noun(c['look'])} in {src}, {c['name']}. {look}".strip())
            keep.append(f"{lab} (appears in [Shot 1]): fully_preserved - the same face, age, hair, build and wardrobe as in {src}; "
                        "only the pose, expression and lighting follow this shot.")
        visual = _label_names(visual, c["name"], lab); others = _label_names(others, c["name"], lab)
        labels.append(lab)
        for ln in lines or []:
            if ln["who"] == c.get("id"):
                said.append(f"{lab} (S{i + 1}) {ln['verb']}, lips moving clearly, <d>[English] {ln['text']}</d>")
    for text in places:
        lab = f"<Subject {subj}>"; subj += 1
        defs.append(f"{lab} is the place in <Picture {pic}>. {oneline(text)}".strip())
        keep.append(f"{lab} (appears in [Shot 1]): partially_preserved - the same architecture, materials, colors and light as in <Picture {pic}>; "
                    "the camera angle follows this shot.")
        labels.append(lab); pic += 1
    task = "keyframe completion + reference generation" if anchors else "reference generation"
    known = " and ".join([", ".join(labels[:-1]), labels[-1]]) if len(labels) > 1 else labels[0]
    where = "" if places else oneline(setting)
    body = " ".join(x for x in [where, oneline(others), begins + visual, " ".join(said)] if x) + ends
    return "\n".join([
        "subject_definitions:", *defs,
        f"summary: [{task}] One continuous shot with {known}, matching the reference pictures from the first frame to the last.",
        "retention_analysis:", *keep,
        f"detailed_description: {oneline(style)}".rstrip(),
        f"[Shot 1] {body}",
        f"overall_soundscape: {oneline(sound) or 'Natural ambient sound.'}",
        "non_diegetic_music: N/A"])


# ------------------------------------------------------------------ pictures -> model inputs
def fit(im, canvas_w: int, canvas_h: int, detail: float = 1.0):
    """Scale down (never up) to `detail` times the canvas area, sides rounded to 32, LANCZOS."""
    from PIL import Image
    im = im.convert("RGB"); w, h = im.size
    if w > 4 * h or h > 4 * w:
        raise SystemExit(f"a reference picture must be within 1:4 and 4:1, got {w}x{h}")
    s = min(1.0, math.sqrt(canvas_w * canvas_h * detail / (w * h)))
    tw, th = max(32, round(w * s / 32) * 32), max(32, round(h * s / 32) * 32)
    return im if im.size == (tw, th) else im.resize((tw, th), Image.Resampling.LANCZOS)


def write_refs(path: str, latents: list) -> None:
    """latents: [24, 2h, 2w] float32 each -> the file `h3_t6000 --refs` reads"""
    import numpy as np
    if not 1 <= len(latents) <= MAX_REFS:
        raise SystemExit(f"{len(latents)} reference pictures; the model takes 1 to {MAX_REFS}")
    with open(path, "wb") as f:
        f.write(struct.pack("<4I", H3RF_MAGIC, 1, len(latents), 0))
        for z in latents:
            assert z.ndim == 3 and z.shape[0] == 24 and z.shape[1] % 2 == 0 and z.shape[2] % 2 == 0, z.shape
            f.write(struct.pack("<2I", z.shape[1] // 2, z.shape[2] // 2))
        for z in latents:
            f.write(np.ascontiguousarray(z, np.float32).tobytes())


def prepare(vae_dir: str, paths: list, width: int, height: int, detail: float, cache: str):
    """Fit and encode the pictures. The encode is deterministic, so each picture is only ever encoded once per size."""
    import numpy as np
    from PIL import Image
    images, latents, todo = [], [], []
    os.makedirs(cache, exist_ok=True)
    for p in paths:
        im = fit(Image.open(p), width, height, detail)
        key = hashlib.sha256(im.tobytes() + repr(im.size).encode()).hexdigest()[:24]
        f = os.path.join(cache, f"{key}_{im.size[0]}x{im.size[1]}.npy")
        images.append(im)
        latents.append(np.load(f) if os.path.exists(f) else None)
        if latents[-1] is None: todo.append((len(images) - 1, f))
    if todo:
        from h3_keyframes import encode_keyframes, load_vae_encoder
        vae = load_vae_encoder(vae_dir)
        for i, f in todo:
            z = encode_keyframes(vae, [images[i]])[0]
            if not np.isfinite(z).all() or np.abs(z).max() > 50:
                raise SystemExit(f"{paths[i]}: the VAE encode is broken (non-finite or out of range)")
            np.save(f + ".tmp.npy", z); os.replace(f + ".tmp.npy", f)
            latents[i] = z
        del vae
    return images, latents, len(todo)


def main():
    ap = argparse.ArgumentParser(description="Make character cards and place pictures from a film's own stills")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("card", help="a character card from one or two stills")
    c.add_argument("film"); c.add_argument("who", help="character id from the manifest, e.g. ANNA")
    c.add_argument("--face", required=True, metavar="STILL[@l,t,r,b]"); c.add_argument("--body", metavar="STILL[@l,t,r,b]")
    c.add_argument("--name", help="only when the manifest has no such character"); c.add_argument("--look")
    c.set_defaults(fn=cmd_card)
    p = sub.add_parser("place", help="a place picture for a scene")
    p.add_argument("film"); p.add_argument("scene"); p.add_argument("still", metavar="STILL[@l,t,r,b]")
    p.set_defaults(fn=cmd_place)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    main()
