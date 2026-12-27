#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""
film.py - turn a film manifest (TOML) into a finished, mixed movie with h3-t6000.

  uv run tools/film/film.py films/demo/demo.toml status
  uv run tools/film/film.py films/demo/demo.toml prompts s03
  uv run tools/film/film.py films/demo/demo.toml render s01 s02_3 [--draft] [--refs] [--force] [--dry-run]
  uv run tools/film/film.py films/demo/demo.toml scratch            (macOS: scratch dialogue with `say`)
  uv run --with kokoro-onnx --with soundfile tools/film/film.py films/demo/demo.toml tts ANNA    (real voices)
  uv run tools/film/film.py films/demo/demo.toml cues               (music generation briefs)
  uv run tools/film/film.py films/demo/demo.toml voices             (casting sheet + line list)
  uv run tools/film/film.py films/demo/demo.toml plan [s03 ...] [--hours 8]          (what to render each night)
  uv run --with numpy tools/film/film.py films/demo/demo.toml sync [s03 ...]          (locked voices onto the lips)
  uv run --with numpy --with opencv-python-headless tools/film/film.py films/demo/demo.toml check [s03 ...]
                                                                                      (do the faces match the cards?)
  uv run tools/film/film.py films/demo/demo.toml script             (the screenplay, readable)
  uv run tools/film/film.py films/demo/demo.toml assemble [s03 ...] [--preview] [--no-drafts] [--native]

Run from the h3-t6000 folder. Needs Python 3.11+ (for tomllib) and ffmpeg on PATH.
Only `render` needs the model; everything else is stdlib + ffmpeg.

Sound design: picture renders carry their own synchronized effects (rain, printer, footsteps)
with no voices and no music. Dialogue (one consistent voice per character) and one continuous
score are laid in at assembly, with per-route voice treatment, music ducking under dialogue,
and a looped ambience bed per scene that starts before each cut so sound leads picture.

A manifest can also build all of its sound in post: clips muted ([mix] clip_audio = "mute"), long beds that run across
cuts ([[beds]]), spot effects pinned to a moment in a shot ([[fx]]), and lines written inside their shot
([[scenes.shots.lines]] with `at` in seconds). Everything is then tied to shots, not to film times, so a shot can get
longer or shorter without anything after it coming loose.
"""
import argparse, json, math, os, re, shutil, subprocess, sys
from pathlib import Path

try:
    import tomllib
except ImportError:
    sys.exit("film.py needs Python 3.11 or newer (for tomllib). Run it with: uv run tools/film/film.py ...")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import h3_refs  # character cards and reference prompts (stdlib only at import)

IMG_EXT = (".png", ".jpg", ".jpeg", ".webp")
AUD_EXT = (".wav", ".aiff", ".aif", ".flac", ".mp3", ".m4a")
# torch 2.16 crashes the audio decoder on Apple silicon (oneDNN "illegal immediate parameter"); tokenizers 1.x changed the API
GEN_DEPS = ["torch<2.16", "diffusers", "transformers", "accelerate", "tokenizers<1", "safetensors", "numpy", "pillow"]


# ------------------------------------------------------------------ helpers
def tsec(v):
    """'1:34.6' or '0:06' or 94.6 -> seconds."""
    if isinstance(v, (int, float)):
        return float(v)
    parts = str(v).strip().split(":")
    s = 0.0
    for p in parts:
        s = s * 60 + float(p)
    return s


def fmt(t):
    m = int(t // 60)
    return f"{m}:{t - 60 * m:05.2f}"


def oneline(s):
    return re.sub(r"\s+", " ", (s or "")).strip()


def frames_for(seconds):
    """Smallest 17n+5 frame count covering `seconds` at 24 fps."""
    need = math.ceil(seconds * 24 - 1e-6)
    n = max(1, math.ceil((need - 5) / 17))
    return 17 * n + 5


def run(cmd, quiet=False, check=True):
    if not quiet:
        print("  $ " + " ".join(c if len(c) < 120 else c[:117] + "..." for c in cmd))
    r = subprocess.run(cmd, stdin=subprocess.DEVNULL,
                       stdout=subprocess.PIPE if quiet else None,
                       stderr=subprocess.PIPE if quiet else None, text=True)
    if check and r.returncode != 0:
        err = (r.stderr or "")[-3000:] if quiet else ""
        raise SystemExit(f"command failed ({r.returncode}): {cmd[0]} {' '.join(cmd[1:4])} ...\n{err}")
    return r


def ff(args, quiet=True):
    return run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y"] + args, quiet=quiet)


def probe_dur(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                        "default=nw=1:nk=1", str(path)], capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return 0.0


def has_audio(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
                        "stream=index", "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    return bool(r.stdout.strip())


def has_filter(name):
    r = subprocess.run(["ffmpeg", "-hide_banner", "-filters"], capture_output=True, text=True)
    return re.search(rf"\s{re.escape(name)}\s", r.stdout) is not None


def find_file(base, exts):
    for e in exts:
        p = Path(str(base) + e)
        if p.exists():
            return p
    return None


def db(x):
    return 10 ** (x / 20.0)


# ------------------------------------------------------------------ manifest model
class Film:
    def __init__(self, manifest):
        self.path = Path(manifest).resolve()
        self.dir = self.path.parent
        self.repo = Path(__file__).resolve().parents[2]
        with open(self.path, "rb") as f:
            m = tomllib.load(f)
        self.m = m
        self.R = m.get("render", {})
        self.O = m.get("output", {})
        self.X = m.get("mix", {})
        self.via = m.get("via", {})
        self.chars = m.get("characters", {})
        self.style = oneline(m.get("style", ""))
        self.sound_tail = oneline(m.get("sound_tail", ""))
        self.talk_tail = oneline(m.get("talk_tail", "Only the on-camera speaker talks, close and clear. No music."))
        self.places = m.get("places", {})
        self.fps = int(self.O.get("fps", 24))

        # timeline
        self.scenes, self.shots, nested = [], [], []
        head, least = float(self.R.get("head", 0.0)), float(self.R.get("min_seconds", 0.0))
        t = 0.0
        for sc in m.get("scenes", []):
            sc = dict(sc)
            sc["start"] = t
            shots = []
            for i, sh in enumerate(sc.get("shots", [])):
                sh = dict(sh)
                sh["scene"] = sc["id"]
                sh["dur"] = float(sh.get("dur", 10.0))
                sh["start"] = t
                sh["end"] = t + sh["dur"]
                if i == 0:
                    sh["tin"] = sh.get("transition", sc.get("transition_in", "cut"))
                    sh["tin_dur"] = float(sh.get("transition_dur", sc.get("transition_dur", 1.0)))
                else:
                    sh["tin"] = sh.get("transition", "cut")
                    sh["tin_dur"] = float(sh.get("transition_dur", 1.0))
                sh["blend"] = float(sh.get("chain_blend", 0.0)) if sh["tin"] == "chain" else 0.0
                if sh["blend"]:
                    sh["tin_dur"] = sh["blend"]
                sh["first_in_scene"] = (i == 0)
                sh["head"] = 0.0 if sh["tin"] == "chain" else float(sh.get("head", head))   # seconds of the render to skip
                for k, ln in enumerate(sh.get("lines", [])):    # lines written inside the shot, timed from its start
                    ln = dict(ln)
                    ln.setdefault("id", f"{sh['id']}{chr(97 + k)}")
                    ln["t"], ln["shot"] = t + float(ln.get("at", 0.5)), sh
                    ln.setdefault("via", "onset")
                    if ln["via"] != "onset":
                        ln["off"] = True                        # heard over the shot, not said in it
                    nested.append(ln)
                t = sh["end"]
                shots.append(sh)
                self.shots.append(sh)
            sc["shots"] = shots
            sc["end"] = t
            self.scenes.append(sc)
        self.total = t
        self.by_id = {s["id"]: s for s in self.shots}
        for i, sh in enumerate(self.shots):
            sh["idx"] = i
            nxt = self.shots[i + 1] if i + 1 < len(self.shots) else None
            sh["tout"] = nxt["tin"] if nxt else "end"
            sh["tout_dur"] = nxt["tin_dur"] if nxt else 0.0
            blends = sh["tout"] == "dissolve" or (nxt is not None and nxt["blend"] > 0)
            sh["handle"] = sh["tout_dur"] if blends else 0.0
            sh["frames"] = frames_for(max(sh["head"] + sh["dur"] + sh["handle"], least))

        # dialogue
        self.lines = []
        for ln in m.get("lines", []):
            ln = dict(ln)
            ln["t"] = tsec(ln["t"])
            ln["shot"] = self.shot_at(ln["t"])
            self.lines.append(ln)
        self.lines += nested
        self.lines.sort(key=lambda l: l["t"])
        for sh in self.shots:
            sh["lines"] = [l for l in self.lines if l["shot"] is sh]
            mode = sh.get("dialogue", "dub")
            said = [l["who"] for l in sh["lines"] if "at" in l and not l.get("off") and l["who"] in sh.get("chars", [])]
            sh["speakers"] = [x.upper() for x in sh.get("speakers", list(dict.fromkeys(said)))]
            sh["speaks"] = bool(sh["speakers"]) or bool(sh.get("speaks"))
            sh["onscreen_lines"] = [l for l in sh["lines"] if l["who"] in sh["speakers"] and not l.get("off")]
            default = "keep" if mode == "native" else ("mute" if sh["speaks"] else self.X.get("clip_audio", "keep"))
            sh["clip_audio"] = sh.get("clip_audio", default)

        self.cues = [dict(c, start_s=self.moment(c, "start", "from"), end_s=self.moment(c, "end", "to")) for c in m.get("cues", [])]
        self.titles = [dict(x, start_s=tsec(x["start"]), end_s=tsec(x["end"])) for x in m.get("titles", [])]
        self.beds = [dict(b, start_s=self.moment(b, "start", "from"), end_s=self.moment(b, "end", "to")) for b in m.get("beds", [])]
        self.fx = [dict(x, t=self.by_id[x["shot"]]["start"] + float(x.get("at", 0.0))) for x in m.get("fx", [])]

        # folders
        self.d_shots = self.dir / "shots"
        self.d_drafts = self.dir / "drafts"
        self.d_keys = self.dir / "keyframes"
        self.d_cards = self.dir / "cards"
        self.d_dia = self.dir / "audio" / "dialogue"
        self.d_scratch = self.dir / "audio" / "scratch"
        self.d_music = self.dir / "audio" / "music"
        self.d_amb = self.dir / "audio" / "ambience"
        self.d_beds = self.dir / "audio" / "beds"
        self.d_fx = self.dir / "audio" / "fx"
        self.d_synced = self.dir / "audio" / "synced"
        self.d_boards = self.dir / "storyboard"
        self.d_build = self.dir / "build"

    def shot_at(self, t):
        for sh in self.shots:
            if sh["start"] <= t < sh["end"]:
                return sh
        return self.shots[-1] if self.shots else None

    def moment(self, x, key, anchor):
        """A time in the film: `start`/`end` as before, or `from`/`to` naming a shot or a scene (+ from_at / to_at seconds)."""
        if key in x:
            return tsec(x[key])
        want, end = x[anchor], anchor == "to"
        hit = [s for s in self.shots if s["id"] == want or s["scene"] == want]
        if not hit:
            raise SystemExit(f"no shot or scene called {want} (in a {'bed' if 'file' in x and 'gain' in x else 'cue'})")
        off = x.get(f"{anchor}_at")
        if end:                                         # to = the end of that shot; to_at = seconds into it instead
            return hit[-1]["start"] + float(off) if off is not None else hit[-1]["end"]
        return hit[0]["start"] + float(off or 0.0)

    def select(self, ids):
        if not ids:
            return list(self.shots)
        out = []
        for want in ids:
            hit = [s for s in self.shots if s["id"] == want or s["scene"] == want]
            if not hit:
                raise SystemExit(f"no shot or scene called {want}")
            out += [s for s in hit if s not in out]
        return sorted(out, key=lambda s: s["idx"])

    # ---- files
    def render_path(self, sh, draft=False):
        # from_shot = "s03_09": this cut uses another part of that shot's render instead of one of its own
        return (self.d_drafts if draft else self.d_shots) / f"{sh.get('from_shot', sh['id'])}.mp4"

    def best_render(self, sh, allow_draft=True):
        p = self.render_path(sh)
        if p.exists():
            return p, "final"
        p = self.render_path(sh, draft=True)
        if allow_draft and p.exists():
            return p, "draft"
        return None, None

    def first_image(self, sh):
        """Explicit keyframe for a shot: its own file, else the scene master for a scene's first shot."""
        p = find_file(self.d_keys / sh["id"], IMG_EXT)
        if p:
            return p, "shot keyframe"
        if sh["first_in_scene"]:
            p = find_file(self.d_keys / sh["scene"], IMG_EXT)
            if p:
                return p, "scene master"
        return None, None

    def last_image(self, sh):
        return find_file(self.d_keys / f"{sh['id']}_last", IMG_EXT)

    def card_image(self, sh):
        """A shot that is a picture made in post (a title card), never rendered: still = "titles/main.png"."""
        if not sh.get("still"):
            return None
        p = self.dir / sh["still"]
        if not p.exists():
            raise SystemExit(f"{sh['id']}: {sh['still']} is missing")
        return p

    def dia_file(self, ln):
        p = find_file(self.d_dia / ln.get("take", ln["id"]), AUD_EXT)     # take = play another line's recording again
        if p:
            return p, "recorded"
        p = find_file(self.d_scratch / ln["id"], AUD_EXT)
        if p:
            return p, "scratch"
        return None, None

    # ---- prompt
    def setting(self, sh):
        """Where a shot happens, in words: its own setting, its place's, or its scene's."""
        sc = next(s for s in self.scenes if s["id"] == sh["scene"])
        return oneline(sh.get("setting") or self.places.get(str(sh.get("place") or ""), {}).get("look") or sc.get("setting", ""))

    def manner(self, ln):
        """How a line is said: the line's own delivery, the character's, or a plain default."""
        ask = ln["text"].rstrip().endswith("?")
        c = self.chars.get(ln["who"], {})
        return ln.get("delivery") or (c.get("delivery_ask") if ask else None) or c.get("delivery") or ("asks quietly" if ask else "says quietly")

    def prompt(self, sh):
        setting = self.setting(sh)
        looks = " ".join(oneline(self.chars[c]["look"]) for c in sh.get("chars", [])
                         if self.chars.get(c, {}).get("look"))
        visual = oneline(sh["visual"])
        sfx = oneline(sh.get("sfx", ""))
        native = sh.get("dialogue") == "native"
        said_lines = sh["lines"] if native else sh["onscreen_lines"]
        if said_lines:
            said = []
            for ln in said_lines:
                c = self.chars.get(ln["who"], {})
                said.append(f'{c.get("name", ln["who"])} {self.manner(ln)}, lips moving clearly: "{ln["text"]}"')
            visual = visual + " " + " ".join(said)
            tail = self.talk_tail
        else:
            tail = self.sound_tail
        vis = " ".join(x for x in [self.style, setting, looks, visual] if x)
        snd = " ".join(x for x in [sfx, tail] if x)
        return (f"integrated_multimodal_description: [Shot 1] {vis} "
                f"overall_soundscape: {snd} non_diegetic_music: N/A")


    # ---- character cards and places (render --refs)
    def refs(self, sh, has_first):
        """
        (cards, place) for a shot. Cards: every character in the shot that has one in cards/<ID>, two pictures each, or
        one each when three or more share the frame. Place: cards/places/<scene>.png, but only when no still already
        shows the set (a first frame does) and the shot has no setting of its own. place = "<name>" in the manifest
        picks one by name; place = false turns it off; place_picture = false keeps the place's echo but not its picture.
        """
        ids = [c for c in sh.get("chars", []) if (self.d_cards / c / "card.toml").exists()]
        people = [c for c in ids if not self.chars.get(c, {}).get("prop")]
        cards = [h3_refs.load_card(self.d_cards / c, 1 if len(people) > 2 else 2, check=False) for c in ids]
        want = sh.get("place", None if has_first or "setting" in sh else sh["scene"])
        if sh.get("place_picture") is False:            # a tight close-up: with a wide place picture the model opens on the place, then moves in
            want = None
        place = find_file(self.d_cards / "places" / str(want), IMG_EXT) if want else None
        if want and "place" in sh and not place:
            raise SystemExit(f"{sh['id']}: no place picture called {want} in {self.d_cards / 'places'}")
        return cards, place

    def ref_prompt(self, sh, cards, place, anchors):
        setting = self.setting(sh)
        have = {c["id"] for c in cards}
        others = " ".join(oneline(self.chars[c]["look"]) for c in sh.get("chars", [])
                          if c not in have and self.chars.get(c, {}).get("look"))
        native = sh.get("dialogue") == "native"
        lines, visual = [], oneline(sh["visual"])
        for ln in (sh["lines"] if native else sh["onscreen_lines"]):
            verb = self.manner(ln)
            lines.append({"who": ln["who"], "verb": verb, "text": ln["text"]})
            if ln["who"] not in have:
                visual += f' {self.chars.get(ln["who"], {}).get("name", ln["who"])} {verb}, lips moving clearly: "{ln["text"]}"'
        tail = self.talk_tail if lines else self.sound_tail
        chars = [{"id": c["id"], "name": self.chars.get(c["id"], {}).get("name") or c["name"] or c["id"].title(),
                  "look": oneline(self.chars.get(c["id"], {}).get("look") or c["look"]), "n": len(c["images"]),
                  "prop": self.chars.get(c["id"], {}).get("prop")} for c in cards]
        return h3_refs.compose(chars, [setting] if place else [], anchors, self.style, setting, visual,
                               " ".join(x for x in [oneline(sh.get("sfx", "")), tail] if x), others, lines)


# ------------------------------------------------------------------ commands
def cmd_status(F, a):
    print(f"\n{F.m.get('title', '')}  |  {len(F.scenes)} scenes, {len(F.shots)} shots, {fmt(F.total)}\n")
    n_final = n_draft = n_key = 0
    for sc in F.scenes:
        print(f"{sc['id']}  {sc.get('title', '')}  [{fmt(sc['start'])} - {fmt(sc['end'])}]  in: {sc['shots'][0]['tin']}")
        for sh in sc["shots"]:
            r, kind = F.best_render(sh)
            if F.card_image(sh):
                print(f"   {sh['id']:7s} made in post  {sh['still']}")
                n_final += 1
                continue
            n_final += kind == "final"
            n_draft += kind == "draft"
            img, src = F.first_image(sh)
            if sh["tin"] == "chain":
                first = "chain (prev final frame)"
            elif img:
                first = f"{src}: {img.name}"
                n_key += 1
            else:
                first = "text only"
            if F.R.get("refs"):
                cards, place = F.refs(sh, bool(img) or sh["tin"] == "chain")
                used = "+".join(c["id"] for c in cards) + (f" @ {place.stem}" if place else "")
                first = f"{img.name + ', ' if img else ''}{used}" if used else first
            last = F.last_image(sh)
            extra = []
            if last:
                extra.append(f"lands on {last.name}")
            if sh["handle"]:
                extra.append(f"+{sh['handle']:.1f}s blend handle")
            if sh["blend"]:
                extra.append(f"blends in over {sh['blend']:.1f}s")
            if sh["speakers"]:
                extra.append("speaks: " + "+".join(sh["speakers"]))
            if sh.get("dialogue") == "native":
                extra.append("native voices")
            if sh["clip_audio"] != "keep":
                extra.append(f"clip audio {sh['clip_audio']}")
            flag = {"final": "RENDERED", "draft": "draft   ", None: "--      "}[kind]
            print(f"   {sh['id']:7s} {flag} {sh['frames']:3d}f  first: {first:34s} {', '.join(extra)}")
        print()
    have = sum(1 for l in F.lines if F.dia_file(l)[1] == "recorded")
    scr = sum(1 for l in F.lines if F.dia_file(l)[1] == "scratch")
    score = find_file(F.d_music / "score", AUD_EXT)
    cues = sum(1 for c in F.cues if (F.d_music / c["file"]).exists())
    print(f"Shots: {n_final} rendered, {n_draft} draft only, {len(F.shots) - n_final - n_draft} not rendered. "
          f"Keyframes found for {n_key} shots.")
    print(f"Dialogue: {have} recorded, {scr} scratch, {len(F.lines) - have - scr} missing (of {len(F.lines)}).")
    print(f"Music: {'full score file' if score else f'{cues} of {len(F.cues)} cues'} present.")
    over = [s for s in F.shots if s["frames"] / 24 > float(F.R.get("max_seconds", 15.1))]
    for s in over:
        print(f"WARNING: {s['id']} needs {s['frames'] / 24:.1f}s, longer than max_seconds")
    check_dialogue(F)


def check_dialogue(F):
    issues = []
    for i, ln in enumerate(F.lines):
        p, _ = F.dia_file(ln)
        d = probe_dur(p) if p else None
        if d is None:
            c = F.chars.get(ln["who"], {})
            d = len(ln["text"].split()) / float(c.get("wpm", 110)) * 60 + 0.3
        end = ln["t"] + d
        nxt = F.lines[i + 1] if i + 1 < len(F.lines) else None
        if nxt and end > nxt["t"] + 0.05:
            issues.append(f"  {ln['id']} ({ln['who']}) runs to {fmt(end)}, overlapping {nxt['id']} at {fmt(nxt['t'])}")
        sc_end = next(s["end"] for s in F.scenes if s["id"] == ln["shot"]["scene"])
        if end > sc_end + 0.5:
            issues.append(f"  {ln['id']} runs {end - sc_end:.1f}s past the end of its scene")
    if issues:
        print("\nDialogue timing to check (move the t values in the manifest):")
        print("\n".join(issues))


def cmd_prompts(F, a):
    for sh in F.select(a.ids):
        print(f"\n=== {sh['id']}  ({fmt(sh['start'])}, {sh['frames']} frames) ===")
        if a.refs:
            first = (sh["tin"] == "chain" and sh["idx"] > 0) or F.first_image(sh)[0]
            cards, place = F.refs(sh, bool(first))
            if cards or place:
                print(F.ref_prompt(sh, cards, place, [k for k, v in (("first", first), ("last", F.last_image(sh))) if v]))
                continue
        print(F.prompt(sh))


def fit_image(F, src, tag):
    """Center-crop any image to the render canvas shape so it is never stretched."""
    w, h = int(F.R.get("width", 704)), int(F.R.get("height", 384))
    out = F.d_build / "fit" / f"{tag}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and out.stat().st_mtime >= Path(src).stat().st_mtime:
        return out
    vf = (f"crop='min(iw,ih*{w}/{h})':'min(ih,iw*{h}/{w})',scale={w * 2}:{h * 2}:flags=lanczos")
    ff(["-i", str(src), "-vf", vf, "-frames:v", "1", "-update", "1", str(out)])
    return out


def join_kind(sh):
    """How a shot joins the one before it in the cut: a blended chain is a short dissolve."""
    return "dissolve" if sh["tin"] == "chain" and sh.get("blend") else sh["tin"]


def chain_frame(F, sh, draft):
    prev = F.shots[sh["idx"] - 1]
    src = F.render_path(prev)
    if draft and not src.exists():
        src = F.render_path(prev, draft=True)
    if not src.exists():
        raise SystemExit(f"{sh['id']} chains from {prev['id']}, which is not rendered yet")
    out = F.d_build / "chain" / f"{sh['id']}_first.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    if sh["blend"]:
        t = prev["dur"]  # overlap starts here; the next shot begins on this exact frame
    else:
        t = max(0.0, prev["dur"] - 1.0 / F.fps)  # the last frame actually shown before the cut
    ff(["-ss", f"{t:.3f}", "-i", str(src), "-frames:v", "1", "-update", "1", str(out)])
    return out


def keep_take(F, out):
    """A shot that is rendered again keeps its old take in shots/_takes/."""
    d = out.parent / "_takes"
    d.mkdir(exist_ok=True)
    n = 1
    while (d / f"{out.stem}_take{n}{out.suffix}").exists():
        n += 1
    out.rename(d / f"{out.stem}_take{n}{out.suffix}")
    print(f"    the old {out.name} is now {d.name}/{out.stem}_take{n}{out.suffix}")


def goes_fast(F, sh, asked=False):
    """The faster start (h3_generate.py --fast): asked for, or fast = true on the shot or under [render]. Never with a first or last frame."""
    want = asked or sh.get("fast", F.R.get("fast", False))
    return bool(want) and not (sh["tin"] == "chain" and sh["idx"] > 0) and not F.first_image(sh)[0] and not F.last_image(sh)


def minutes(F, sh, fast=False):
    """Rough render time on the 16 GB M1 Pro, fitted to the engine's logs (full recipe, 704x384, 1080p upscale)."""
    cards, place = F.refs(sh, bool(F.first_image(sh)[0])) if F.R.get("refs") else ([], None)
    pics = sum(len(c["images"]) for c in cards) + bool(place) + bool(F.first_image(sh)[0]) + bool(F.last_image(sh))
    n, sec = sh["frames"], sh["frames"] / 24
    tall, other = 5 * (n - 5) / 17 + 2, 2 * round(sec * 40) + 600 + 530 * pics
    rows, small = tall * 264 + other, tall * 120 + other
    later = 5.41e-3 * rows + 1.0866e-7 * rows ** 2                     # one step after the first two
    if goes_fast(F, sh, fast):
        steps = 5 * (3.993e-3 * small + 3.164e-7 * small ** 2) + 3 * later
    else:
        steps = 2 * (3.534e-3 * rows + 3.347e-7 * rows ** 2) + 6 * later
    return (steps + 23 * sec + 90) / 60


def cmd_plan(F, a):
    """The render list in nights, in story order, with a time for each."""
    todo = [sh for sh in F.select(a.ids) if not F.card_image(sh) and not sh.get("from_shot") and not F.render_path(sh).exists()]
    night, used, k, total = [], 0.0, 1, 0.0
    man = Path(a.manifest)

    def flush():
        print(f"\nBatch {k}: {len(night)} shots, about {used / 60:.1f} h")
        print(f"  uv run tools/film/film.py {man} render {' '.join(night)}")
    for sh in todo:
        m = minutes(F, sh, a.fast)
        if night and used + m > a.hours * 60:
            flush()
            night, used, k = [], 0.0, k + 1
        night.append(sh["id"])
        used, total = used + m, total + m
    if night:
        flush()
    print(f"\n{len(todo)} shots to render, about {total / 60:.0f} h in all "
          f"({min((s['frames'] for s in todo), default=0) / 24:.1f} to {max((s['frames'] for s in todo), default=0) / 24:.1f} s each). "
          "Finished shots are skipped, so any batch can be stopped and started again.")


def cmd_render(F, a):
    shots = [sh for sh in F.select(a.ids) if not F.card_image(sh) and not sh.get("from_shot")]
    R = F.R
    done = 0
    for sh in shots:
        out = F.render_path(sh, draft=a.draft)
        if a.four_step:  # comparison render: 4-step model at full output quality, kept out of the film
            out = F.dir / "compare" / f"{sh['id']}_4step.mp4"
        if a.fast:  # comparison render with the faster start, kept out of the film
            if not goes_fast(F, sh, True):
                print(f"=== {sh['id']}: starts or ends on a picture, so --fast does not apply, skipping")
                continue
            out = F.dir / "compare" / f"{sh['id']}_fast.mp4"
        if out.exists() and not a.force:
            print(f"=== {sh['id']}: already rendered ({out.relative_to(F.dir)}), skipping. --force to redo")
            continue
        first = last = None
        if sh["tin"] == "chain" and sh["idx"] > 0:
            first = "(chain)" if a.dry_run else chain_frame(F, sh, a.draft)
        else:
            img, _ = F.first_image(sh)
            if img:
                first = img if a.dry_run else fit_image(F, img, sh["id"])
        li = F.last_image(sh)
        if li:
            last = li if a.dry_run else fit_image(F, li, sh["id"] + "_last")
        if a.draft:
            dit, steps, shift, up, master = (R.get("draft_dit"), R.get("draft_steps", 4),
                                             R.get("draft_shift_v", 6.0), "none", "mp4")
        elif a.four_step:
            dit, steps, shift, up, master = (R.get("draft_dit"), R.get("draft_steps", 4),
                                             R.get("draft_shift_v", 6.0), R.get("upscale", "1080p"),
                                             R.get("master", "hevc10"))
        else:
            dit, steps, shift, up, master = (R["dit"], R.get("steps", 8), R.get("shift_v", 12.0),
                                             R.get("upscale", "1080p"), R.get("master", "hevc10"))
        out.parent.mkdir(parents=True, exist_ok=True)
        cards, place = F.refs(sh, bool(first)) if (a.refs or R.get("refs")) and not a.no_refs else ([], None)
        anchors = [k for k, v in (("first", first), ("last", last)) if v]
        gen = ["uv", "run"]
        for d in GEN_DEPS:
            gen += ["--with", d]
        gen += ["tools/h3_generate.py",
                "--prompt", F.ref_prompt(sh, cards, place, anchors) if cards or place else F.prompt(sh),
                "--dit", str(dit), "--steps", str(steps), "--shift-v", str(shift), "--shift-a", "3.0",
                "--height", str(R.get("height", 384)), "--width", str(R.get("width", 704)),
                "--frames", str(sh["frames"]), "--sparse-pct", str(R.get("sparse_pct", 25)),
                "--upscale", up, "--master", master,
                "--seed", str(a.seed if a.seed is not None else sh.get("seed", R.get("seed", 42))),
                "--mode", "A", "--out", str(out)]
        if first:
            gen += ["--first-frame", str(first)]
        if last:
            gen += ["--last-frame", str(last)]
        most = str(max((len(c["images"]) for c in cards), default=2))   # one setting for all cards; a thing has only one picture anyway
        for c in cards:
            gen += ["--card", str(F.d_cards / c["id"]), "--card-pictures", most]
        if place:
            gen += ["--place", str(place)]
        quick = not a.draft and not a.four_step and goes_fast(F, sh, a.fast)
        if quick:
            gen += ["--fast"]
        if sys.platform == "darwin":
            gen = ["caffeinate", "-i"] + gen
        print(f"\n=== {sh['id']}: {sh['frames']} frames ({sh['frames'] / 24:.2f}s)"
              f"{' DRAFT' if a.draft else ''}{' 4-STEP' if a.four_step else ''}{' FAST' if quick else ''}  first={Path(str(first)).name if first else 'none'}"
              f"  last={Path(str(last)).name if last else 'none'}"
              + (f"  cards={'+'.join(c['id'] for c in cards) or 'none'}  place={place.name if place else 'none'}" if cards or place else ""))
        if a.dry_run:
            continue
        if out.exists():
            keep_take(F, out)
        r = subprocess.run(gen, cwd=F.repo, stdin=subprocess.DEVNULL)
        if r.returncode != 0:
            raise SystemExit(f"render failed for {sh['id']} (exit {r.returncode}). Fix and rerun; finished shots are kept.")
        done += 1
    print(f"\n{done} shot(s) rendered.")


def say_voices():
    r = subprocess.run(["say", "-v", "?"], capture_output=True, text=True)
    return {ln.split()[0] for ln in r.stdout.splitlines() if ln.strip()}


def cmd_scratch(F, a):
    if not shutil.which("say"):
        raise SystemExit("scratch uses the macOS `say` command; run it on your Mac.")
    have = say_voices()
    F.d_scratch.mkdir(parents=True, exist_ok=True)
    warned = set()
    for ln in F.lines:
        out = F.d_scratch / f"{ln['id']}.wav"
        if out.exists() and not a.force:
            continue
        c = F.chars.get(ln["who"], {})
        v = c.get("say_voice")
        cmd = ["say"]
        if v and v in have:
            cmd += ["-v", v]
        elif v and v not in warned:
            print(f"  voice {v} not installed, using the system default for {ln['who']}")
            warned.add(v)
        cmd += ["-r", str(int(c.get("wpm", 110))), "-o", str(out.with_suffix(".aiff")), ln["text"]]
        run(cmd, quiet=True)
        ff(["-i", str(out.with_suffix(".aiff")), "-ac", "1", "-ar", "48000", str(out)])
        out.with_suffix(".aiff").unlink()
        print(f"  {ln['id']} {ln['who']:9s} {ln['text'][:60]}")
    print(f"Scratch dialogue in {F.d_scratch.relative_to(F.dir)}. Real recordings in audio/dialogue/ replace these.")


def cmd_cues(F, a):
    base = oneline(F.m.get("music_prompt", ""))
    xf = float(F.X.get("cue_crossfade", 3.0))
    print(f"Generate each cue at least as long as shown. Same tool, same settings, same key family for all {len(F.cues)}.\n")
    for i, c in enumerate(F.cues):
        length = c["end_s"] - c["start_s"] + (xf if i + 1 < len(F.cues) else 0)
        print(f"--- {c['id']}  {c['title']}  ->  audio/music/{c['file']}   "
              f"({fmt(c['start_s'])}-{fmt(c['end_s'])}, generate {math.ceil(length)} s)")
        print(f"{base} {oneline(c.get('brief', ''))} Length: {math.ceil(length)} seconds.\n")


def cmd_voices(F, a):
    print("CASTING (one voice per character; record or generate all of a character's lines in one sitting)\n")
    for k, c in F.chars.items():
        n = sum(1 for l in F.lines if l["who"] == k)
        print(f"{k:9s} {c.get('name', ''):15s} {n:2d} lines  {c.get('voice', '')}")
    print("\nLINES  (save each as audio/dialogue/<id>.wav, dry and clean; the route effect is added in the mix)\n")
    for l in F.lines:
        cam = "ON " if l["who"] in l["shot"]["speakers"] else "off"
        print(f"{l['id']}  {fmt(l['t']):>8s}  {l['who']:9s} [{l['via']:10s}] {cam} {l['shot']['id']:6s} {l['text']}")



def kokoro_style(k, spec):
    """'am_michael' or a blend 'am_onyx:0.65,am_michael:0.35'."""
    if ":" not in spec:
        return k.get_voice_style(spec)
    st = None
    for part in spec.split(","):
        v, w = part.split(":")
        x = k.get_voice_style(v.strip()) * float(w)
        st = x if st is None else st + x
    return st


def tidy_end(x, sr, phonemes):
    """Kokoro often adds a stray hiss after a sentence that ends on a vowel, n, l or r ("Meridians", "Vales"). Fade it out."""
    import numpy as np
    last = re.sub(r"[^\w]|[ːˈˌ]", "", phonemes)[-1:]
    n = sr // 100
    if not last or last in "szʃʒfvθðtdkgpbʧʤ" or len(x) < 20 * n:
        return x
    fr = x[:len(x) // n * n].reshape(-1, n)
    low = np.abs(np.fft.rfft(np.concatenate([fr[:-1], fr[1:]], 1) * np.hanning(2 * n)))[:, 1:max(2, int(1000 * 2 * n / sr))]
    e = 10 * np.log10((low ** 2).sum(1) + 1e-12)
    end = (int(np.nonzero(e > e.max() - 30)[0][-1]) + 2) * n            # the voice itself stops here
    fade = int(0.04 * sr)
    y = x[:end + fade].copy()
    a = max(0, end - int(0.11 * sr))                                    # its last tenth of a second, without the top
    S = np.fft.rfft(y[a:], 2 * len(y[a:]))
    f = np.fft.rfftfreq(2 * len(y[a:]), 1.0 / sr)
    soft = np.fft.irfft(S * np.clip((4200 - f) / 1400, 0, 1))[:len(y) - a]
    mix = np.clip(np.arange(len(y) - a) / (0.04 * sr), 0, 1)
    y[a:] = y[a:] * (1 - mix) + soft * mix
    k = len(y) - end
    if k > 0:
        y[end:] *= np.linspace(1, 0, k) ** 2
    return y


def cmd_tts(F, a):
    """Generate dialogue with a local Kokoro model, one locked voice per character."""
    try:
        from kokoro_onnx import Kokoro
        import numpy as np
        import soundfile as sf
    except ImportError:
        raise SystemExit("tts needs: uv run --with kokoro-onnx --with soundfile tools/film/film.py ... tts")
    T = F.m.get("tts", {})
    model = F.repo / T.get("model", "models/tts/kokoro-v1.0.onnx")
    voices = F.repo / T.get("voices", "models/tts/voices-v1.0.bin")
    if not model.exists() or not voices.exists():
        base = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
        raise SystemExit(f"Kokoro model files missing. Download into {model.parent}:\n  {base}kokoro-v1.0.onnx\n  {base}voices-v1.0.bin")
    k = Kokoro(str(model), str(voices))
    want = set(x.upper() for x in a.ids) if a.ids else None
    F.d_dia.mkdir(parents=True, exist_ok=True)
    made = skipped = 0
    for ln in F.lines:
        c = F.chars.get(ln["who"], {})
        if want and ln["who"] not in want and ln["id"].upper() not in want:
            continue
        if not c.get("tts_voice") or ln.get("take"):
            continue
        out = F.d_dia / f"{ln['id']}.wav"
        if out.exists() and not a.force:
            skipped += 1
            continue
        style = kokoro_style(k, c["tts_voice"])
        speed = float(ln.get("speed", c.get("tts_speed", 1.0)))
        gap = float(c.get("tts_pause_vo" if ln.get("via") == "vo" else "tts_pause", 0.5))
        sents = [x for x in re.split(r"(?<!\bMr\.)(?<!\bMrs\.)(?<!\bMs\.)(?<!\bDr\.)(?<!\bSt\.)(?<=[.?!])\s+", ln["text"].strip()) if x]
        sr, parts, lang = 24000, [], c.get("tts_lang", "en-us")
        for i, t in enumerate(sents):
            for name, say in T.get("say", {}).items():      # how a name is spoken when the model gets it wrong
                t = t.replace(name, say)
            audio, sr = k.create(t, voice=style, speed=speed, lang=lang)
            if T.get("tidy"):
                audio = tidy_end(audio, sr, k.tokenizer.phonemize(t, lang=lang))
            if i:
                parts.append(np.zeros(int(sr * gap), dtype=np.float32))
            parts.append(audio)
        tmp = out.with_suffix(".raw.wav")
        sf.write(tmp, np.concatenate(parts), sr)
        ff(["-i", str(tmp), "-af", "highpass=f=60,loudnorm=I=-20:TP=-2:LRA=7,aresample=48000", "-ac", "1", str(out)])
        tmp.unlink()
        made += 1
        print(f"  {ln['id']} {ln['who']:9s} {probe_dur(out):4.1f}s  {ln['text'][:58]}")
    print(f"{made} line(s) generated, {skipped} already existed (--force to redo).")
    check_dialogue(F)

# ------------------------------------------------------------------ voices onto lips, faces against cards
def pcm(path, sr):
    import numpy as np
    r = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
                       capture_output=True)
    return np.frombuffer(r.stdout, np.float32)


def sync_file(F, sh):
    return F.d_build / "sync" / f"{sh['id']}.json"


def sync_info(F, sh, src):
    """What `sync` found for this very render, or None."""
    p = sync_file(F, sh)
    if not src or not p.exists() or sh.get("sync") is False:     # sync = false: head and at are set by hand for this take
        return None
    d = json.loads(p.read_text())
    ok = d.get("render") == [src.name, src.stat().st_mtime] and all((F.d_synced / f"{i}.wav").exists() for i in d["lines"])
    return d if ok else None


def cmd_sync(F, a):
    """Find each on-camera line in its clip and retime the locked voice to the actor's lips (see lipsync.py)."""
    try:
        import numpy as np
    except ImportError:
        raise SystemExit("sync needs numpy: uv run --with numpy tools/film/film.py ... sync")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import lipsync as L
    import wave
    F.d_synced.mkdir(parents=True, exist_ok=True)
    sync_file(F, F.shots[0]).parent.mkdir(parents=True, exist_ok=True)
    look, n = [], 0
    for sh in F.select(a.ids):
        src, kind = F.best_render(sh)
        said = [l for l in sh["onscreen_lines"] if F.dia_file(l)[0]]
        if not src or not said or sh.get("sync") is False or sh.get("dialogue") == "native" or not has_audio(src):
            continue
        if sync_info(F, sh, src) and not a.force:
            continue
        clip = pcm(src, L.SR)
        gap = 0.4
        lo, hi, marks = [], [], []
        for l in said:                                  # the whole exchange at once: the lines come in this order
            x, y = pcm(F.dia_file(l)[0], L.SR), pcm(F.dia_file(l)[0], 48000)
            marks.append((sum(map(len, lo)) // L.HOP, (sum(map(len, lo)) + len(x)) // L.HOP))
            lo += [x, np.zeros(int(gap * L.SR), np.float32)]
            hi += [y, np.zeros(int(gap * 48000), np.float32)]
        x, y = np.concatenate(lo[:-1]), np.concatenate(hi[:-1])
        at, cost, sil = L.align(x, clip)
        lines = {}
        for l, (r0, r1) in zip(said, marks):
            r1 = min(r1, len(at))
            if sil[r0:r1].all():
                continue
            out, t0 = L.warp(y[r0 * 480:r1 * 480], at[r0:r1], sil[r0:r1], 48000)
            pk = float(np.abs(out).max()) or 1.0
            with wave.open(str(F.d_synced / f"{l['id']}.wav"), "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(48000)
                w.writeframes((np.clip(out * min(1.0, 0.98 / pk), -1, 1) * 32767).astype("<i2").tobytes())
            lines[l["id"]] = {"start": round(t0, 3), "end": round(t0 + len(out) / 48000, 3), "pace": L.speeds(at[r0:r1], sil[r0:r1])}
        if not lines:
            print(f"  {sh['id']}  LINE NOT FOUND, render again")
            look.append(sh["id"])
            continue
        sure = L.chance(x, clip) - cost
        sync_file(F, sh).write_text(json.dumps({"render": [src.name, src.stat().st_mtime], "cost": round(cost, 3), "margin": round(sure, 3), "lines": lines}, indent=1))
        n += 1
        word = "locked" if sure >= L.CLEAR else ("listen to it" if sure >= L.MAYBE else "LINE NOT FOUND, render again")
        if sure < L.CLEAR:
            look.append(sh["id"])
        head = min(v["start"] for v in lines.values())
        tail = max(v["end"] for v in lines.values())
        print(f"  {sh['id']}  {word:16s} ({sure:.2f})  speaks {head:.2f}-{tail:.2f} s of {len(clip) / L.SR:.2f}  "
              + "  ".join(f"{i}: {min(v['pace']):.2f}-{max(v['pace']):.2f}x" for i, v in lines.items()))
        if tail - head > sh["dur"]:
            print(f"           the line is longer than the cut: set dur to {tail - head + 0.6:.1f} or more")
    print(f"{n} shot(s) synced." + (f" Look at: {' '.join(look)}" if look else ""))


def cmd_check(F, a):
    """Score every face in the finished shots against its character card. Same measure for every shot, so drift shows."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import facecheck
    except ImportError:
        raise SystemExit("check needs: uv run --with numpy --with opencv-python-headless tools/film/film.py ... check")
    print(f"{facecheck.GOOD:.2f} or more is the same person; under {facecheck.BAD:.2f} is somebody else.\n")
    cards, redo = {}, []
    for sh in F.select(a.ids):
        src, _ = F.best_render(sh)
        if a.fast:
            src = F.dir / "compare" / f"{sh['id']}_fast.mp4"
            src = src if src.exists() else None
        who = [c for c in sh.get("chars", []) if not F.chars.get(c, {}).get("prop") and (F.d_cards / c / "card.toml").exists()]
        if not src or not who:
            continue
        for c in who:
            if c not in cards:
                cards[c] = facecheck.person([F.d_cards / c / p.name for p in sorted((F.d_cards / c).glob("*.png"))])
        got = facecheck.score(src, {c: cards[c] for c in who}, float(sh["head"]), sh["dur"])
        out = []
        for c in who:
            v = got.get(c)
            if v is None:
                out.append(f"{c} no face big enough to judge")
                continue
            side = v["turn"] >= facecheck.SIDE and v["mid"] >= facecheck.BAD_SIDE     # the card shows the front, so a profile scores low
            tag = "" if v["mid"] >= facecheck.GOOD else "  <- side view, look" if side else ("  <- look" if v["mid"] >= facecheck.BAD else "  <- NOT THEM")
            out.append(f"{c} {v['mid']:.2f} (worst {v['low']:.2f}){tag}")
            if v["mid"] < facecheck.BAD and not side:
                redo.append(sh["id"])
        print(f"  {sh['id']}  " + "   ".join(out))
    if redo:
        redo = list(dict.fromkeys(redo))
        print(f"\nRender these again with another seed:\n  uv run tools/film/film.py {a.manifest} render {' '.join(redo)} --force --seed 7")


VIA_NOTE = {"vo": "V.O.", "phone": "on the phone", "pa": "loudspeaker", "pa_city": "city loudspeakers", "pa_distant": "distant loudspeaker",
            "terminal": "speaker", "recorded": "recording", "radio": "radio"}


def cmd_script(F, a):
    """The screenplay, from the manifest: scenes, pictures, lines, times."""
    print(f"# {F.m.get('title', '')}\n\n{oneline(F.m.get('logline', ''))}\n\nRunning time {fmt(F.total)}\n")
    for i, sc in enumerate(F.scenes, 1):
        if a.ids and sc["id"] not in a.ids:
            continue
        print(f"\n## {i}. {sc.get('title', sc['id'])}  ({fmt(sc['start'])} to {fmt(sc['end'])})\n")
        if sc.get("about"):
            print(oneline(sc["about"]) + "\n")
        for sh in sc["shots"]:
            print(f"**{sh['id']}** ({sh['dur']:.1f} s) {oneline(sh.get('beat') or sh.get('visual', ''))}\n")
            for l in sh["lines"]:
                note = VIA_NOTE.get(l.get("via", "onset"), "") or ("off screen" if l.get("off") else "")
                print(f"> **{F.chars.get(l['who'], {}).get('name', l['who']).upper()}**{f' ({note})' if note else ''}: {l['text']}\n")


# ------------------------------------------------------------------ assembly
def seg_paths(F, sh):
    d = F.d_build / "seg"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{sh['id']}.mp4", d / f"{sh['id']}.wav", d / f"{sh['id']}.json"


def luma(path, at):
    """Mean luma (0-1) of one frame."""
    r = subprocess.run(["ffmpeg", "-nostdin", "-v", "info", "-ss", f"{at:.3f}", "-i", str(path), "-frames:v", "1",
                        "-vf", "scale=640:-2,format=yuv420p,signalstats,metadata=print:key=lavfi.signalstats.YAVG",
                        "-f", "null", "-"], capture_output=True, text=True)
    m = re.findall(r"YAVG=([0-9.]+)", r.stderr)
    return float(m[0]) / 255.0 if m else None


def lufs(path, af="", seconds=None, start=0.0):
    """Integrated loudness of a file (optionally through a filter chain), or None if silent."""
    cmd = ["ffmpeg", "-nostdin", "-hide_banner"] + (["-ss", f"{start:.3f}"] if start else []) + ["-i", str(path), "-vn"]
    if seconds:
        cmd += ["-t", f"{seconds:.3f}"]
    cmd += ["-af", (af + "," if af else "") + "loudnorm=print_format=json", "-f", "null", "-"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    m = re.findall(r'"input_i"\s*:\s*"([-0-9.inf]+)"', r.stderr)
    try:
        v = float(m[-1])
    except (IndexError, ValueError):
        return None
    return v if v > -60 else None


def peak(path):
    """Highest sample of a file in dBFS."""
    r = subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-i", str(path), "-vn", "-af", "volumedetect", "-f", "null", "-"],
                       capture_output=True, text=True)
    m = re.findall(r"max_volume: ([-0-9.]+) dB", r.stderr)
    return float(m[-1]) if m else 0.0


def clip_in(F, sh, src):
    """Where in the render the cut starts. Normally `head` seconds in (a shot made from pictures takes a few frames to
    settle). When `sync` has found the first line, the cut moves so the actor speaks at the moment the script says."""
    info = sync_info(F, sh, src)
    if not info or sh["tin"] == "chain":
        return sh["head"]
    first = min(sh["onscreen_lines"], key=lambda l: l["t"])
    if first["id"] not in info["lines"]:
        return sh["head"]
    want = info["lines"][first["id"]]["start"] - (first["t"] - sh["start"])
    room = probe_dur(src) - sh["dur"] - sh["handle"]
    return round(max(min(sh["head"], room), min(want, room), 0.0), 3)


def place_lines(F, sh, src):
    """[(line, file, film time)] for a shot: on-camera lines on the lips when synced, and whatever answers them kept in step."""
    info = sync_info(F, sh, src) if src else None
    t0, out, slip = clip_in(F, sh, src) if info else 0.0, [], 0.0
    for l in sorted(sh["lines"], key=lambda l: l["t"]):
        p, _ = F.dia_file(l)
        if info and l["id"] in info["lines"] and l in sh["onscreen_lines"]:
            v = info["lines"][l["id"]]
            t = sh["start"] + v["start"] - t0
            slip = (t + v["end"] - v["start"]) - (l["t"] + (probe_dur(p) if p else 0.0))
            out.append((l, F.d_synced / f"{l['id']}.wav", max(0.0, t)))
        else:
            out.append((l, p, max(0.0, l["t"] + slip)))
    return out


def motion(path, start, seconds):
    """Mean frame-to-frame change over a stretch of a clip: a rough measure of camera speed."""
    r = subprocess.run(["ffmpeg", "-nostdin", "-v", "info", "-ss", f"{max(0.0, start):.3f}", "-t", f"{seconds:.3f}",
                        "-i", str(path), "-vf", "scale=320:-2,format=yuv420p,tblend=all_mode=difference,signalstats,"
                        "metadata=print:key=lavfi.signalstats.YAVG", "-f", "null", "-"], capture_output=True, text=True)
    v = [float(x) for x in re.findall(r"YAVG=([0-9.]+)", r.stderr)][1:]
    v = sorted(v)[:max(1, int(len(v) * 0.8))]  # drop flashes (lightning, flicker)
    return sum(v) / len(v) if v else None


def shot_vfx(F, sh, src):
    """Picture fixes applied to a render before it is cut in, from the shot's manifest keys.
    match_light: a blended chain shot often starts darker than the frame it continues from and
      recovers over a few seconds; lift its start to match, fading the lift out (match_decay s).
    ease_in / ease_from: start the shot's motion at ease_from x speed and ramp to full speed over
      ease_in seconds, so it picks up the pace of the shot before it instead of lurching."""
    parts, key = [], {}
    prev = F.shots[sh["idx"] - 1] if sh["idx"] > 0 else None
    if sh.get("match_light", bool(sh.get("blend"))) and prev is not None and sh["tin"] == "chain":
        psrc, _ = F.best_render(prev, False)
        if psrc:
            a, b = luma(psrc, prev["dur"] if sh.get("blend") else max(0.0, prev["dur"] - 1.0 / F.fps)), luma(src, 0.0)
            if a and b and 0.5 < a / b < 1.6 and abs(a / b - 1) > 0.02:
                g0, k = a / b - 1, float(sh.get("match_decay", 2.2))
                parts.append(f"format=yuv420p,eq=contrast='1+{g0:.4f}*exp(-t/{k})':"
                             f"brightness='{g0 / 2:.4f}*exp(-t/{k})':eval=frame")
                key["light"] = round(g0, 4)
    ease, a0 = float(sh.get("ease_in", 0.0)), sh.get("ease_from", "auto")
    if ease > 0 and a0 == "auto":
        a0 = None
        psrc = F.best_render(prev, False)[0] if prev is not None else None
        if psrc:
            cut = prev["dur"] if sh.get("blend") else prev["dur"] - 1.0 / F.fps
            mp, mn = motion(psrc, cut - 0.75, 0.75), motion(src, 0.0, 0.75)
            if mp and mn:
                a0 = round(min(1.0, max(0.2, mp / mn)), 2)
                key["speeds"] = [round(mp, 2), round(mn, 2)]
    a0 = float(a0) if (ease > 0 and a0 not in (None, "auto")) else 1.0
    if ease > 0 and 0 < a0 < 0.85:
        tau = ease * (1 + a0) / 2           # source seconds consumed during the ramp
        shift = (1 - a0) * ease / 2         # how much longer the ramp makes the shot
        ramp = (f"if(lt(T,{tau:.4f}),(-{a0}+sqrt({a0 * a0:.4f}+{2 * (1 - a0) / ease:.5f}*T))*{ease / (1 - a0):.5f},"
                f"T+{shift:.4f})/TB")
        parts.append(f"split[ea][eb];[ea]trim=0:{tau:.4f},setpts=PTS-STARTPTS,"
                     f"minterpolate=fps={F.fps * 4}:mi_mode=mci:mc_mode=aobmc:vsbmc=1,setpts='{ramp}',"
                     f"fps={F.fps},settb=1/{F.fps}[ec];[eb]trim=start={tau:.4f},setpts=PTS-STARTPTS,"
                     f"fps={F.fps},settb=1/{F.fps}[ed];[ec][ed]concat=n=2:v=1:a=0")
        key["ease"] = [ease, a0]
    return ",".join(parts), key


def clean_filter(F, sh):
    """Noise filter for a shot's own sound: its production_filter if set ("" = leave it alone), else [mix] rain_filter when its sfx mentions rain."""
    if "production_filter" in sh:
        return sh["production_filter"]
    return F.X.get("rain_filter", "") if re.search(r"\brain", sh.get("sfx", ""), re.I) else ""


def seg_frames(F, sh):
    """Frames a shot gets in the cut: from its first film frame to the next shot's, so the picture can never drift from the sound."""
    return round(sh["end"] * F.fps) - round(sh["start"] * F.fps) + round(sh["handle"] * F.fps)


def reframe(sh, W, H):
    """Fit a render to the film's frame. frame = [zoom, x, y] in a shot moves in on part of it: zoom 1.4 keeps 1/1.4 of the
    picture; x and y say which part (0 = left or top edge, 0.5 = middle, 1 = right or bottom edge)."""
    if not sh.get("frame"):
        return f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H}"
    z, x, y = (list(map(float, sh["frame"])) + [0.5, 0.5])[:3]
    zw, zh = 2 * round(W * z / 2), 2 * round(H * z / 2)
    return (f"scale={zw}:{zh}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={W}:{H}:(in_w-{W})*{x:.4f}:(in_h-{H})*{y:.4f}")


def make_seg(F, sh, W, H, allow_draft, label_ok):
    """Normalize one shot to W x H, exact length (dur + dissolve handle), plus its audio as WAV."""
    L, N = sh["dur"] + sh["handle"], seg_frames(F, sh)
    vout, aout, meta = seg_paths(F, sh)
    src, kind = F.best_render(sh, allow_draft)
    push = 0.0
    if F.card_image(sh):
        src, kind = F.card_image(sh), "title"
    elif not src:
        board = find_file(F.d_boards / sh["id"], IMG_EXT)
        img, _ = F.first_image(sh)
        src, kind = (board, "still") if board else ((img, "still") if img else (None, "black"))
        push = float(sh.get("push", 0.045)) if board else 0.0   # a storyboard frame drifts in slowly
    pre, fixkey = shot_vfx(F, sh, src) if kind in ("final", "draft") else ("", {})
    t0 = clip_in(F, sh, src) if kind in ("final", "draft") else 0.0
    seek = ["-ss", f"{t0:.3f}"] if t0 else []
    target = F.X.get("production_lufs")
    af = clean_filter(F, sh)
    key = {"src": str(src), "mtime": src.stat().st_mtime if src else 0, "L": L, "W": W, "H": H,
           "fix": fixkey, "lufs": target, "trim": sh.get("production_gain", 0.0), "frames": N, "cut": 2}
    if sh.get("frame"):
        key["frame"] = sh["frame"]
    if sh.get("grade"):
        key["grade"] = sh["grade"]
    if af:
        key["clean"] = af
    if t0:
        key["in"] = t0
    if push or kind == "title":
        key["push"] = push
    if F.labels:
        key["label"] = True
    if meta.exists() and vout.exists() and aout.exists() and json.loads(meta.read_text()) == key:
        return kind
    fit = reframe(sh, W, H)
    # setpts: a cut-in between two frames otherwise leaves a hole at the start, and the shot loses a frame when it is joined
    look = f"format=yuv420p,{sh['grade']}," if sh.get("grade") else ""      # grade = "ffmpeg color filters", to match a shot to its neighbors
    vf = (f"setpts=PTS-STARTPTS,{fit},{look}fps={F.fps},setsar=1,"
          f"tpad=stop_mode=clone:stop_duration={L + 1:.3f},format=yuv420p")
    if F.labels and label_ok and kind != "title":
        vf += (f",drawtext=text='{sh['id']}':fontcolor=white@0.55:fontsize={H // 34}:x={H // 30}:y=h-text_h-{H // 30}"
               f":shadowcolor=black@0.7:shadowx=1:shadowy=1")
    enc = ["-an", "-c:v", "libx264", "-crf", "12", "-preset", "veryfast", "-frames:v", str(N)]
    if kind in ("final", "draft"):
        vfx = vf.replace("setsar=1,", f"setsar=1,{pre},", 1) if pre else vf  # fixes run at output size
        ff(seek + ["-i", str(src), "-vf", vfx] + enc + [str(vout)])
        if has_audio(src):
            # level every shot's own sound to the same loudness so cuts don't jump in volume
            gain = float(sh.get("production_gain", 0.0))
            if target is not None:
                i = lufs(src, af, seconds=L, start=t0)  # level what is left after the cleaning, not the hiss
                if i is not None:
                    gain += float(target) - i
            ff(seek + ["-i", str(src), "-vn", "-af", f"aresample=48000,{af + ',' if af else ''}apad,volume={db(gain):.4f}", "-ac", "2",
                "-ar", "48000", "-t", f"{L:.4f}", str(aout)])
        else:
            ff(["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-t", f"{L:.4f}", str(aout)])
    else:
        if kind == "title":
            d = min(0.9, L / 4)
            ff(["-loop", "1", "-framerate", str(F.fps), "-t", f"{L:.4f}", "-i", str(src), "-vf",
                f"{vf},fade=t=in:st=0:d={d:.3f},fade=t=out:st={L - d:.3f}:d={d:.3f}"] + enc + [str(vout)])
        elif push:
            n = max(2, round(L * F.fps))                # perspective moves in fractions of a pixel; zoompan jumps whole ones
            m = f"(1-1/(1+{abs(push):.4f}*{'on' if push > 0 else f'({n}-on)'}/{n}))/2"
            zoom = (f"scale={W}:{H}:force_original_aspect_ratio=increase:flags=lanczos,crop={W}:{H},format=yuv444p,"
                    f"perspective=x0='W*{m}':y0='H*{m}':x1='W-W*{m}':y1='H*{m}':x2='W*{m}':y2='H-H*{m}':x3='W-W*{m}':y3='H-H*{m}'"
                    ":interpolation=cubic:sense=source:eval=frame")
            ff(["-loop", "1", "-framerate", str(F.fps), "-t", f"{L:.4f}", "-i", str(src), "-vf",
                vf.replace(fit, zoom, 1)] + enc + [str(vout)])
        elif kind == "still":
            ff(["-loop", "1", "-framerate", str(F.fps), "-t", f"{L + 1:.4f}", "-i", str(src), "-vf", vf] + enc + [str(vout)])
        else:
            lab = (f",drawtext=text='{sh['id']}  not rendered':fontcolor=0x777777:fontsize={H // 18}:"
                   f"x=(w-text_w)/2:y=(h-text_h)/2" if label_ok else "")
            ff(["-f", "lavfi", "-i", f"color=c=0x101010:s={W}x{H}:r={F.fps}:d={L:.4f}",
                "-vf", f"format=yuv420p{lab}"] + enc + [str(vout)])
        ff(["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-t", f"{L:.4f}", str(aout)])
    meta.write_text(json.dumps(key))
    return kind


def join_video(F, items, bounds, out, fade_in=0.0, fade_out=0.0, post=""):
    """items: [(path, length)], bounds[i] = (type, dur) between items i and i+1."""
    args, fc = [], []
    for p, _ in items:
        args += ["-i", str(p)]
    for i, (p, L) in enumerate(items):
        f = ["setpts=PTS-STARTPTS", f"settb=1/{F.fps}", f"fps={F.fps}"]
        if i == 0 and fade_in > 0:
            f.append(f"fade=t=in:st=0:d={fade_in:.3f}")
        if i > 0 and bounds[i - 1][0] == "fade":
            f.append(f"fade=t=in:st=0:d={bounds[i - 1][1] / 2:.3f}")
        if i < len(items) - 1 and bounds[i][0] == "fade":
            d = bounds[i][1] / 2
            f.append(f"fade=t=out:st={L - d:.3f}:d={d:.3f}")
        fc.append(f"[{i}:v]{','.join(f)}[v{i}]")
    acc, acc_len = "v0", items[0][1]
    for i in range(1, len(items)):
        kind, d = bounds[i - 1]
        o = f"j{i}"
        if kind == "dissolve":
            fc.append(f"[{acc}][v{i}]xfade=transition=fade:duration={d:.3f}:offset={acc_len - d:.3f},"
                      f"settb=1/{F.fps}[{o}]")
            acc_len += items[i][1] - d
        else:
            fc.append(f"[{acc}][v{i}]concat=n=2:v=1:a=0,settb=1/{F.fps}[{o}]")
            acc_len += items[i][1]
        acc = o
    tail = [f"fade=t=out:st={acc_len - fade_out:.3f}:d={fade_out:.3f}"] if fade_out > 0 else []
    if post:
        tail.append(post)
    fc.append(f"[{acc}]{','.join(tail) if tail else 'null'}[vout]")
    return args, ";".join(fc), acc_len


def write_bus(F, specs, out, total):
    """specs: [(input_args, filterchain)] -> one stereo 48k bus, exactly `total` seconds."""
    if not specs:
        ff(["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-t", f"{total:.4f}", "-c:a", "pcm_f32le", str(out)])
        return
    args, fc, labs = [], [], []
    for i, (ia, chain) in enumerate(specs):
        args += ia
        fc.append(f"[{i}:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,{chain}[a{i}]")
        labs.append(f"[a{i}]")
    fc.append(f"{''.join(labs)}amix=inputs={len(labs)}:normalize=0:duration=longest,"
              f"apad,atrim=0:{total:.4f}[out]")
    script = Path(str(out) + ".graph.txt")
    script.write_text(";\n".join(fc))
    ff(args + ["-filter_complex_script", str(script), "-map", "[out]", "-c:a", "pcm_f32le", str(out)])


def delay(t):
    return f"adelay=delays={max(0, int(round(t * 1000)))}:all=1"



def restrict_to_scenes(F, ids):
    """Cut the timeline down to the named scenes or shots (a contiguous run), starting at 0.
    Scene ids (s03 s04) take whole scenes; shot ids (s01_1 s01_3) take every shot from the
    first named to the last named."""
    if all(i in F.by_id for i in ids):
        idx = [F.by_id[i]["idx"] for i in ids]
        shots = F.shots[min(idx):max(idx) + 1]
    else:
        want = [sc for sc in F.scenes if sc["id"] in ids]
        if not want:
            raise SystemExit("assemble: name scenes (s03 s04) or shots (s01_1 s01_3)")
        i0, i1 = F.scenes.index(want[0]), F.scenes.index(want[-1])
        shots = [sh for sc in F.scenes[i0:i1 + 1] for sh in sc["shots"]]
    keep = {sh["id"] for sh in shots}
    scenes = []
    for sc in F.scenes:
        sub = [sh for sh in sc["shots"] if sh["id"] in keep]
        if sub:
            scenes.append(dict(sc, shots=sub, start=sub[0]["start"], end=sub[-1]["end"]))
    t0, t1 = shots[0]["start"], shots[-1]["end"]
    for sc in scenes:
        sc["start"] -= t0
        sc["end"] -= t0
    for sh in shots:
        sh["start"] -= t0
        sh["end"] -= t0
    if t0 > 0 and shots[0]["tin"] in ("fade", "dissolve", "chain"):
        shots[0]["tin"] = "cut"
        shots[0]["blend"] = 0.0
    last = shots[-1]
    if last["handle"]:  # nothing follows it in this cut, so drop its overlap
        last["handle"], last["tout"], last["tout_dur"] = 0.0, "end", 0.0
    F.lines = [dict(l, t=l["t"] - t0) for l in F.lines if t0 <= l["t"] < t1]
    for l in F.lines:
        l["shot"] = next(sh for sh in shots if sh["start"] <= l["t"] < sh["end"])
    for i, sh in enumerate(shots):
        sh["idx"] = i
        on = {l["id"] for l in sh["onscreen_lines"]}
        sh["lines"] = [l for l in F.lines if l["shot"] is sh]
        sh["onscreen_lines"] = [l for l in sh["lines"] if l["id"] in on]
    F.beds = [dict(b, start_s=max(0.0, b["start_s"] - t0), end_s=min(t1, b["end_s"]) - t0,
                   fade_in=b.get("fade_in", 1.0) if b["start_s"] >= t0 else 0.3) for b in F.beds if b["start_s"] < t1 and b["end_s"] > t0]
    F.fx = [dict(x, t=x["t"] - t0) for x in F.fx if x["shot"] in keep]
    F.scenes, F.shots, F.total = scenes, shots, t1 - t0
    F.cues, F.titles = [], []
    F.d_music = F.dir / "audio" / "_no_score_in_scene_tests"

def cmd_assemble(F, a):
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg not found on PATH")
    W, H = (960, 540) if a.preview else (int(F.O.get("width", 1920)), int(F.O.get("height", 1080)))
    if a.size:
        W, H = map(int, a.size.lower().split("x"))
    if a.ids:
        restrict_to_scenes(F, a.ids)
        print(f"Scene test: {', '.join(sc['id'] for sc in F.scenes)} ({fmt(F.total)}), no score")
    if a.native:
        for sh in F.shots:
            if sh["speakers"]:
                sh["clip_audio"] = "keep"
        print("Native voices: on-camera lines use the model's own audio (lips match), off-camera lines use the cast")
    total = F.total
    F.labels = a.labels
    label_ok = has_filter("drawtext")
    F.d_build.mkdir(parents=True, exist_ok=True)
    allow_draft = not a.no_drafts

    # 1. normalize shots
    print(f"[1/5] Normalizing {len(F.shots)} shots to {W}x{H}")
    kinds = {}
    for sh in F.shots:
        kinds[sh["id"]] = make_seg(F, sh, W, H, allow_draft, label_ok)
    counts = {k: list(kinds.values()).count(k) for k in ("final", "draft", "still", "title", "black")}
    print("      " + ", ".join(f"{v} {k}" for k, v in counts.items() if v))

    # 2. picture: scenes, then film
    print("[2/5] Cutting picture")
    scene_files = []
    for sc in F.scenes:
        items = [(seg_paths(F, sh)[0], seg_frames(F, sh) / F.fps) for sh in sc["shots"]]
        bounds = [(join_kind(sh), sh["tin_dur"]) for sh in sc["shots"][1:]]
        out = F.d_build / f"scene_{sc['id']}.mp4"
        args, fc, L = join_video(F, items, bounds, out)
        ff(args + ["-filter_complex", fc, "-map", "[vout]", "-an", "-c:v", "libx264", "-crf", "12",
                   "-preset", "veryfast", "-pix_fmt", "yuv420p", str(out)])
        scene_files.append((out, L))
    sbounds = [(join_kind(sc["shots"][0]), sc["shots"][0]["tin_dur"]) for sc in F.scenes[1:]]
    first = F.scenes[0]["shots"][0]
    fade_in = first["tin_dur"] if first["tin"] in ("fade", "dissolve") else 0.0
    post = []
    if F.titles and label_ok:
        font = next((p for p in ["/System/Library/Fonts/Supplemental/Futura.ttc",
                                 "/System/Library/Fonts/Helvetica.ttc",
                                 "/Library/Fonts/Arial.ttf",
                                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"] if Path(p).exists()), None)
        for t in F.titles:
            st, en = t["start_s"], t["end_s"]
            alpha = f"if(lt(t,{st}+0.9),(t-{st})/0.9,if(gt(t,{en}-0.9),({en}-t)/0.9,1))"
            txt = t["text"].replace("'", "").replace(":", " ")
            fs = max(12, int(H * float(t.get("size", 0.034))))
            fnt = f"fontfile='{font}':" if font else ""
            post.append(f"drawtext={fnt}text='{txt}':fontcolor=white:fontsize={fs}:"
                        f"x=(w-text_w)/2:y=(h-text_h)/2:alpha='{alpha}':enable='between(t,{st},{en})'")
    elif F.titles:
        print("      (ffmpeg has no drawtext filter; titles skipped. Add them in your editor.)")
    pic = F.d_build / "picture.mp4"
    args, fc, L = join_video(F, scene_files, sbounds, pic, fade_in=fade_in,
                             fade_out=float(F.O.get("fade_out", 3.0)), post=",".join(post))
    ff(args + ["-filter_complex", fc, "-map", "[vout]", "-an", "-c:v", "libx264", "-crf", "12",
               "-preset", "veryfast", "-pix_fmt", "yuv420p", str(pic)])
    r = subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v", "-show_entries", "stream=nb_read_packets",
                        "-of", "csv=p=0", str(pic)], capture_output=True, text=True)
    got = int(re.sub(r"\D", "", r.stdout) or 0) / F.fps
    if abs(got - total) > 2.5 / F.fps:
        raise SystemExit(f"The joined picture is {got:.2f}s but the sound is laid out for {total:.2f}s, so voices would slip off the lips. "
                         "Nothing was mixed. Remove build/seg and assemble again.")
    print(f"      picture {got:.2f}s, timeline {total:.2f}s")

    # 3. audio buses
    print("[3/5] Building sound: production, ambience beds, dialogue, music")
    X = F.X
    prod = []
    for sh in F.shots:
        if sh["clip_audio"] == "mute" or kinds[sh["id"]] not in ("final", "draft"):
            continue
        gain = X.get("production", 0.0) + (X.get("duck_production", -8.0) if sh["clip_audio"] == "duck" else 0.0)
        L = sh["dur"] + sh["handle"]
        fi = sh["tin_dur"] if join_kind(sh) == "dissolve" else (sh["tin_dur"] / 2 if sh["tin"] == "fade" else 0.03)
        fo = sh["handle"] if sh["handle"] else (sh["tout_dur"] / 2 if sh["tout"] == "fade" else 0.06)
        cin = ":curve=qsin" if join_kind(sh) == "dissolve" else ""
        cout = ":curve=qsin" if sh["handle"] else ""
        chain = (f"atrim=0:{L:.4f},afade=t=in:st=0:d={fi:.3f}{cin},afade=t=out:st={L - fo:.3f}:d={fo:.3f}{cout},"
                 f"volume={db(gain):.4f},{delay(sh['start'])}")
        prod.append((["-i", str(seg_paths(F, sh)[1])], chain))
    lost = []
    for x in F.fx:                                      # spot effects sit with the shots' own sound
        p = find_file(F.d_fx / x["file"], AUD_EXT) or (F.d_fx / x["file"] if (F.d_fx / x["file"]).is_file() else None)
        if not p:
            lost.append(x["file"])
            continue
        g = float(X.get("fx_peak", -10.0)) - peak(p) + float(x.get("gain", 0.0))
        via = F.via.get(x.get("via", ""), "")
        prod.append((["-i", str(p)], f"{via + ',' if via else ''}volume={db(g):.4f},{delay(x['t'])}"))
    write_bus(F, prod, F.d_build / "bus_production.wav", total)

    beds = []
    for b in F.beds:                                    # one long recording under many shots; loops with a crossfade
        p = find_file(F.d_beds / b["file"], AUD_EXT) or (F.d_beds / b["file"] if (F.d_beds / b["file"]).is_file() else None)
        if not p:
            lost.append(b["file"])
            continue
        flt = b.get("filter", "")
        i = lufs(p, flt)
        g = float(X.get("bed_lufs", -32.0)) + float(b.get("gain", 0.0)) - (i if i is not None else float(X.get("bed_lufs", -32.0)))
        n, long, t = probe_dur(p), b["end_s"] - b["start_s"], 0.0
        xf = min(3.0, n / 4)
        while t < long - 0.02:
            more = t + n - xf < long - 0.02
            seg = min(n, long - t)
            fi = min(xf if t else float(b.get("fade_in", 1.0)), seg / 2)
            fo = min(xf if more else float(b.get("fade_out", 1.5)), seg / 2)
            beds.append((["-i", str(p)],
                         f"atrim=0:{seg:.4f},{flt + ',' if flt else ''}afade=t=in:st=0:d={max(fi, 0.005):.3f}:curve=qsin,"
                         f"afade=t=out:st={seg - max(fo, 0.005):.3f}:d={max(fo, 0.005):.3f}:curve=qsin,"
                         f"volume={db(g):.4f},{delay(b['start_s'] + t)}"))
            t += n - xf
    if lost:
        print(f"      no file yet for: {' '.join(dict.fromkeys(lost))}")
    lead, tailt = float(X.get("bed_lead", 1.0)), float(X.get("bed_tail", 1.2))
    for sc in F.scenes:
        src = find_file(F.d_amb / sc["id"], AUD_EXT)
        if not src and sc.get("bed") in F.by_id and kinds[sc["bed"]] in ("final", "draft"):
            src = seg_paths(F, F.by_id[sc["bed"]])[1]
        if not src:
            continue
        st = max(0.0, sc["start"] - lead)
        en = min(total, sc["end"] + tailt)
        n = int(max(1.0, probe_dur(src)) * 48000)
        chain = (f"aloop=loop=-1:size={n},atrim=0:{en - st:.4f},afade=t=in:st=0:d={min(lead, en - st) or 0.05:.3f},"
                 f"afade=t=out:st={max(0.0, en - st - tailt):.3f}:d={tailt:.3f},"
                 f"volume={db(X.get('bed', -10.0)):.4f},{delay(st)}")
        beds.append((["-i", str(src)], chain))
    write_bus(F, beds, F.d_build / "bus_bed.wav", total)

    dia, missing, synced = [], [], 0
    put = [x for sh in F.shots for x in place_lines(F, sh, F.best_render(sh, allow_draft)[0])]
    for ln, p, at in sorted(put, key=lambda x: x[2]):
        sh = ln["shot"]
        if sh.get("dialogue") == "native" and kinds[sh["id"]] == "final":
            continue
        if a.native and ln["who"] in sh["speakers"] and kinds[sh["id"]] in ("final", "draft"):
            continue
        if not p:
            missing.append(ln["id"])
            continue
        synced += p.parent == F.d_synced
        fx = F.via.get(ln.get("via", "onset"), "anull")
        space = F.places.get(str(sh.get("place") or ""), {}).get("room")   # the place's echo, so voices sit in the set
        if space and ln.get("via", "onset") in ("onset", "terminal", "recorded"):
            fx = f"{fx},{space}"
        g = X.get("dialogue", 0.0) + ln.get("gain", 0.0)
        if X.get("dialogue_lufs") is not None:  # every line lands at the same loudness, whatever its route
            i = lufs(p, f"aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,pan=mono|c0=0.5*c0+0.5*c1,{fx}")
            if i is not None:
                g += float(X["dialogue_lufs"]) - i
        chain = (f"pan=mono|c0=0.5*c0+0.5*c1,{fx},volume={db(g):.4f},"
                 f"pan=stereo|c0=c0|c1=c0,{delay(at)}")
        dia.append((["-i", str(p)], chain))
    write_bus(F, dia, F.d_build / "bus_dialogue.wav", total)
    if synced:
        print(f"      {synced} of {len(put)} lines are locked to the actors' lips")
    if missing:
        print(f"      {len(missing)} dialogue lines have no audio yet: {' '.join(missing[:12])}{' ...' if len(missing) > 12 else ''}")

    mus = []
    score = find_file(F.d_music / "score", AUD_EXT)
    xf = float(X.get("cue_crossfade", 3.0))
    if score:
        mus.append((["-i", str(score)], f"atrim=0:{total:.4f},volume={db(X.get('music', -9.0)):.4f}"))
    else:
        for i, c in enumerate(F.cues):
            p = F.d_music / c["file"]
            if not p.exists():
                continue
            last = i + 1 == len(F.cues)
            length = c["end_s"] - c["start_s"] + (0 if last else xf)
            fin = 0.05 if i == 0 else xf
            chain = (f"atrim=0:{length:.4f},apad,atrim=0:{length:.4f},afade=t=in:st=0:d={fin:.3f},"
                     f"afade=t=out:st={length - (2.0 if last else xf):.3f}:d={2.0 if last else xf:.3f},"
                     f"volume={db(X.get('music', -9.0)):.4f},{delay(c['start_s'])}")
            mus.append((["-i", str(p)], chain))
    write_bus(F, mus, F.d_build / "bus_music.wav", total)

    # 4. final mix: music and effects duck under dialogue
    print("[4/5] Mixing")
    fo = float(F.O.get("fade_out", 3.0))
    mix = F.d_build / "mix.wav"
    graph = (
        "[0:a][1:a]amix=inputs=2:normalize=0[fx];"
        "[2:a]asplit=3[k1][k2][dl];"
        "[3:a][k1]sidechaincompress=threshold=0.02:ratio=6:attack=25:release=600:makeup=1[mus];"
        "[fx][k2]sidechaincompress=threshold=0.03:ratio=2.5:attack=20:release=400:makeup=1[fxd];"
        f"[mus][fxd][dl]amix=inputs=3:normalize=0:duration=longest,atrim=0:{total:.4f},"
        f"afade=t=out:st={total - fo:.3f}:d={fo:.3f},"
        + ("aresample=48000[out]" if X.get("master") == "linear" else
           f"loudnorm=I={float(F.O.get('loudness', -16.0))}:TP=-1.5:LRA=11,aresample=48000[out]"))
    ff(["-i", str(F.d_build / "bus_production.wav"), "-i", str(F.d_build / "bus_bed.wav"),
        "-i", str(F.d_build / "bus_dialogue.wav"), "-i", str(F.d_build / "bus_music.wav"),
        "-filter_complex", graph, "-map", "[out]", "-c:a", "pcm_s24le" if X.get("master") != "linear" else "pcm_f32le", str(mix)])
    if X.get("master") == "linear":                     # one gain for the whole film: the silences stay silent
        i = lufs(mix)
        g = float(F.O.get("loudness", -16.0)) - i if i is not None else 0.0
        ff(["-i", str(mix), "-af", f"volume={g:.2f}dB,alimiter=limit=0.84:attack=4:release=80:level=false", "-c:a", "pcm_s24le",
            str(mix.with_name("mix_master.wav"))])
        mix = mix.with_name("mix_master.wav")

    # 5. master
    print("[5/5] Mastering")
    name = a.out or (f"{F.m.get('slug', 'film')}{'_preview' if a.preview else ''}.mp4")
    out = F.dir / name
    crf = "23" if a.preview else str(F.O.get("crf", 16))
    preset = "veryfast" if a.preview else F.O.get("preset", "veryfast")
    ff(["-i", str(pic), "-i", str(mix), "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-crf", crf,
        "-preset", preset, "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "320k", "-t", f"{total:.4f}",
        "-movflags", "+faststart", str(out)])
    stems = F.dir / "stems"
    stems.mkdir(exist_ok=True)
    for b in ("production", "bed", "dialogue", "music"):
        shutil.copy2(F.d_build / f"bus_{b}.wav", stems / f"{b}.wav")
    print(f"\nDone: {out.relative_to(F.repo) if out.is_relative_to(F.repo) else out}  ({fmt(probe_dur(out))})")
    print(f"Separate stems for your editor: {stems.relative_to(F.dir)}/ (production, bed, dialogue, music)")


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description="Film pipeline for h3-t6000")
    ap.add_argument("manifest")
    ap.add_argument("command", choices=["status", "prompts", "plan", "render", "scratch", "tts", "sync", "check", "cues", "voices",
                                        "script", "assemble"])
    ap.add_argument("ids", nargs="*", help="shot ids (s03_2) or scene ids (s03); default all. assemble: a run of scenes or shots")
    ap.add_argument("--draft", action="store_true", help="render: fast 4-step draft into drafts/")
    ap.add_argument("--four-step", action="store_true",
                    help="render: 4-step model at full output quality (1080p) into compare/, to compare with the 8-step render")
    ap.add_argument("--fast", action="store_true",
                    help="render: faster start (5 of 8 steps on a smaller grid) into compare/. check: score those. plan: times with it")
    ap.add_argument("--force", action="store_true", help="render/scratch/tts/sync: redo existing files (render keeps the old take)")
    ap.add_argument("--seed", type=int, help="render: another seed for this run, to get a different take")
    ap.add_argument("--hours", type=float, default=8.0, help="plan: length of a batch")
    ap.add_argument("--dry-run", action="store_true", help="render: show what would run")
    ap.add_argument("--refs", action="store_true", help="render/prompts: use the character cards and places in cards/ (or set refs = true under [render])")
    ap.add_argument("--no-refs", action="store_true", help="render: ignore them")
    ap.add_argument("--preview", action="store_true", help="assemble: quick 960x540 cut")
    ap.add_argument("--no-drafts", action="store_true", help="assemble: ignore draft renders")
    ap.add_argument("--size", help="assemble: output size, e.g. 1280x720")
    ap.add_argument("--labels", action="store_true", help="assemble: print each shot's name in the corner, for notes")
    ap.add_argument("--out", help="assemble: output file name")
    ap.add_argument("--native", action="store_true", help="assemble: keep the model's own voices on on-camera lines (sync check)")
    a = ap.parse_args()
    F = Film(a.manifest)
    F.labels = a.labels
    {"status": cmd_status, "prompts": cmd_prompts, "plan": cmd_plan, "render": cmd_render, "scratch": cmd_scratch, "tts": cmd_tts,
     "sync": cmd_sync, "check": cmd_check, "cues": cmd_cues, "voices": cmd_voices, "script": cmd_script,
     "assemble": cmd_assemble}[a.command](F, a)


if __name__ == "__main__":
    main()
