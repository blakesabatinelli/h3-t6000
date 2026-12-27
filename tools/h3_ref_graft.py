# managed-by: claude
"""
h3_ref_graft.py - give an existing .h3m1 model reference images, without downloading a second model.

MiniMax ships two H3 checkpoints. FL2VA (what this engine runs) takes a first and last frame; Ref2VA takes up to nine
reference pictures. They share nearly every weight. What differs is the per-block modulation projection (`adaln_proj`),
and people who run H3 in ComfyUI get one model that does both by taking those tables from Ref2VA for blocks 25-49 and
everything else from FL2VA. This engine stores the tables collapsed to rank 16, about 2 MB a block, so here the whole
transplant is a small file next to the model:

    models/minimax_h3_dit_w8_8step.h3m1       untouched
    models/minimax_h3_dit_w8_8step.ref.h3rg   written by this script, used with  h3_t6000 --graft

Recipe, per block:   tables = this model's own + strength x (Ref2VA - FL2VA)
The difference is added to the model's own tables, so the 8-step speed-up already merged into them is kept.

Where the numbers come from:
  --source pruned     (default) Comfy-Org's "pruned" builds store the projections against a small table of the time
                      curve. Only those tensors are read, with HTTP range requests: under 1 GB, not two 40 GB files.
  --source official   MiniMaxAI/MiniMax-H3 itself, range-read and projected on the fly. About 1 GB per block.

Self-check: the FL2VA tables are converted the same way and compared with what the .h3m1 already holds. If they do not
agree, the format is not what this script thinks it is, and nothing is written.

    uv run --with numpy tools/h3_ref_graft.py
    uv run --with numpy tools/h3_ref_graft.py --strength 0.8 --out models/test.h3rg
"""
from __future__ import annotations

import argparse
import json
import os
import re
import ssl
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pack_h3m1 import (H3_ADALN_OUT, H3_HIDDEN, H3_TIME_DIM, H3M1_MAGIC,  # noqa: E402
                       compute_block_layout, compute_globals_layout)

HOST = os.environ.get("H3_HF_HOST", "https://huggingface.co")
PRUNED = {"fl2va": ("Comfy-Org/MiniMax-H3", "diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors"),
          "ref2va": ("Comfy-Org/MiniMax-H3", "diffusion_models/minimax_h3_ref2va_pruned_bf16.safetensors")}
OFFICIAL = {"fl2va": ("MiniMaxAI/MiniMax-H3", "transformer"), "ref2va": ("MiniMaxAI/MiniMax-H3", "transformer_ref")}
H3RG_MAGIC = 0x47523348
STEPS_T = 1.0 - np.array([12.0 * u / (1.0 + 11.0 * u) for u in np.linspace(1.0, 0.125, 8)])  # the 8-step film schedule


# ------------------------------------------------------------------ range reads
class _KeepRange(urllib.request.HTTPRedirectHandler):
    """Follow the hop to the file store with the Range header, and without the Hugging Face login."""
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = urllib.request.Request(newurl, headers={"Range": req.get_header("Range"), "User-Agent": "h3-t6000"})
        if urllib.parse.urlsplit(newurl).netloc == urllib.parse.urlsplit(req.full_url).netloc and req.get_header("Authorization"):
            new.add_header("Authorization", req.get_header("Authorization"))
        return new


def tls() -> ssl.SSLContext:
    """The system's certificates, or certifi's when this Python has none of its own."""
    c = ssl.create_default_context()
    if not c.cert_store_stats()["x509_ca"]:
        try:
            import certifi
            c = ssl.create_default_context(cafile=certifi.where())
        except ImportError:
            pass
    return c


class Remote:
    """One safetensors file on Hugging Face, read tensor by tensor."""
    opener = urllib.request.build_opener(_KeepRange, urllib.request.HTTPSHandler(context=tls()))
    got = 0

    def __init__(self, repo: str, path: str, token: str | None):
        self.url = f"{HOST}/{repo}/resolve/main/{urllib.parse.quote(path)}"
        self.token = token
        n = struct.unpack("<Q", self.read(0, 8))[0]
        if not 2 <= n <= 200_000_000:
            raise SystemExit(f"{self.url} does not look like a safetensors file")
        self.hdr = json.loads(self.read(8, 8 + n))
        self.meta = self.hdr.pop("__metadata__", {})
        self.start = 8 + n

    def read(self, a: int, b: int) -> bytes:
        for attempt in range(8):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={a}-{b - 1}", "User-Agent": "h3-t6000"})
                if self.token:
                    req.add_header("Authorization", f"Bearer {self.token}")
                with self.opener.open(req, timeout=60) as r:
                    if r.status != 206:
                        raise SystemExit(f"{self.url}: the server ignored the range request (status {r.status})")
                    data = r.read()
                if len(data) == b - a:
                    Remote.got += len(data)
                    return data
                err = f"got {len(data)} of {b - a} bytes"
            except urllib.error.HTTPError as e:
                if e.code in (401, 403, 404):
                    raise SystemExit(f"{self.url}: HTTP {e.code}. " + ("The file is not there." if e.code == 404 else
                                     "Open the model page in a browser, accept its terms, then run `hf auth login`."))
                err = f"HTTP {e.code}"
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
                err = str(e)
            print(f"  retry {attempt + 1}: {err}", flush=True)
            time.sleep(min(30, 2 ** attempt))
        raise SystemExit(f"{self.url}: gave up after 8 tries")

    @staticmethod
    def to_f32(raw: bytes, dtype: str) -> np.ndarray:
        if dtype == "BF16":
            return (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
        if dtype == "F16":
            return np.frombuffer(raw, np.float16).astype(np.float32)
        if dtype == "F32":
            return np.frombuffer(raw, np.float32)
        raise SystemExit(f"unexpected number format {dtype}")

    def get(self, key: str) -> np.ndarray:
        i = self.hdr[key]; a, b = i["data_offsets"]
        return self.to_f32(self.read(self.start + a, self.start + b), i["dtype"]).reshape(i["shape"])

    def project(self, key: str, vr_t: np.ndarray, rows_at_once: int = 12096) -> np.ndarray:
        """tensor @ vr_t for a tall matrix, a slice of rows at a time so a 520 MB tensor never sits in memory."""
        i = self.hdr[key]; a, b = i["data_offsets"]; n, d = i["shape"]; bpr = (b - a) // n
        out = np.empty((n, vr_t.shape[1]), np.float32)
        for r in range(0, n, rows_at_once):
            e = min(n, r + rows_at_once)
            raw = self.read(self.start + a + r * bpr, self.start + a + e * bpr)
            out[r:e] = self.to_f32(raw, i["dtype"]).reshape(e - r, d) @ vr_t
        return out


def hf_token() -> str | None:
    """The login `hf auth login` already saved on this Mac, if there is one. Sent to huggingface.co only."""
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    p = os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "token")
    return open(p).read().strip() or None if os.path.exists(p) else None


# ------------------------------------------------------------------ the model on disk
def fnv1a(data: bytes) -> int:
    h = 1469598103934665603
    for c in data:
        h = ((h ^ c) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


class Model:
    def __init__(self, path: str):
        self.path = path
        self.f = open(path, "rb")
        h = struct.unpack("<14I6Q", self.f.read(104))
        if h[0] != H3M1_MAGIC:
            raise SystemExit(f"{path} is not an .h3m1 model")
        self.layers, self.rank, self.quant = h[2], h[9], h[10]
        self.off_globals, _, _, self.off_blocks, self.stride, _ = h[14:]
        self.G, _ = compute_globals_layout(self.rank)
        self.L, stride = compute_block_layout(self.rank, self.quant)
        if stride != self.stride:
            raise SystemExit(f"{path}: block size {self.stride}, expected {stride}")
        g = lambda k, *s: np.frombuffer(self.at(self.off_globals + self.G[k], int(np.prod(s)) * 4), np.float32).reshape(s)
        self.w1, self.b1 = g("te_w1", H3_HIDDEN, 256), g("te_b1", H3_HIDDEN)
        self.w2, self.b2 = g("te_w2", H3_TIME_DIM, H3_HIDDEN), g("te_b2", H3_TIME_DIM)
        self.vr = g("adaln_vr", self.rank, H3_TIME_DIM)

    def at(self, off: int, n: int) -> bytes:
        self.f.seek(off)
        return self.f.read(n)

    def curve(self, t: np.ndarray) -> np.ndarray:
        """Coordinates of the time embedding on this model's basis, one row per t (what the engine feeds the tables)."""
        fr = np.exp(-np.log(10000.0) * np.arange(128) / 128)
        a = np.asarray(t, np.float64)[:, None] * fr[None]
        h = np.concatenate([np.cos(a), np.sin(a)], 1).astype(np.float32) @ self.w1.T + self.b1
        h = h / (1.0 + np.exp(-h))
        h = h @ self.w2.T + self.b2
        h = h / (1.0 + np.exp(-h))
        return (h @ self.vr.T).astype(np.float64)

    def tables(self, l: int) -> tuple[np.ndarray, np.ndarray]:
        o = self.off_blocks + l * self.stride
        q = np.frombuffer(self.at(o + self.L["adaln_q8"], H3_ADALN_OUT * self.rank), np.int8).reshape(H3_ADALN_OUT, self.rank)
        s = np.frombuffer(self.at(o + self.L["adaln_scale"], H3_ADALN_OUT * 2), np.float16)
        b = np.frombuffer(self.at(o + self.L["adaln_bias"], H3_ADALN_OUT * 2), np.float16)
        return q.astype(np.float32) * s.astype(np.float32)[:, None], b.astype(np.float32)


# ------------------------------------------------------------------ the two checkpoints, on the model's basis
class Pruned:
    def __init__(self, which: str, model: Model, token, cache: str):
        self.which, self.cache = which, cache
        self.r = Remote(*PRUNED[which], token)
        pat = re.compile(r"(?:^|\.)blocks\.(\d+)\.adaln_proj\.linear\.(weight|bias)$")
        self.keys = {}
        for k in self.r.hdr:
            m = pat.search(k)
            if m and "refiner" not in k:
                self.keys[int(m.group(1)), m.group(2)] = k
        tab = [k for k in self.r.hdr if k.endswith("adaln_t_table")]
        if len(tab) != 1 or (0, "weight") not in self.keys:
            raise SystemExit(f"{PRUNED[which][1]} has no curve tables. Use --source official.")
        table = self.r.get(tab[0]).astype(np.float64)                  # [grid, d]: the time curve this file projects from
        w = self.r.hdr[self.keys[0, "weight"]]["shape"]
        if table.ndim != 2 or w != [H3_ADALN_OUT, table.shape[1]]:
            raise SystemExit(f"{PRUNED[which][1]}: unexpected shapes, table {table.shape}, block 0 {w}. Use --source official.")
        # table(t) = curve(t) @ M + c, both sides known on the file's own grid, so M and c are a least squares fit. The
        # curve can nearly make a constant by itself, so the split between M and c is not unique: take the smallest one,
        # and only ever compare whole modulations (M and c together), never the parts.
        c = model.curve(np.linspace(0.0, 1.0, table.shape[0]))
        A = np.concatenate([c, np.full((len(c), 1), np.abs(c).max())], 1)
        sol = np.linalg.lstsq(A, table, rcond=1e-9)[0]
        sol[-1] *= np.abs(c).max(); A[:, -1] = 1.0
        self.M, self.c = sol[:-1], sol[-1]
        self.fit = float(np.linalg.norm(A @ sol - table) / np.linalg.norm(table - table.mean(0)))

    def tables(self, l: int):
        p = os.path.join(self.cache, f"{self.which}_{l:02d}.npz")
        if os.path.exists(p):
            z = np.load(p); W, b = z["w"], z["b"]
        else:
            W, b = self.r.get(self.keys[l, "weight"]), self.r.get(self.keys[l, "bias"])
            np.savez(p + ".tmp.npz", w=W, b=b); os.replace(p + ".tmp.npz", p)
        return (W.astype(np.float64) @ self.M.T).astype(np.float32), (b + W @ self.c).astype(np.float32)


class Official:
    fit = 0.0

    def __init__(self, which: str, model: Model, token, cache: str):
        repo, sub = OFFICIAL[which]
        self.repo, self.sub, self.token, self.which, self.cache = repo, sub, token, which, cache
        req = urllib.request.Request(f"{HOST}/{repo}/resolve/main/{sub}/diffusion_pytorch_model.safetensors.index.json",
                                     headers={"User-Agent": "h3-t6000", **({"Authorization": f"Bearer {token}"} if token else {})})
        with urllib.request.urlopen(req, timeout=60, context=tls()) as r:
            self.map = json.loads(r.read())["weight_map"]
        self.files, self.vr_t = {}, model.vr.T.astype(np.float32)

    def tables(self, l: int):
        p = os.path.join(self.cache, f"official_{self.which}_{l:02d}.npz")
        if os.path.exists(p):
            z = np.load(p); return z["w"], z["b"]
        k = f"transformer_blocks.{l}.adaln_proj.linear."
        def f(key):
            s = self.map[key]
            if s not in self.files:
                self.files[s] = Remote(self.repo, f"{self.sub}/{s}", self.token)
            return self.files[s]
        W, b = f(k + "weight").project(k + "weight", self.vr_t), f(k + "bias").get(k + "bias")
        np.savez(p + ".tmp.npz", w=W, b=b); os.replace(p + ".tmp.npz", p)
        return W, b


def quantize(B: np.ndarray, b: np.ndarray) -> bytes:
    """Same rule as pack_h3m1.py, so a graft of nothing gives the tables back."""
    amax = np.abs(B).max(1)
    sc = np.where(amax > 1e-12, amax / 127.0, 1.0).astype(np.float16)
    q = np.clip(np.rint(B / np.maximum(sc.astype(np.float32), 1e-12)[:, None]), -127, 127).astype(np.int8)
    return q.tobytes() + sc.tobytes() + b.astype(np.float16).tobytes()


def main():
    ap = argparse.ArgumentParser(description="Add MiniMax-H3 Ref2VA reference ability to an .h3m1 model")
    ap.add_argument("--dit", default="models/minimax_h3_dit_w8_8step.h3m1")
    ap.add_argument("--out", default=None, help="default: <model>.ref.h3rg next to the model")
    ap.add_argument("--source", choices=["pruned", "official"], default="pruned")
    ap.add_argument("--blocks", default=None, help="a-b (default 0-49 from pruned, 25-49 from official)")
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--cache", default="models/_ref_tables")
    a = ap.parse_args()

    m = Model(a.dit)
    lo, hi = (int(x) for x in (a.blocks or ("0-49" if a.source == "pruned" else "25-49")).split("-"))
    if not 0 <= lo <= hi < m.layers:
        raise SystemExit(f"--blocks {lo}-{hi} is outside 0-{m.layers - 1}")
    out = a.out or os.path.splitext(a.dit)[0] + ".ref.h3rg"
    os.makedirs(a.cache, exist_ok=True)
    tok = hf_token()
    print(f"model   {a.dit} (rank {m.rank}, {'W8' if m.quant == 2 else 'W4'})\nsource  {a.source}, blocks {lo}-{hi}, strength {a.strength:g}", flush=True)
    Src = Pruned if a.source == "pruned" else Official
    fl, rf = Src("fl2va", m, tok, a.cache), Src("ref2va", m, tok, a.cache)
    if a.source == "pruned":
        print(f"time curve fit: FL2VA {fl.fit:.1e}, Ref2VA {rf.fit:.1e} (relative error)", flush=True)
        if max(fl.fit, rf.fit) > 1e-2:
            raise SystemExit("STOP: the pruned files use a different time curve. Nothing written. Use --source official.")

    C = m.curve(np.append(STEPS_T, 0.999)).astype(np.float32)     # the 8 noise levels of a film shot + the reference rows
    mod = lambda B, b: B @ C.T + b[:, None]                       # what the engine multiplies and adds, per noise level
    cen = lambda F: F - F.mean(1, keepdims=True)                  # only how it changes from step to step
    cos = lambda x, y: float(np.vdot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-30))
    body, rows, n = [], [], H3_ADALN_OUT // 3
    print("\n      self-check: FL2VA here vs this model |  Ref2VA vs FL2VA, how different  | after INT8")
    print(f"{'block':>5} {'match':>10} {'match over time':>17}        | {'video':>8} {'text':>8} {'audio':>8}       | {'error':>8}")
    for l in range(lo, hi + 1):
        (B0, b0), (Bf, bf), (Br, br) = m.tables(l), fl.tables(l), rf.tables(l)
        F0, Ff, Fr = mod(B0, b0), mod(Bf, bf), mod(Br, br)
        # FL2VA converted here against what this model was packed with. They differ by the 8-step merge only, so a wrong
        # row order, a wrong time direction or the wrong file all show up as a low number.
        c1, c2 = cos(Ff, F0), cos(cen(Ff), cen(F0))
        if c1 < 0.95 or c2 < 0.70:
            raise SystemExit(f"STOP: block {l}: FL2VA from '{a.source}' does not match {a.dit} (match {c1:.3f}, over time {c2:.3f}). "
                             "Nothing written.")
        rel = [float(np.linalg.norm((Fr - Ff)[k * n:(k + 1) * n]) / np.linalg.norm(Ff[k * n:(k + 1) * n])) for k in range(3)]
        rows.append(rel)
        raw = quantize(B0 + a.strength * (Br - Bf), b0 + a.strength * (br - bf))
        q = np.frombuffer(raw, np.int8, n * 3 * m.rank).reshape(-1, m.rank).astype(np.float32)
        sc, bb = np.frombuffer(raw, np.float16, n * 6, n * 3 * m.rank).astype(np.float32).reshape(2, -1)
        want = F0 + a.strength * (Fr - Ff)
        err = float(np.linalg.norm(mod(q * sc[:, None], bb) - want) / np.linalg.norm(want))
        if not np.isfinite(err) or err > 0.03:
            raise SystemExit(f"STOP: block {l}: the INT8 tables miss their target by {100 * err:.1f}%. Nothing written.")
        print(f"{l:>5} {c1:>10.4f} {c2:>17.4f}        | {100 * rel[0]:>7.1f}% {100 * rel[1]:>7.1f}% {100 * rel[2]:>7.1f}%       | {100 * err:>7.2f}%", flush=True)
        body.append(raw)

    first_scale = m.at(m.off_blocks + lo * m.stride + m.L["adaln_scale"], H3_ADALN_OUT * 2)
    label = f"Ref2VA x{a.strength:g} on {os.path.basename(a.dit)}".encode()[:63]
    hdr = struct.pack("<8I2Q64s16x", H3RG_MAGIC, 1, m.rank, H3_ADALN_OUT, lo, hi - lo + 1, 0, 0,
                      fnv1a(m.vr.tobytes()), fnv1a(first_scale), label)
    assert len(hdr) == 128
    with open(out + ".tmp", "wb") as f:
        f.write(hdr)
        for b in body:
            f.write(b)
    os.replace(out + ".tmp", out)
    v = np.array(rows)
    print(f"\nSelf-check passed on {len(rows)} blocks. Downloaded {Remote.got / 1e6:.0f} MB this run.")
    print(f"Wrote {out} ({os.path.getsize(out) / 1e6:.0f} MB). {a.dit} was not changed.")
    if lo == 0 and hi >= 25:
        print(f"Difference on video rows: blocks 0-24 average {100 * v[:25, 0].mean():.1f}%, blocks 25-{hi} average {100 * v[25:, 0].mean():.1f}%.")


if __name__ == "__main__":
    main()
