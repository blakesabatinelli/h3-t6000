#!/usr/bin/env python3
"""
spectrum_probe.py - can a block's linear layers be run on fewer token rows?

Question it answers: a linear layer Y = X W commutes with any orthogonal transform T applied across the
token axis, T (X W) = (T X) W. If T X has only a few rows that matter, the GEMM can be run on those rows
alone. This tool measures, on the hidden states the engine actually produced (tools/parity dump format),
how many rows that is for each of the four linear groups of a block:

    qkv      input = AdaLN(norm1(h))            -> to_q, to_k, to_v
    to_out   input = attention output           -> to_out
    gate/up  input = AdaLN(norm2(h + attn))     -> ff_gate, ff_up
    ff_down  input = up * silu(gate)            -> ff_down

Two bases are measured:

    DCT   3D DCT over the video token grid (audio and text rows are always kept). Rows are ranked by the
          energy of the INPUT; the reported error is the exact relative L2 error of the linear's OUTPUT
          (by Parseval on the transformed reference output). A fixed low-pass ("zonal") ranking and the
          half-band box that a 2x2 spatial pyramid keeps are reported next to it.
    SVD   The best any token-axis basis can do: truncate the input to rank r. Exact output error for qkv
          and gate/up; for to_out and ff_down the rank is read off the input's energy (marked ~).

Errors are measured on the token-varying part: the mean row (the DC term) is always kept and is left out
of both numerator and denominator, so a large common-mode component cannot make truncation look free.

It also reports how concentrated exact attention is: the share of attention mass that the best 6 / 12 / 25 / 50%
of 64-row key cubes hold, per head and per video query cube (the granularity the engine's sparse attention uses).

A verification pass then reruns the block with every linear input DCT-truncated to a per-linear tolerance
and reports how far the block update (h_out - h_in) moved. That is the number to hold against the engine's
existing error budget (4-bit weights are about 20.5 dB, i.e. roughly 9% per matrix).

Usage (after tools/parity/parity_real_block.py dump):
    uv run --with numpy tools/parity/spectrum_probe.py models/_parity/spectrum/step0/tri [more run dirs]
           [--dit models/minimax_h3_dit.h3m1] [--report out.txt] [--json out.json]

Only numpy is needed. Nothing is written except the report files.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import parity_real_block as PR  # noqa: E402  (dump loader, container reader, layout constants)

P = PR.P
EPS = PR.NORM_EPS
TOLS = (0.10, 0.03, 0.01)
GROUPS = (  # name, weight names (inputs are produced by run_block in this order)
    ("qkv", ("to_q", "to_k", "to_v")),
    ("to_out", ("to_out",)),
    ("gate/up", ("ff_gate", "ff_up")),
    ("ff_down", ("ff_down",)),
)
EXACT_SVD = ("qkv", "gate/up")  # groups whose SVD output-error curve is computed exactly

_out_files: list = []


def say(msg: str = "") -> None:
    print(msg, flush=True)
    for f in _out_files:
        f.write(msg + "\n")
        f.flush()


def flop_shares() -> dict:
    H, A, F = P.H3_HIDDEN, P.H3_ATTN_DIM, P.H3_FFN_DIM
    raw = {"qkv": 3 * H * A, "to_out": A * H, "gate/up": 2 * H * F, "ff_down": F * H}
    tot = float(sum(raw.values()))
    return {k: v / tot for k, v in raw.items()}


# ======================================================================================
# Video token grid: positions decoded from the engine's own rotary table, and the 3D DCT
# ======================================================================================
def dct_matrix(n: int) -> np.ndarray:
    """Orthonormal DCT-II, rows are frequencies."""
    k = np.arange(n, dtype=np.float64)[:, None]
    i = np.arange(n, dtype=np.float64)[None, :]
    D = np.cos(np.pi * (i + 0.5) * k / n) * math.sqrt(2.0 / n)
    D[0] *= math.sqrt(0.5)
    return D.astype(np.float32)


def _apply_axis(D: np.ndarray, A: np.ndarray, axis: int) -> np.ndarray:
    A = np.moveaxis(A, axis, 0)
    shp = A.shape
    out = (D @ np.ascontiguousarray(A).reshape(shp[0], -1)).reshape(shp)
    return np.moveaxis(out, 0, axis)


class Grid:
    """Maps packed video rows (Morton order in the engine) to the (t, h, w) raster and back."""

    def __init__(self, meta: dict, tags: np.ndarray, cos: np.ndarray, sin: np.ndarray):
        rows = np.flatnonzero(tags == 0)
        nv = int(meta["num_video"])
        if rows.size != nv:
            raise SystemExit(f"tags say {rows.size} video rows, meta says {nv}")
        f = 11  # rotary frequency 10000^(-11/16): unambiguous for positions in (-1760, 1760); width positions can be negative
        inv = 1.0 / (PR.ROPE_THETA ** (2.0 * f / (2.0 * PR.ROPE_FREQ_DIM)))
        labels, dims = [], []
        for ax in range(3):
            c = cos[rows, ax * 16 + f].astype(np.float64)
            s = sin[rows, ax * 16 + f].astype(np.float64)
            pos = np.arctan2(s, c) / inv
            order = np.argsort(pos, kind="stable")
            grp = np.concatenate([[0], np.cumsum(np.diff(pos[order]) > 0.25)])  # grid points are >= ~1 apart
            lab = np.empty(nv, dtype=np.int64)
            lab[order] = grp
            labels.append(lab)
            dims.append(int(grp[-1]) + 1)
        T, Hh, Ww = dims
        raster = (labels[0] * Hh + labels[1]) * Ww + labels[2]
        if T * Hh * Ww != nv or np.unique(raster).size != nv:
            raise SystemExit(f"could not recover the video grid from the rotary table (got {T}x{Hh}x{Ww} for {nv} rows)")
        self.dims = (T, Hh, Ww)
        self.nv = nv
        self.src = rows[np.argsort(raster, kind="stable")]  # raster position -> packed row
        self.D = [dct_matrix(n) for n in self.dims]
        t, h, w = np.meshgrid(np.arange(T), np.arange(Hh), np.arange(Ww), indexing="ij")
        rad = np.sqrt((t / T) ** 2 + (h / Hh) ** 2 + (w / Ww) ** 2).reshape(-1)
        self.zonal_order = np.argsort(rad, kind="stable")  # fixed low-pass ranking, DC first
        self.box_mask = ((h < (Hh + 1) // 2) & (w < (Ww + 1) // 2)).reshape(-1)  # what a 2x2 spatial pyramid keeps

    def spectrum(self, X: np.ndarray) -> np.ndarray:
        """[S, C] -> DCT coefficients [T*H*W, C] of the video rows (raster-frequency order)."""
        G = X[self.src].reshape(*self.dims, X.shape[1])
        for ax in range(3):
            G = _apply_axis(self.D[ax], G, ax)
        return np.ascontiguousarray(G).reshape(self.nv, X.shape[1])

    def row_energy(self, X: np.ndarray) -> np.ndarray:
        Sx = self.spectrum(X)
        e = np.empty(self.nv, dtype=np.float64)
        for a in range(0, self.nv, 1024):
            blk = Sx[a:a + 1024].astype(np.float64)
            e[a:a + 1024] = np.einsum("ij,ij->i", blk, blk)
        return e

    def truncate(self, X: np.ndarray, keep: np.ndarray) -> np.ndarray:
        """Copy of X whose video rows keep only the DCT rows flagged in `keep` [T*H*W] bool."""
        Sx = self.spectrum(X)
        Sx[~keep] = 0.0
        G = Sx.reshape(*self.dims, X.shape[1])
        for ax in range(3):
            G = _apply_axis(self.D[ax].T, G, ax)
        out = X.copy()
        out[self.src] = np.ascontiguousarray(G).reshape(self.nv, X.shape[1])
        return out


# ======================================================================================
# Block math in numpy float32 (mirrors parity_real_block.block_forward line by line)
# ======================================================================================
def _rms(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    ms = np.einsum("...i,...i->...", x, x, dtype=np.float64)[..., None] / x.shape[-1]
    return (x * (1.0 / np.sqrt(ms + EPS)).astype(np.float32)) * w


def _rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    rot = cos.shape[-1]
    half = rot // 2
    xr = x[..., :rot]
    swapped = np.concatenate((-xr[..., half:], xr[..., :half]), axis=-1)
    out = x.copy()
    out[..., :rot] = xr * cos[:, None, :] + swapped * sin[:, None, :]
    return out


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


CUBE = 64  # the engine's sparse attention works on blocks of 64 consecutive packed rows


def _attention(q: np.ndarray, k: np.ndarray, v: np.ndarray, threads: int, cube_mass: np.ndarray | None = None) -> np.ndarray:
    """
    q, k, v: [S, heads, hd] float32. Exact dense softmax attention, one head per worker thread.
    cube_mass [heads, n_cubes, n_cubes] float64, if given, receives the attention mass summed per (query cube, key cube).
    """
    S, heads, hd = q.shape
    starts = np.arange(0, S, CUBE)
    scale = np.float32(1.0 / math.sqrt(hd))
    out = np.empty((S, heads, hd), dtype=np.float32)
    chunk = max(16, min(S, int(2.5e7 // max(1, S))))  # ~100 MB of scores per worker

    def one(h: int) -> None:
        qh = np.ascontiguousarray(q[:, h])
        kt = np.ascontiguousarray(k[:, h].T)
        vh = np.ascontiguousarray(v[:, h])
        for s in range(0, S, chunk):
            sc = (qh[s:s + chunk] @ kt) * scale
            sc -= sc.max(axis=1, keepdims=True)
            np.exp(sc, out=sc)
            sc /= sc.sum(axis=1, keepdims=True, dtype=np.float64).astype(np.float32)
            out[s:s + chunk, h] = sc @ vh
            if cube_mass is not None:
                per_key_cube = np.add.reduceat(sc, starts, axis=1, dtype=np.float64)
                np.add.at(cube_mass[h], np.arange(s, s + sc.shape[0]) // CUBE, per_key_cube)

    with ThreadPoolExecutor(max_workers=max(1, threads)) as ex:
        list(ex.map(one, range(heads)))
    return out.reshape(S, heads * hd)


def run_block(d: dict, W: dict, grid: Grid, threads: int, masks: dict | None = None, an: "Analyzer | None" = None) -> np.ndarray:
    """
    Recompute one block from its dumped input. `masks` (group -> bool [T*H*W]) truncates each linear's input in
    the DCT basis before its GEMMs. `an` receives every linear input and output of the untruncated run.
    """
    h = d["h_in"]
    S = h.shape[0]
    heads, hd = P.H3_HEADS, P.H3_HEAD_DIM
    idx = d["tags"].astype(np.int64)
    mod = d["mod"]
    shift1, scale1, gate1, shift2, scale2, gate2 = (mod[i][idx] for i in range(6))

    def linears(group: str, x: np.ndarray, names: tuple) -> list:
        if masks is not None and group in masks:
            x = grid.truncate(x, masks[group])
        if an is not None:
            an.begin(group, x)
        ys = []
        for name in names:
            y = x @ W[name]
            if an is not None:
                an.output(group, name, W[name], y)
            ys.append(y)
        if an is not None:
            an.end(group)
        return ys

    x1 = _rms(h, W["norm1"]) * (1.0 + scale1) + shift1
    yq, yk, yv = linears("qkv", x1, ("to_q", "to_k", "to_v"))
    del x1
    q = _rope(_rms(yq.reshape(S, heads, hd), W["norm_q"]), d["cos"], d["sin"])
    k = _rope(_rms(yk.reshape(S, heads, hd), W["norm_k"]), d["cos"], d["sin"])
    del yq, yk
    cube_mass = None
    if an is not None:
        n_cubes = (S + CUBE - 1) // CUBE
        cube_mass = np.zeros((heads, n_cubes, n_cubes), dtype=np.float64)
    o = _attention(q, k, yv.reshape(S, heads, hd), threads, cube_mass)
    if an is not None:
        an.attention(cube_mass, int(np.flatnonzero(d["tags"] == 0).size))
    del q, k, yv
    (yo,) = linears("to_out", o, ("to_out",))
    del o
    hm = h + gate1 * yo
    del yo
    x2 = _rms(hm, W["norm2"]) * (1.0 + scale2) + shift2
    gate, up = linears("gate/up", x2, ("ff_gate", "ff_up"))
    del x2
    g = up * _silu(gate)
    del up, gate
    (yd,) = linears("ff_down", g, ("ff_down",))
    del g
    return hm + gate2 * yd


# ======================================================================================
# Per-group measurement
# ======================================================================================
def _need(err: np.ndarray, tol: float) -> int:
    """err[i] = relative error when i components are kept (non-increasing). Smallest i with err <= tol."""
    hit = np.flatnonzero(err <= tol)
    return int(hit[0]) if hit.size else int(err.size - 1)


def _tail_err(contrib_in_keep_order: np.ndarray) -> np.ndarray:
    """Relative error after keeping the first i components, i = 0..n, from their squared contributions."""
    tot = float(contrib_in_keep_order.sum())
    tail = tot - np.concatenate([[0.0], np.cumsum(contrib_in_keep_order)])
    return np.sqrt(np.clip(tail, 0.0, None) / max(tot, 1e-300))


def _gram(X: np.ndarray, feature_side: bool) -> np.ndarray:
    """X^T X (feature side) or X X^T (token side) in float64, accumulated in blocks to bound memory."""
    if feature_side:
        G = np.zeros((X.shape[1], X.shape[1]), dtype=np.float64)
        for a in range(0, X.shape[0], 2048):
            blk = X[a:a + 2048].astype(np.float64)
            G += blk.T @ blk
        return G
    G = np.zeros((X.shape[0], X.shape[0]), dtype=np.float64)
    for a in range(0, X.shape[1], 2048):
        blk = X[:, a:a + 2048].astype(np.float64)
        G += blk @ blk.T
    return G


class Analyzer:
    def __init__(self, grid: Grid, n_valid: int, do_svd: bool):
        self.grid, self.S, self.do_svd = grid, n_valid, do_svd
        self.res: dict = {}
        self.attn: dict = {}
        self._cur: dict = {}

    def begin(self, group: str, X: np.ndarray) -> None:
        t0 = time.time()
        cur = {"K": int(X.shape[1]), "e_in": self.grid.row_energy(X), "e_out": np.zeros(self.grid.nv)}
        if self.do_svd:
            Xc = X - X.mean(axis=0, dtype=np.float64).astype(np.float32)
            K = X.shape[1]
            exact = group in EXACT_SVD
            G = _gram(Xc, exact or K <= X.shape[0])
            del Xc
            if exact:
                lam, V = np.linalg.eigh(G)
                cur["V"] = np.ascontiguousarray(V[:, ::-1]).astype(np.float32)
                cur["c"] = np.zeros(K, dtype=np.float64)
                del V
            else:
                lam = np.linalg.eigvalsh(G)
            del G
            cur["lam"] = np.clip(lam[::-1], 0.0, None)
        cur["t"] = time.time() - t0
        self._cur = cur

    def attention(self, cube_mass: np.ndarray, num_video: int) -> None:
        """How concentrated is exact attention? Mass kept by the best key cubes of each (head, video query cube)."""
        n_q = num_video // CUBE                      # query cubes that hold video rows only
        n_k = cube_mass.shape[2]
        if n_q < 1 or n_k < 4:
            return
        A = cube_mass[:, :n_q, :] / float(CUBE)      # every row sums to 1
        srt = np.sort(A, axis=2)[:, :, ::-1].cumsum(axis=2)
        res = {"key_cubes": int(n_k), "video_query_cubes": int(n_q), "kept": {}, "kept_worst_decile": {}}
        for frac in (1 / 16, 1 / 8, 1 / 4, 1 / 2):
            kk = max(1, int(round(frac * n_k)))
            cov = srt[:, :, kk - 1]
            res["kept"][f"{frac:g}"] = float(cov.mean())
            res["kept_worst_decile"][f"{frac:g}"] = float(np.quantile(cov, 0.10))
        res["mass_on_non_video_keys"] = float(A[:, :, (num_video + CUBE - 1) // CUBE:].sum(axis=2).mean())
        self.attn = res

    def output(self, group: str, name: str, Wm: np.ndarray, Y: np.ndarray) -> None:
        t0 = time.time()
        cur = self._cur
        cur["e_out"] += self.grid.row_energy(Y)
        if "V" in cur:
            M = cur["V"].T @ Wm
            cur["c"] += cur["lam"] * np.einsum("ij,ij->i", M, M, dtype=np.float64)
        cur["t"] += time.time() - t0

    def end(self, group: str) -> None:
        cur, g = self._cur, self.grid
        nv, S, K = g.nv, self.S, cur["K"]
        n_other = S - nv
        e_in, e_out = cur["e_in"], cur["e_out"]
        r: dict = {"K": K, "seconds": round(cur["t"], 1)}
        r["dc_share_out"] = float(e_out[0] / max(e_out.sum(), 1e-300))

        # DCT, rows ranked by input energy (DC first, always kept; error is on the remaining rows of the OUTPUT)
        ac = np.arange(1, nv)
        oracle = ac[np.argsort(-e_in[1:], kind="stable")]
        err_o = _tail_err(e_out[oracle])
        zonal = g.zonal_order[g.zonal_order != 0]
        err_z = _tail_err(e_out[zonal])
        r["dct_rows"] = {f"{t:g}": 1 + _need(err_o, t) for t in TOLS}
        r["dct_rows_zonal"] = {f"{t:g}": 1 + _need(err_z, t) for t in TOLS}
        r["dct_cost"] = {k: (v + n_other) / S for k, v in r["dct_rows"].items()}
        r["dct_cost_zonal"] = {k: (v + n_other) / S for k, v in r["dct_rows_zonal"].items()}
        box = g.box_mask.copy()
        box[0] = True
        r["box_rows"] = int(box.sum())
        r["box_err"] = float(math.sqrt(e_out[~box].sum() / max(e_out[1:].sum(), 1e-300)))
        r["oracle_order"] = oracle
        pts = np.unique(np.round(np.geomspace(1, nv - 1, 48)).astype(int))
        r["dct_curve"] = {"rows": (pts + 1).tolist(), "err": [float(err_o[p]) for p in pts], "err_zonal": [float(err_z[p]) for p in pts]}

        # SVD: rank needed (plus the mean row). Token-axis truncation to rank r costs r*(K+S) instead of S*K.
        if "lam" in cur:
            exact = "c" in cur
            err_s = _tail_err(cur["c"] if exact else cur["lam"])
            r["svd_exact"] = exact
            r["svd_rank"] = {f"{t:g}": 1 + _need(err_s, t) for t in TOLS}
            r["svd_cost"] = {k: min(1.0, v * (K + S) / (float(S) * K)) for k, v in r["svd_rank"].items()}
            n = err_s.size - 1
            pts = np.unique(np.round(np.geomspace(1, n, 48)).astype(int))
            r["svd_curve"] = {"rank": pts.tolist(), "err": [float(err_s[p]) for p in pts]}
        self.res[group] = r
        self._cur = {}


def update_metrics(test: np.ndarray, ref: np.ndarray, h_in: np.ndarray, rows: np.ndarray | None = None) -> dict:
    if rows is not None:
        test, ref, h_in = test[rows], ref[rows], h_in[rows]
    ur = (ref - h_in).astype(np.float64)
    ut = (test - h_in).astype(np.float64)
    nr, nt = float(np.linalg.norm(ur)), float(np.linalg.norm(ut))
    return {"rel_l2_update": float(np.linalg.norm(ut - ur)) / max(nr, 1e-300),
            "cos_update": float((ur * ut).sum()) / max(nr * nt, 1e-300)}


def probe_block(d: dict, W: dict, threads: int, do_svd: bool, verify_tols: tuple) -> dict:
    meta = d["meta"]
    S = int(d["h_in"].shape[0])
    grid = Grid(meta, d["tags"], d["cos"], d["sin"])
    shares = flop_shares()
    T, Hh, Ww = grid.dims
    say("=" * 118)
    say(f" step {meta['step']}  block {meta['block']}   S={S} = {grid.nv} video [{T}x{Hh}x{Ww}] + {meta['num_audio']} audio"
        f" + {meta['num_text']} text   sigma_v={meta['sigma_v']:.3f}")
    say("=" * 118)
    if meta.get("sparse_topk", 0):
        say("  WARNING: this block ran sparse attention in the engine; the forward check below includes that difference.")

    t0 = time.time()
    an = Analyzer(grid, S, do_svd)
    ref = run_block(d, W, grid, threads, an=an)
    chk = update_metrics(d["h_out"], ref, d["h_in"])
    flag = "" if chk["rel_l2_update"] < 0.1 else "   <-- LARGE: this recomputation does not match the engine, treat the numbers below with care"
    say(f"  forward check (engine dump vs this float32 recomputation): update rel_l2 = {chk['rel_l2_update']:.2e},"
        f" cos = {chk['cos_update']:.6f}{flag}   [{time.time() - t0:.0f} s]")
    say("")
    say("  cost = fraction of that group's GEMM work left at the given OUTPUT error (token-varying part), 100% = no saving")
    hdr = "  group    flops  DC%  | DCT by input energy  10% / 3% / 1% | DCT fixed low-pass  10% / 3% / 1% | 2x2 box err |"
    hdr += " SVD rank 10% / 3% / 1% (cost)" if do_svd else ""
    say(hdr)
    for name, _ in GROUPS:
        r = an.res[name]
        line = f"  {name:<8} {shares[name] * 100:4.0f}% {r['dc_share_out'] * 100:4.0f}% | "
        line += " / ".join(f"{r['dct_cost'][f'{t:g}'] * 100:5.1f}%" for t in TOLS).ljust(34) + "| "
        line += " / ".join(f"{r['dct_cost_zonal'][f'{t:g}'] * 100:5.1f}%" for t in TOLS).ljust(34) + "| "
        line += f"{r['box_err'] * 100:8.1f}%   |"
        if do_svd:
            mark = " " if r.get("svd_exact") else "~"
            line += " " + " / ".join(f"{r['svd_rank'][f'{t:g}']:5d}" for t in TOLS)
            line += f" of {r['K']}{mark} (" + " / ".join(f"{r['svd_cost'][f'{t:g}'] * 100:3.0f}%" for t in TOLS) + ")"
        say(line)

    out: dict = {"step": meta["step"], "block": meta["block"], "sigma_v": meta["sigma_v"], "S": S, "grid": list(grid.dims),
                 "forward_check": chk, "groups": {}, "weighted": {}, "verify": {}}
    for kind in ("dct_cost", "dct_cost_zonal") + (("svd_cost",) if do_svd else ()):
        out["weighted"][kind] = {f"{t:g}": float(sum(shares[n] * an.res[n][kind][f"{t:g}"] for n, _ in GROUPS)) for t in TOLS}
    say("  all linears, FLOP-weighted cost:  DCT by energy " + " / ".join(f"{out['weighted']['dct_cost'][f'{t:g}'] * 100:.1f}%" for t in TOLS)
        + "   DCT low-pass " + " / ".join(f"{out['weighted']['dct_cost_zonal'][f'{t:g}'] * 100:.1f}%" for t in TOLS)
        + ("   SVD " + " / ".join(f"{out['weighted']['svd_cost'][f'{t:g}'] * 100:.1f}%" for t in TOLS) if do_svd else ""))

    if an.attn:
        a = an.attn
        out["attention"] = a
        say(f"  attention mass kept by the best 6% / 12% / 25% / 50% of the {a['key_cubes']} key cubes (per head and video query cube): "
            + " / ".join(f"{a['kept'][f] * 100:.0f}%" for f in ("0.0625", "0.125", "0.25", "0.5"))
            + "   worst decile: " + " / ".join(f"{a['kept_worst_decile'][f] * 100:.0f}%" for f in ("0.0625", "0.125", "0.25", "0.5"))
            + f"   | on audio+text keys: {a['mass_on_non_video_keys'] * 100:.1f}%")
    vid_rows = np.flatnonzero(d["tags"] == 0)
    for tol in verify_tols:
        t1 = time.time()
        masks = {}
        for name, _ in GROUPS:
            keep = np.zeros(grid.nv, dtype=bool)
            keep[0] = True
            keep[an.res[name]["oracle_order"][: an.res[name]["dct_rows"][f"{tol:g}"] - 1]] = True
            masks[name] = keep
        test = run_block(d, W, grid, threads, masks=masks)
        m_all = update_metrics(test, ref, d["h_in"])
        m_vid = update_metrics(test, ref, d["h_in"], vid_rows)
        cost = out["weighted"]["dct_cost"][f"{tol:g}"]
        out["verify"][f"{tol:g}"] = {"linear_cost": cost, "all": m_all, "video": m_vid}
        say(f"  verify, every linear DCT-truncated to {tol * 100:g}% (linear work x{cost:.2f}): block update moved"
            f" rel_l2 = {m_all['rel_l2_update']:.3f} (video rows {m_vid['rel_l2_update']:.3f}), cos = {m_all['cos_update']:.5f}"
            f"   [{time.time() - t1:.0f} s]")
    for name, _ in GROUPS:
        r = dict(an.res[name])
        r.pop("oracle_order")
        out["groups"][name] = r
    say(f"  block done in {time.time() - t0:.0f} s")
    say("")
    return out


def load_weights(C, block: int) -> dict:
    cb = PR.ContBlock(C, block)
    return cb.weights()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="dump directories written by parity_real_block.py dump (the .../tri folder)")
    ap.add_argument("--dit", default=os.path.join(PR.ROOT, "models", "minimax_h3_dit.h3m1"), help=".h3m1 container the dumps came from")
    ap.add_argument("--blocks", type=lambda s: [int(x) for x in s.split(",")], default=None)
    ap.add_argument("--no-svd", action="store_true", help="skip the SVD measurements (faster)")
    ap.add_argument("--verify", type=lambda s: tuple(float(x) for x in s.split(",") if x), default=(0.10, 0.03),
                    help="per-linear tolerances for the rerun-with-truncation check, e.g. 0.1,0.03 ('' to skip)")
    ap.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--report", default=None)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    if args.report:
        os.makedirs(os.path.dirname(os.path.abspath(args.report)), exist_ok=True)
        _out_files.append(open(args.report, "w"))
    C = PR.Container(args.dit)
    say(f"spectrum_probe: {os.path.basename(args.dit)} ({C.quant_name}), tolerances {', '.join(f'{t * 100:g}%' for t in TOLS)}")
    say("")
    results = []
    t_all = time.time()
    for run_dir in args.runs:
        found = PR.list_dumps(run_dir)
        if not found:
            say(f"no dumps (s*_b*_meta.json) in {run_dir}")
            continue
        for step, block in found:
            if args.blocks is not None and block not in args.blocks:
                continue
            d = PR.load_dump(run_dir, step, block)
            if d["meta"]["quant_type"] != C.quant:
                raise SystemExit("dump was produced from a different container than --dit")
            if not (np.isfinite(d["h_in"]).all() and np.isfinite(d["h_out"]).all()):
                say(f"step {step} block {block}: non-finite values in the dump, skipped")
                continue
            t0 = time.time()
            W = load_weights(C, block)
            say(f"[weights for block {block} dequantized in {time.time() - t0:.0f} s]")
            res = probe_block(d, W, args.threads, not args.no_svd, args.verify)
            res["run"] = run_dir
            results.append(res)
            del W, d
            if args.json:
                with open(args.json, "w") as f:
                    json.dump({"dit": args.dit, "tolerances": TOLS, "flop_shares": flop_shares(), "blocks": results}, f, indent=1)

    if results:
        say("=" * 118)
        say(" SUMMARY  (FLOP-weighted cost of ALL linears in the block; 100% = no saving, 33% = 3x fewer linear FLOPs)")
        say("=" * 118)
        say("  step block sigma_v | DCT by energy 10% / 3% / 1% | DCT low-pass 10% / 3% / 1% | SVD 10% / 3% / 1%      | verify: update moved (at tol)")
        for r in results:
            w = r["weighted"]
            line = f"  {r['step']:>4} {r['block']:>5} {r['sigma_v']:7.3f} | "
            line += " / ".join(f"{w['dct_cost'][f'{t:g}'] * 100:5.1f}%" for t in TOLS).ljust(28) + "| "
            line += " / ".join(f"{w['dct_cost_zonal'][f'{t:g}'] * 100:5.1f}%" for t in TOLS).ljust(27) + "| "
            line += (" / ".join(f"{w['svd_cost'][f'{t:g}'] * 100:5.1f}%" for t in TOLS) if "svd_cost" in w else "skipped").ljust(23) + "| "
            line += ", ".join(f"{v['all']['rel_l2_update']:.3f} ({float(k) * 100:g}%)" for k, v in r["verify"].items())
            say(line)
        if any("attention" in r for r in results):
            say("")
            say("  attention mass kept by the best 6% / 12% / 25% / 50% of key cubes (exact dense attention, mean over heads and video query cubes)")
            for r in results:
                if "attention" in r:
                    say(f"  {r['step']:>4} {r['block']:>5} {r['sigma_v']:7.3f} | "
                        + " / ".join(f"{r['attention']['kept'][f] * 100:.0f}%" for f in ("0.0625", "0.125", "0.25", "0.5")))
        say("")
        say("  Yardstick: 4-bit weights already put about 9% relative error on every linear's output.")
        say(f"  total time {time.time() - t_all:.0f} s")
    for f in _out_files:
        f.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
