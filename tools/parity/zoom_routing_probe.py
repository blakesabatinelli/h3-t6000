#!/usr/bin/env python3
"""
zoom_routing_probe.py - better key selection for sparse attention, measured on real dumped blocks.

Now (SVG-EAR): 64 queries share one choice, made with one probe (their mean), of 28 whole cubes of 64 keys; every
other cube is replaced by its average.

Zoom routing, same score formula, two levels:
  1. Shortlist: today's per-cube score, but keep the best 64 cubes instead of 28.
  2. Fine choice: split the 64 queries into 4 groups of 16. Each group probes with its own mean, only against the
     shortlisted cubes, and keeps the best 16-key PIECES (88 pieces = 1408 keys, or 64 pieces = 1024 keys).
  3. What a cube has left over is one averaged key: (cube sum - sums of the chosen pieces) / count, bias ln(count).
Pinned audio/text/keyframe keys and the query's own cube are always exact, as now.

"cost" counts everything against today: exact keys, averaged keys and both probe passes. It is arithmetic, not time:
the GPU, AMX and ANE kernels have to gather 16-key pieces instead of 64-key cubes, and that is not measured here.

    uv run --with numpy python3 tools/parity/zoom_routing_probe.py            # blocks 24 46 2, about 5 minutes
    uv run --with numpy python3 tools/parity/zoom_routing_probe.py 24

Needs models/minimax_h3_dit.h3m1 and models/_parity/spectrum/step3 (written by run_spectrum.sh). Reads only.
Scope: 8 of 56 heads, 3 of 50 blocks, one step of the 4-step model. Single-layer error, not video.
"""
import math, os, sys
import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import parity_real_block as PR  # noqa: E402

HEADS = [3, 10, 17, 24, 31, 38, 45, 52]
STEP = 3
V, C0 = 9397, 138                    # valid tokens; full video cubes
PIN = C0 * 64
NP = V - PIN
ISD = 1 / math.sqrt(128)
QC = np.arange(1, C0, 4)             # every 4th query cube


def rms(x, w):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5) * w


def rope(x, c, s):
    r = x[..., :96]
    o = x.copy()
    o[..., :96] = r * c[:, None] + np.concatenate((-r[..., 48:], r[..., :48]), -1) * s[:, None]
    return o


def load_qkv(C, block):
    B = PR.ContBlock(C, block)
    n = B.norms()
    cols = np.concatenate([np.arange(h * 128, h * 128 + 128) for h in HEADS])
    W = {m: B.matrix(m)[:, cols].copy() for m in ("to_q", "to_k", "to_v")}
    d = os.path.join(PR.ROOT, "models", "_parity", "spectrum", f"step{STEP}", "tri", f"s{STEP}_b{block:02d}_")
    h = np.memmap(d + "h_in.f32", "<f4", "r").reshape(-1, 5376)[:V]
    mod = np.fromfile(d + "mod.f16", "<f2").reshape(6, -1, 5376).astype(np.float32)
    tag = np.fromfile(d + "tags.u8", np.uint8)[:V].astype(int)
    c = np.fromfile(d + "rope_cos.f32", "<f4").reshape(-1, 96)[:V]
    s = np.fromfile(d + "rope_sin.f32", "<f4").reshape(-1, 96)[:V]
    out = [np.empty((V, len(HEADS), 128), np.float32) for _ in range(3)]
    for i in range(0, V, 1024):
        t = tag[i:i + 1024]
        x = rms(np.array(h[i:i + 1024]), n["norm1"]) * (1 + mod[1][t]) + mod[0][t]
        f = lambda m: (x @ W[m]).reshape(-1, len(HEADS), 128)
        out[0][i:i + 1024] = rope(rms(f("to_q"), n["norm_q"]), c[i:i + 1024], s[i:i + 1024])
        out[1][i:i + 1024] = rope(rms(f("to_k"), n["norm_k"]), c[i:i + 1024], s[i:i + 1024])
        out[2][i:i + 1024] = f("to_v")
    return out


def attend(s, v):
    p = np.exp(s - s.max(1, keepdims=True))
    return (p @ v) / p.sum(1, keepdims=True)


def score(probe, k, vb, vv, piece):
    """Expected squared output error if a piece is folded into its cube's average, for one probe query."""
    s = (probe @ k.T) * ISD
    m = s.max()
    lz = m + math.log(np.exp(s - m).sum())
    p = np.exp(s - lz)[:PIN].reshape(C0, 64)
    pb = np.exp(s[:PIN].reshape(C0, 64).mean(1) - lz)
    e = (p - pb[:, None]) ** 2 * (vb ** 2).sum(1)[:, None] + (pb ** 2)[:, None] * vv
    return e.reshape(-1, piece).sum(1)


def approx(q, k, v, ks, vs, sel, piece):
    mask = np.zeros(PIN // piece, bool)
    mask[sel] = True
    tm = np.repeat(mask, piece)
    left = 64 - tm.reshape(C0, 64).sum(1)
    t = np.flatnonzero(tm)
    kr, vr = ks.copy(), vs.copy()
    np.subtract.at(kr, t // 64, k[t])
    np.subtract.at(vr, t // 64, v[t])
    u = np.flatnonzero(left > 0)
    n = left[u][:, None].astype(np.float32)
    K = np.concatenate((k[t], k[PIN:], kr[u] / n))
    Vv = np.concatenate((v[t], v[PIN:], vr[u] / n))
    b = np.concatenate((np.zeros(len(t) + NP, np.float32), np.log(n[:, 0])))
    return attend((q @ K.T) * ISD + b, Vv)


def main():
    C = PR.Container(os.path.join(PR.ROOT, "models", "minimax_h3_dit.h3m1"))
    base_cost = (1792 + NP + 110) / V + 1 / 64 / 2
    for block in [int(a) for a in sys.argv[1:]] or [24, 46, 2]:
        Q, K, VV = load_qkv(C, block)
        ref2, now, new = 0.0, 0.0, {1792: 0.0, 1408: 0.0, 1024: 0.0}
        for h in range(len(HEADS)):
            q, k, v = Q[:, h], K[:, h], VV[:, h]
            vh = v[:PIN].reshape(C0, 64, 128)
            vb = vh.mean(1)
            vv = ((vh - vb[:, None]) ** 2).sum(2)
            ks, vs = k[:PIN].reshape(C0, 64, 128).sum(1), vh.sum(1)
            for c in QC:
                qs = q[c * 64:c * 64 + 64]
                ref = attend((qs @ k.T) * ISD, v)
                ref2 += (ref ** 2).sum()
                e = score(qs.mean(0), k, vb, vv, 64)
                e[c] = 1e9
                o = np.argsort(-e)
                now += ((approx(qs, k, v, ks, vs, o[:28], 64) - ref) ** 2).sum()
                ok = np.zeros(C0, bool)
                ok[o[:64]] = True
                for j in range(4):
                    qg = qs[j * 16:j * 16 + 16]
                    f = score(qg.mean(0), k, vb, vv, 16).reshape(C0, 4)
                    f[c] = 1e9
                    f = np.where(ok[:, None], f, -1).ravel()
                    for t in new:
                        n = t // 16
                        new[t] += ((approx(qg, k, v, ks, vs, np.argpartition(f, -n)[-n:], 16) - ref[j * 16:j * 16 + 16]) ** 2).sum()
        b = math.sqrt(now / ref2)
        print(f"block {block:2d}: now {b:.4f} error, cost 1.00")
        for t, x in new.items():
            cost = ((t + NP + 138) / V + 1 / 64 / 2 + (1 / 16 / 2) * (64 * 64 / V)) / base_cost
            print(f"          zoom, {t} exact keys: {math.sqrt(x / ref2):.4f} error ({math.sqrt(x / ref2) / b - 1:+.0%}), cost {cost:.2f}", flush=True)


if __name__ == "__main__":
    main()
