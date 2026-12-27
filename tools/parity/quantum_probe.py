# managed-by: opencode-agent
"""
quantum_probe.py — Fast real-weight algorithmic headroom probe on dumped MiniMax-H3 blocks.

Uses existing dumps in models/_parity/spectrum/{step0,step3}/tri/ (blocks 2, 24, 46) to measure:
  1. Cross-step residual correlation & AdaLN-gate calibration (u_step3 vs u_step0).
  2. SVD effective rank of cross-step deltas (dX, dU) vs full states (X, U).
  3. Per-token drift concentration (causal active-set token flow: compute top-p% drifting tokens,
     reuse cached residual on frozen tokens).
  4. Super-cube (G=1,2,4,8) SVG-EAR routing overlap, per-head entropy-adaptive K, and cross-step
     routing support stability on real Q, K, V.
"""
from __future__ import annotations

import math
import os
import sys
import time
import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import parity_real_block as PR  # noqa: E402

P = PR.P
EPS = PR.NORM_EPS
TOLS = (0.10, 0.03, 0.01)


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


def svd_ranks(X: np.ndarray, remove_mean: bool = True) -> tuple[list[int], float]:
    """Exact rank for 10% / 3% / 1% relative L2 error via [C, C] Gram matrix."""
    A = X.astype(np.float32, copy=True)
    if remove_mean:
        A -= A.mean(axis=0, keepdims=True)
    # Gram G = A^T @ A [C, C] in float32 (Accelerate SGEMM + SSYEVD, ~1.5s!)
    G = A.T @ A
    eig = np.linalg.eigvalsh(G).astype(np.float64)[::-1]
    eig = np.maximum(eig, 0.0)
    tot = float(eig.sum())
    if tot <= 0.0:
        return [0, 0, 0], 0.0
    cum = np.cumsum(eig)
    rem = np.maximum(0.0, tot - cum) / tot
    ranks = []
    for tol in TOLS:
        thresh = tol * tol
        idx = int(np.searchsorted(-rem, -thresh)) + 1
        ranks.append(min(idx, len(eig)))
    p = eig / tot
    nz = p[p > 1e-15]
    eff_rank = float(math.exp(-float(np.sum(nz * np.log(nz)))))
    return ranks, eff_rank


def rel_cos(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    a64 = a.astype(np.float64).ravel()
    b64 = b.astype(np.float64).ravel()
    nb = float(np.linalg.norm(b64))
    na = float(np.linalg.norm(a64))
    err = float(np.linalg.norm(a64 - b64)) / max(nb, 1e-12)
    cos = float(np.dot(a64, b64)) / max(na * nb, 1e-12)
    return err, cos


def probe_block(C: PR.Container, block: int, dir0: str, dir3: str) -> None:
    t0 = time.time()
    d0 = PR.load_dump(dir0, 0, block)
    d3 = PR.load_dump(dir3, 3, block)
    tags = d3["tags"].astype(np.int64)
    vid = np.flatnonzero(tags == 0)
    nv = int(vid.size)

    h0_in, h0_out = d0["h_in"][vid], d0["h_out"][vid]
    h3_in, h3_out = d3["h_in"][vid], d3["h_out"][vid]
    u0 = h0_out - h0_in
    u3 = h3_out - h3_in
    dh = h3_in - h0_in
    du = u3 - u0

    print("=" * 110)
    print(f"BLOCK {block:02d}  (step 0 sigma=1.000 -> step 3 sigma=0.667, NV={nv} video tokens)")
    print("=" * 110)

    # 1. Cross-step similarity & AdaLN gate calibration
    err_h, cos_h = rel_cos(h0_in, h3_in)
    err_u, cos_u = rel_cos(u0, u3)

    # AdaLN modulation for video (tag 0): [shift1, scale1, gate1, shift2, scale2, gate2]
    g1_0, g2_0 = d0["mod"][2][0].astype(np.float32), d0["mod"][5][0].astype(np.float32)
    g1_3, g2_3 = d3["mod"][2][0].astype(np.float32), d3["mod"][5][0].astype(np.float32)

    def safe_ratio(a, b, clip=4.0):
        r = np.where(np.abs(b) > 1e-3, a / b, 1.0)
        return np.clip(r, -clip, clip)

    r_g1 = safe_ratio(g1_3, g1_0)
    r_g2 = safe_ratio(g2_3, g2_0)
    r_gavg = 0.5 * (r_g1 + r_g2)
    # Scalar gate norm ratio (zero-parameter!)
    s_g2 = float(np.linalg.norm(g2_3) / max(np.linalg.norm(g2_0), 1e-9))
    s_g1 = float(np.linalg.norm(g1_3) / max(np.linalg.norm(g1_0), 1e-9))
    s_opt = float(np.dot(u0.ravel().astype(np.float64), u3.ravel().astype(np.float64)) /
                  max(float(np.dot(u0.ravel().astype(np.float64), u0.ravel().astype(np.float64))), 1e-12))

    err_g2, cos_g2 = rel_cos(u0 * r_g2[None, :], u3)
    err_ga, cos_ga = rel_cos(u0 * r_gavg[None, :], u3)
    err_s2, cos_s2 = rel_cos(u0 * s_g2, u3)
    err_so, cos_so = rel_cos(u0 * s_opt, u3)

    print(f"  [1] Cross-step correlation (step 0 -> step 3, huge delta_sigma=0.333):")
    print(f"      h_in  (step0 vs step3)       : rel_l2={err_h:.4f}  cos={cos_h:.5f}")
    print(f"      u raw (copy u0 -> u3)        : rel_l2={err_u:.4f}  cos={cos_u:.5f}")
    print(f"      u * scalar(||g2_3||/||g2_0||): rel_l2={err_s2:.4f}  cos={cos_s2:.5f}  (scale={s_g2:.3f}, g1_scale={s_g1:.3f}, opt={s_opt:.3f})")
    print(f"      u * ch-wise(g2_3 / g2_0)     : rel_l2={err_g2:.4f}  cos={cos_g2:.5f}")
    print(f"      u * ch-wise(avg g1,g2 ratio) : rel_l2={err_ga:.4f}  cos={cos_ga:.5f}")
    print(f"      u * optimal scalar           : rel_l2={err_so:.4f}  cos={cos_so:.5f}")

    # 2. SVD ranks of full state vs cross-step deltas!
    W = PR.ContBlock(C, block).weights()
    w_norm1 = W["norm1"]
    sh1_0, sc1_0 = d0["mod"][0][0].astype(np.float32), d0["mod"][1][0].astype(np.float32)
    sh1_3, sc1_3 = d3["mod"][0][0].astype(np.float32), d3["mod"][1][0].astype(np.float32)
    x1_0 = _rms(h0_in, w_norm1) * (1.0 + sc1_0) + sh1_0
    x1_3 = _rms(h3_in, w_norm1) * (1.0 + sc1_3) + sh1_3
    dx1 = x1_3 - x1_0

    rk_x1, er_x1 = svd_ranks(x1_3)
    rk_dx1, er_dx1 = svd_ranks(dx1)
    rk_u3, er_u3 = svd_ranks(u3)
    rk_du, er_du = svd_ranks(du)
    rk_dh, er_dh = svd_ranks(dh)
    print(f"  [2] Effective SVD ranks (10% / 3% / 1% rel_l2 out of 5376, plus von Neumann exp(H)):")
    print(f"      full x1_3  : {rk_x1[0]:4d} / {rk_x1[1]:4d} / {rk_x1[2]:4d}  (eff_rank={er_x1:6.1f})")
    print(f"      delta dx1  : {rk_dx1[0]:4d} / {rk_dx1[1]:4d} / {rk_dx1[2]:4d}  (eff_rank={er_dx1:6.1f})  ||dx1||/||x1||={np.linalg.norm(dx1)/np.linalg.norm(x1_3):.3f}")
    print(f"      delta dh   : {rk_dh[0]:4d} / {rk_dh[1]:4d} / {rk_dh[2]:4d}  (eff_rank={er_dh:6.1f})")
    print(f"      full u3    : {rk_u3[0]:4d} / {rk_u3[1]:4d} / {rk_u3[2]:4d}  (eff_rank={er_u3:6.1f})")
    print(f"      delta du   : {rk_du[0]:4d} / {rk_du[1]:4d} / {rk_du[2]:4d}  (eff_rank={er_du:6.1f})")

    # 3. Per-token active-set drift concentration
    dh_norm = np.linalg.norm(dh, axis=1)
    dx1_norm = np.linalg.norm(dx1, axis=1)
    du_e = np.einsum("ij,ij->i", du, du, dtype=np.float64)
    u3_e = float(np.einsum("ij,ij->", u3, u3, dtype=np.float64))
    tot_du_e = float(du_e.sum())

    # Compare causal proxy (dh_norm, dx1_norm) vs oracle (du_e)
    ord_dh = np.argsort(dh_norm)[::-1]
    ord_dx = np.argsort(dx1_norm)[::-1]
    ord_or = np.argsort(du_e)[::-1]
    print(f"  [3] Per-token active-set flow (compute top-p% tokens exact, freeze rest at u0):")
    print(f"      top-p% | captured dU^2 (causal dh / dx1 / oracle) | hybrid u rel_l2 (dh / dx1 / oracle)")
    for pct in (10, 20, 30, 50):
        k = max(1, (nv * pct) // 100)
        cap_dh = float(du_e[ord_dh[:k]].sum()) / max(tot_du_e, 1e-12)
        cap_dx = float(du_e[ord_dx[:k]].sum()) / max(tot_du_e, 1e-12)
        cap_or = float(du_e[ord_or[:k]].sum()) / max(tot_du_e, 1e-12)
        r_dh = math.sqrt(max(0.0, tot_du_e - float(du_e[ord_dh[:k]].sum())) / max(u3_e, 1e-12))
        r_dx = math.sqrt(max(0.0, tot_du_e - float(du_e[ord_dx[:k]].sum())) / max(u3_e, 1e-12))
        r_or = math.sqrt(max(0.0, tot_du_e - float(du_e[ord_or[:k]].sum())) / max(u3_e, 1e-12))
        print(f"        {pct:2d}%  |   {100*cap_dh:5.1f}%  /  {100*cap_dx:5.1f}%  /  {100*cap_or:5.1f}%       |   {r_dh:.4f}  /  {r_dx:.4f}  /  {r_or:.4f}")

    # Also check cube-level (64-token Morton cube) drift concentration!
    n_cubes = nv // 64
    dh_cube = dh_norm[:n_cubes * 64].reshape(n_cubes, 64).mean(axis=1)
    du_cube = du_e[:n_cubes * 64].reshape(n_cubes, 64).sum(axis=1)
    ord_c = np.argsort(dh_cube)[::-1]
    tot_c = float(du_cube.sum())
    c_caps = [100.0 * float(du_cube[ord_c[:max(1, (n_cubes * p) // 100)]].sum()) / max(tot_c, 1e-12) for p in (10, 20, 30, 50)]
    print(f"      64-tok cube drift capture (10/20/30/50% cubes): {c_caps[0]:.1f}% / {c_caps[1]:.1f}% / {c_caps[2]:.1f}% / {c_caps[3]:.1f}%")

    # 4. Super-cube (G=1,2,4,8) SVG-EAR routing overlap + per-head entropy + cross-step support stability!
    # Compute exact Q, K, V for step 3 (and step 0 for cross-step support overlap) on ALL valid rows!
    wq = W["to_q"]  # [5376, 7168]
    wk = W["to_k"]
    wv = W["to_v"]
    wnq = W["norm_q"]
    wnk = W["norm_k"]

    def get_qkv(d):
        S_all = d["h_in"].shape[0]
        idx = d["tags"].astype(np.int64)
        sh1 = d["mod"][0][idx].astype(np.float32)
        sc1 = d["mod"][1][idx].astype(np.float32)
        x1 = _rms(d["h_in"], w_norm1) * (1.0 + sc1) + sh1
        q = _rope(_rms((x1 @ wq).reshape(S_all, P.H3_HEADS, P.H3_HEAD_DIM), wnq), d["cos"], d["sin"])
        k = _rope(_rms((x1 @ wk).reshape(S_all, P.H3_HEADS, P.H3_HEAD_DIM), wnk), d["cos"], d["sin"])
        v = (x1 @ wv).reshape(S_all, P.H3_HEADS, P.H3_HEAD_DIM)
        return q, k, v

    q3, k3, v3 = get_qkv(d3)
    q0, k0, v0 = get_qkv(d0)
    S_all = q3.shape[0]
    real_cubes = (S_all + 63) // 64
    pin0 = nv // 64  # video cubes 0..pin0-1, pinned cubes pin0..real_cubes-1
    n_pinned = real_cubes - pin0
    inv_sd = 1.0 / math.sqrt(P.H3_HEAD_DIM)

    def ear_scores_for_heads(q, k, v, heads_list):
        """Exact SVG-EAR error score matrix [len(heads), pin0, pin0] for video query/key cubes."""
        out = np.empty((len(heads_list), pin0, pin0), dtype=np.float32)
        for hi, h in enumerate(heads_list):
            qh = q[:pin0 * 64, h].reshape(pin0, 64, 128).mean(axis=1)  # [pin0, 128]
            kh = k[:pin0 * 64, h]  # [pin0*64, 128]
            vh = v[:pin0 * 64, h].reshape(pin0, 64, 128)
            vbar = vh.mean(axis=1)  # [pin0, 128]
            vbar_sq = np.einsum("ij,ij->i", vbar, vbar)  # [pin0]
            dv = vh - vbar[:, None, :]
            vvar_sum = np.einsum("ijk,ijk->i", dv, dv)  # [pin0]

            # Exact dot products [pin0, pin0*64]
            sc = (qh @ kh.T) * inv_sd
            sc = sc.reshape(pin0, pin0, 64)
            sbar = sc.mean(axis=2, keepdims=True)  # [pin0, pin0, 1]
            # Exact log2 error: log2(vbar_sq * sum((e^s - e^sbar)^2) + e^(2*sbar) * vvar_sum)
            smax = np.maximum(sc.max(axis=2, keepdims=True), sbar)
            ds = np.exp(sc - smax) - np.exp(sbar - smax)
            term1 = vbar_sq[None, :] * np.sum(ds * ds, axis=2)
            term2 = np.exp(2.0 * (sbar[:, :, 0] - smax[:, :, 0])) * vvar_sum[None, :]
            out[hi] = (2.0 * smax[:, :, 0]) * (1.0 / math.log(2.0)) + np.log2(np.maximum(term1 + term2, 1e-30))
        return out

    heads_sample = list(range(0, P.H3_HEADS, 4))  # 14 evenly spaced heads across all 56
    ear3 = ear_scores_for_heads(q3, k3, v3, heads_sample)
    ear0 = ear_scores_for_heads(q0, k0, v0, heads_sample)

    K_vid = 37 - n_pinned  # video cubes selected out of pin0=138 (about 28 cubes!)
    # Cross-step routing overlap (step 0 vs step 3)
    overlaps_step = []
    # Super-cube G=2, 4, 8 union sizes & overlap
    unions = {2: [], 4: [], 8: []}
    # Per-head error tail concentration (at K_vid)
    head_err_ratios = []

    for hi in range(len(heads_sample)):
        e3 = ear3[hi]  # [pin0, pin0]
        e0 = ear0[hi]
        top3 = np.argpartition(e3, -K_vid, axis=1)[:, -K_vid:]
        top0 = np.argpartition(e0, -K_vid, axis=1)[:, -K_vid:]
        # Force diagonal self-cube inclusion like the engine does
        sets3 = []
        for qc in range(pin0):
            s3 = set(top3[qc].tolist()); s3.add(qc)
            s0 = set(top0[qc].tolist()); s0.add(qc)
            sets3.append(s3)
            overlaps_step.append(len(s3 & s0) / max(len(s3), 1))
        for G in (2, 4, 8):
            for q0_c in range(0, pin0, G):
                u = set()
                for c in range(q0_c, min(pin0, q0_c + G)):
                    u |= sets3[c]
                unions[G].append(len(u))
        # Per-head total unselected linear error energy after keeping K_vid cubes (proxy for head difficulty!)
        # Convert log2 error back to relative linear scale per query cube
        mx = e3.max(axis=1, keepdims=True)
        lin = np.exp2(np.clip(e3 - mx, -40.0, 0.0))
        sorted_lin = np.sort(lin, axis=1)[:, ::-1]
        tot_lin = sorted_lin.sum(axis=1)
        rem_k12 = sorted_lin[:, max(1, K_vid // 2):].sum(axis=1) / np.maximum(tot_lin, 1e-12)
        rem_k25 = sorted_lin[:, K_vid:].sum(axis=1) / np.maximum(tot_lin, 1e-12)
        head_err_ratios.append((heads_sample[hi], float(rem_k12.mean()), float(rem_k25.mean())))

    # Also test exact attention output error on 4 heads for G=1 (K=37) vs G=4 super-cube (K=37, 44, 48) vs K=24!
    # Precompute exact dense reference and EAR scores ONCE per test head!
    test_heads = [0, 16, 32, 48]
    refs = {}
    ksums, vsums = {}, {}
    eh3_map = {h: ear_scores_for_heads(q3, k3, v3, [h])[0] for h in test_heads}
    eh0_map = {h: ear_scores_for_heads(q0, k0, v0, [h])[0] for h in test_heads}
    for h in test_heads:
        qh = q3[:nv, h]
        kh = k3[:S_all, h]
        vh = v3[:S_all, h]
        ref = np.empty_like(qh)
        for s in range(0, nv, 256):
            sc = (qh[s:s + 256] @ kh.T) * inv_sd
            sc -= sc.max(axis=1, keepdims=True)
            p = np.exp(sc)
            p /= p.sum(axis=1, keepdims=True)
            ref[s:s + 256] = p @ vh
        refs[h] = ref
        ksums[h] = k3[:pin0 * 64, h].reshape(pin0, 64, 128).mean(axis=1)
        vsums[h] = v3[:pin0 * 64, h].reshape(pin0, 64, 128).mean(axis=1)

    def eval_sparse_mode(G: int, K_tot: int, use_step0_idx: bool = False) -> tuple[float, float]:
        K_v = K_tot - n_pinned
        errs, coss = [], []
        for h in test_heads:
            ref = refs[h]
            ksum, vsum = ksums[h], vsums[h]
            eh = eh0_map[h] if use_step0_idx else eh3_map[h]
            out = np.empty_like(ref)
            for q0_c in range(0, pin0, G):
                q1_c = min(pin0, q0_c + G)
                sub_e = eh[q0_c:q1_c]
                m_e = sub_e.max()
                agg = np.log2(np.maximum(np.exp2(np.clip(sub_e - m_e, -40.0, 0.0)).sum(axis=0), 1e-30)) + m_e
                for c in range(q0_c, q1_c):
                    agg[c] = 1e9
                sel = np.argpartition(agg, -K_v)[-K_v:]
                sel_mask = np.zeros(pin0, dtype=bool)
                sel_mask[sel] = True
                k_parts = [k3[c * 64:(c + 1) * 64, h] for c in sel]
                v_parts = [v3[c * 64:(c + 1) * 64, h] for c in sel]
                k_parts.append(k3[pin0 * 64:S_all, h])
                v_parts.append(v3[pin0 * 64:S_all, h])
                unsel = np.flatnonzero(~sel_mask)
                k_parts.append(ksum[unsel])
                v_parts.append(vsum[unsel])
                Kg = np.concatenate(k_parts, axis=0)
                Vg = np.concatenate(v_parts, axis=0)
                bias = np.zeros(Kg.shape[0], dtype=np.float32)
                bias[Kg.shape[0] - len(unsel):] = math.log(64.0)

                qs = q3[q0_c * 64:q1_c * 64, h]
                sc = (qs @ Kg.T) * inv_sd + bias[None, :]
                sc -= sc.max(axis=1, keepdims=True)
                p = np.exp(sc)
                p /= p.sum(axis=1, keepdims=True)
                out[q0_c * 64:q1_c * 64] = p @ Vg
            if pin0 * 64 < nv:
                out[pin0 * 64:nv] = ref[pin0 * 64:nv]
            e, c = rel_cos(out, ref)
            errs.append(e); coss.append(c)
        return float(np.mean(errs)), float(np.mean(coss))

    print(f"  [4] SVG-EAR Super-Cube & Cross-Step Routing (K_tot=37 -> K_vid={K_vid} + {n_pinned} pinned):")
    print(f"      Cross-step top-K support overlap (step 0 -> step 3): {100*np.mean(overlaps_step):.1f}%")
    print(f"      Mean union size of top-{K_vid} video cubes across G adjacent Morton cubes:")
    print(f"        G=2: {np.mean(unions[2]):.1f} (vs {2*K_vid})  |  G=4: {np.mean(unions[4]):.1f} (vs {4*K_vid})  |  G=8: {np.mean(unions[8]):.1f} (vs {8*K_vid})")
    rem12 = [x[1] for x in head_err_ratios]
    rem25 = [x[2] for x in head_err_ratios]
    print(f"      Per-head residual error spread @12% density: min={100*min(rem12):.2f}% med={100*np.median(rem12):.2f}% max={100*max(rem12):.2f}% ({max(rem12)/max(min(rem12),1e-6):.1f}x spread!)")
    print(f"      Per-head residual error spread @25% density: min={100*min(rem25):.2f}% med={100*np.median(rem25):.2f}% max={100*max(rem25):.2f}% ({max(rem25)/max(min(rem25),1e-6):.1f}x spread!)")

    for label, G, K, st0 in [
        ("G=1 K=37 (current SVG-EAR 25%)", 1, 37, False),
        ("G=1 K=37 (step-0 stale idx!)  ", 1, 37, True),
        ("G=1 K=24 (16% density)        ", 1, 24, False),
        ("G=2 K=37 (2x less gather)     ", 2, 37, False),
        ("G=4 K=37 (4x less gather)     ", 4, 37, False),
        ("G=4 K=44 (3.4x less gather)   ", 4, 44, False),
        ("G=4 K=48 (3.1x less gather)   ", 4, 48, False),
    ]:
        e, c = eval_sparse_mode(G, K, st0)
        print(f"      Attn parity {label}: rel_l2={e:.4f}  cos={c:.5f}")
    print(f"  [block {block:02d} probed in {time.time() - t0:.1f} s]\n")


def main() -> None:
    root = PR.ROOT
    dit = os.path.join(root, "models", "minimax_h3_dit.h3m1")
    dir0 = os.path.join(root, "models", "_parity", "spectrum", "step0", "tri")
    dir3 = os.path.join(root, "models", "_parity", "spectrum", "step3", "tri")
    C = PR.Container(dit)
    for blk in (2, 24, 46):
        probe_block(C, blk, dir0, dir3)


if __name__ == "__main__":
    main()
