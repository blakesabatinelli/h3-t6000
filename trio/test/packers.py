"""packers.py - made-up weights in the formats the models come in, and the numbers they stand for"""
import numpy as np

import engine


def h3w8(W):
    """K x N -> the video model's 8-bit format"""
    K, N = W.shape
    t = W.reshape(K // 32, 32, N // 32, 32).transpose(2, 0, 1, 3)                      # nt, kt, 32 inputs, 32 outputs
    s = (np.abs(t).max(2) / 127).astype(np.float16)
    s[s == 0] = 1e-7
    q = np.clip(np.rint(t / s[:, :, None, :].astype(np.float32)), -127, 127).astype(np.int8)
    w = np.ascontiguousarray(q.reshape(N // 32, K // 32, 8, 4, 32).transpose(0, 1, 2, 4, 3))
    back = (q.astype(np.float32) * s[:, :, None, :].astype(np.float32)).transpose(1, 2, 0, 3).reshape(K, N)
    return engine.Packed(engine.H3W8, w.reshape(-1), s.reshape(-1), None, K, N, 32, 0), back


def bf16(x):
    u = x.astype(np.float32).view(np.uint32)
    return ((u + 0x7fff + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def mlx(W, bits=4, group=64, bf=True):
    """K x N -> MLX's format"""
    K, N = W.shape
    t = W.T.reshape(N, K // group, group).astype(np.float32)
    lo, hi = t.min(2), t.max(2)
    s = np.maximum((hi - lo) / (2 ** bits - 1), 1e-7)
    if bf:
        su, bu = bf16(s), bf16(lo)
        s, lo = ((a.astype(np.uint32) << 16).view(np.float32) for a in (su, bu))
    else:
        su, bu = s.astype(np.float16), lo.astype(np.float16)
        s, lo = su.astype(np.float32), bu.astype(np.float32)
    q = np.clip(np.rint((t - lo[..., None]) / s[..., None]), 0, 2 ** bits - 1).astype(np.uint8)
    back = (q * s[..., None] + lo[..., None]).reshape(N, K).T
    q = q.reshape(N, K)
    w = (q[:, ::2] | q[:, 1::2] << 4) if bits == 4 else q
    return engine.Packed(engine.MLX4 if bits == 4 else engine.MLX8, np.ascontiguousarray(w), np.ascontiguousarray(su), np.ascontiguousarray(bu), K, N, group, int(bf)), np.ascontiguousarray(back)


def ternary(W, block=1024, seed=0, group=128):
    """K x N -> 2 bits, stored spun: rows of numbers that are -s, 0 or s in the basis where signs and Walsh-Hadamard have been applied to the inputs"""
    import models
    K, N = W.shape
    signs = np.random.default_rng(seed).choice([-1, 1], K).astype(np.float16)
    t = models.hadamard(W.T * signs, block).reshape(N, K // group, group)
    s = (np.sqrt((t ** 2).mean(2)) * 1.2).astype(np.float16)
    q = np.where(t > .6 * s[..., None], 2, np.where(t < -.6 * s[..., None], 0, 1)).astype(np.uint8)
    back = models.hadamard(((q.astype(np.float32) - 1) * s[..., None]).reshape(N, K), block) * signs
    q = q.reshape(N, K // 4, 4)
    w = np.ascontiguousarray(q[..., 0] | q[..., 1] << 2 | q[..., 2] << 4 | q[..., 3] << 6)
    return engine.Packed(engine.MLX2, w, s, -s, K, N, group, 0, signs=signs, block=block), np.ascontiguousarray(back.T.astype(np.float32))


def dense(W, like):
    """K x N -> 16-bit numbers in the basis of another matrix, with 64 outputs"""
    import models
    w = models.hadamard(W.T * like.signs, like.block)
    out = np.zeros((engine.up_to(len(w), 64), w.shape[1]), np.float16)
    out[:len(w)] = w
    return engine.Packed(engine.HALF, out, None, None, W.shape[0], len(out), 0, 0, signs=like.signs, block=like.block), W


def three(q):
    """a ternary matrix in MLX's 2 bits -> the format with five weights in a byte"""
    w = q.w.view(np.uint8).reshape(q.outputs, -1)
    t = np.stack([w >> 2 * i & 3 for i in range(4)], -1).reshape(q.outputs, q.inputs // 128, 128)
    u = np.ones((q.outputs, q.inputs // 128, 130), np.uint8)
    u[..., :128] = t
    c = (u.reshape(q.outputs, -1, 26, 5) * np.array([1, 3, 9, 27, 81], np.uint8)).sum(-1).astype(np.uint8)
    w = c.reshape(q.outputs // 32, 32, q.inputs // 256, 13, 4).transpose(2, 0, 3, 1, 4)
    s = q.s.view(np.float16).reshape(q.outputs // 32, 32, q.inputs // 256, 2).transpose(2, 0, 3, 1)
    return q._replace(fmt=engine.THREE, w=np.ascontiguousarray(w), s=np.ascontiguousarray(s), b=None)
