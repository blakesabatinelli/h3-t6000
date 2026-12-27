"""layers.py - small layers with made-up numbers: (program, values as the engines get them, the same as 32-bit numbers, options)"""
import os

import numpy as np

import packers, trio

P = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "programs")
rng = np.random.default_rng(1)


def angles(rows, turned, base=1e4):
    w = np.arange(rows)[:, None] / base ** (np.arange(turned // 2) / (turned // 2))
    w = np.concatenate((w, w), 1)
    return np.cos(w).astype(np.float32), np.sin(w).astype(np.float32)


def made(p, v, sizes, pack):
    packed, real = {}, {}
    for n, K, N in sizes:
        packed[n], w = pack(rng.normal(0, 1 / np.sqrt(K), (K, N)).astype(np.float32))
        real[n] = w.reshape([p.sizes[d] for d in p.values[n].dims])
    v.update({n: rng.normal(1, .1, p.sizes["chan"]).astype(np.float16) for n in ("n1", "n2")})
    v.update({n: rng.normal(1, .1, 128).astype(np.float16) for n in ("nq", "nk")})
    return {**v, **packed}, {**v, **real}


def h3(rows, chan=256, head=4, unit=512):
    p = trio.Program.load(P + "/h3_layer.trio", chan=chan, head=head, unit=unit)
    c, s = angles(rows, 96)
    loud = (1 + 20 * (np.arange(rows) > rows * .9))[:, None].astype(np.float32)
    v = dict(x=rng.normal(0, 3, (rows, chan)).astype(np.float32) * loud, tag=rng.integers(0, 3, rows), mod=rng.normal(0, .3, (6, 3, chan)).astype(np.float16), cos=c, sin=s)
    H = head * 128
    return (p, *made(p, v, (("Q", chan, H), ("K", chan, H), ("V", chan, H), ("O", H, chan), ("G", chan, unit), ("U", chan, unit), ("D", unit, chan)), packers.h3w8), dict(slab=384, units=256))


def qwen(rows, chan=256, pair=2, head=4, unit=768, bits=4, group=64, bf=True):
    p = trio.Program.load(P + "/qwen3_layer.trio", chan=chan, pair=pair, head=head, unit=unit)
    c, s = angles(rows, 128)
    v = dict(x=rng.normal(0, 1, (rows, chan)).astype(np.float32), cos=c, sin=s)
    H, S = head * 128, pair * 128
    return (p, *made(p, v, (("Q", chan, H), ("K", chan, S), ("V", chan, S), ("O", H, chan), ("G", chan, unit), ("U", chan, unit), ("D", unit, chan)), lambda w: packers.mlx(w, bits, group, bf)), dict(slab=256, units=256))


def empty(shape, type_):
    """memory that begins at a page"""
    import mmap
    n = int(np.prod(shape))
    return np.frombuffer(mmap.mmap(-1, n * np.dtype(type_).itemsize), type_).reshape(shape)


def spun(p, v, sizes, alike, chan, three=False):
    """matrices stored spun; alike: those with the same signs; three: five weights in a byte"""
    packed, real = {}, {}
    seed = {n: i for i, names in enumerate(alike) for n in names.split()}
    for n, K, N in sizes:
        packed[n], real[n] = packers.ternary(rng.normal(0, 1 / np.sqrt(K), (K, N)).astype(np.float32), seed=seed[n])
        packed[n] = packers.three(packed[n]) if three else packed[n]
    v.update({n: rng.normal(1, .1, chan).astype(np.float16) for n in ("n1", "n2")})
    return packed, real, {n: (seed[n], 1024) for n in p.values if n in seed}


def linear(rows, block, same=False, three=False, chan=1024, key=4, head=8, unit=2048):
    """heads that hand a memory from row to row"""
    p, H, S = trio.Program.load(P + "/qwen35_linear.trio", chan=chan, key=key, head=head, near=4, unit=unit), head * 128, key * 128
    v = dict(x=rng.normal(0, 1, (rows, chan)).astype(np.float32), al=np.log(10 ** rng.uniform(-3, 0, head)).astype(np.float32), ab=rng.normal(0, 1, head).astype(np.float32), no=rng.normal(1, .1, 128).astype(np.float16),
             cq=rng.normal(0, .7, (key, 128, 4)).astype(np.float16), ck=rng.normal(0, .7, (key, 128, 4)).astype(np.float16), cv=rng.normal(0, .7, (head, 128, 4)).astype(np.float16))
    packed, real, basis = spun(p, v, (("Q", chan, 2 * S + H), ("Z", chan, H), ("O", H, chan), ("G", chan, unit), ("U", chan, unit), ("D", unit, chan)), ("Q K V A B" + " Z" * same, "Z" * (not same), "O", "G" + " U" * same, "U" * (not same), "D"), chan, three)
    q, w = packed["Q"], real["Q"]
    packed.update(K=q._replace(first=S), V=q._replace(first=2 * S))
    for n in "AB":
        packed[n], real[n] = packers.dense(rng.normal(0, 1 / np.sqrt(chan), (chan, head)).astype(np.float32), q)
    real.update(Q=w[:, :S].reshape(chan, key, 128), K=w[:, S:2 * S].reshape(chan, key, 128), V=w[:, 2 * S:].reshape(chan, head, 128), Z=real["Z"].reshape(chan, head, 128), O=real["O"].reshape(head, 128, chan))
    keep = empty((-(-rows // block) + 1, 3, 2 * S + H), np.float16), empty((head, 128, 128), np.float32)
    return p, {**v, **packed, "keep": keep}, {**v, **real}, dict(slab=1024, units=1024, eps=1e-6, keep=True, basis=basis)


def gated(rows, block, same=False, three=False, chan=1024, pair=2, head=4, unit=2048, d=256, turned=64):
    """heads that are twice as wide, look back and have gates"""
    p, H, S = trio.Program.load(P + "/qwen35_full.trio", chan=chan, pair=pair, head=head, d=d, unit=unit, turned=turned), head * d, pair * d
    c, s = angles(rows, turned)
    v = dict(x=rng.normal(0, 1, (rows, chan)).astype(np.float32), cos=c, sin=s, nq=rng.normal(1, .1, d).astype(np.float16), nk=rng.normal(1, .1, d).astype(np.float16))
    packed, real, basis = spun(p, v, (("Q", chan, 2 * H), ("K", chan, S), ("V", chan, S), ("O", H, chan), ("G", chan, unit), ("U", chan, unit), ("D", unit, chan)), ("Q Z" + " K V" * same, "K" * (not same), "V" * (not same), "O", "G" + " U" * same, "U" * (not same), "D"), chan, three)
    q, w = packed["Q"], real["Q"].reshape(chan, head, 2, d)
    packed.update(Q=q._replace(wide=d, step=2 * d), Z=q._replace(first=d, wide=d, step=2 * d))
    real.update(Q=w[:, :, 0], Z=w[:, :, 1], K=real["K"].reshape(chan, pair, d), V=real["V"].reshape(chan, pair, d), O=real["O"].reshape(head, d, chan))
    room = -(-rows // 64) * 64
    return p, {**v, **packed, "keep": (empty((pair, room, d), np.float16), empty((pair, room, d), np.float16))}, {**v, **real}, dict(slab=1024, units=1024, eps=1e-6, keep=True, basis=basis)


SETS = ("gpu", "cpu", "gpu+cpu", "gpu+ane", "cpu+ane", "all")
CASES = (   # name, how to make it, rows of a block, engines
    ("video layer, 256 rows", lambda: h3(256), 256, SETS), ("video layer, 4 blocks", lambda: h3(256), 64, SETS), ("video layer, 5 pieces", lambda: h3(256, unit=1280), 128, ("gpu", "all")),
    ("video layer, 300 rows", lambda: h3(300), 128, ("gpu", "all")), ("language layer, 192 rows, 4 bits", lambda: qwen(192), 192, SETS), ("language layer, 3 blocks", lambda: qwen(192), 64, SETS),
    ("language layer, 131 rows, 8 bits", lambda: qwen(131, bits=8, group=32, bf=False), 64, ("gpu", "all")),
    ("linear attention, 192 rows", lambda: linear(192, 192), 192, SETS), ("linear attention, 3 blocks", lambda: linear(150, 64, True, True), 64, ("gpu", "cpu", "gpu+ane", "all")),
    ("gated heads, 192 rows", lambda: gated(192, 192), 192, SETS), ("gated heads, 3 blocks", lambda: gated(150, 64, True, True), 64, ("gpu", "cpu", "gpu+ane", "all")))


def room_for(p, layers, room):
    """empty keys and values for some layers, memory that begins at a page"""
    import mmap
    n = p.sizes["pair"] * room * 128
    a = np.frombuffer(mmap.mmap(-1, layers * 2 * n * 2), np.float16).reshape(layers, 2, p.sizes["pair"], room, 128)
    return [tuple(a[i]) for i in range(layers)]
