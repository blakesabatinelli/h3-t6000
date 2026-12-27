#!/usr/bin/env python3
"""
ternary.py - how fast can this chip multiply one row of numbers with a ternary matrix? That is what writing one word of a ternary model is made of.

A 27B model has about 27 billion weights of -1, 0 or 1. MLX turns every one of them into a number and multiplies. The kernels here look up what
several inputs add up to instead, because a weight that is -1, 0 or 1 leaves only 243 possible sums for five inputs. Made-up weights, about 1 minute.
"""
import json, os, statistics, sys, time

import mlx.core as mx
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("TRIO_OUT") or os.path.normpath(os.path.join(HERE, "..", "results", "ternary"))
MODEL = 27.0e9                                                           # weights of the model


def say(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------------------------------------------------------------- kernels
# "three": 128 weights of an output are 26 bytes, each one five digits to the base of 3
#    w [chunks of 128 or 256 inputs][blocks of 32 outputs][words][32 outputs]       s [chunks][blocks][1 or 2][32] 16-bit scales
# All 243 sums five inputs can have are looked up in threadgroup memory: one load and one addition for five weights.
THREE = """
    const uint S = simdgroups_per_threadgroup, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint chunk = threadgroup_position_in_grid.x, part = threadgroup_position_in_grid.y;
    threadgroup half T[TABLES * 243];
    device const half *xc = x + chunk * (TABLES / 26u * 128u);
    if (lane < 27u) {
        const half d0 = half(lane % 3u) - 1.0h, d1 = half(lane / 3u % 3u) - 1.0h, d2 = half(lane / 9u) - 1.0h;
        for (uint t = sg; t < TABLES; t += S) {
            const uint g = t / 26u, i = t % 26u;
            device const half *v = xc + g * 128u + i * 5u;
            const half x3 = i < 25u ? v[3] : 0.0h, x4 = i < 25u ? v[4] : 0.0h, a = d0 * v[0] + d1 * v[1] + d2 * v[2];
            threadgroup half *to = T + t * 243u + lane;
            to[0]   = a - x3 - x4; to[27]  = a - x4; to[54]  = a + x3 - x4;
            to[81]  = a - x3;      to[108] = a;      to[135] = a + x3;
            to[162] = a - x3 + x4; to[189] = a + x4; to[216] = a + x3 + x4;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint first = part * BLOCKS;
    for (uint b = first + sg; b < min(first + BLOCKS, OUTS / 32u); b += S) {
        const uint at = chunk * (OUTS / 32u) + b;
        device const uchar4 *q = reinterpret_cast<device const uchar4 *>(w) + at * (WORDS * 32u) + lane;
        device const half *f = s + at * (TABLES / 26u * 32u) + lane;
        float a0 = 0.0f, a1 = 0.0f; uchar4 u;
LOOK        y[chunk * OUTS + b * 32u + lane] = a0 * float(f[0]) + (TABLES > 26 ? a1 * float(f[(TABLES / 26u - 1u) * 32u]) : 0.0f);
    }
"""


def look(tables):
    s = ""
    for i in range(-(-tables // 4)):
        s += f"        u = q[{i} * 32];" + "".join(f" a{(4 * i + j) // 26} += T[{4 * i + j} * 243 + u.{'xyzw'[j]}];" for j in range(4) if 4 * i + j < tables) + "\n"
    return s


# "shuffle": the 27 sums of three inputs fit into one register of a SIMD group, so no memory is needed. 43 fields of 5 bits in 7 words
SHUFFLE = """
    const uint lane = thread_index_in_simdgroup, group = threadgroup_position_in_grid.x;
    const half d0 = lane < 27u ? half(lane % 3u) - 1.0h : 0.0h, d1 = lane < 27u ? half(lane / 3u % 3u) - 1.0h : 0.0h, d2 = lane < 27u ? half(lane / 9u) - 1.0h : 0.0h;
    device const half *v = x + group * 128u;
    half T[43];
    #pragma unroll
    for (uint t = 0; t < 42u; ++t) T[t] = d0 * v[3u * t] + d1 * v[3u * t + 1u] + d2 * v[3u * t + 2u];
    T[42] = d0 * v[126] + d1 * v[127];
    const uint first = (threadgroup_position_in_grid.y * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup) * BLOCKS;
    for (uint b = first; b < min(first + BLOCKS, OUTS / 32u); ++b) {
        const uint at = group * (OUTS / 32u) + b;
        device const uint *q = w + at * 224u + lane;
        float a = 0.0f; uint last = 0u;
        #pragma unroll
        for (uint i = 0; i < 7u; ++i) {
            const uint u = q[i * 32u];
            #pragma unroll
            for (uint j = 0; j < 6u; ++j) a += simd_shuffle(T[i * 6u + j], ushort(u >> (5u * j) & 31u));
            last |= (u >> 30u) << (2u * i);
        }
        a += simd_shuffle(T[42], ushort(last & 31u));
        y[group * OUTS + b * 32u + lane] = a * float(s[at * 32u + lane]);
    }
"""
# only reads: nothing can be faster than this
READ = """
    device const uint4 *q = reinterpret_cast<device const uint4 *>(w) + thread_position_in_grid.x * 16u;
    uint4 a = uint4(0u);
    #pragma unroll
    for (uint i = 0; i < 16u; ++i) a ^= q[i];
    if ((a.x ^ a.y ^ a.z ^ a.w) == 12345u) y[0] = 1.0f;
"""


# ---------------------------------------------------------------------------------------------------------------------- formats
def as_mlx(t, s):
    """t [N][K] of 0, 1, 2 -> MLX's 2 bits"""
    q = t.reshape(len(t), -1, 4)
    w = q[..., 0] | q[..., 1] << 2 | q[..., 2] << 4 | q[..., 3] << 6
    return mx.array(np.ascontiguousarray(w)).view(mx.uint32), mx.array(s), mx.array(-s)


def as_three(t, s, tables):
    N, K = t.shape
    G = tables // 26
    u = np.ones((N, K // 128, 130), np.uint8)
    u[..., :128] = t.reshape(N, K // 128, 128)
    c = (u.reshape(N, K // 128, 26, 5) * np.array([1, 3, 9, 27, 81], np.uint8)).sum(-1).astype(np.uint8)                  # one byte for five weights
    words = -(-tables // 4)
    out = np.zeros((N, K // 128 // G, words * 4), np.uint8)
    out[..., :tables] = c.reshape(N, K // 128 // G, tables)
    w = out.view(np.uint32).reshape(N // 32, 32, -1, words).transpose(2, 0, 3, 1)
    return mx.array(np.ascontiguousarray(w).reshape(-1)), mx.array(np.ascontiguousarray(s.reshape(N // 32, 32, -1, G).transpose(2, 0, 3, 1)).reshape(-1))


def as_fields(t, s):
    N, K = t.shape
    u = np.ones((N, K // 128, 129), np.uint32)
    u[..., :128] = t.reshape(N, K // 128, 128)
    c = (u.reshape(N, K // 128, 43, 3) * np.array([1, 3, 9], np.uint32)).sum(-1).astype(np.uint32)
    w = np.zeros((N, K // 128, 7), np.uint32)
    for i in range(7):
        for j in range(6):
            w[..., i] |= c[..., 6 * i + j] << np.uint32(5 * j)
        w[..., i] |= (c[..., 42] >> np.uint32(2 * i) & np.uint32(3)) << np.uint32(30)
    return mx.array(np.ascontiguousarray(w.reshape(N // 32, 32, -1, 7).transpose(2, 0, 3, 1)).reshape(-1)), mx.array(np.ascontiguousarray(s.reshape(N // 32, 32, -1).transpose(2, 0, 1)).reshape(-1))


# ---------------------------------------------------------------------------------------------------------------------- ways
class Way:
    """tables: how many of them a threadgroup has. parts: the outputs are shared by so many threadgroups, each with `groups` SIMD groups"""
    made = {}

    def __init__(self, kind, tables=52, parts=2, groups=16, blocks=8, add=True):
        self.kind, self.tables, self.parts, self.groups, self.blocks, self.add = kind, tables, parts, groups, blocks, add
        self.name = dict(mlx="MLX", read="only reading").get(kind) or (f"lookups, {tables} tables, {parts} parts, {groups} SIMD groups" if kind == "three" else f"shuffles, {blocks} blocks a SIMD group") + ("" if add else ", not added up")

    def format(self):
        return "mlx" if self.kind == "mlx" else "fields" if self.kind == "shuffle" else f"three{self.tables}"

    def __call__(self, x, W, N, K):
        if self.kind == "mlx":
            w, s, b = W
            return mx.quantized_matmul(x[None], w, s, b, transpose=True, group_size=128, bits=2)[0]
        w, s = W
        if self.kind == "read":
            k = Way.made.setdefault("read", mx.fast.metal_kernel(name="trio_read", input_names=["w"], output_names=["y"], source=READ))
            return k(inputs=[w], grid=(w.size // 64, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(32,)], output_dtypes=[mx.float32])[0]
        blocks = -(-(N // 32) // self.parts) if self.kind == "three" else self.blocks
        chunks = K // 128 // (self.tables // 26) if self.kind == "three" else K // 128
        defs = dict(TABLES=f"{self.tables}u", WORDS=f"{-(-self.tables // 4)}u", OUTS=f"{N}u", BLOCKS=f"{blocks}u")
        key = f"{self.kind}_{'_'.join(str(v)[:-1] for v in defs.values())}"
        if key not in Way.made:
            head = "".join(f"#define {k} {v}\n" for k, v in defs.items())
            Way.made[key] = mx.fast.metal_kernel(name="trio_" + key, input_names=["x", "w", "s"], output_names=["y"], header=head, source=THREE.replace("LOOK", look(self.tables)) if self.kind == "three" else SHUFFLE)
        lanes = self.groups * 32
        rows = self.parts if self.kind == "three" else -(-(N // 32) // (blocks * self.groups))
        y = Way.made[key](inputs=[x, w, s], grid=(chunks * lanes, rows, 1), threadgroup=(lanes, 1, 1), output_shapes=[(chunks, N)], output_dtypes=[mx.float32])[0]
        return y.sum(0).astype(mx.float16) if self.add else y


def main():
    os.makedirs(OUT, exist_ok=True)
    rng, result, bad = np.random.default_rng(1), {}, 0
    say(f"  MLX {mx.__version__}, {mx.device_info().get('device_name', '')}" if hasattr(mx, "device_info") else "")
    make = lambda N, K: (rng.integers(0, 3, (N, K), np.uint8), (0.01 * (1 + rng.random((N, K // 128)))).astype(np.float16))
    formats = dict(mlx=as_mlx, three52=lambda t, s: as_three(t, s, 52), three26=lambda t, s: as_three(t, s, 26), fields=as_fields)
    # right?
    N, K = 640, 1024
    t, s = make(N, K)
    x = rng.normal(0, 1, K).astype(np.float16)
    want = ((t.astype(np.float64) - 1) * np.repeat(s.astype(np.float64), 128, 1)) @ x.astype(np.float64)
    for way in (Way("mlx"), Way("three"), Way("three", 26, 1, 5), Way("shuffle", groups=1), Way("shuffle", groups=4, blocks=3)):
        try:
            got = np.array(way(mx.array(x), formats[way.format()](t, s), N, K).astype(mx.float32), np.float64)
        except Exception as e:
            say(f"  {way.name:48} {e}")
            bad += 1
            continue
        off = float(np.linalg.norm(got - want) / np.linalg.norm(want))
        bad += not off < 2e-3
        say(f"  {way.name:48} {100 * off:.3f}% from exact{'' if off < 2e-3 else '   NOT OK'}")
        result.setdefault("right", {})[way.name] = off
    if "--check" in sys.argv:
        return bad
    # how fast? matrices of the model's sizes, several of each so that they do not fit into a cache
    ways = [Way("mlx"), Way("read")] + [Way("three", 52, p, g) for p, g in ((1, 32), (2, 16), (2, 32), (4, 8), (4, 16), (4, 32), (8, 8), (8, 16))] + [Way("three", 26, p, g) for p, g in ((1, 16), (1, 32), (2, 16), (4, 8))] + \
           [Way("shuffle", groups=1, blocks=b) for b in (8, 17, 34)] + [Way("three", 52, 4, 16, add=False)]
    shapes = (("feed-forward up", 17408, 5120, 6), ("feed-forward down", 5120, 17408, 6), ("in", 10240, 5120, 6))
    speeds = {}
    for what, N, K, M in shapes:
        t, s = make(N, K)
        x = mx.array(rng.normal(0, 1, K).astype(np.float16))
        say(f"  {what}: {N} outputs, {K} inputs")
        kept = {}
        for way in ways if what != "in" else sorted(ways, key=lambda v: speeds.get(v.name, 9))[:4] + ways[:2]:
            fm = way.format()
            if fm not in kept:
                kept.clear()
                one = formats[fm](t, s)
                kept[fm] = [tuple(a + 0 for a in one) for _ in range(M)]        # M copies, each with memory of its own
                mx.eval(kept[fm])
            W, times, again = kept[fm], [], []
            try:
                for n in range(12):
                    a = time.perf_counter()
                    mx.eval([way(x, v, N, K) for v in W])
                    times.append((time.perf_counter() - a) / M)
                for n in range(12):                                      # the same one all the time comes from the chip's cache: this is what the kernel itself can do
                    a = time.perf_counter()
                    mx.eval([way(x + i, W[0], N, K) for i in range(4)] if way.kind != "read" else [way(x, W[0], N, K)])
                    again.append((time.perf_counter() - a) / (4 if way.kind != "read" else 1))
            except Exception as e:
                say(f"    {way.name:48} {e}")
                continue
            sec, size, near = statistics.median(times[4:]), sum(a.nbytes for a in W[0]) if way.kind != "read" else W[0][0].nbytes, statistics.median(again[4:])
            whole = MODEL / (N * K) * sec
            speeds[way.name] = speeds.get(way.name, 0) + whole / 2 if what != "in" else speeds.get(way.name, 0)
            result.setdefault(what, {})[way.name] = dict(s=sec, near=near, bytes=size, all=times)
            say(f"    {way.name:48} {1000 * sec:6.2f} ms, {size / sec / 1e9:4.0f} GB/s ({1000 * near:5.2f} ms from the cache); all weights of the 27B model: {1000 * whole:4.0f} ms = {1 / whole:4.1f} words/s")
            with open(os.path.join(OUT, "ternary.json"), "w") as f:
                json.dump(result, f)
        kept.clear()
        mx.clear_cache()
    return bad


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
