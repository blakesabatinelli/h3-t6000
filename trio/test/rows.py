#!/usr/bin/env python3
"""
rows.py - how fast can this chip multiply a few rows of numbers with a ternary matrix? Checking several words at once is made of that.

One row of a model with 27 billion weights takes 52 ms, and so far every further row 23 ms more. But the weights are the same for all rows, and a
table can hold the sums of several rows next to each other, so one look into it could give several. Made-up weights, 1 minute.
"""
import json, os, statistics, sys, time

import mlx.core as mx
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("TRIO_OUT") or os.path.normpath(os.path.join(HERE, "..", "results", "rows"))
MODEL = 27.0e9                                                           # weights of the model
SHAPES = (("feed-forward up", 17408, 5120, 6), ("feed-forward down", 5120, 17408, 6))


def say(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------------------------------------------------------------- kernels
# w [inputs / 256][outputs / 32][13 words][32]: 52 bytes, each five digits to the base of 3 (the 26th and the 52nd: three)      s [..][..][2][32]
PHASES = {1: ((0, 13),), 2: ((0, 7), (7, 13)), 4: ((0, 3), (3, 6), (6, 9), (9, 13))}      # as many words at once as there is room for their tables


def look(rows, per):
    """`rows` rows at once: an entry of a table has their sums next to each other. per: blocks of 32 outputs a SIMD group adds up in registers"""
    H, F, phases = (("half", "float") if rows == 1 else (f"half{rows}", f"float{rows}")) + (PHASES[rows],)
    s = f"""
    const uint S = simdgroups_per_threadgroup, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint first = threadgroup_position_in_grid.y * BLOCKS + sg, some = threadgroup_position_in_grid.x, four = threadgroup_position_in_grid.z, limit = min((threadgroup_position_in_grid.y + 1u) * BLOCKS, N / 32u);
    threadgroup {H} T[{4 * max(b - a for a, b in phases)} * 243];
    const half d0 = half(lane % 3u) - 1.0h, d1 = half(lane / 3u % 3u) - 1.0h, d2 = half(lane / 9u) - 1.0h;
""" + "".join(f"    {F} a{j} = {F}(0.0f);\n" for j in range(per)) + f"""
    for (uint chunk = some * MANY; chunk < min((some + 1u) * MANY, K / 256u); ++chunk) {{
        device const {H} *v = reinterpret_cast<device const {H} *>(x) + four * K + chunk * 256u;
        const uint base = chunk * (N / 32u) + first;
"""
    for n, (a, b) in enumerate(phases):
        s += f"        {'threadgroup_barrier(mem_flags::mem_threadgroup);' if n else 'if (chunk != some * MANY) threadgroup_barrier(mem_flags::mem_threadgroup);'}\n" + f"""        if (lane < 27u) for (uint t = sg; t < {4 * (b - a)}u; t += S) {{
            const uint c = t + {4 * a}u, i = c % 26u, k = c / 26u * 128u + i * 5u;
            const {H} x3 = i < 25u ? v[k + 3u] : {H}(0.0h), x4 = i < 25u ? v[k + 4u] : {H}(0.0h), m = d0 * v[k] + d1 * v[k + 1u] + d2 * v[k + 2u];
            threadgroup {H} *to = T + t * 243u + lane;
            to[0]   = m - x3 - x4; to[27]  = m - x4; to[54]  = m + x3 - x4;
            to[81]  = m - x3;      to[108] = m;      to[135] = m + x3;
            to[162] = m - x3 + x4; to[189] = m + x4; to[216] = m + x3 + x4;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
"""
        for j in range(per):
            s += f"        if (first + {j}u * S < limit) {{\n            const uint at = base + {j}u * S; device const uchar4 *q = reinterpret_cast<device const uchar4 *>(w) + at * 416u + lane; device const half *f = s + at * 64u + lane;\n"
            s += "            const uchar4 " + ", ".join(f"u{i} = q[{i * 32}]" for i in range(a, b)) + ";\n"
            for g in sorted({(4 * i + z) // 26 for i in range(a, b) for z in range(4)}):
                terms = [f"{F}(T[{(4 * (i - a) + z) * 243} + u{i}.{'xyzw'[z]}])" for i in range(a, b) for z in range(4) if (4 * i + z) // 26 == g]
                s += f"            {F} e{g} = {terms[0]};" + "".join(f" e{g} += {t};" for t in terms[1:]) + f"\n            a{j} += e{g} * float(f[{32 * g}]);\n"
            s += "        }\n"
    s += "    }\n"
    for j in range(per):
        s += f"    if (first + {j}u * S < limit) reinterpret_cast<device PART *>(out)[(four * CHUNKS + some) * N + (first + {j}u * S) * 32u + lane] = PART(a{j});\n"
    return s


def split(rows, per):
    """a byte is taken apart: three digits have 27 sums, two have 9. Twice as many looks, but all 52 tables fit, for eight rows too"""
    R = rows // 4
    s = f"""
    const uint S = simdgroups_per_threadgroup, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint first = threadgroup_position_in_grid.y * BLOCKS + sg, some = threadgroup_position_in_grid.x, four = threadgroup_position_in_grid.z * {R}u, limit = min((threadgroup_position_in_grid.y + 1u) * BLOCKS, N / 32u);
    threadgroup half4 T[{R}][52 * 27];
    threadgroup half4 U[{R}][52 * 9];
    const half d0 = half(lane % 3u) - 1.0h, d1 = half(lane / 3u % 3u) - 1.0h, d2 = half(lane / 9u) - 1.0h;
""" + "".join(f"    float4 a{j}_{r} = float4(0.0f);\n" for j in range(per) for r in range(R)) + """
    for (uint chunk = some * MANY; chunk < min((some + 1u) * MANY, K / 256u); ++chunk) {
        const uint base = chunk * (N / 32u) + first;
        if (chunk != some * MANY) threadgroup_barrier(mem_flags::mem_threadgroup);
"""
    for r in range(R):
        s += f"""        if (lane < 27u) for (uint t = sg; t < 52u; t += S) {{
            const uint i = t % 26u; device const half4 *v = reinterpret_cast<device const half4 *>(x) + (four + {r}u) * K + chunk * 256u + t / 26u * 128u + i * 5u;
            T[{r}][t * 27u + lane] = d0 * v[0] + d1 * v[1] + d2 * v[2];
            if (lane < 9u) U[{r}][t * 9u + lane] = i < 25u ? d0 * v[3] + d1 * v[4] : half4(0.0h);
        }}
"""
    s += "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    for j in range(per):
        s += f"        if (first + {j}u * S < limit) {{\n            const uint at = base + {j}u * S; device const uchar4 *q = reinterpret_cast<device const uchar4 *>(w) + at * 416u + lane; device const half *f = s + at * 64u + lane; uchar4 u; uint h, l;\n"
        s += "".join(f"            float4 e{r}0 = float4(0.0f), e{r}1 = float4(0.0f);\n" for r in range(R))
        for i in range(13):
            s += f"            u = q[{i * 32}];\n"
            for z in range(4):
                c = 4 * i + z
                s += f"            h = uint(u.{'xyzw'[z]}) * 19u >> 9u; l = uint(u.{'xyzw'[z]}) - h * 27u;" + "".join(f" e{r}{c // 26} += float4(T[{r}][{c * 27} + l]) + float4(U[{r}][{c * 9} + h]);" for r in range(R)) + "\n"
        s += "".join(f"            a{j}_{r} += e{r}0 * float(f[0]) + e{r}1 * float(f[32]);\n" for r in range(R)) + "        }\n"
    s += "    }\n"
    for j in range(per):
        s += f"    if (first + {j}u * S < limit) {{" + "".join(f" reinterpret_cast<device PART *>(out)[((four + {r}u) * CHUNKS + some) * N + (first + {j}u * S) * 32u + lane] = PART(a{j}_{r});" for r in range(R)) + " }\n"
    return s


# what the module does now: every row for itself, and the weights are read again for each
NOW = """
    const uint S = simdgroups_per_threadgroup, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint chunk = threadgroup_position_in_grid.x, part = threadgroup_position_in_grid.y, row = threadgroup_position_in_grid.z;
    threadgroup half T[52 * 243];
    device const half *xc = x + row * K + chunk * 256u;
    if (lane < 27u) {
        const half d0 = half(lane % 3u) - 1.0h, d1 = half(lane / 3u % 3u) - 1.0h, d2 = half(lane / 9u) - 1.0h;
        for (uint t = sg; t < 52u; t += S) {
            const uint i = t % 26u;
            device const half *v = xc + t / 26u * 128u + i * 5u;
            const half x3 = i < 25u ? v[3] : 0.0h, x4 = i < 25u ? v[4] : 0.0h, a = d0 * v[0] + d1 * v[1] + d2 * v[2];
            threadgroup half *to = T + t * 243u + lane;
            to[0]   = a - x3 - x4; to[27]  = a - x4; to[54]  = a + x3 - x4;
            to[81]  = a - x3;      to[108] = a;      to[135] = a + x3;
            to[162] = a - x3 + x4; to[189] = a + x4; to[216] = a + x3 + x4;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint first = part * BLOCKS;
    for (uint b = first + sg; b < min(first + BLOCKS, N / 32u); b += S) {
        const uint at = chunk * (N / 32u) + b;
        device const uchar4 *q = reinterpret_cast<device const uchar4 *>(w) + at * 416u + lane;
        device const half *f = s + at * 64u + lane;
        float a0 = 0.0f, a1 = 0.0f; uchar4 u;
""" + "".join(f"        u = q[{i * 32}];" + "".join(f" a{(4 * i + j) // 26} += T[{(4 * i + j) * 243} + u.{'xyzw'[j]}];" for j in range(4)) + "\n" for i in range(13)) + """
        y[(row * (K / 256u) + chunk) * N + b * 32u + lane] = a0 * float(f[0]) + a1 * float(f[32]);
    }
"""
ADD = """
    const uint n = thread_position_in_grid.x, g = thread_position_in_grid.y;
    WIDE a = WIDE(0.0f);
    for (uint c = 0; c < CHUNKS; ++c) a += WIDE(reinterpret_cast<device const FROM *>(x)[(g * CHUNKS + c) * N + n]);
    STORE
"""
MADE = {}


def kernel(name, source, inputs, outputs, **sizes):
    key = "_".join([name, *(str(v) for v in sizes.values() if len(str(v)) < 12)])
    if key not in MADE:
        MADE[key] = mx.fast.metal_kernel(name="trio_rows_" + key, input_names=inputs, output_names=outputs, header="".join(f"#define {k} {f'{v}u' if isinstance(v, int) else v}\n" for k, v in sizes.items()), source=source)
    return MADE[key]


class Way:
    """kind: now, look or split. wide: rows an entry of a table has. S: SIMD groups in a threadgroup. most: blocks of outputs for each of them. many: chunks of 256 inputs a threadgroup adds up. part: type of these sums"""
    def __init__(self, kind, wide=1, S=16, most=8, many=1, part="half"):
        self.kind, self.wide, self.S, self.most, self.many, self.part = kind, wide, S, most, many, part
        self.name = "row by row, as now" if kind == "now" else f"{wide} row{'s' * (wide > 1)} a look{', bytes in two' * (kind == 'split')}, {S} SIMD groups x {most}, {many} chunk{'s' * (many > 1)}, {part}"

    def lay(self, x):
        """[rows][K] -> what this way reads"""
        r = -(-len(x) // self.wide) * self.wide
        if r > len(x):
            x = mx.concatenate([x, mx.zeros((r - len(x), x.shape[1]), x.dtype)])
        if self.kind == "now" or self.wide == 1:
            return x
        v = min(self.wide, 4)
        return mx.contiguous(x.reshape(-1, v, x.shape[1]).transpose(0, 2, 1))

    def __call__(self, x, W, N, K, rows):
        w, s = W
        if self.kind == "now":
            blocks, lanes, chunks, v = -(-(N // 32) // 4), 512, K // 256, 1
            y = kernel("now", NOW, ["x", "w", "s"], ["y"], K=K, N=N, BLOCKS=blocks)(inputs=[x, w, s], grid=(chunks * lanes, 4, rows), threadgroup=(lanes, 1, 1), output_shapes=[(rows, chunks, N)], output_dtypes=[mx.float32])[0]
            part, groups = "float", rows
        else:
            parts = -(-(N // 32) // (self.S * self.most))
            per = -(-(N // 32) // (self.S * parts))
            chunks, v, part = -(-(K // 256) // self.many), min(self.wide, 4), self.part
            tall = -(-rows // self.wide)
            groups = tall * (self.wide // v)
            T = part + (str(v) if v > 1 else "")
            y = kernel(f"{self.kind}{self.wide}", (look if self.kind == "look" else split)(self.wide, per), ["x", "w", "s"], ["out"], K=K, N=N, BLOCKS=per * self.S, MANY=self.many, CHUNKS=chunks, PART=T, GROUPS=self.S)(
                inputs=[x, w, s], grid=(chunks * self.S * 32, parts, tall), threadgroup=(self.S * 32, 1, 1), output_shapes=[(groups * v, chunks, N)], output_dtypes=[mx.float16 if part == "half" else mx.float32])[0]
        f = "" if v == 1 else str(v)
        store = " ".join(f"y[(g * {v}u + {i}u) * N + n] = half(a{'.' + 'xyzw'[i] if v > 1 else ''});" for i in range(v))
        return kernel("add", ADD.replace("STORE", store), ["x"], ["y"], CHUNKS=chunks, N=N, WIDE="float" + f, FROM=part + f)(
            inputs=[y], grid=(N, groups, 1), threadgroup=(256, 1, 1), output_shapes=[(groups * v, N)], output_dtypes=[mx.float16])[0]


def make(rng, N, K):
    """weights of -1, 0 and 1 as digits, scales, and the format"""
    t, s = rng.integers(0, 3, (N, K), np.uint8), (0.01 * (1 + rng.random((N, K // 128)))).astype(np.float16)
    u = np.ones((N, K // 128, 130), np.uint8)
    u[..., :128] = t.reshape(N, K // 128, 128)
    c = (u.reshape(N, K // 256, 52, 5) * np.array([1, 3, 9, 27, 81], np.uint8)).sum(-1).astype(np.uint8)
    w = np.ascontiguousarray(c).view(np.uint32).reshape(N // 32, 32, -1, 13).transpose(2, 0, 3, 1)
    return t, s, (mx.array(np.ascontiguousarray(w).reshape(-1)), mx.array(np.ascontiguousarray(s.reshape(N // 32, 32, -1, 2).transpose(2, 0, 3, 1)).reshape(-1)))


def main():
    os.makedirs(OUT, exist_ok=True)
    rng, result, bad = np.random.default_rng(1), {}, 0
    if hasattr(mx, "device_info"):
        say(f"  MLX {mx.__version__}, {mx.device_info().get('device_name', '')}")
    now = Way("now")
    check = [now, Way("look", 1), Way("look", 2), Way("look", 4), Way("look", 4, 8, 5, 2), Way("look", 4, 32, 4, 1, "float"), Way("split", 4), Way("split", 8, 16, 4), Way("split", 4, 16, 8, 3, "float")]
    N, K = 1280, 2560
    t, s, W = make(rng, N, K)
    x = rng.normal(0, 1, (6, K)).astype(np.float16)
    want = x.astype(np.float64) @ ((t.astype(np.float64) - 1) * np.repeat(s.astype(np.float64), 128, 1)).T
    for way in check:
        for rows in (1, 3, 6) if "--check" in sys.argv else (6,):
            try:
                got = np.array(way(way.lay(mx.array(x[:rows])), W, N, K, rows)[:rows].astype(mx.float32), np.float64)
            except Exception as e:
                say(f"  {way.name}: {str(e)[:600]}")
                bad += 1
                continue
            off = float(np.linalg.norm(got - want[:rows]) / np.linalg.norm(want[:rows]))
            bad += not off < 2e-3
            say(f"  {way.name:62} {rows} rows  {100 * off:.3f}% from exact{'' if off < 2e-3 else '   NOT OK'}")
            result.setdefault("right", {})[f"{way.name}, {rows}"] = off
    if "--check" in sys.argv:
        return bad
    plan = {1: [now, Way("look", 1, 16, 9), Way("look", 1, 16, 9, 2), Way("look", 1, 32, 5), Way("look", 4, 16, 8)],
            4: [now, Way("look", 2, 16, 8), Way("look", 4, 16, 8), Way("look", 4, 16, 8, part="float"), Way("look", 4, 16, 8, 2), Way("look", 4, 16, 8, 4), Way("look", 4, 16, 4), Way("look", 4, 32, 4), Way("look", 4, 8, 8), Way("split", 4, 16, 8), Way("split", 4, 16, 8, 2), Way("split", 4, 32, 4)]}
    best = {}
    for what, N, K, M in SHAPES:
        _, _, one = make(rng, N, K)
        W = [tuple(a + 0 for a in one) for _ in range(M)]                # M copies, each with memory of its own
        mx.eval(W)
        x = mx.array(rng.normal(0, 1, (32, K)).astype(np.float16))

        def measure(way, rows):
            """ms for all weights of the model"""
            a, times = way.lay(x[:rows]), []
            mx.eval(a)
            while len(times) < 9 or sum(times[1:]) < 0.15:               # long enough for the chip to reach its full speed
                q = time.perf_counter()
                mx.eval([way(a, v, N, K, rows) for v in W])
                times.append(time.perf_counter() - q)
            return 1000 * statistics.median(times[len(times) // 2:]) / M * MODEL / (N * K)

        say(f"  {what}: {N} outputs, {K} inputs. Milliseconds for all weights of a 27B model")
        for rows, ways in plan.items():
            for way in ways:
                try:
                    ms = measure(way, rows)
                except Exception as e:
                    say(f"    {way.name}: {str(e)[:300]}")
                    continue
                say(f"    {rows} row{'s' * (rows > 1)}  {way.name:62} {ms:6.1f} ms")
                result.setdefault(what, {})[f"{rows}: {way.name}"] = ms
                best.setdefault(rows, {}).setdefault(way.name, [way, 0])[1] += ms
            with open(os.path.join(OUT, "rows.json"), "w") as f:
                json.dump(result, f)
        if what == SHAPES[0][0]:
            some = sorted((v for v in best[4].values() if v[0].kind != "now"), key=lambda v: v[1])[:2]
            more = [now] + [v[0] for v in some] + [Way("split", 8, 16, 4), Way("split", 8, 32, 2)]
        for rows in (2, 3, 8, 16, 32):
            for way in more:
                if (way.wide > rows and rows > 1) or (way.kind == "now" and rows > 8):
                    if not (way.wide == 4 and rows == 3):
                        continue
                try:
                    ms = measure(way, rows)
                except Exception as e:
                    say(f"    {way.name}: {str(e)[:300]}")
                    continue
                say(f"    {rows} rows {way.name:62} {ms:6.1f} ms = {ms / rows:5.1f} a row")
                result.setdefault(what, {})[f"{rows}: {way.name}"] = ms
        with open(os.path.join(OUT, "rows.json"), "w") as f:
            json.dump(result, f)
        del W, x
        mx.clear_cache()
    return bad


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
