"""
signed.py - made for test/search.py: products with -1, 0 and 1 that need half the tables

The sums that five inputs can have come in pairs: turn every weight around and the sum has the other sign. So a table needs 122 entries instead of 243,
and a byte says which one, with the sign in its highest bit. Nothing has to be divided to find a place in a table, which is what costs the most today
(three.. in five.py), and all 52 tables of 256 inputs fit for two rows, 26 of them for four.

    half     entries are 16-bit numbers: 1 or 2 rows an entry with 52 tables, 4 rows with 26
    byte     entries are 8-bit numbers next to each other, added as whole numbers: 4 rows with 52 tables, 8 with 26. Not exact: 0.5 to 1% noise
    sets     first the same weights for all sets of rows, then the next weights: they are still near the GPU's cores
"""
import functools

WAYS = {("half", 1): 52, ("half", 2): 52, ("half", 4): 26, ("byte", 4): 52, ("byte", 8): 26}      # tables that fit


def names(wide):
    return "half" + str(wide) * (wide > 1), "float" + str(wide) * (wide > 1)


@functools.lru_cache(None)
def program(kind, wide, ahead=False, sets=False):
    """a threadgroup does one piece of the inputs for BLOCKS blocks of 32 outputs"""
    count = WAYS[kind, wide]
    pieces, half = 52 // count, kind == "half"
    H, F = names(wide if half else 4)
    parts = 1 if half or wide == 4 else 2                                # an entry of 8 rows is two words of 4
    T = H if half else "uint" + "2" * (parts == 2)
    x, y, z = ("y", "z", "x") if sets else ("x", "y", "z")
    s = f"""
    const uint S = simdgroups_per_threadgroup, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint chunk = threadgroup_position_in_grid.{x} / {pieces}u, piece = threadgroup_position_in_grid.{x} % {pieces}u, first = threadgroup_position_in_grid.{y} * BLOCKS, set = threadgroup_position_in_grid.{z};
    const uint end = min(first + BLOCKS, N / 32u);
    threadgroup {T} T[{count * 122}];
"""
    v = "reinterpret_cast<device const {} *>(x) + set * K + chunk * 256u".format(H) if parts == 1 else "reinterpret_cast<device const half4 *>(x) + (set * K + chunk * 256u) * 2u"
    s += f"    device const {H} *v = {v};\n"
    if not half:                                                         # the largest sum there can be, for every row and every 128 inputs
        s += f"    float4 most[{max(1, count // 26)}][{parts}];\n    for (uint g = 0; g < {max(1, count // 26)}u; ++g) for (uint p = 0; p < {parts}u; ++p) {{\n"
        s += f"        const uint c = (piece * {count}u) / 26u + g;\n        float4 m = float4(1e-9f);\n        if (lane < 26u) for (uint i = 0; i < (lane < 25u ? 5u : 3u); ++i) m += float4(abs(v[(c * 128u + lane * 5u + i) * {parts}u + p]));\n"
        s += "        most[g][p] = simd_max(m);\n    }\n"
    s += f"""    if (lane < 27u) {{
        const half d0 = half(lane % 3u) - 1.0h, d1 = half(lane / 3u % 3u) - 1.0h, d2 = half(lane / 9u) - 1.0h;
        for (uint t = sg; t < {count}u; t += S) {{
            const uint c = piece * {count}u + t, i = c % 26u;
            threadgroup {T} *to = T + t * 122u + lane;
"""
    if half:
        s += f"""            device const {H} *y = v + c / 26u * 128u + i * 5u;
            const {H} x3 = i < 25u ? y[3] : {H}(0.0h), x4 = i < 25u ? y[4] : {H}(0.0h), m = d0 * y[0] + d1 * y[1] + d2 * y[2];
            if (lane >= 13u) to[-13] = m;
            to[14] = m + x3; to[41] = m - x3 + x4; to[68] = m + x4; to[95] = m + x3 + x4;
"""
    else:
        dot = lambda p: "" if parts == 1 else ".x" if p == 0 else ".y"
        for p in range(parts):
            s += f"""            {{
                device const half4 *y = v + (c / 26u * 128u + i * 5u) * {parts}u + {p}u;
                const float4 f = 0.5f / most[t / 26u][{p}], x3 = i < 25u ? float4(y[{3 * parts}]) * f : float4(0.0f), x4 = i < 25u ? float4(y[{4 * parts}]) * f : float4(0.0f);
                const float4 m = float4(d0 * y[0] + d1 * y[{parts}] + d2 * y[{2 * parts}]) * f + 0.5f;
                if (lane >= 13u) to[-13]{dot(p)} = pack_float_to_unorm4x8(m);
                to[14]{dot(p)} = pack_float_to_unorm4x8(m + x3); to[41]{dot(p)} = pack_float_to_unorm4x8(m - x3 + x4); to[68]{dot(p)} = pack_float_to_unorm4x8(m + x4); to[95]{dot(p)} = pack_float_to_unorm4x8(m + x3 + x4);
            }}
"""
    s += "        }\n    }\n    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    fetch = "reinterpret_cast<device const uchar4 *>(w) + (chunk * (N / 32u) + {}) * 416u + lane"
    for p in range(pieces):
        lo, hi = p * count, (p + 1) * count
        need, groups = range(lo // 4, (hi - 1) // 4 + 1), sorted({c // 26 for c in range(lo, hi)})
        s += (f"    {'if' if p == 0 else 'else if'} (piece == {p}u) {{\n" if pieces > 1 else "    {\n")
        if ahead:
            s += f"        device const uchar4 *q = {fetch.format('min(first + sg, end - 1u)')};\n        uchar4 " + ", ".join(f"n{i} = q[{32 * i}]" for i in need) + ";\n"
        s += "        for (uint b = first + sg; b < end; b += S) {\n"
        if ahead:
            s += "            const uchar4 " + ", ".join(f"u{i} = n{i}" for i in need) + f";\n            q = {fetch.format('min(b + S, end - 1u)')};\n            " + " ".join(f"n{i} = q[{32 * i}];" for i in need) + "\n"
        else:
            s += f"            device const uchar4 *q = {fetch.format('b')};\n"
        s += "            device const half *f = s + (chunk * (N / 32u) + b) * 64u + lane;\n"
        for g in groups:
            s += f"            {F} a{g} = {F}(0.0f);\n" if half else "".join(f"            uint2 a{g}{k} = uint2(0u);\n            ushort2 l{g}{k} = ushort2(0);\n" for k in range(parts))
        for i in need:
            if not ahead:
                s += f"            const uchar4 u{i} = q[{32 * i}];\n"
            s += "           "
            for z in range(4):
                c = 4 * i + z
                if not lo <= c < hi:
                    continue
                g, look = c // 26, f"T[{(c - lo) * 122}u + (c & 127u)]"
                if half:
                    s += f" {{ const ushort c = u{i}.{'xyzw'[z]}; a{g} += {F}({look}) * (c > 127u ? -1.0f : 1.0f); }}"
                else:
                    s += f" {{ const ushort c = u{i}.{'xyzw'[z]}; const {T} t = {look} ^ {T}(c > 127u ? 0xffffffffu : 0u);"
                    for k in range(parts):
                        s += f" const ushort2 h{k} = as_type<ushort2>(t{'' if parts == 1 else '.xy'[0] + 'xy'[k]}); a{g}{k} += uint2(h{k}); l{g}{k} += h{k} & ushort2(255);"
                    s += " }"
            s += "\n"
        out = f"reinterpret_cast<device {'half4' if not half else H} *>(y)[((set * CHUNKS + threadgroup_position_in_grid.{x}) * N + b * 32u + lane)"
        if half:
            s += f"            {out}] = {H}({' + '.join(f'a{g} * float(f[{32 * g}])' for g in groups)});\n"
        else:                                                            # l: rows 0 and 2, a - l: 256 times rows 1 and 3
            for k in range(parts):
                s += "            {\n" + "".join(f"                const uint2 e{g} = (a{g}{k} - uint2(l{g}{k})) >> 8u;\n                const float4 r{g} = (float4(float(l{g}{k}.x), float(e{g}.x), float(l{g}{k}.y), float(e{g}.y)) - {127.5 * 26}f) * most[{g - groups[0]}][{k}] * (float(f[{32 * g}]) * {1 / 127.5!r}f);\n" for g in groups)
                s += f"                {out} * {parts}u + {k}u] = half4({' + '.join(f'r{g}' for g in groups)});\n            }}\n"
        s += "        }\n    }\n"
    return s


SUM8 = """
    const uint n = thread_position_in_grid.x, g = thread_position_in_grid.y;
    float4 a = float4(0.0f), b = float4(0.0f);
    for (uint c = 0; c < CHUNKS; ++c) { device const half4 *p = reinterpret_cast<device const half4 *>(x) + ((g * CHUNKS + c) * N + n) * 2u; a += float4(p[0]); b += float4(p[1]); }
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) { y[(g * 8u + i) * N + n] = half(a[i]); y[(g * 8u + 4u + i) * N + n] = half(b[i]); }
"""


def look(five, mx, x, w, s, K, N, kind, wide, sets, S, blocks, ahead):
    """x [sets][K][wide] times a matrix -> [sets * wide][N]"""
    B, pieces = N // 32, K // 256 * (52 // WAYS[kind, wide])
    parts = max(1, -(-B // (S * blocks)))
    y = five.kernel(f"{kind}{wide}{'_ahead' * ahead}{'_sets' * sets}", program(kind, wide, ahead, sets), ["x", "w", "s"], ["y"], K=K, N=N, BLOCKS=-(-B // parts), CHUNKS=pieces)(
        inputs=[x, w, s], grid=(len(x) * S * 32, pieces, parts) if sets else (pieces * S * 32, parts, len(x)), threadgroup=(S * 32, 1, 1), output_shapes=[(len(x), pieces, N * wide)], output_dtypes=[mx.float16])[0]
    if wide < 8:
        return five.add(y, wide, pieces, N)
    return five.kernel("add8", SUM8, ["x"], ["y"], CHUNKS=pieces, N=N)(
        inputs=[y], grid=(N, len(y), 1), threadgroup=(256, 1, 1), output_shapes=[(len(y) * 8, N)], output_dtypes=[mx.float16])[0]
