"""
signed.py - made for test/search.py: products with -1, 0 and 1 that need half the tables

The sums that five inputs can have come in pairs: turn every weight around and the sum has the other sign. So a table needs 122 entries instead of 243,
and a byte says which one, with the sign in its highest bit. Then all 52 tables of 256 inputs fit for two rows, and 26 of them for four.
A threadgroup may also do several pieces of the inputs one after the other and keep the sums of its outputs in registers in the meantime (hold): the
sums of parts go to memory less often.
"""
import functools

LIMIT = {1: 52, 2: 52, 4: 26}                                            # tables that fit


def names(wide):
    return "half" + str(wide) * (wide > 1), "float" + str(wide) * (wide > 1)


def tables(wide, count):
    """T for (chunk, piece): 122 sums for every byte"""
    H, _ = names(wide)
    return f"""
        if (lane < 27u) {{
            const half d0 = half(lane % 3u) - 1.0h, d1 = half(lane / 3u % 3u) - 1.0h, d2 = half(lane / 9u) - 1.0h;
            for (uint t = sg; t < {count}u; t += S) {{
                const uint c = piece * {count}u + t, i = c % 26u;
                device const {H} *y = v + chunk * 256u + c / 26u * 128u + i * 5u;
                const {H} x3 = i < 25u ? y[3] : {H}(0.0h), x4 = i < 25u ? y[4] : {H}(0.0h), m = d0 * y[0] + d1 * y[1] + d2 * y[2];
                threadgroup {H} *to = T + t * 122u + lane;
                if (lane >= 13u) to[-13] = m;
                to[14] = m + x3; to[41] = m - x3 + x4; to[68] = m + x4; to[95] = m + x3 + x4;
            }}
        }}
"""


def looks(wide, lo, hi, ahead=False, tag=""):
    """a0, a1 (inputs 0 - 127, 128 - 255) of block b, from the bytes lo .. hi. ahead: the words are there already"""
    _, F = names(wide)
    need, s = range(lo // 4, (hi - 1) // 4 + 1), ""
    if not ahead:
        s += f"            device const uchar4 *q{tag} = reinterpret_cast<device const uchar4 *>(w) + (chunk * (N / 32u) + b{tag}) * 416u + lane;\n"
    s += "".join(f"            {F} a{g}{tag} = {F}(0.0f);\n" for g in sorted({c // 26 for c in range(lo, hi)}))
    for i in need:
        if not ahead:
            s += f"            const uchar4 u{i}{tag} = q{tag}[{32 * i}];\n"
        s += "           "
        for z in range(4):
            c = 4 * i + z
            if lo <= c < hi:
                s += f" {{ const ushort c = u{i}{tag}.{'xyzw'[z]}; a{c // 26}{tag} += {F}(T[{(c - lo) * 122}u + (c & 127u)]) * float(as_type<half>(ushort(0x3c00u | (c & 128u) << 8))); }}"
        s += "\n"
    return s


HEAD = """
    const uint S = simdgroups_per_threadgroup, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup, set = threadgroup_position_in_grid.z;
    threadgroup {H} T[{count} * 122];
    device const {H} *v = reinterpret_cast<device const {H} *>(x) + set * K;
"""


@functools.lru_cache(None)
def program(wide, ahead=False):
    """a threadgroup does one piece of the inputs for BLOCKS blocks of 32 outputs"""
    H, F = names(wide)
    count = LIMIT[wide]
    pieces = 52 // count
    s = HEAD.format(H=H, count=count) + f"""
    const uint chunk = threadgroup_position_in_grid.x / {pieces}u, piece = threadgroup_position_in_grid.x % {pieces}u, first = threadgroup_position_in_grid.y * BLOCKS, end = min(first + BLOCKS, N / 32u);
    {{{tables(wide, count)}    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
"""
    fetch = "reinterpret_cast<device const uchar4 *>(w) + (chunk * (N / 32u) + {}) * 416u + lane"
    for p in range(pieces):
        lo, hi = p * count, (p + 1) * count
        need = range(lo // 4, (hi - 1) // 4 + 1)
        s += (f"    {'if' if p == 0 else 'else if'} (piece == {p}u) {{\n" if pieces > 1 else "    {\n")
        if ahead:
            s += f"        device const uchar4 *q = {fetch.format('min(first + sg, end - 1u)')};\n        uchar4 " + ", ".join(f"n{i} = q[{32 * i}]" for i in need) + ";\n"
        s += "        for (uint b = first + sg; b < end; b += S) {\n"
        if ahead:
            s += "            const uchar4 " + ", ".join(f"u{i} = n{i}" for i in need) + f";\n            q = {fetch.format('min(b + S, end - 1u)')};\n            " + " ".join(f"n{i} = q[{32 * i}];" for i in need) + "\n"
        s += "            device const half *f = s + (chunk * (N / 32u) + b) * 64u + lane;\n" + looks(wide, lo, hi, ahead)
        s += f"            reinterpret_cast<device {H} *>(y)[(set * CHUNKS + threadgroup_position_in_grid.x) * N + b * 32u + lane] = {H}(" + " + ".join(f"a{g} * float(f[{32 * g}])" for g in sorted({c // 26 for c in range(lo, hi)})) + ");\n        }\n    }\n"
    return s


@functools.lru_cache(None)
def holding(wide, blocks):
    """a threadgroup does HOLD pieces one after the other, and every SIMD group keeps the sums of `blocks` blocks of 32 outputs in registers"""
    H, F = names(wide)
    count = LIMIT[wide]
    pieces = 52 // count
    s = HEAD.format(H=H, count=count) + f"""
    const uint first = threadgroup_position_in_grid.y * S * {blocks}u + sg, from = threadgroup_position_in_grid.x * HOLD;
""" + "".join(f"    {F} sum{i} = {F}(0.0f);\n" for i in range(blocks)) + f"""    for (uint part = from; part < min(from + HOLD, K / 256u * {pieces}u); ++part) {{
        const uint chunk = part / {pieces}u, piece = part % {pieces}u;{tables(wide, count)}        threadgroup_barrier(mem_flags::mem_threadgroup);
"""
    for p in range(pieces):
        lo, hi = p * count, (p + 1) * count
        s += (f"        {'if' if p == 0 else 'else if'} (piece == {p}u) {{\n" if pieces > 1 else "        {\n")
        for i in range(blocks):
            s += f"            {{ const uint b = min(first + {i}u * S, N / 32u - 1u);\n            device const half *f = s + (chunk * (N / 32u) + b) * 64u + lane;\n" + looks(wide, lo, hi) + f"            sum{i} += " + " + ".join(f"a{g} * float(f[{32 * g}])" for g in sorted({c // 26 for c in range(lo, hi)})) + "; }\n"
        s += "        }\n"
    s += "        threadgroup_barrier(mem_flags::mem_threadgroup);\n    }\n"
    for i in range(blocks):
        s += f"    if (first + {i}u * S < N / 32u) reinterpret_cast<device {H} *>(y)[(set * CHUNKS + threadgroup_position_in_grid.x) * N + (first + {i}u * S) * 32u + lane] = {H}(sum{i});\n"
    return s


def look(five, mx, x, w, s, K, N, wide, hold, S, blocks, ahead):
    """x [sets][K][wide] times a matrix -> [sets * wide][N]. hold 0: a threadgroup does one piece and `blocks` blocks a SIMD group at most"""
    all_, B = K // 256 * (52 // LIMIT[wide]), N // 32
    parts, pieces = max(1, -(-B // (S * blocks))), -(-all_ // max(hold, 1))
    if hold:
        y = five.kernel(f"held{wide}_{blocks}", holding(wide, blocks), ["x", "w", "s"], ["y"], K=K, N=N, HOLD=hold, CHUNKS=pieces)
    else:
        y = five.kernel(f"signed{wide}{'_ahead' * ahead}", program(wide, ahead), ["x", "w", "s"], ["y"], K=K, N=N, BLOCKS=-(-B // parts), CHUNKS=pieces)
    y = y(inputs=[x, w, s], grid=(pieces * S * 32, parts, len(x)), threadgroup=(S * 32, 1, 1), output_shapes=[(len(x), pieces, N * wide)], output_dtypes=[mx.float16])[0]
    return five.add(y, wide, pieces, N)
