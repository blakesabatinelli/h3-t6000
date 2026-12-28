"""
five.py - matrices of -1, 0 and 1 for mlx_lm: five weights in a byte, and products made of looking things up.

MLX stores such a matrix with 2 bits a weight, turns every one of them into a number and multiplies. But five inputs with weights of -1, 0 or 1 can
only add up to 3^5 = 243 different sums. All of them are computed once and put into fast memory; then a byte is a place in that table, and one load
and one addition do the work of five products. The matrix is also a fifth smaller: 26 bytes for 128 weights instead of 32, and no biases.

    w [inputs / 256][outputs / 32][13][32] words: 52 bytes for 256 inputs, 32 outputs next to each other
    s [inputs / 256][outputs / 32][EACH] scales: 64, one for 128 inputs, or 32 if two of them are always the same. Then there is less to read
"""
import functools, json, os, re

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_unflatten

# the fastest ways to multiply, up to so many rows: kind, rows an entry of a table has, SIMD groups of a threadgroup, blocks of 32 outputs each of them
# does at most, ahead. Measured on an M1 Pro (test/search.py); what was measured on this Mac goes first (build/ways.json)
WAYS = [[1, "full", 1, 8, 9, True], [2, "full", 2, 16, 9, False], [4, "three", 4, 16, 9, False], [11, "three", 4, 16, 17, False], [64, "three", 4, 8, 25, False]]
ROWS = 128                                                               # so many rows at once
MEASURED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "build", "ways.json")


def measured(what, otherwise):
    """what this Mac found out about itself"""
    try:
        return json.load(open(MEASURED)).get(what) or otherwise
    except (OSError, ValueError):
        return otherwise


WAYS = measured("ways", WAYS)

PACK = """
    const uint lane = thread_index_in_simdgroup, chunk = threadgroup_position_in_grid.x, block = threadgroup_position_in_grid.y, n = block * 32u + lane;
    device const uint *q = w + n * (K / 16u) + chunk * 16u;
    uint wrong = 0u, word = 0u;
    for (uint i = 0; i < 52u; ++i) {
        const uint g = i / 26u, k = i % 26u, first = g * 128u + k * 5u;
        const float s = float(scales[n * (K / 128u) + chunk * 2u + g]), b = float(biases[n * (K / 128u) + chunk * 2u + g]);
        const int zero = s == 0.0f ? 0 : int(rint(b / s));                // the code that stands for 0 is -zero
        if (s != 0.0f && fabs(b - float(zero) * s) > 1e-3f * fabs(s)) wrong |= 1u;
        uint code = k < 25u ? 0u : 4u;                                   // there are no inputs 128 and 129
        for (uint j = k < 25u ? 5u : 3u; j-- > 0u;) {
            const uint at = first + j;
            const int d = s == 0.0f ? 1 : int(q[at / 16u] >> (2u * (at % 16u)) & 3u) + zero + 1;
            if (d < 0 || d > 2) wrong |= 1u;
            code = code * 3u + uint(clamp(d, 0, 2));
        }
        word |= code << (8u * (i % 4u));
        if (i % 4u == 3u) { out[((chunk * (N / 32u) + block) * 13u + i / 4u) * 32u + lane] = word; word = 0u; }
        if (k == 0u) outs[((chunk * (N / 32u) + block) * 2u + g) * 32u + lane] = s;
        if (k == 0u && g == 1u && s != float(scales[n * (K / 128u) + chunk * 2u])) wrong |= 2u;
    }
    if (wrong & 1u) bad[0] = 1u;
    if (wrong & 2u) bad[1] = 1u;
"""
# signs, then Walsh-Hadamard in blocks of 1024: 256 threads, each with four numbers
SPIN = """
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, c = sg * 32u + lane, at = threadgroup_position_in_grid.y * K + threadgroup_position_in_grid.x * 1024u;
    threadgroup float all[4][8][32];
    float v[4];
    for (uint i = 0; i < 4u; ++i) v[i] = float(x[at + i * 256u + c]) * float(signs[threadgroup_position_in_grid.x * 1024u + i * 256u + c]);
    { const float a = v[0] + v[1], b = v[0] - v[1], e = v[2] + v[3], f = v[2] - v[3]; v[0] = a + e; v[1] = b + f; v[2] = a - e; v[3] = b - f; }
    for (uint i = 0; i < 4u; ++i) {
        float a = v[i];
        #pragma unroll
        for (uint k = 0; k < 5u; ++k) { const float b = simd_shuffle_xor(a, ushort(1u << k)); a = (lane >> k & 1u) ? b - a : a + b; }
        all[i][sg][lane] = a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < 4u; ++i) {
        float a = 0.0f;
        #pragma unroll
        for (uint k = 0; k < 8u; ++k) { const float b = all[i][k][lane]; a += popcount(k & sg) & 1u ? -b : b; }
        y[PLACE] = half(a * 0.03125f);
    }
"""
SPUN = "((threadgroup_position_in_grid.y / WIDE) * K + threadgroup_position_in_grid.x * 1024u + i * 256u + c) * WIDE + threadgroup_position_in_grid.y % WIDE"      # WIDE rows next to each other

KINDS = {"full": 1.0, "half": 1.0, "three": 1.5, "split": 2.0}            # looks for a byte


@functools.lru_cache(None)
def program(kind, wide, ahead=0, calm=0, some=False):
    """An entry of a table has the sums of `wide` rows next to each other, so one look gives them all: 1, 2 or 4.
    full: a byte is looked up at once, 243 entries. There is room for 52, 26 or 13 such tables, so a threadgroup does the whole chunk, half or a
    quarter of it, and writes a sum for every output each time.
    half: the same with half a table: turn every weight around and the sum has the other sign. The larger one of c and 242 - c says where to look,
    and whether c is below 121 says the sign. 52, 52 or 26 tables.
    three: the ten digits of two bytes are looked up as 4 + 3 + 3, 81 + 27 + 27 entries. A few more looks, but the whole chunk fits, also for four
    rows. Writing sums takes longer than looking.
    split: 3 + 2 digits, 27 + 9 entries.
    ahead: 0: a block's weights are fetched when they are needed. 1: before the block before is worked on. 2: all at once, just before
    calm: so many words of weights (four bytes) are looked up and added before the next looks begin. Otherwise Apple's compiler does all looks of a block
    first, and needs so many registers that only half as many threads fit into a core. 0: it may
    some: only the first some[0] blocks of 32 outputs, some[1] for a threadgroup"""
    pieces = {"full": wide, "half": max(1, wide // 2)}.get(kind, 1)
    H, F = "half" + str(wide) * (wide > 1), "float" + str(wide) * (wide > 1)
    entries = {"full": 243, "half": 122, "three": 135, "split": 36}[kind]
    room = {"full": 52 // pieces * 243, "half": 52 // pieces * 122 + 121, "three": 26 * 135, "split": 52 * 36}[kind]
    s = f"""
    const uint S = simdgroups_per_threadgroup, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint chunk = threadgroup_position_in_grid.x / {pieces}u, piece = threadgroup_position_in_grid.x % {pieces}u, first = threadgroup_position_in_grid.y * BLOCKS, set = threadgroup_position_in_grid.z;
    const uint end = min(first + BLOCKS, {'some[0]' if some else 'N / 32u'});
    threadgroup {H} T[{room}];
    device const {H} *v = reinterpret_cast<device const {H} *>(x) + set * K + chunk * 256u;
    if (lane < 27u) {{
        const half d0 = half(lane % 3u) - 1.0h, d1 = half(lane / 3u % 3u) - 1.0h, d2 = half(lane / 9u) - 1.0h;
"""
    if kind in ("full", "half"):
        s += f"""        for (uint t = sg; t < {52 // pieces}u; t += S) {{
            const uint c = piece * {52 // pieces}u + t, i = c % 26u;
            device const {H} *y = v + c / 26u * 128u + i * 5u;
            const {H} x3 = i < 25u ? y[3] : {H}(0.0h), x4 = i < 25u ? y[4] : {H}(0.0h), m = d0 * y[0] + d1 * y[1] + d2 * y[2];
"""
        s += f"""            threadgroup {H} *to = T + t * 243u + lane;
            to[0]   = m - x3 - x4; to[27]  = m - x4; to[54]  = m + x3 - x4;
            to[81]  = m - x3;      to[108] = m;      to[135] = m + x3;
            to[162] = m - x3 + x4; to[189] = m + x4; to[216] = m + x3 + x4;
        }}
""" if kind == "full" else f"""            threadgroup {H} *to = T + t * 122u + 121u + lane;
            if (lane >= 13u) to[-13] = m;
            to[14] = m + x3; to[41] = m - x3 + x4; to[68] = m + x4; to[95] = m + x3 + x4;
        }}
"""
    elif kind == "three":
        s += f"""        for (uint t = sg; t < 26u; t += S) {{
            const uint i = t % 13u;
            device const {H} *y = v + t / 13u * 128u + i * 10u;
            const {H} m = d0 * y[0] + d1 * y[1] + d2 * y[2], x8 = i < 12u ? y[8] : {H}(0.0h), x9 = i < 12u ? y[9] : {H}(0.0h);
            threadgroup {H} *to = T + t * 135u + lane;
            to[0] = m - y[3]; to[27] = m; to[54] = m + y[3];
            to[81] = d0 * y[4] + d1 * y[5] + d2 * y[6];
            to[108] = d0 * y[7] + d1 * x8 + d2 * x9;
        }}
"""
    else:
        s += f"""        for (uint t = sg; t < 52u; t += S) {{
            const uint i = t % 26u;
            device const {H} *y = v + t / 26u * 128u + i * 5u;
            threadgroup {H} *to = T + t * 36u + lane;
            to[0] = d0 * y[0] + d1 * y[1] + d2 * y[2];
            if (lane < 9u) to[27] = i < 25u ? d0 * y[3] + d1 * y[4] : {H}(0.0h);
        }}
"""
    s += "    }\n    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    U = "uint" if calm or ahead == 2 else "uchar4"                       # four bytes in one register, or taken apart by the load itself
    fetch = f"reinterpret_cast<device const {U} *>(w) + (chunk * (N / 32u) + {{}}) * 416u + lane"
    tie = "tie + " if calm else ""
    for p in range(pieces):
        lo, hi = p * 52 // pieces, (p + 1) * 52 // pieces
        need = range(lo // 4, (hi - 1) // 4 + 1)                         # the words these bytes are in
        s += (f"    {'if' if p == 0 else 'else if'} (piece == {p}u) {{\n" if pieces > 1 else "    {\n")
        if ahead == 1:
            s += f"        device const {U} *q = {fetch.format('min(first + sg, end - 1u)')};\n        {U} " + ", ".join(f"n{i} = q[{32 * i}]" for i in need) + ";\n"
        s += "        for (uint b = first + sg; b < end; b += S) {\n"
        if ahead == 1:
            s += f"            const {U} " + ", ".join(f"w{i} = n{i}" for i in need) + f";\n            q = {fetch.format('min(b + S, end - 1u)')};\n            " + " ".join(f"n{i} = q[{32 * i}];" for i in need) + "\n"
        else:
            s += f"            device const {U} *q = {fetch.format('b')};\n"
        if ahead == 2:
            s += f"            const {U} " + ", ".join(f"w{i} = q[{32 * i}]" for i in need) + ";\n"
        s += "            device const half *f = s + (chunk * (N / 32u) + b) * EACH + lane;\n"
        groups = sorted({c // 26 for c in range(lo, hi)})
        s += "".join(f"            {F} a{g} = {F}(0.0f);\n" for g in groups) + "            uint tie = 0u;\n" * bool(calm)
        for n, i in enumerate(need):
            s += f"            {{ const uchar4 u = {'as_type<uchar4>(' * (U == 'uint')}{f'w{i}' if ahead else f'q[{32 * i}]'}{')' * (U == 'uint')};"
            for z in range(4):
                c = 4 * i + z
                if not lo <= c < hi:
                    continue
                byte, a = f"u.{'xyzw'[z]}", f"a{c // 26}"
                if kind == "full":
                    s += f" {a} += {F}(T[{tie}{(c - lo) * 243}u + {byte}]);"
                elif kind == "half":
                    s += f" {{ const ushort c = {byte}, e = max(c, ushort(242 - c)); {a} += {F}(T[{tie}{(c - lo) * 122}u + e]) * (c < 121 ? -1.0f : 1.0f); }}"
                elif kind == "split":
                    s += f" {{ const ushort c = {byte}, h = ushort(c * 19u) >> 9u, l = c - h * 27u; {a} += {F}(T[{tie}{c * 36}u + l]); {a} += {F}(T[{tie}{c * 36 + 27}u + h]); }}"
                elif z % 2 == 0:
                    s += f" {{ const ushort c = {byte}, e = u.{'xyzw'[z + 1]}, h = ushort(c * 203u) >> 14u, l = c - h * 81u, j = ushort(e * 57u) >> 9u, k = h + (e - j * 9u) * 3u; {a} += {F}(T[{tie}{c // 2 * 135}u + l]); {a} += {F}(T[{tie}{c // 2 * 135 + 81}u + k]); {a} += {F}(T[{tie}{c // 2 * 135 + 108}u + j]); }}"
            s += " }\n"
            if calm and n % calm == calm - 1 and i != need[-1]:          # never more than 1e30, but only the GPU knows: the next places wait for this sum
                s += f"            tie = uint(a{(4 * i + 3) // 26 if (4 * i + 3) // 26 in groups else groups[-1]}{'.x' * (wide > 1)} > 1e30f);\n"
        s += f"            reinterpret_cast<device {H} *>(y)[(set * CHUNKS + threadgroup_position_in_grid.x) * N + b * 32u + lane] = {H}({' + '.join(f'a{g} * float(f[{g}u * (EACH - 32u)])' for g in groups)});\n        }}\n    }}\n"
    return s


@functools.lru_cache(None)
def summing(wide):
    """[sets][chunks][N][wide] -> [sets * wide][N]"""
    v = str(wide) * (wide > 1)
    return f"""
    const uint n = thread_position_in_grid.x, g = thread_position_in_grid.y;
    float{v} a = float{v}(0.0f);
    for (uint c = 0; c < CHUNKS; ++c) a += float{v}(reinterpret_cast<device const half{v} *>(x)[(g * CHUNKS + c) * N + n]);
""" + "    " + " ".join(f"y[(g * {wide}u + {i}u) * N + n] = half(a{'.' + 'xyzw'[i] if v else ''});" for i in range(wide)) + "\n"


KERNELS = {}
READY = mx.metal.is_available()


def kernel(name, source, inputs, outputs, before="", first="", **sizes):
    """before: functions of its own. first: what has to come before everything else"""
    key = "_".join([name, *(str(v) for v in sizes.values())])
    if key not in KERNELS:
        head = "".join(f"#define {k} {f'{v}u' if isinstance(v, int) else v}\n" for k, v in sizes.items()) + before
        KERNELS[key] = mx.fast.metal_kernel(name="trio_" + re.sub(r"\W", "_", key), input_names=inputs, output_names=outputs, header=first + "using namespace metal;\n" + head, source=source)
    return KERNELS[key]


class Spinner:
    """matrices with the same input get the same spun rows: they are computed once"""
    last = None

    @staticmethod
    def spin(x, signs, wide):
        """x [rows][K] -> [rows / wide][K][wide], with zeros for rows that are missing. No signs: only brought into this order"""
        rows, K = x.shape
        sets = -(-rows // wide)
        if signs is None:
            if sets * wide > rows:
                x = mx.concatenate([x, mx.zeros((sets * wide - rows, K), x.dtype)])
            return x if wide == 1 else mx.contiguous(x.reshape(-1, wide, K).transpose(0, 2, 1))
        return kernel("spin", SPIN.replace("PLACE", SPUN), ["x", "signs"], ["y"], K=K, WIDE=wide)(
            inputs=[x, signs], grid=(K // 1024 * 256, rows, 1), threadgroup=(256, 1, 1), output_shapes=[(sets, K, wide)], output_dtypes=[mx.float16], init_value=0 if sets * wide > rows else None)[0]

    def __call__(self, x, signs, wide):
        s = Spinner.last
        if s is None or s[0] is not x or s[1] is not signs or s[2] != wide:
            Spinner.last = x, signs, wide, self.spin(x.reshape(-1, x.shape[-1]).astype(mx.float16), signs, wide)
        return Spinner.last[3]


def way(rows):
    """how so many rows are multiplied: (kind, wide, SIMD groups, blocks, ahead, calm)"""
    w = next((w for w in WAYS if rows <= w[0]), WAYS[-1])[1:]
    return *w[:4], int(w[4]), w[5] if len(w) > 5 else 0


def cut(kind, wide):
    """into how many pieces a chunk of 256 inputs is cut"""
    return {"full": wide, "half": max(1, wide // 2)}.get(kind, 1)


@functools.lru_cache(2048)
def limits(*numbers):
    """for a GPU program: numbers that are not part of it, because then it would be compiled again whenever they change"""
    return mx.array(numbers, mx.uint32)


def apart(s, K, N):
    """so many scales for a block of 256 inputs and 32 outputs"""
    return s.size // (K // 256 * (N // 32))


def parts(x, w, s, K, N, kind, wide, S, blocks, ahead=0, calm=0, do=None):
    """x [sets][K][wide] times a matrix, as sums over pieces of the inputs: [sets][pieces][N * wide], and how many pieces there are. do: only so many
    blocks of 32 outputs, the first ones; nothing is written for the others"""
    B = N // 32 if do is None else do
    each, pieces, name = max(1, -(-B // (S * blocks))), K // 256 * cut(kind, wide), f"{kind}{wide}{'_ahead' * int(ahead)}{f'_calm{calm}' if calm else ''}"
    if do is None:
        run, more = kernel(name, program(kind, wide, int(ahead), calm), ["x", "w", "s"], ["y"], K=K, N=N, BLOCKS=-(-B // each), CHUNKS=pieces, EACH=apart(s, K, N)), []
    else:
        run = kernel(name + "_some", program(kind, wide, int(ahead), calm, True).replace("BLOCKS", "some[1]"), ["x", "w", "s", "some"], ["y"], K=K, N=N, CHUNKS=pieces, EACH=apart(s, K, N))
        more = [limits(B, -(-B // each))]
    return run(inputs=[x, w, s, *more], grid=(pieces * S * 32, each, len(x)), threadgroup=(S * 32, 1, 1), output_shapes=[(len(x), pieces, N * wide)], output_dtypes=[mx.float16])[0], pieces


def look(x, w, s, K, N, kind, wide, *how):
    """x [sets][K][wide] times a matrix -> [sets * wide][N]"""
    y, pieces = parts(x, w, s, K, N, kind, wide, *how)
    return add(y, wide, pieces, N)


class Ternary(nn.Module):
    """does what MLX's 2-bit module did"""
    def __init__(self, w, s, signs, K, N, block):
        super().__init__()
        self.weight, self.scales, self.signs, self.block = w, s, signs, block
        self.K, self.N, self.three, self.apart = K, N, True, apart(s, K, N)
        self.freeze()

    def widen(self):
        """a scale for every 128 inputs, also if two are the same"""
        if self.apart == 32:
            self.scales, self.apart = mx.contiguous(mx.repeat(self.scales.reshape(-1, 1, 32), 2, axis=1).reshape(-1)), 64
            mx.eval(self.scales)
        return self

    def __call__(self, x):
        shape, dtype, rows = x.shape[:-1], x.dtype, x.size // self.K
        how = way(rows)
        x, some, y = Spinner()(x, self.signs, how[1]), ROWS // how[1], []
        for at in range(0, len(x), some):
            y.append(look(x[at:at + some], self.weight, self.scales, self.K, self.N, *how))
            if len(x) > some:                                            # the pieces of 128 rows are up to 90 MB: they should be gone before the next but one come
                mx.async_eval(y[-1])
                if len(y) > 1:
                    mx.eval(y[-2])
        return (y[0] if len(y) == 1 else mx.concatenate(y))[:rows].reshape(*shape, self.N).astype(dtype)


def add(y, wide, chunks, N):
    """the sums of all chunks"""
    return kernel(f"add{wide}", summing(wide), ["x"], ["y"], CHUNKS=chunks, N=N)(
        inputs=[y], grid=(N, len(y), 1), threadgroup=(256, 1, 1), output_shapes=[(len(y) * wide, N)], output_dtypes=[mx.float16])[0]


def gather(y, wide, pieces, N, do=None):
    """the same, but `wide` rows stay next to each other: [sets][pieces][N * wide] -> [sets][1][N * wide]. do: only so many outputs"""
    H, F = "half" + str(wide) * (wide > 1), "float" + str(wide) * (wide > 1)
    return kernel(f"gather{wide}", f"""
    const uint n = thread_position_in_grid.x, g = thread_position_in_grid.y;
    {F} a = {F}(0.0f);
    for (uint c = 0; c < CHUNKS; ++c) a += {F}(reinterpret_cast<device const {H} *>(x)[(g * CHUNKS + c) * N + n]);
    reinterpret_cast<device {H} *>(y)[g * N + n] = {H}(a);
""", ["x"], ["y"], CHUNKS=pieces, N=N)(inputs=[y], grid=(do or N, len(y), 1), threadgroup=(256 if (do or N) % 256 == 0 else 32, 1, 1), output_shapes=[(len(y), 1, N * wide)], output_dtypes=[mx.float16])[0]


def pack(q):
    """an mlx_lm module with 2 bits a weight -> Ternary, or None if there are other weights than -1, 0 and 1"""
    N, K = q.scales.shape[0], q.scales.shape[1] * 128
    if q.bits != 2 or q.group_size != 128 or K % 256 or N % 32 or getattr(q, "block", 0) not in (0, 1024) or "bias" in q:
        return None
    w, s, bad = kernel("pack", PACK, ["w", "scales", "biases"], ["out", "outs", "bad"], K=K, N=N)(
        inputs=[q.weight, q.scales.astype(mx.float32), q.biases.astype(mx.float32)], grid=(K // 256 * 32, N // 32, 1), threadgroup=(32, 1, 1),
        output_shapes=[(K // 256 * (N // 32) * 416,), (K // 256 * (N // 32) * 64,), (2,)], output_dtypes=[mx.uint32, mx.float16, mx.uint32], init_value=0)
    mx.eval(w, s, bad)
    if bad[0].item():
        return None
    if not bad[1].item():
        s = mx.contiguous(s.reshape(-1, 2, 32)[:, 0].reshape(-1))
        mx.eval(s)
    return Ternary(w, s, q.signs if getattr(q, "block", 0) else None, K, N, getattr(q, "block", 0))


def shrink(model, wait=lambda: None):
    """every matrix of a model that can be. Returns how many, and the bytes saved. wait: is called after every layer"""
    n = saved = 0
    if not READY:
        return n, saved
    signs = {}
    for part in getattr(model, "language_model", model).layers:
        new = []
        for name, q in part.named_modules():
            if type(q).__name__ == "HadamardQuantizedLinear":
                t = pack(q)
                if t is None:
                    continue
                if t.signs is not None:                                  # the same signs are the same array, so what is spun with them is computed once
                    key = bytes(memoryview(t.signs.astype(mx.int8)))
                    t.signs = signs.setdefault(key, t.signs.astype(mx.float16))
                n, saved = n + 1, saved + sum(a.nbytes for a in (q.weight, q.scales, q.biases)) - t.weight.nbytes - t.scales.nbytes
                new.append((name, t))
        if len({t.apart for _, t in new}) > 1:                           # products can be done together, and then all have the same number of scales
            for _, t in new:
                t.widen()
        part.update_modules(tree_unflatten(new))
        mx.clear_cache()
        wait()
    return n, saved
