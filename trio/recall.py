"""
recall.py - layers that look back, for a few new words and a long memory

Every new word asks, for every head, how well each earlier word fits. Several heads share the same memory: in a 27B Qwen six of them, so four new words
are 24 questions to the same keys and values. In a long conversation that is a large part of the work: 26,000 words are 1.7 GB for all layers. What
takes the time is not the arithmetic but to fetch the numbers for it, so every key and value that was fetched is used for all 24 questions. A single word, a
guess, has 6: they are answered by a smaller program.

    one piece      a threadgroup takes 256 words at a time. First every SIMD group scores 32 of them for all questions; then every SIMD group adds up 32
                   channels of all 256 values. The best score so far is the reference, so nothing overflows; when a better one comes, what was summed up
                   before gets smaller. Values that nobody wants (less than a 16 millionth of the sum) are not read
    together       an answer is the mean of the pieces' answers, weighted by how much each piece had to say

In a long talk the numbers are fetched from a copy with 8 bits (eight): half as much to read. The largest number of a key or a value is 127, and how much
that is stands next to it. The numbers with 16 bits stay where they are: mlx_lm and the prompt store want them.
"""
import mlx.core as mx

import five

EIGHT = 1024                                                             # from so many words on the copy with 8 bits is made and read; None: never
PIECES = 24                                                              # of a long memory: enough for all cores to be busy until the end
WAYS = five.measured("recall", None)                                     # what was measured on this Mac (test/search.py): [rows, words, pieces], 0 pieces: MLX is faster

# the two numbers of an 8 x 8 matrix a lane has: columns c8 and c8 + 1 of row r8. MLX counts on the same places. How to get at them is not written
# down anywhere, so prepare() tries
TWO_OF = ["reinterpret_cast<thread float2 &>(m)", "reinterpret_cast<thread float2 &>((m).thread_elements())"]
TWO = """
    const uint r8 = (lane & 16u) / 4u + (lane & 7u) / 2u, c8 = (lane & 8u) / 2u + (lane & 1u) * 2u;
"""
# the copy with 8 bits: channels 0 1 8 9, 2 3 10 11, .. of 16 lie next to each other, so that one load of four bytes has what a lane needs of two 8 x 8 matrices
PLACE = "#define PLACE8(d) (((d) & ~15u) + ((d) & 6u) * 2u + ((d) >> 2u & 2u) + ((d) & 1u))\n"
# a key or a value v [D / 32], channel j * 32 + lane, becomes word `word` of head `head`; what: 0 for keys, 1 for values
KEEP = ("#define KEEP8(what, head, word, v) { float m_ = 0.0f; for (uint j = 0; j < D / 32u; ++j) m_ = max(m_, fabs(v[j])); m_ = float(half(max(simd_max(m_), 1e-6f))); "
        "for (uint j = 0; j < D / 32u; ++j) ((device char *)eight)[((ulong)((what) * SHARED + (head)) * ROOM + (word)) * D + PLACE8(j * 32u + lane)] = char(rint(clamp(v[j] / m_, -1.0f, 1.0f) * 127.0f)); "
        "if (lane == 0u) ((device half *)sizes)[((what) * SHARED + (head)) * ROOM + (word)] = half(m_); }\n")
EIGHTH = """
    const uint lane = thread_index_in_simdgroup, word = threadgroup_position_in_grid.x, head = threadgroup_position_in_grid.y, what = threadgroup_position_in_grid.z;
    device const half *from = (what == 0u ? keys : values) + (head * ROOM + word) * D;
    float v[D / 32];
    for (uint j = 0; j < D / 32u; ++j) v[j] = float(from[j * 32u + lane]);
    KEEP8(what, head, word, v)
    if (lane == 0u && word == 0u) done[0] = 1.0f;
"""
PIECE = """
    const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup, piece = threadgroup_position_in_grid.x, kv = threadgroup_position_in_grid.y / GROUPS, first = threadgroup_position_in_grid.y % GROUPS * MANY;
    const uint sure = uint(at[0]), rounds = (sure + ROWS + 255u) / 256u, per = (rounds + PIECES - 1u) / PIECES, from = piece * per, to = min(from + per, rounds);
""" + TWO + """
    threadgroup half ask[D][MANY];                                        // the questions, turned around
    threadgroup half P[MANY][256];
    threadgroup float top[2][8][MANY];
    threadgroup float part_[8][MANY];
    threadgroup float best[2][MANY];
    threadgroup float mass[2][MANY];
    {
        const uint d = sg * 32u + lane;
        device const half *mine = q + (kv * ASK + first) * D;
        if (d < D) for (uint r = 0; r < MANY; ++r) ask[d][r] = first + r < ASK ? mine[r * D + d] : 0.0h;
        if (d < MANY) { best[0][d] = -1e20f; mass[0][d] = 0.0f; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 o[MANY / 8][D / 64];
    #pragma unroll
    for (uint a = 0; a < MANY / 8u; ++a)
        #pragma unroll
        for (uint i = 0; i < D / 64u; ++i) o[a][i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint now = 0u;
    for (uint round = from; round < to; ++round, now ^= 1u) {
        const uint key0 = round * 256u, mine = key0 + sg * 32u;
        device const half *K = keys + (kv * ROOM + mine) * D, *V = values + (kv * ROOM + key0) * D + sg * (D / 8u);
        const bool edge = key0 + 255u > sure;
        // scores of 32 keys, turned around: a key is a row
        simdgroup_float8x8 s[4][MANY / 8];
        #pragma unroll
        for (uint j = 0; j < 4u; ++j)
            #pragma unroll
            for (uint a = 0; a < MANY / 8u; ++a) s[j][a] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint d = 0; d < D; d += 8u) {
            simdgroup_half8x8 k[4], b[MANY / 8];
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) simdgroup_load(k[j], K + j * 8u * D + d, D);
            #pragma unroll
            for (uint a = 0; a < MANY / 8u; ++a) simdgroup_load(b[a], ask[d] + a * 8u, MANY);
            #pragma unroll
            for (uint j = 0; j < 4u; ++j)
                #pragma unroll
                for (uint a = 0; a < MANY / 8u; ++a) simdgroup_multiply_accumulate(s[j][a], k[j], b[a], s[j][a]);
        }
        #pragma unroll
        for (uint a = 0; a < MANY / 8u; ++a) {
            float2 m = float2(-1e20f);
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) {
                thread float2 &e = TWO_OF(s[j][a]);
                e *= SCALE;
                if (edge) {
                    const uint key = mine + j * 8u + r8, r = first + a * 8u + c8;
                    if (key > sure + r % ROWS) e.x = -1e20f;
                    if (key > sure + (r + 1u) % ROWS) e.y = -1e20f;
                }
                m = max(m, e);
            }
            m = max(m, simd_shuffle_xor(m, ushort(2))); m = max(m, simd_shuffle_xor(m, ushort(4))); m = max(m, simd_shuffle_xor(m, ushort(16)));
            if (r8 == 0u) { top[now][sg][a * 8u + c8] = m.x; top[now][sg][a * 8u + c8 + 1u] = m.y; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint a = 0; a < MANY / 8u; ++a) {
            const uint c = a * 8u + c8;
            float2 m = float2(best[now][c], best[now][c + 1u]), l = float2(0.0f);
            #pragma unroll
            for (uint g = 0; g < 8u; ++g) m = max(m, float2(top[now][g][c], top[now][g][c + 1u]));
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) {
                const float2 e = TWO_OF(s[j][a]);
                const float px = e.x > -1e19f ? exp2(e.x - m.x) : 0.0f, py = e.y > -1e19f ? exp2(e.y - m.y) : 0.0f;
                P[c][sg * 32u + j * 8u + r8] = half(px);
                P[c + 1u][sg * 32u + j * 8u + r8] = half(py);
                l += float2(px, py);
            }
            l += simd_shuffle_xor(l, ushort(2)); l += simd_shuffle_xor(l, ushort(4)); l += simd_shuffle_xor(l, ushort(16));
            if (r8 == 0u) { part_[sg][c] = l.x; part_[sg][c + 1u] = l.y; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // how much this round has to say, and what that makes of the rounds before
        bool wanted = false;
        if (lane < MANY) {
            float m = best[now][lane], l = 0.0f;
            #pragma unroll
            for (uint g = 0; g < 8u; ++g) { m = max(m, top[now][g][lane]); l += part_[g][lane]; }
            const float sum = mass[now][lane] * (best[now][lane] > -1e19f ? exp2(best[now][lane] - m) : 0.0f) + l;
            wanted = l > sum * 6e-8f;
            if (sg == 0u) { best[now ^ 1u][lane] = m; mass[now ^ 1u][lane] = sum; }
        }
        #pragma unroll
        for (uint a = 0; a < MANY / 8u; ++a) {                                  // here a question is a row
            const uint r = a * 8u + r8;
            const float old = best[now][r];
            float m = old;
            #pragma unroll
            for (uint g = 0; g < 8u; ++g) m = max(m, top[now][g][r]);
            const float less = old > -1e19f ? exp2(old - m) : 0.0f;
            if (less != 1.0f)
                #pragma unroll
                for (uint i = 0; i < D / 64u; ++i) TWO_OF(o[a][i]) *= less;
        }
        if (!simd_any(wanted)) continue;
        for (uint kk = 0; kk < 256u; kk += 8u) {
            simdgroup_half8x8 p[MANY / 8], v[D / 64];
            #pragma unroll
            for (uint a = 0; a < MANY / 8u; ++a) simdgroup_load(p[a], P[a * 8u] + kk, 256u);
            #pragma unroll
            for (uint i = 0; i < D / 64u; ++i) simdgroup_load(v[i], V + kk * D + i * 8u, D);
            #pragma unroll
            for (uint a = 0; a < MANY / 8u; ++a)
                #pragma unroll
                for (uint i = 0; i < D / 64u; ++i) simdgroup_multiply_accumulate(o[a][i], p[a], v[i], o[a][i]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint a = 0; a < MANY / 8u; ++a) {
        const uint r = a * 8u + r8;
        if (first + r >= ASK) continue;
        const float l = mass[now][r], f = l > 0.0f ? 1.0f / l : 0.0f;
        #pragma unroll
        for (uint i = 0; i < D / 64u; ++i) {
            const float2 e = TWO_OF(o[a][i]) * f;
            device half *to = part + ((kv * ASK + first + r) * PIECES + piece) * D + sg * (D / 8u) + i * 8u + c8;
            to[0] = half(e.x); to[1] = half(e.y);
        }
    }
    if (sg == 0u && lane < MANY && first + lane < ASK) {
        const uint i = ((kv * ASK + first + lane) * PIECES + piece) * 2u;
        weight[i] = best[now][lane]; weight[i + 1u] = mass[now][lane];
    }
"""
# the same with the copy
OLD_NEW = [
    ("device const half *K = keys + (kv * ROOM + mine) * D, *V = values + (kv * ROOM + key0) * D + sg * (D / 8u);",
     "device const FOUR *K = reinterpret_cast<device const FOUR *>(eight) + ((ulong)kv * ROOM + mine + r8) * (D / 4u) + c8 / 2u, *V = reinterpret_cast<device const FOUR *>(eight) + ((ulong)(SHARED + kv) * ROOM + key0 + r8) * (D / 4u) + sg * (D / 32u) + c8 / 2u;"),
    ("for (uint d = 0; d < D; d += 8u) {", "for (uint d = 0; d < D; d += 16u) {"),
    ("simdgroup_half8x8 k[4], b[MANY / 8];", "simdgroup_half8x8 k[4], l[4], b[MANY / 8];"),
    ("for (uint j = 0; j < 4u; ++j) simdgroup_load(k[j], K + j * 8u * D + d, D);", "for (uint j = 0; j < 4u; ++j) { const half4 e = THE_FOUR(K[(j * 8u * D + d) / 4u]); TWO_HALF(k[j]) = half2(e.x, e.y); TWO_HALF(l[j]) = half2(e.z, e.w); }"),
    ("for (uint a = 0; a < MANY / 8u; ++a) simdgroup_multiply_accumulate(s[j][a], k[j], b[a], s[j][a]);",
     "for (uint a = 0; a < MANY / 8u; ++a) simdgroup_multiply_accumulate(s[j][a], k[j], b[a], s[j][a]);\n            #pragma unroll\n            for (uint a = 0; a < MANY / 8u; ++a) simdgroup_load(b[a], ask[d + 8u] + a * 8u, MANY);\n            #pragma unroll\n"
     "            for (uint j = 0; j < 4u; ++j)\n                #pragma unroll\n                for (uint a = 0; a < MANY / 8u; ++a) simdgroup_multiply_accumulate(s[j][a], l[j], b[a], s[j][a]);"),
    ("        #pragma unroll\n        for (uint a = 0; a < MANY / 8u; ++a) {\n            float2 m = float2(-1e20f);",
     "        float long_[4], wide[4];                                         // how much 1 means in the keys of this SIMD group, and in the values\n        #pragma unroll\n        for (uint j = 0; j < 4u; ++j) { long_[j] = SCALE * float(sizes[kv * ROOM + mine + j * 8u + r8]); wide[j] = float(sizes[(SHARED + kv) * ROOM + mine + j * 8u + r8]); }\n"
     "        #pragma unroll\n        for (uint a = 0; a < MANY / 8u; ++a) {\n            float2 m = float2(-1e20f);"),
    ("e *= SCALE;", "e *= long_[j];"),
    ("= half(px);", "= half(px * wide[j]);"),
    ("= half(py);", "= half(py * wide[j]);"),
    ("for (uint i = 0; i < D / 64u; ++i) simdgroup_load(v[i], V + kk * D + i * 8u, D);", "for (uint i = 0; i < D / 64u; i += 2u) { const half4 e = THE_FOUR(V[(kk * D + i * 8u) / 4u]); TWO_HALF(v[i]) = half2(e.x, e.y); TWO_HALF(v[i + 1u]) = half2(e.z, e.w); }"),
]


# four numbers of the copy at once: the load does it, or a conversion after it
FOURS = {"pixel": "#define FOUR rgba8snorm<half4>\n#define THE_FOUR(x) half4(x)\n", "char": "#define FOUR char4\n#define THE_FOUR(x) (half4(x) * 0.007874h)\n", "unpack": "#define FOUR uint\n#define THE_FOUR(x) unpack_snorm4x8_to_half(x)\n"}
HOW = "pixel"


def fewer(source):
    for old, new in OLD_NEW:
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    return source


TOGETHER = """
    const uint lane = thread_index_in_simdgroup, i = threadgroup_position_in_grid.x;
    threadgroup float w[64];
    float best = -1e20f;
    for (uint p = lane; p < PIECES; p += 32u) best = max(best, weight[(i * PIECES + p) * 2u]);
    best = simd_max(best);
    float all = 0.0f;
    for (uint p = lane; p < PIECES; p += 32u) { const float m = weight[(i * PIECES + p) * 2u]; w[p] = m > -1e19f ? exp2(m - best) * weight[(i * PIECES + p) * 2u + 1u] : 0.0f; all += w[p]; }
    all = simd_sum(all);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 a[D / 128];
    #pragma unroll
    for (uint d = 0; d < D / 128u; ++d) a[d] = float4(0.0f);
    for (uint p = 0; p < PIECES; ++p) {
        if (w[p] == 0.0f) continue;
        #pragma unroll
        for (uint d = 0; d < D / 128u; ++d) a[d] += float4(reinterpret_cast<device const half4 *>(part)[((i * PIECES + p) * D + d * 128u) / 4u + lane]) * w[p];
    }
    #pragma unroll
    for (uint d = 0; d < D / 128u; ++d) reinterpret_cast<device half4 *>(y)[(i * D + d * 128u) / 4u + lane] = half4(a[d] / all);
"""


def way(rows, known):
    """how many pieces for so many rows and a memory of `known` words; 0: MLX does it"""
    rounds = -(-(known + rows) // 256)
    if WAYS:
        some = [w for w in WAYS if w[0] == min((v[0] for v in WAYS), key=lambda r: abs(r - rows))]
        n = min(some, key=lambda w: abs(w[1] - known))[2]
    else:
        n = PIECES if rows > 1 else 0
    return n and max(1, min(n, rounds))


def eighth(keys, values, words):
    """the copy with 8 bits of the first `words` words of keys and values [1][shared][room][D]: (numbers [2][shared][room][D / 4], four in one; how much 127 means [2][shared][room]). Later words are written into it in place"""
    _, shared, room, D = keys.shape
    eight, sizes = mx.zeros((2, shared, room, D // 4), mx.uint32), mx.zeros((2, shared, room), mx.float16)
    mx.eval(eight, sizes)
    if words:
        mx.eval(five.kernel("eighth", EIGHTH, ["keys", "values", "eight", "sizes", "size"], ["done"], before=PLACE + KEEP, D=D, SHARED=shared, ROOM="size[0]")(
            inputs=[keys, values, eight, sizes, five.limits(room, 0)], grid=(words * 32, shared, 2), threadgroup=(32, 1, 1), output_shapes=[(1,)], output_dtypes=[mx.float32]))
    return eight, sizes


def pieces(q, keys, values, at, scale, n, eight=None):
    """q [1][heads][rows][D], normalized and turned; keys, values [1][shared][room][D], of which row r sees the first at + r + 1. eight: their copy with 8
    bits, eighth(): then this is what is read. Returns the answers of the n pieces and how much each has to say"""
    _, heads, rows, D = q.shape
    shared, room = keys.shape[1:3]
    ask = heads // shared * rows                                         # questions to the same memory
    many = min(24, -(-ask // 8) * 8)                                     # as many as a threadgroup answers: 8, 16 or 24
    groups = -(-ask // many)
    names, numbers = ("keys", "values"), (keys, values)
    if eight:
        names, numbers = ("eight", "sizes"), eight
    both = f"#define TWO_OF(m) {TWO_OF[0]}\n#define TWO_HALF(m) {TWO_OF[0].replace('float2', 'half2')}\n" + FOURS[HOW] * bool(eight)
    return five.kernel("recall" + f"_eight_{HOW}" * bool(eight), fewer(PIECE) if eight else PIECE, ["q", *names, "at", "size"], ["part", "weight"], before=both, D=D, ROWS=rows, ASK=ask, ROOM="size[0]", GROUPS=groups, PIECES="size[1]", MANY=many,
                       SCALE=f"{scale * 1.4426950408889634:.9g}f", SHARED=shared)(
        inputs=[q.astype(mx.float16), *numbers, at.reshape(1).astype(mx.int32), five.limits(room, n)], grid=(n * 256, shared * groups, 1), threadgroup=(256, 1, 1),
        output_shapes=[(heads * rows, n, D), (heads * rows, n, 2)], output_dtypes=[mx.float16, mx.float32])


def sees(at, rows, room):
    """which places the rows may look at: everything up to themselves"""
    return (mx.arange(room)[None] <= at + mx.arange(rows)[:, None])[None, None]


def attend(q, keys, values, at, scale, known=0, n=None, eight=None):
    """the same, put together: [1][heads][rows][D]. known: at least so many words are there"""
    _, heads, rows, D = q.shape
    n = min(way(rows, known) if n is None else n, 64)
    if not n or not possible(heads, keys.shape[1], D) or keys.shape[2] % 256:
        return mx.fast.scaled_dot_product_attention(q, keys, values, scale=scale, mask=sees(at, rows, keys.shape[2]))
    part, weight = pieces(q, keys, values, at, scale, n, eight)
    return five.kernel("together", TOGETHER, ["part", "weight", "size"], ["y"], D=D, PIECES="size[1]")(
        inputs=[part, weight, five.limits(keys.shape[2], n)], grid=(heads * rows * 32, 1, 1), threadgroup=(32, 1, 1), output_shapes=[(1, heads, rows, D)], output_dtypes=[mx.float16])[0]


def possible(heads, shared, D):
    return WORKS and five.READY and D in (128, 256) and heads % shared == 0


WORKS = True


def prepare():
    """does it work on this GPU? A small example, against MLX. If not, MLX does it"""
    global WORKS, EIGHT
    if not five.READY or prepare.done:
        return WORKS
    prepare.done, mx_state = True, mx.random.key(1)
    a, b, c = mx.random.split(mx_state, 3)
    q, k, v, at = mx.random.normal((1, 8, 3, 128), key=a).astype(mx.float16) * 3, mx.random.normal((1, 2, 512, 128), key=b).astype(mx.float16), mx.random.normal((1, 2, 512, 128), key=c).astype(mx.float16), mx.array(300)
    want = mx.fast.scaled_dot_product_attention(q.astype(mx.float32), k.astype(mx.float32), v.astype(mx.float32), scale=128 ** -0.5, mask=sees(at, 3, 512))
    for _ in range(len(TWO_OF)):
        try:
            got = attend(q, k, v, at, 128 ** -0.5, n=2).astype(mx.float32)
            if (mx.linalg.norm(got - want) / mx.linalg.norm(want)).item() < 5e-3:
                try:                                                     # and with the copy?
                    got = attend(q, k, v, at, 128 ** -0.5, n=2, eight=eighth(k, v, 304)).astype(mx.float32)
                    if not (mx.linalg.norm(got - want) / mx.linalg.norm(want)).item() < 5e-2:
                        EIGHT = None
                except Exception:
                    EIGHT = None
                return True
        except Exception:
            pass
        TWO_OF.append(TWO_OF.pop(0))                                     # the other way to get at them
        for key in [k for k in five.KERNELS if k.startswith("recall")]:
            del five.KERNELS[key]
    WORKS = False
    return False


prepare.done = False
