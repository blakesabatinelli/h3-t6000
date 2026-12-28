"""
owed.py - the memory of the layers that hand it on from word to word, written down only now and then

Such a layer keeps a matrix [128][128] for each of its heads. Every word fades it, takes away what it says about the word's key and puts the word's value
there. To do that for every word means to read and write all of these matrices in every step: 300 MB in a 27B model, as much as a twentieth of its weights.

But a word changes the matrix only by one line times one column. So the matrix stays as it is, and what the last words did to it is kept next to it: key,
difference, and how far everything has faded. An answer is what the old matrix says, faded, and what each of these words adds. Only when there are some 30
of them, once in eight steps, they are worked into the matrix, and not in all layers at once. It is read once a step then and hardly ever written, a wrong
guess costs nothing (its place is written over), and because it is rounded so seldom, 16 bits are enough for it.

    difference = (value - what the memory says about the key) * beta        answer = what the memory with this word says about the query
"""
import mlx.core as mx

import five, recall

RING, EVERY = 40, 8                                                      # places for words that are not in the matrix yet; after so many steps they are worked in

# Everything is done with matrices of 8 x 8, for which a GPU has instructions. The new words' keys and queries are 2 * ROWS columns next to each other
ANSWER = """
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, all = sg * 32u + lane, hv = threadgroup_position_in_grid.y, hk = hv / (HV / HK), old = uint(at[0] - since[0]);
""" + recall.TWO + """
    threadgroup half kq[128][8 * W];
    threadgroup half qk[8 * W][128];
    threadgroup float found[RING + 16][8 * W];                           // how much of every word that is owed do the new keys and queries find? The last 16: of the new words themselves
    threadgroup float sums[128][8 * W];
    float l[ROWS];                                                       // how far everything has faded since the matrix was written, as a logarithm
    {
        float a = old > 0u ? faded[(old - 1u) * HV + hv] : 0.0f;
        #pragma unroll
        for (uint r = 0; r < ROWS; ++r) { a += g[r * HV + hv]; l[r] = a; }
    }
    for (uint i = all; i < 1024u * W; i += simdgroups_per_threadgroup * 32u) {
        const uint c = i % 128u, n = i / 128u;
        const half a = n < ROWS ? k[(n * HK + hk) * 128u + c] : n < 2u * ROWS ? q[((n - ROWS) * HK + hk) * 128u + c] : 0.0h;
        kq[c][n] = a;
        qk[n][c] = a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint first = sg * 16u;                                         // 16 lines of the matrix
    device const half *M = memory + (hv * 128u + first) * 128u;
    simdgroup_float8x8 o[2][W];
    #pragma unroll
    for (uint i = 0; i < 2u; ++i)
        #pragma unroll
        for (uint w = 0; w < W; ++w) o[i][w] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint c = 0; c < 128u; c += 32u) {
        simdgroup_half8x8 m[4][2];
        #pragma unroll
        for (uint u = 0; u < 4u; ++u)
            #pragma unroll
            for (uint i = 0; i < 2u; ++i) simdgroup_load(m[u][i], M + i * 1024u + c + u * 8u, 128u);
        #pragma unroll
        for (uint u = 0; u < 4u; ++u)
            #pragma unroll
            for (uint w = 0; w < W; ++w) {
                simdgroup_half8x8 b;
                simdgroup_load(b, kq[c + u * 8u] + w * 8u, 8u * W);
                #pragma unroll
                for (uint i = 0; i < 2u; ++i) simdgroup_multiply_accumulate(o[i][w], m[u][i], b, o[i][w]);
            }
    }
    const uint fresh = sg >= 6u ? sg - 6u : 2u;                          // SIMD groups 0 to 4: 8 words each that are owed; 6 and 7: the new ones
    if (sg * 8u < old && sg < RING / 8u || fresh * 8u < ROWS) {
        simdgroup_float8x8 f[W];
        #pragma unroll
        for (uint w = 0; w < W; ++w) f[w] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint c = 0; c < 128u; c += 32u) {
            simdgroup_half8x8 a[4];
            #pragma unroll
            for (uint u = 0; u < 4u; ++u) if (fresh < 2u) simdgroup_load(a[u], qk[fresh * 8u] + c + u * 8u, 128u); else simdgroup_load(a[u], keys + (hk * RING + sg * 8u) * 128u + c + u * 8u, 128u);
            #pragma unroll
            for (uint u = 0; u < 4u; ++u)
                #pragma unroll
                for (uint w = 0; w < W; ++w) {
                    simdgroup_half8x8 b;
                    simdgroup_load(b, kq[c + u * 8u] + w * 8u, 8u * W);
                    simdgroup_multiply_accumulate(f[w], a[u], b, f[w]);
                }
        }
        const uint t = (fresh < 2u ? fresh : sg) * 8u + r8;
        const float then = fresh < 2u ? (t < ROWS ? l[t] : 0.0f) : t < old ? faded[t * HV + hv] : 0.0f;
        #pragma unroll
        for (uint w = 0; w < W; ++w) {
            const float2 e = TWO_OF(f[w]);
            #pragma unroll
            for (uint i = 0; i < 2u; ++i) {
                const uint n = w * 8u + c8 + i, r = n < ROWS ? n : n - ROWS;
                const bool counts = n < 2u * ROWS && (fresh < 2u ? t <= r : t < old);
                found[(fresh < 2u ? RING : 0u) + t][n] = counts ? e[i] * exp(l[min(r, uint(ROWS - 1u))] - then) : 0.0f;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint w = 0; w < W; ++w) {
        const uint n = w * 8u + c8;
        const float2 f = float2(exp(l[min(n < ROWS ? n : n - ROWS, uint(ROWS - 1u))]), exp(l[min(n + 1u < ROWS ? n + 1u : n + 1u - ROWS, uint(ROWS - 1u))]));
        #pragma unroll
        for (uint i = 0; i < 2u; ++i) { thread float2 &e = TWO_OF(o[i][w]); e = e * f; }
    }
    if (old > 0u) {
        simdgroup_half8x8 d[RING / 8][2];
        #pragma unroll
        for (uint b = 0; b < RING / 8u; ++b)
            #pragma unroll
            for (uint i = 0; i < 2u; ++i) simdgroup_load(d[b][i], differences + (hv * 128u + first + i * 8u) * RING + b * 8u, RING);
        #pragma unroll
        for (uint b = 0; b < RING / 8u; ++b) {
            if (b * 8u >= old) continue;
            #pragma unroll
            for (uint w = 0; w < W; ++w) {
                simdgroup_float8x8 c;
                simdgroup_load(c, found[b * 8u] + w * 8u, 8u * W);
                #pragma unroll
                for (uint i = 0; i < 2u; ++i) simdgroup_multiply_accumulate(o[i][w], d[b][i], c, o[i][w]);
            }
        }
    }
    #pragma unroll
    for (uint i = 0; i < 2u; ++i)
        #pragma unroll
        for (uint w = 0; w < W; ++w) simdgroup_store(o[i][w], sums[first + i * 8u] + w * 8u, 8u * W);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (all < 128u) {                                                    // one line each, one word after the other
        float d[ROWS];
        #pragma unroll
        for (uint r = 0; r < ROWS; ++r) {
            float x = sums[all][r], z = sums[all][ROWS + r];
            #pragma unroll
            for (uint s = 0; s < r; ++s) { x += d[s] * found[RING + s][r]; z += d[s] * found[RING + s][ROWS + r]; }
            d[r] = (float(v[(r * HV + hv) * 128u + all]) - x) * beta[r * HV + hv];
            z += d[r] * found[RING + r][ROWS + r];
            y[(r * HV + hv) * 128u + all] = half(z);
            ((device half *)differences)[(hv * 128u + all) * RING + old + r] = half(d[r]);
        }
        if (hv % (HV / HK) == 0u)
            #pragma unroll
            for (uint r = 0; r < ROWS; ++r) ((device half *)keys)[(hk * RING + old + r) * 128u + all] = k[(r * HK + hk) * 128u + all];
        if (all < ROWS) ((device float *)faded)[(old + all) * HV + hv] = l[all];
    }
"""
WORK_IN = """
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, hv = threadgroup_position_in_grid.y, hk = hv / (HV / HK), n = uint(at[0] - since[0]);
""" + recall.TWO + """
    threadgroup half key[RING][128];                                     // times how much of the word is left
    const float end = n > 0u ? faded[(n - 1u) * HV + hv] : 0.0f, f = exp(end);
    for (uint i = sg * 32u + lane; i < RING * 128u; i += simdgroups_per_threadgroup * 32u) {
        const uint t = i / 128u;
        key[t][i % 128u] = t < n ? half(float(keys[(hk * RING + t) * 128u + i % 128u]) * exp(end - faded[t * HV + hv])) : 0.0h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint part = sg; part < 32u; part += simdgroups_per_threadgroup) {      // 8 lines, 64 columns
        const uint line = part / 2u * 8u, column = part % 2u * 64u;
        simdgroup_float8x8 o[8];
        #pragma unroll
        for (uint j = 0; j < 8u; ++j) {
            o[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            device const half *from = memory + ((hv * 128u + line + r8) * 128u + column + j * 8u + c8);
            TWO_OF(o[j]) = float2(float(from[0]), float(from[1])) * f;
        }
        for (uint b = 0; b * 8u < n; ++b) {
            simdgroup_half8x8 d;
            simdgroup_load(d, differences + (hv * 128u + line) * RING + b * 8u, RING);
            #pragma unroll
            for (uint j = 0; j < 8u; ++j) {
                simdgroup_half8x8 a;
                simdgroup_load(a, key[b * 8u] + column + j * 8u, 128u);
                simdgroup_multiply_accumulate(o[j], d, a, o[j]);
            }
        }
        #pragma unroll
        for (uint j = 0; j < 8u; ++j) {
            const float2 e = TWO_OF(o[j]);
            device OUT *to = out + ((hv * 128u + line + r8) * 128u + column + j * 8u + c8);
            to[0] = OUT(e.x); to[1] = OUT(e.y);
        }
    }
"""


class Owed:
    """the memory of a layer. matrix [HV][128][128], as it was after `since` words; here: (keys [HK][RING][128], differences [HV][128][RING], faded [RING][HV]) of
    the words after that, written in place; there: the same once more, for the words after the next time: a step may have to be done again. age: so many
    steps since then, most: at most so many words"""
    def __init__(self, matrix, here, there, since, age, most):
        self.matrix, self.here, self.there, self.since, self.age, self.most = matrix, here, there, since, age, most

    def arrays(self):
        return [self.matrix, self.since]


def begin(matrix, HK, at, turn=0):
    """matrix [HV][128][128]: after `at` words, an array. turn: layers with another turn work in their words in other steps"""
    HV = len(matrix)
    a, b = ((mx.zeros((HK, RING, 128), mx.float16), mx.zeros((HV, 128, RING), mx.float16), mx.zeros((RING, HV), mx.float32)) for _ in range(2))
    matrix = mx.contiguous(matrix.astype(mx.float16))
    mx.eval(matrix, a, b)                                                # they are written in place, so they have to be there
    return Owed(matrix, a, b, at, turn % EVERY, 0)


def run(name, source, inputs, outputs, shapes, types, HV, **sizes):
    return five.kernel(name, source, list(inputs), outputs, before=f"#define TWO_OF(m) {recall.TWO_OF[0]}\n", HV=HV, RING=RING, **sizes)(
        inputs=list(inputs.values()), grid=(256, HV, 1), threadgroup=(256, 1, 1), output_shapes=shapes, output_dtypes=types)[0]


def said(o, at):
    """what both programs need to know"""
    return dict(memory=o.matrix, **dict(zip(("keys", "differences", "faded"), o.here)), at=at.reshape(1).astype(mx.int32), since=o.since.reshape(1).astype(mx.int32))


def work_in(o, at, kind=mx.float16):
    """the matrix [HV][128][128] after `at` words"""
    return run("work_in", WORK_IN, said(o, at), ["out"], [o.matrix.shape], [kind], len(o.matrix), HK=len(o.here[0]), OUT="half" if kind == mx.float16 else "float")


def answer(q, k, v, g, beta, o, at):
    """the new rows' q, k [rows][HK][128], v [rows][HV][128], beta [rows][HV] and g, the logarithm of how much is left after each; at: how many words are certain.
    Returns the answers [rows][HV][128], and the memory with all these words waiting: the next step says how many of them were right"""
    rows, HK, HV = *k.shape[:2], v.shape[1]
    if o.age >= EVERY or o.most + rows > RING:
        o = Owed(work_in(o, at), o.there, o.here, at, 0, 0)
    y = run("owed", ANSWER, dict(q=q, k=k, v=v, g=g, beta=beta, **said(o, at)), ["y"], [(rows, HV, 128)], [mx.float16], HV, HK=HK, ROWS=rows, W=-(-rows // 4))
    return y, Owed(o.matrix, o.here, o.there, o.since, o.age + 1, o.most + rows)
