"""
glance.py - which word is the likeliest? First a glance at all of them, then a close look at a few

To choose among 248,320 words, a GPU reads a matrix with 4 bits a weight: 0.7 GB, a tenth of all it reads for a step. But nearly all words are nowhere
near: the scores of 248,320 words spread by 2, and the best is 25 above their mean. So there is a second, rough copy of this matrix, turned like the others
(Walsh-Hadamard), of which only the signs are kept, and one number for 256 of them: a quarter as large. It tells how good every word looks, and only words
that could be better than the best one are looked at closely.

Could be: what the copy leaves out has nothing to do with what is in it, because every number was replaced by the mean of those that became the same. So a
word with the score y looks like (1 - m) y, where m is the part of its length² that is missing, some 36%, give or take a little: that is as if at random,
and how large it usually is, is known for every word. A word is ruled out if it would have to be SURE times as far off. The scores of all others are those
of the matrix itself, to the last bit.

    scan     how good does every word look, and how good could it be? The best of every 32 words
    first    64 words that look good, looked at closely: the best of them is the bar
    mark     every word that could be over the bar
    close    the scores of these

If chances are wanted, not only the likeliest word, there is a second bar: so many words have to be over it. The words between the two have small chances, so
for them SOME times as far off is enough. What all others have together comes from the rough copy.
"""
import math

import mlx.core as mx

import five, whole

SURE, SOME = 6.0, 2.6                                                    # 6: once in a billion. Measured: 3.6 at most for the likeliest word in 8,000 places, 6.2 among all words in 4,000
MOST, MUST = 4096, 3584                                                  # so many words can be looked at closely; so many places are for those that have to be
MORE = 7.0                                                               # for chances: words that look so much worse than the best still count exactly
CUT = 9.0                                                                # nobody chooses a word that is 8,000 times less likely than the best
FIRST, PICK_ = 64, 256
WORDS = 32768                                                            # with fewer it is not worth the trouble
ROOM = 48.0                                                              # sums have room for so many times what is usual

LENGTH = """
    const uint lane = thread_index_in_simdgroup, row = threadgroup_position_in_grid.x;
    float s = 0.0f;
    for (uint c = lane; c < K; c += 32u) { const float v = float(h[row * K + c]); s += v * v; }
    s = simd_sum(s);
    if (lane == 0u) y[row] = sqrt(s);
"""
# four rows of a set for word w: `much` is what the rough copy says, `like` the score that looks like this, `top` the best it could be
WORD = """
        const uint at_ = (set * 2u * (N / 32u) + w / 32u) * 64u + w % 32u, a0 = y[at_], a1 = y[at_ + 32u], b0 = y[at_ + N * 2u], b1 = y[at_ + N * 2u + 32u];
        const int4 a_ = int4(as_type<int>(a0 + 32768u) >> 16u, as_type<int>(a0 << 16u) >> 16u, as_type<int>(a1 + 32768u) >> 16u, as_type<int>(a1 << 16u) >> 16u);
        const int4 b_ = int4(as_type<int>(b0 + 32768u) >> 16u, as_type<int>(b0 << 16u) >> 16u, as_type<int>(b1 + 32768u) >> 16u, as_type<int>(b1 << 16u) >> 16u);
        const float4 long_ = float4(length[set * 4u], length[set * 4u + 1u], length[set * 4u + 2u], length[set * 4u + 3u]), much = float4(a_ + b_) * one[w], like = much * up[w], top = like + long_ * slack[w];
"""
MASS = "exp(much + 0.5f * (long_ * (slack[w] / (float(sqrt(up[w])) * SURE))) * (long_ * (slack[w] / (float(sqrt(up[w])) * SURE))))"      # what a word like this has on average
SCAN = """
    const uint lane = thread_index_in_simdgroup, block = threadgroup_position_in_grid.x * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup, set = threadgroup_position_in_grid.y;
    if (block >= N / 32u) return;
    const uint w = block * 32u + lane;
""" + WORD + """
        const float4 high_ = simd_max(top), best_ = simd_max(like), mass_ = simd_sum(""" + MASS + """);
        for (uint r = 0; r < 4u; ++r) {
            const uint who_ = simd_min(like[r] == best_[r] ? lane : 31u), at = (set * 4u + r) * (N / 32u) + block;
            if (lane == 0u) { high[at] = high_[r]; look[at] = best_[r]; who[at] = who_; mass[at] = mass_[r]; }
        }
        if (max(max(max(abs(a_.x), abs(a_.y)), max(abs(a_.z), abs(a_.w))), max(max(abs(b_.x), abs(b_.y)), max(abs(b_.z), abs(b_.w)))) > LIMIT) ((device uint *)danger)[0] = 1u;
"""
BEST = """
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, row = threadgroup_position_in_grid.x, me = sg * 32u + lane;
    float best = -1e30f, sum = 0.0f;
    uint at = min(me, N / 32u - 1u);
    for (uint b = me; b < N / 32u; b += FIRST) {
        const float v = look[row * (N / 32u) + b];
        if (v > best) { best = v; at = b; }
        sum += mass[row * (N / 32u) + b];
    }
    ids[row * FIRST + me] = at * 32u + who[row * (N / 32u) + at] + 1u;
    sum = simd_sum(sum);
    if (lane == 0u) all[row * (FIRST / 32u) + sg] = sum;
"""
MARK = """
    const uint lane = thread_index_in_simdgroup, block = threadgroup_position_in_grid.x * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup;
    if (block >= N / 32u) return;
    bool any = false;
    for (uint r = 0; r < ROWS; ++r) any = any || high[r * (N / 32u) + block] >= min(low[r], bar[r] - more[0]);
    if (!any) return;
    const uint w = block * 32u + lane;
    bool must = false, nice = false;
    for (uint set = 0; set < SETS; ++set) {
""" + WORD + """
        for (uint r = 0; r < 4u && set * 4u + r < ROWS; ++r) {
            const uint i = set * 4u + r;
            must = must || top[r] >= bar[i] || like[r] + long_[r] * slack[w] * (SOME / SURE) >= low[i];
            nice = nice || like[r] >= bar[i] - more[0];
        }
    }
    if (!must && !nice) return;
    device atomic_uint *n = reinterpret_cast<device atomic_uint *>(ids) + MOST;
    const uint i = atomic_fetch_add_explicit(n + (must ? 0u : 1u), 1u, memory_order_relaxed);
    if (i < (must ? MUST : MOST - MUST)) ids[(must ? 0u : MUST) + i] = w + 1u;
    else if (must) ((device uint *)danger)[0] = 2u;
"""
# once.py's program for four rows, for any words
CLOSE = """
    const uint lane = thread_index_in_simdgroup, first = threadgroup_position_in_grid.x * 8u, set = threadgroup_position_in_grid.y;
    uint word[8];
    bool any = false;
    #pragma unroll
    for (uint o = 0; o < 8u; ++o) { const uint i = ids[first + o]; any = any || i > 0u; word[o] = i > 0u ? i - 1u : 0u; }
    float4 a[8];
    #pragma unroll
    for (uint o = 0; o < 8u; ++o) a[o] = float4(0.0f);
    if (any) for (uint k = lane * 8u; k < K; k += 256u) {
        device const half4 *X = reinterpret_cast<device const half4 *>(x) + set * K + k;
        const float4 x0 = float4(X[0]), x1 = float4(X[1]), x2 = float4(X[2]), x3 = float4(X[3]), x4 = float4(X[4]), x5 = float4(X[5]), x6 = float4(X[6]), x7 = float4(X[7]), sum = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
        #pragma unroll
        for (uint o = 0; o < 8u; ++o) {
            const uint u = w[word[o] * (K / 8u) + k / 8u], v = u >> 16u, g = word[o] * (K / G) + k / G;
            const float4 d = float4(float(u & 15u), float(u & 240u), float(u & 3840u), float(u & 61440u)), e = float4(float(v & 15u), float(v & 240u), float(v & 3840u), float(v & 61440u));
            float4 c = float4(0.0f);
            c += x0 * (d.x * 1.0f); c += x1 * (d.y * 0.0625f); c += x2 * (d.z * 0.00390625f); c += x3 * (d.w * 0.000244140625f);
            c += x4 * (e.x * 1.0f); c += x5 * (e.y * 0.0625f); c += x6 * (e.z * 0.00390625f); c += x7 * (e.w * 0.000244140625f);
            a[o] += c * float(s[g]) + sum * float(b[g]);
        }
    }
    #pragma unroll
    for (uint o = 0; o < 8u; ++o) {
        const float4 t = float4(simd_sum(a[o].x), simd_sum(a[o].y), simd_sum(a[o].z), simd_sum(a[o].w));
        if (lane == 0u) for (uint r = 0; r < 4u && set * 4u + r < ROWS; ++r) y[(set * 4u + r) * MANY + first + o] = ids[first + o] > 0u ? TYPE(t[r]) : TYPE(-INFINITY);
    }
"""
REST = """
    const uint lane = thread_index_in_simdgroup, set = threadgroup_position_in_grid.x;
    float4 sum = float4(0.0f);
    for (uint i = lane; i < MOST; i += 32u) {
        const uint id = ids[i];
        if (id == 0u) continue;
        const uint w = id - 1u;
""" + WORD + """
        sum += """ + MASS + """;
    }
    sum = simd_sum(sum);
    if (lane == 0u) for (uint r = 0; r < 4u && set * 4u + r < ROWS; ++r) {
        float a = 0.0f;
        for (uint j = 0; j < FIRST / 32u; ++j) a += all[(set * 4u + r) * (FIRST / 32u) + j];
        rest[set * 4u + r] = max(a - sum[r], 0.0f);
    }
"""


# for one row: every thread has one word in PICK of the rough copy, and says which of them looks best
PICK = """
    const uint me = simdgroup_index_in_threadgroup * 32u + thread_index_in_simdgroup;
    float best = -1e30f;
    uint at = me;
    for (uint w = me; w < N; w += PICK) {
        const uint i = w / 32u * 64u + w % 32u;
        const float v = float((as_type<int>(y[i] + 32768u) >> 16u) + (as_type<int>(y[i + N * 2u] + 32768u) >> 16u)) * one[w] * up[w];
        if (v > best) { best = v; at = w; }
    }
    ids[me] = uint(words[at]);
"""
# their scores
CLOSE_ONE = """
    const uint lane = thread_index_in_simdgroup, first = threadgroup_position_in_grid.x * 8u;
    float a[8];
    #pragma unroll
    for (uint o = 0; o < 8u; ++o) a[o] = 0.0f;
    for (uint k = lane * 16u; k < K; k += 512u) {
        device const half4 *X = reinterpret_cast<device const half4 *>(x + k);
        const float4 x0 = float4(X[0]), x1 = float4(X[1]), x2 = float4(X[2]), x3 = float4(X[3]);
        const float sum = dot(x0 + x1 + x2 + x3, float4(1.0f));
        const float4 f = float4(1.0f, 0.0625f, 0.00390625f, 0.000244140625f), z0 = x0 * f, z1 = x1 * f, z2 = x2 * f, z3 = x3 * f;
        #pragma unroll
        for (uint o = 0; o < 8u; ++o) {
            const uint id = ids[first + o], u = w[id * (K / 8u) + k / 8u], v = w[id * (K / 8u) + k / 8u + 1u], u2 = u >> 16u, v2 = v >> 16u, g = id * (K / G) + k / G;
            const float c = dot(z0, float4(float(u & 15u), float(u & 240u), float(u & 3840u), float(u & 61440u))) + dot(z1, float4(float(u2 & 15u), float(u2 & 240u), float(u2 & 3840u), float(u2 & 61440u)))
                          + dot(z2, float4(float(v & 15u), float(v & 240u), float(v & 3840u), float(v & 61440u))) + dot(z3, float4(float(v2 & 15u), float(v2 & 240u), float(v2 & 3840u), float(v2 & 61440u)));
            a[o] += c * float(s[g]) + sum * float(b[g]);
        }
    }
    #pragma unroll
    for (uint o = 0; o < 8u; ++o) { const float t = simd_sum(a[o]); if (lane == 0u) y[first + o] = t; }
"""


# the product with signs, for four rows. Eight inputs add up to 256 sums, half of which are the others with a minus. 128 inputs are 16 such tables
SIGNS = """
    const uint S = simdgroups_per_threadgroup, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup, set = threadgroup_position_in_grid.z;
    const uint chunk = threadgroup_position_in_grid.x / 2u, half_ = threadgroup_position_in_grid.x % 2u, first = threadgroup_position_in_grid.y * some[1], end = min(first + some[1], some[0]);
    threadgroup half4 T[2048];
    device const half4 *v = reinterpret_cast<device const half4 *>(x) + set * K + (chunk / KEEP * 4u + chunk % KEEP) * 256u + half_ * 128u;
    for (uint t = sg; t < 16u; t += S) {
        const half4 """ + ", ".join(f"y{i} = v[t * 8u + {i}u]" for i in range(8)) + """;
        const half4 m = y7 + """ + " + ".join(f"y{i} * (lane & {1 << i}u ? 1.0h : -1.0h)" for i in range(5)) + """;
        threadgroup half4 *to = T + t * 128u + lane;
        to[0] = m - y5 - y6; to[32] = m + y5 - y6; to[64] = m - y5 + y6; to[96] = m + y5 + y6;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const uchar4 *q = reinterpret_cast<device const uchar4 *>(w) + (chunk * (N / 32u) + min(first + sg, end - 1u)) * 256u + half_ * 128u + lane;
    uchar4 n0 = q[0], n1 = q[32], n2 = q[64], n3 = q[96];
    for (uint b = first + sg; b < end; b += S) {
        const uchar4 w0 = n0, w1 = n1, w2 = n2, w3 = n3;
        q = reinterpret_cast<device const uchar4 *>(w) + (chunk * (N / 32u) + min(b + S, end - 1u)) * 256u + half_ * 128u + lane;
        n0 = q[0]; n1 = q[32]; n2 = q[64]; n3 = q[96];
        float4 a = float4(0.0f);
""" + "".join(f"        {{ const ushort c = w{i // 4}.{'xyzw'[i % 4]}, e = max(c, ushort(255 - c)); a += float4(T[{i * 128}u + e - 128u]) * (c < 128 ? -1.0f : 1.0f); }}\n" for i in range(16)) + """        const int4 i_ = int4(rint(a * float(s[(chunk * (N / 32u) + b) * 32u + lane]) * unit[b * 32u + lane]));
        device atomic_uint *to_ = reinterpret_cast<device atomic_uint *>(y) + ((set * 2u + threadgroup_position_in_grid.x % 2u) * (N / 32u) + b) * 64u + lane;
        atomic_fetch_add_explicit(to_, uint(i_[0] * 65536 + i_[1]), memory_order_relaxed);
        atomic_fetch_add_explicit(to_ + 32u, uint(i_[2] * 65536 + i_[3]), memory_order_relaxed);
    }
"""
KEEP = 4                                                                 # so many of four pieces of 256 numbers are in the copy
CUT_ = 16, 17                                                            # SIMD groups, blocks of 32 words for each


def only_signs(rows, signs, keep):
    """rows [n][K] of a matrix -> turned, then only the signs, and the usual size of every 256 numbers: (w [pieces][n / 32][8][32], s [pieces][n / 32][32], the length² of a row, and of what is missing [n])"""
    n, K = rows.shape
    v = five.Spinner.spin(rows.astype(mx.float16), signs, 1).reshape(n, K // 256, 256).astype(mx.float32)
    all_ = mx.square(v).sum((1, 2))
    v = v[:, mx.array([i for i in range(K // 256) if i % 4 < keep])]
    many = mx.abs(v).sum(-1)
    s = (many / 256).astype(mx.float16)
    off = all_ - (2 * s * many - 256 * mx.square(s.astype(mx.float32))).sum(-1)
    bits = (v >= 0).astype(mx.uint32).reshape(n, -1, 8, 32)
    w = (bits << mx.arange(32, dtype=mx.uint32)).sum(-1)
    return w.reshape(n // 32, 32, -1, 8).transpose(2, 0, 3, 1), s.reshape(n // 32, 32, -1).transpose(2, 0, 1), all_, off


def rough(rows, signs):
    """rows [n][K] of a matrix -> turned, then the nearest -1, 0 and 1 times a scale for every 128: (codes [n][K / 128][128] of 0, 1 and 2, scales [n][K / 128],
    the length² of a row, and of what is missing [n])"""
    n, K = rows.shape
    v = five.Spinner.spin(rows.astype(mx.float16), signs, 1).reshape(n, K // 128, 128).astype(mx.float32)
    a = mx.abs(v)
    s = 1.5 * a.mean(-1, keepdims=True)
    for _ in range(6):                                                   # which are nearer to s than to 0? Then s is their mean
        far = (a > s / 2).astype(mx.float32)
        s = (a * far).sum(-1, keepdims=True) / mx.maximum(far.sum(-1, keepdims=True), 1)
    t = mx.sign(v) * (a > s / 2)
    s = s.astype(mx.float16)
    return (t + 1).astype(mx.uint8), s[..., 0], mx.square(v).sum((1, 2)), mx.square(v - t * s).sum((1, 2))


def packed(codes, scales):
    """-> five.py's order, for n = a multiple of 32 outputs: w [K / 256][n / 32][13][32], s [K / 256][n / 32][2][32]"""
    n, H, _ = codes.shape
    c = mx.concatenate([codes, mx.ones((n, H, 2), mx.uint8)], axis=2).reshape(n, H // 2, 52, 5).astype(mx.uint32)
    c = (c * mx.array([1, 3, 9, 27, 81], mx.uint32)).sum(-1).reshape(n, H // 2, 13, 4)
    w = (c * mx.array([1, 1 << 8, 1 << 16, 1 << 24], mx.uint32)).sum(-1)
    return w.reshape(n // 32, 32, H // 2, 13).transpose(2, 0, 3, 1), scales.reshape(n // 32, 32, H // 2, 2).transpose(2, 0, 3, 1)


class Look:
    """scores of the words that were looked at closely. ids [words]: which, in ascending order, 0 where there is none; y [rows][words]: their scores; rest: () -> what all others have together, for every row, as exp(score)"""
    def __init__(self, ids, y, rest):
        self.ids, self.y, self.rest_ = ids, y, rest

    def word(self, i):
        """the number of the word at place i"""
        return self.ids[i].astype(mx.int32) - 1

    def all(self):
        """logsumexp of all words' scores"""
        return mx.logaddexp(mx.logsumexp(self.y.astype(mx.float32), axis=-1), mx.log(self.rest_()))

    def score(self, words):
        """of one word for every row"""
        return mx.where(self.ids[None] == (words[:, None] + 1).astype(mx.uint32), self.y.astype(mx.float32), -mx.inf).max(-1)


class Rough:
    """the rough copy of a matrix"""
    def __init__(self, rows, K, N, usual, step=8192, keep=None):
        """rows(a, b): the rows a to b of the matrix. usual: how long an input usually is. keep: so many of four pieces of a row, or 0: -1, 0 and 1 instead of signs. For whole.parts that is a matrix like the others"""
        self.K, self.N, self.usual, self.room, self.keep = K, N, usual, ROOM, KEEP if keep is None else keep
        a = mx.arange(K, dtype=mx.uint32) * 2654435761
        self.signs = (1 - 2 * ((a ^ (a >> 15)) * 2246822519 >> 31).astype(mx.float32)).astype(mx.float16)
        w, s, size, off = [], [], [], []
        for at in range(0, N, step):
            if self.keep:
                p, f, l, m = only_signs(rows(at, min(at + step, N)), self.signs, self.keep)
            else:
                c, f, l, m = rough(rows(at, min(at + step, N)), self.signs)
                p, f = packed(c, f)
            mx.eval(p, f, l, m)
            for to, x in zip((w, s, size, off), (p, f, l, m)):
                to.append(x)
        self.weight, self.scales = (mx.contiguous(mx.concatenate(x, axis=1).reshape(-1)) for x in (w, s))
        self.apart = 64                                                  # scales: as in five.py
        size, off = mx.concatenate(size), mx.concatenate(off)
        self.size, self.up = mx.sqrt(size / K), 1 / mx.maximum(1 - off / mx.maximum(size, 1e-12), 0.05)
        self.slack = SURE * mx.sqrt(off / K * self.up)
        mx.eval(self.weight, self.scales, self.size, self.up, self.slack, self.signs)
        self.measure()
        del w, s
        mx.clear_cache()

    def measure(self):
        """one: how much a unit is in whole.py's sums, unit: how many units a one is"""
        self.one = self.room * self.usual / 32767 * mx.maximum(self.size, 1e-9)
        self.unit = 1 / self.one
        mx.eval(self.one, self.unit)

    def sums(self, h):
        """h [rows][K] -> how good every word looks, as whole.py adds it up"""
        x = five.Spinner.spin(h, self.signs, 4)
        if not self.keep:
            return whole.parts(x, [self], self.unit, "half", 4, 16, 17, 1, 0)
        (S, blocks), B, parts = CUT_, self.N // 32, self.K // 1024 * self.keep * 2
        each = -(-B // (S * blocks))
        return five.kernel("glance_signs", SIGNS, ["x", "w", "s", "unit", "some"], ["y"], K=self.K, N=self.N, KEEP=self.keep)(
            inputs=[x, self.weight, self.scales, self.unit, five.limits(B, -(-B // each))], grid=(parts * S * 32, each, len(x)), threadgroup=(S * 32, 1, 1),
            output_shapes=[(len(x), 2, B, 2, 32)], output_dtypes=[mx.uint32], init_value=0)[0]


class Glance:
    def __init__(self, head, usual):
        """head: once.Once with 4 bits. usual: how long an input usually is"""
        self.head, self.K, self.N, self.group, self.danger = head, head.K, head.N, head.group, mx.zeros((8,), mx.uint32)
        self.rough = Rough(lambda a, b: mx.dequantize(*(x[a:b] for x in head.arrays), group_size=head.group, bits=4), head.K, head.N, usual)
        mx.eval(self.danger)

    @staticmethod
    def possible(head):
        return five.READY and getattr(head, "bits", 0) == 4 and head.K % 1024 == 0 and head.K <= 8192 and head.N % 32 == 0 and head.N >= WORDS

    def trouble(self):
        """did a sum have too little room, or were there too many words to look at? Then what was said is not certain"""
        d = memoryview(self.danger)
        if not d[0]:
            return False
        if d[0] == 1:
            self.rough.room *= 2
            self.rough.measure()
        self.danger = mx.zeros((8,), mx.uint32)
        mx.eval(self.danger)
        return True

    def close(self, ids, x, rows):
        many, sets = len(ids), len(x)
        kind = mx.float32 if self.head.arrays[1].dtype == mx.float32 else mx.float16
        return five.kernel("glance_close", CLOSE, ["ids", "x", "w", "s", "b"], ["y"], K=self.K, G=self.group, ROWS=rows, MANY=many, TYPE="float" if kind == mx.float32 else "half")(
            inputs=[ids, x, *self.head.arrays], grid=(many // 8 * 32, sets, 1), threadgroup=(32, 1, 1), output_shapes=[(rows, many)], output_dtypes=[kind])[0]

    def __call__(self, h, want=1, more=0.0):
        """h [rows][K]: what the model makes of some words. want: so many of the likeliest have to be among them, except those with less than a chance of exp(-CUT) for every one of the best; more: and all that look less
        than so much worse than the best"""
        rows, K, N, r = *h.shape, self.N, self.rough
        sets, B = -(-rows // 4), N // 32
        h = h.astype(mx.float16)
        if rows % 4:
            h = mx.concatenate([h, mx.zeros((sets * 4 - rows, K), mx.float16)])
        x4 = mx.contiguous(h.reshape(sets, 4, K).transpose(0, 2, 1))
        length = five.kernel("glance_length", LENGTH, ["h"], ["y"], K=K)(inputs=[h], grid=(sets * 128, 1, 1), threadgroup=(32, 1, 1), output_shapes=[(sets * 4,)], output_dtypes=[mx.float32])[0]
        arrays, sizes = dict(y=r.sums(h), length=length, one=r.one, up=r.up, slack=r.slack), dict(N=N, SURE=f"{SURE}f")
        high, look, who, mass = five.kernel("glance_scan", SCAN, [*arrays, "danger"], ["high", "look", "who", "mass"], LIMIT=whole.LIMIT, **sizes)(
            inputs=[*arrays.values(), self.danger], grid=(-(-B // 8) * 256, sets, 1), threadgroup=(256, 1, 1), output_shapes=[(sets * 4, B)] * 4, output_dtypes=[mx.float32, mx.float32, mx.uint32, mx.float32])
        ids, all_ = five.kernel("glance_best", BEST, ["look", "who", "mass"], ["ids", "all"], N=N, FIRST=FIRST)(
            inputs=[look, who, mass], grid=(rows * FIRST, 1, 1), threadgroup=(FIRST, 1, 1), output_shapes=[(rows * FIRST,), (rows, FIRST // 32)], output_dtypes=[mx.uint32, mx.float32])
        z = self.close(ids, x4, rows).astype(mx.float32)
        bar = z.max(-1)
        low = mx.maximum(mx.sort(z, axis=-1)[:, -min(want, FIRST)], bar - CUT) if want > 1 else mx.full((rows,), mx.inf)
        ids = five.kernel("glance_mark", MARK, [*arrays, "high", "bar", "low", "more", "danger"], ["ids"], ROWS=rows, SETS=sets, MOST=MOST, MUST=MUST, SOME=f"{SOME}f", **sizes)(
            inputs=[*arrays.values(), high, bar, low, mx.array([more], mx.float32), self.danger], grid=(-(-B // 8) * 256, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(MOST + 2,)], output_dtypes=[mx.uint32], init_value=0)[0]
        ids = mx.sort(ids[:MOST])

        def rest():
            return five.kernel("glance_rest", REST, [*arrays, "ids", "all"], ["rest"], ROWS=rows, MOST=MOST, FIRST=FIRST, **sizes)(
                inputs=[*arrays.values(), ids, all_], grid=(sets * 32, 1, 1), threadgroup=(32, 1, 1), output_shapes=[(rows,)], output_dtypes=[mx.float32])[0]
        return Look(ids, self.close(ids, x4, rows), rest)


class Pick:
    """a good word for one row, out of a list of words: not certainly the best one, for guesses"""
    def __init__(self, head, words, usual):
        """words: their numbers, a multiple of 32"""
        self.head, self.words = head, mx.array(words, mx.int32)
        self.rough = Rough(lambda a, b: mx.dequantize(*(x[self.words[a:b]] for x in head.arrays), group_size=head.group, bits=4), head.K, len(words), usual)

    def __call__(self, h):
        """h [1][K] -> the numbers of some words that look good, and their scores"""
        r, h = self.rough, h.astype(mx.float16)
        ids = five.kernel("glance_pick", PICK, ["y", "one", "up", "words"], ["ids"], N=r.N, PICK=PICK_)(
            inputs=[r.sums(h), r.one, r.up, self.words], grid=(PICK_, 1, 1), threadgroup=(PICK_, 1, 1), output_shapes=[(PICK_,)], output_dtypes=[mx.uint32])[0]
        y = five.kernel("glance_close_one", CLOSE_ONE, ["ids", "x", "w", "s", "b"], ["y"], K=r.K, G=self.head.group)(
            inputs=[ids, h.reshape(-1), *self.head.arrays], grid=(PICK_ // 8 * 32, 1, 1), threadgroup=(32, 1, 1), output_shapes=[(PICK_,)], output_dtypes=[mx.float32])[0]
        return ids.astype(mx.int32), y[None]
