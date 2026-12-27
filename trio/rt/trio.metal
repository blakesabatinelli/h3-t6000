// GPU side of Trio: unpack weights, multiply, attend, and move rows to and from the Neural Engine. The row programs ("maps") are
// written by the compiler and added to the end of this file when the program starts. Compiled at start, no Metal toolchain needed.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

// ---------------------------------------------------------------------------------------------------------------- weights
struct UnpackParams {
    uint K, oc;                 // the slab: K rows, oc columns
    uint cols, col, n0, N;      // this part: `cols` columns from column n0 of its matrix (N wide) go to column `col` of the slab
    uint k0, all;               // the slab's rows are inputs k0 .. of the `all` inputs of the matrix
    uint group, bf16;           // MLX: weights that share one scale (32, 64 or 128); are the scales bfloat16?
    uint ic, kc, seq;           // the Neural Engine's input is [ic, kc * (seq + oc)]: X first, then W, for each of kc parts of K
    float up;                   // a power of two the Neural Engine's weights are multiplied with: it loses products below about 2^-15
};
inline float scale_value(ushort u, uint bf16) { return bf16 ? as_type<float>(uint(u) << 16u) : float(as_type<half>(u)); }

// where weight [k, c] of the slab goes: row by row for the GPU, turned into its input for the Neural Engine
#define TO_GPU(k, c) out[(k) * p.oc + (c)]
#define TO_ANE(k, c) out[((k) - (k) / p.ic * p.ic) * p.kc * (p.seq + p.oc) + (k) / p.ic * (p.seq + p.oc) + p.seq + (c)]

// MLX: the weights of one output lie together, 2, 4 or 8 bits each. One SIMD group does 32 outputs x 64 inputs.
#define UNPACK_MLX(name, bits, TO) \
kernel void name( \
    device const uint   *W [[buffer(0)]], \
    device const ushort *S [[buffer(1)]], \
    device const ushort *B [[buffer(2)]], \
    device half       *out [[buffer(3)]], \
    constant UnpackParams &p [[buffer(4)]], \
    uint2 tgid             [[threadgroup_position_in_grid]], \
    uint  lane             [[thread_index_in_simdgroup]]) \
{ \
    const uint c = tgid.x * 32u + lane, k0 = tgid.y * 64u; \
    if (c >= p.cols || k0 >= p.K) return; \
    const uint per_word = 32u / bits, mask = (1u << bits) - 1u, n = p.n0 + c; \
    device const uint   *w = W + n * (p.all / per_word) + (p.k0 + k0) / per_word; \
    device const ushort *s = S + n * (p.all / p.group), *b = B + n * (p.all / p.group); \
    for (uint h = 0; h < 64u; h += 32u) { \
        const uint  g = (p.k0 + k0 + h) / p.group; \
        const float scale = scale_value(s[g], p.bf16), bias = scale_value(b[g], p.bf16); \
        for (uint i = 0; i < 32u / per_word; ++i) { \
            const uint x = w[h / per_word + i]; \
            for (uint j = 0; j < per_word; ++j) \
                TO(k0 + h + i * per_word + j, p.col + c) = half((float((x >> (j * bits)) & mask) * scale + bias) * p.up); \
        } \
    } \
}
UNPACK_MLX(trio_unpack_mlx4_gpu, 4u, TO_GPU)
UNPACK_MLX(trio_unpack_mlx4_ane, 4u, TO_ANE)
UNPACK_MLX(trio_unpack_mlx8_gpu, 8u, TO_GPU)
UNPACK_MLX(trio_unpack_mlx8_ane, 8u, TO_ANE)
UNPACK_MLX(trio_unpack_mlx2_gpu, 2u, TO_GPU)
UNPACK_MLX(trio_unpack_mlx2_ane, 2u, TO_ANE)

// 16-bit numbers as they are, the weights of one output together
#define UNPACK_HALF(name, TO) \
kernel void name( \
    device const half   *W [[buffer(0)]], \
    device const ushort *S [[buffer(1)]], \
    device const ushort *B [[buffer(2)]], \
    device half       *out [[buffer(3)]], \
    constant UnpackParams &p [[buffer(4)]], \
    uint2 tgid             [[threadgroup_position_in_grid]], \
    uint  lane             [[thread_index_in_simdgroup]]) \
{ \
    const uint c = tgid.x * 32u + lane, k0 = tgid.y * 64u; \
    if (c >= p.cols || k0 >= p.K) return; \
    device const half *w = W + (p.n0 + c) * p.all + p.k0; \
    for (uint k = k0; k < k0 + 64u; ++k) TO(k, p.col + c) = half(float(w[k]) * p.up); \
}
UNPACK_HALF(trio_unpack_half_gpu, TO_GPU)
UNPACK_HALF(trio_unpack_half_ane, TO_ANE)

// Weights of -1, 0 and 1: 128 of them are 26 bytes, each one five digits to the base of 3; a 16-bit scale for every 128.
// W [K / 256][N / 32][13][32] words: 52 bytes for 256 inputs, 32 outputs next to each other. S [K / 256][N / 32][2][32]
constant ushort DIGITS[243] = {                             // the five digits of a byte, 2 bits each
    0, 1, 2, 4, 5, 6, 8, 9, 10, 16, 17, 18, 20, 21, 22, 24, 25, 26, 32, 33, 34, 36, 37, 38, 40, 41, 42,
    64, 65, 66, 68, 69, 70, 72, 73, 74, 80, 81, 82, 84, 85, 86, 88, 89, 90, 96, 97, 98, 100, 101, 102, 104, 105, 106,
    128, 129, 130, 132, 133, 134, 136, 137, 138, 144, 145, 146, 148, 149, 150, 152, 153, 154, 160, 161, 162, 164, 165, 166, 168, 169, 170,
    256, 257, 258, 260, 261, 262, 264, 265, 266, 272, 273, 274, 276, 277, 278, 280, 281, 282, 288, 289, 290, 292, 293, 294, 296, 297, 298,
    320, 321, 322, 324, 325, 326, 328, 329, 330, 336, 337, 338, 340, 341, 342, 344, 345, 346, 352, 353, 354, 356, 357, 358, 360, 361, 362,
    384, 385, 386, 388, 389, 390, 392, 393, 394, 400, 401, 402, 404, 405, 406, 408, 409, 410, 416, 417, 418, 420, 421, 422, 424, 425, 426,
    512, 513, 514, 516, 517, 518, 520, 521, 522, 528, 529, 530, 532, 533, 534, 536, 537, 538, 544, 545, 546, 548, 549, 550, 552, 553, 554,
    576, 577, 578, 580, 581, 582, 584, 585, 586, 592, 593, 594, 596, 597, 598, 600, 601, 602, 608, 609, 610, 612, 613, 614, 616, 617, 618,
    640, 641, 642, 644, 645, 646, 648, 649, 650, 656, 657, 658, 660, 661, 662, 664, 665, 666, 672, 673, 674, 676, 677, 678, 680, 681, 682 };
#define UNPACK_THREE(name, TO) \
kernel void name( \
    device const uchar  *W [[buffer(0)]], \
    device const half   *S [[buffer(1)]], \
    device const ushort *B [[buffer(2)]], \
    device half       *out [[buffer(3)]], \
    constant UnpackParams &p [[buffer(4)]], \
    uint2 tgid             [[threadgroup_position_in_grid]], \
    uint  lane             [[thread_index_in_simdgroup]]) \
{ \
    const uint c = tgid.x * 32u + lane, k0 = tgid.y * 128u; \
    if (c >= p.cols || k0 >= p.K) return; \
    const uint g = (p.k0 + k0) / 128u & 1u, at = (p.k0 + k0) / 256u * (p.N / 32u) + p.n0 / 32u + tgid.x; \
    device const uchar *w = W + at * 1664u + lane * 4u; \
    const float scale = float(S[(at * 2u + g) * 32u + lane]) * p.up; \
    for (uint i = 0; i < 26u; ++i) { \
        const uint b = g * 26u + i, d = DIGITS[w[b / 4u * 128u + b % 4u]]; \
        for (uint j = 0; j < (i < 25u ? 5u : 3u); ++j) \
            TO(k0 + i * 5u + j, p.col + c) = half(float(int(d >> (2u * j) & 3u) - 1) * scale); \
    } \
}
UNPACK_THREE(trio_unpack_three_gpu, TO_GPU)
UNPACK_THREE(trio_unpack_three_ane, TO_ANE)

// The video model: [N / 32][K / 32][8][32] words of four signed 8-bit weights (inputs), a 16-bit scale for every 32 inputs of an output.
#define UNPACK_H3W8(name, TO) \
kernel void name( \
    device const uint   *W [[buffer(0)]], \
    device const half   *S [[buffer(1)]], \
    device const ushort *B [[buffer(2)]], \
    device half       *out [[buffer(3)]], \
    constant UnpackParams &p [[buffer(4)]], \
    uint2 tgid             [[threadgroup_position_in_grid]], \
    uint  lane             [[thread_index_in_simdgroup]]) \
{ \
    const uint c = tgid.x * 32u + lane; \
    if (c >= p.cols || tgid.y * 64u >= p.K) return; \
    for (uint h = 0; h < 2u; ++h) { \
        const uint kt = tgid.y * 2u + h, tile = (p.n0 / 32u + tgid.x) * (p.all / 32u) + p.k0 / 32u + kt; \
        const float scale = float(S[tile * 32u + lane]); \
        for (uint i = 0; i < 8u; ++i) { \
            const uint x = W[tile * 256u + i * 32u + lane]; \
            for (uint j = 0; j < 4u; ++j) \
                TO(kt * 32u + i * 4u + j, p.col + c) = half(float(int(x << (24u - 8u * j)) >> 24) * scale * p.up); \
        } \
    } \
}
UNPACK_H3W8(trio_unpack_h3w8_gpu, TO_GPU)
UNPACK_H3W8(trio_unpack_h3w8_ane, TO_ANE)

// ---------------------------------------------------------------------------------------------------------------- moving rows
struct MoveParams { uint ic, kc, oc, seq, ld, rows; float down; };      // rows: how many of the seq rows exist, the rest is zero; down: 1 / up

// X[rows, K] -> the X part of a Neural Engine input, turned. Threadgroups (seq / 32, K / 32) of 32 x 8.
kernel void trio_x_to_ane(
    device const half    *X   [[buffer(0)]],
    device half          *in  [[buffer(1)]],
    constant MoveParams  &p   [[buffer(2)]],
    uint2 tgid                [[threadgroup_position_in_grid]],
    uint2 ltid                [[thread_position_in_threadgroup]])
{
    const uint s0 = tgid.x * 32u, k0 = tgid.y * 32u;
    if (s0 >= p.seq || k0 >= p.ic * p.kc) return;
    threadgroup half tile[32][33];
    for (uint r = ltid.y; r < 32u; r += 8u) tile[r][ltid.x] = s0 + r < p.rows ? X[(s0 + r) * p.ld + k0 + ltid.x] : 0.0h;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint part = k0 / p.ic, ch0 = k0 - part * p.ic, sp = p.seq + p.oc;
    for (uint k = ltid.y; k < 32u; k += 8u) in[(ch0 + k) * p.kc * sp + part * sp + s0 + ltid.x] = tile[ltid.x][k];
}

// The Neural Engine's result [oc, seq] -> rows of Y. Threadgroups (oc / 32, seq / 32) of 32 x 8.
kernel void trio_y_from_ane(
    device const half    *out [[buffer(0)]],
    device half          *Y   [[buffer(1)]],
    constant MoveParams  &p   [[buffer(2)]],
    uint2 tgid                [[threadgroup_position_in_grid]],
    uint2 ltid                [[thread_position_in_threadgroup]])
{
    const uint o0 = tgid.x * 32u, s0 = tgid.y * 32u;
    if (o0 >= p.oc || s0 >= p.seq) return;
    threadgroup half tile[32][33];
    for (uint r = ltid.y; r < 32u; r += 8u) tile[r][ltid.x] = out[(o0 + r) * p.seq + s0 + ltid.x];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = ltid.y; r < 32u; r += 8u) if (s0 + r < p.rows) Y[(s0 + r) * p.ld + o0 + ltid.x] = half(float(tile[ltid.x][r]) * p.down);
}

// ---------------------------------------------------------------------------------------------------------------- products
struct GemmParams { uint M, N, K, ldA, ldC; };

// C[M, N] = A[M, K] B[K, N], 64 x 64 per threadgroup of 128 threads, sums in 32 bits
kernel void trio_gemm(
    device const half    *A   [[buffer(0)]],
    device const half    *B   [[buffer(1)]],
    device half          *C   [[buffer(2)]],
    constant GemmParams  &d   [[buffer(3)]],
    uint2 tgid                [[threadgroup_position_in_grid]],
    uint2 ntg                 [[threadgroups_per_grid]],
    uint  tid                 [[thread_index_in_threadgroup]],
    uint  sgid                [[simdgroup_index_in_threadgroup]],
    uint  lane                [[thread_index_in_simdgroup]])
{
    // in stripes 8 threadgroups wide, so neighbors read the same part of B
    const uint linear = tgid.y * ntg.x + tgid.x, stripe = ntg.y * 8u, first = linear / stripe * 8u;
    const uint width = min(8u, ntg.x - first), in = linear % stripe;
    const uint row0 = in / width * 64u, col0 = (first + in % width) * 64u;
    if (row0 >= d.M || col0 >= d.N) return;
    const uint sg_row = (sgid >> 1u) * 32u, sg_col = (sgid & 1u) * 32u;

    simdgroup_float8x8 acc[4][4];
    #pragma unroll
    for (uint i = 0; i < 4u; ++i)
        for (uint j = 0; j < 4u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    constexpr uint LA = 40u, LB = 72u;                      // a little wider than the data, against memory bank conflicts
    threadgroup half As[64 * 40];
    threadgroup half Bs[32 * 72];

    for (uint k = 0; k < d.K; k += 32u) {
        {
            const uint r = tid >> 1u, c = (tid & 1u) * 16u;
            const device half4 *src = reinterpret_cast<const device half4 *>(A + (row0 + r) * d.ldA + k + c);
            threadgroup half4  *dst = reinterpret_cast<threadgroup half4 *>(As + r * LA + c);
            dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; dst[3] = src[3];
        }
        {
            const uint r = tid >> 2u, c = (tid & 3u) * 16u;
            const device half4 *src = reinterpret_cast<const device half4 *>(B + (k + r) * d.N + col0 + c);
            threadgroup half4  *dst = reinterpret_cast<threadgroup half4 *>(Bs + r * LB + c);
            dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; dst[3] = src[3];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_half8x8 a[4], b[4];
        #pragma unroll
        for (uint kk = 0; kk < 32u; kk += 8u) {
            #pragma unroll
            for (uint i = 0; i < 4u; ++i) simdgroup_load(a[i], As + (sg_row + i * 8u) * LA + kk, LA);
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) simdgroup_load(b[j], Bs + kk * LB + sg_col + j * 8u, LB);
            #pragma unroll
            for (uint i = 0; i < 4u; ++i)
                for (uint j = 0; j < 4u; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *out = reinterpret_cast<threadgroup float *>(As) + sgid * 256u;   // 16 x 16 at a time, in the space of As
    #pragma unroll
    for (uint qi = 0; qi < 2u; ++qi) {
        #pragma unroll
        for (uint qj = 0; qj < 2u; ++qj) {
            simdgroup_store(acc[qi * 2u][qj * 2u],           out,        16u);
            simdgroup_store(acc[qi * 2u][qj * 2u + 1u],      out + 8u,   16u);
            simdgroup_store(acc[qi * 2u + 1u][qj * 2u],      out + 128u, 16u);
            simdgroup_store(acc[qi * 2u + 1u][qj * 2u + 1u], out + 136u, 16u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint r = lane >> 1u, c = (lane & 1u) * 8u;    // two threads a row
            const threadgroup float4 *src = reinterpret_cast<const threadgroup float4 *>(out + r * 16u + c);
            device half4 *dst = reinterpret_cast<device half4 *>(C + (row0 + sg_row + qi * 16u + r) * d.ldC + col0 + sg_col + qj * 16u + c);
            dst[0] = half4(src[0]);
            dst[1] = half4(src[1]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------- attention
struct PrepParams { uint what, from, row0, rows, first, ld, qcol, kcol, vcol, turned, norm, angle_ld; float eps; uint d; };   // d: 128 or 256

// One head: its Q, K and V, columns of X[rows, ld], each to a piece of its own, Q and K normalized and turned on the way.
// Threadgroups (some of Q, K and V, starting with `what`; rows), 32 threads each. Row `from` of X becomes row row0; `first`: the row of
// the angles that belongs to row 0.
kernel void trio_look_prep(
    device const half   *X      [[buffer(0)]],
    device half         *Q      [[buffer(1)]],
    device half         *K      [[buffer(2)]],
    device half         *V      [[buffer(3)]],
    device const half   *q_norm [[buffer(4)]],
    device const half   *k_norm [[buffer(5)]],
    device const float  *cs     [[buffer(6)]],
    device const float  *sn     [[buffer(7)]],
    constant PrepParams &p      [[buffer(8)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint  lane                  [[thread_index_in_simdgroup]])
{
    const uint what = p.what + tgid.x, s = p.row0 + tgid.y;
    if (what >= 3u || tgid.y >= p.rows) return;
    const uint n = p.d / 32u;
    threadgroup float all[256];
    device const half *in = X + (p.from + tgid.y) * p.ld + (what == 0u ? p.qcol : what == 1u ? p.kcol : p.vcol);
    device half *out = (what == 0u ? Q : what == 1u ? K : V) + s * p.d;
    float x[8];
    for (uint i = 0; i < n; ++i) x[i] = float(in[i * 32u + lane]);
    if (what < 2u) {
        if (p.norm) {
            device const half *w = what == 0u ? q_norm : k_norm;
            float sum = 0.0f;
            for (uint i = 0; i < n; ++i) sum += x[i] * x[i];
            const float inv = rsqrt(simd_sum(sum) / float(p.d) + p.eps);
            for (uint i = 0; i < n; ++i) x[i] *= inv * float(w[i * 32u + lane]);
        }
        if (p.turned) {                                     // channel d is turned together with channel d + turned / 2
            for (uint i = 0; i < n; ++i) all[i * 32u + lane] = x[i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint half_ = p.turned / 2u;
            device const float *c = cs + (p.first + s) * p.angle_ld, *sn_ = sn + (p.first + s) * p.angle_ld;
            for (uint i = 0; i < n; ++i) {
                const uint d = i * 32u + lane;
                if (d < half_)         x[i] = all[d] * c[d] - all[d + half_] * sn_[d];
                else if (d < p.turned) x[i] = all[d] * c[d - half_] + all[d - half_] * sn_[d - half_];
            }
        }
    }
    for (uint i = 0; i < n; ++i) out[i * 32u + lane] = half(x[i]);
}

struct LookParams { uint T, S, tile0, causal, ld; float scale, out_scale, skip_eps; };

// Attention for one head: 32 queries per threadgroup, 4 SIMD groups that each own 32 of the 128 channels. Same method as
// h3_flash_attn_diag_ghost_dense. causal: query t sees keys 0 .. S - T + t, otherwise all S keys. Threadgroups (tiles, 1), 128 threads.
kernel void trio_look(
    device const half   *Qh_ [[buffer(0)]], // [T, 128]
    device const half   *Kh_ [[buffer(1)]], // [S, 128]
    device const half   *Vh_ [[buffer(2)]],
    device half         *O [[buffer(3)]], // [T, ld]
    constant LookParams &p [[buffer(4)]],
    uint2 tgid             [[threadgroup_position_in_grid]],
    uint  sgid             [[simdgroup_index_in_threadgroup]],
    uint  lane             [[thread_index_in_simdgroup]])
{
    const uint q0 = (tgid.x + p.tile0) * 32u;
    if (q0 >= p.T) return;

    const uint d0  = sgid * 32u;
    const float scale = p.scale * 1.4426950408889634f;      // scores in powers of two
    device const half *Qh = Qh_ + d0;
    device const half *Kh = Kh_ + d0;
    device const half *Vh = Vh_ + d0;
    const uint place = p.causal ? p.S - p.T + q0 : q0;      // query 0's own place among the keys

    simdgroup_float8x8 o[4][4];
    #pragma unroll
    for (uint q = 0; q < 4u; ++q)
        for (uint j = 0; j < 4u; ++j)
            o[q][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float S_part[4][32 * 32];
    threadgroup half  P_mat[32 * 32];
    threadgroup float D_mat[4][64];
    threadgroup uint  tg_flags[4];
    D_mat[sgid][lane]       = 0.0f;
    D_mat[sgid][lane + 32u] = 0.0f;

    float rm[8], rl[8];
    #pragma unroll
    for (uint r = 0; r < 8u; ++r) { rm[r] = -1e20f; rl[r] = 0.0f; }

    // the query's own block of keys first: it usually holds the largest score; then backwards, around the end if all are seen
    const uint last   = p.causal ? min(place + 31u, p.S - 1u) >> 5u : (p.S - 1u) >> 5u;
    const uint own    = p.causal ? last : place >> 5u;
    const uint r_base = sgid * 8u;
    for (uint step = 0; step <= last; ++step) {
        const uint kb = own >= step ? own - step : own + last + 1u - step;
        const uint k0 = kb * 32u;
        const bool edge = k0 + 31u > (p.causal ? place : p.S - 1u);   // some of these keys are hidden from some of the queries

        // 1. this SIMD group's part of Q K^T
        simdgroup_float8x8 s[4][4];
        #pragma unroll
        for (uint q = 0; q < 4u; ++q)
            for (uint j = 0; j < 4u; ++j)
                s[q][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint d = 0; d < 4u; ++d) {
            simdgroup_half8x8 qm[4], km[4];
            #pragma unroll
            for (uint q = 0; q < 4u; ++q)
                simdgroup_load(qm[q], Qh + (q0 + q * 8u) * 128u + d * 8u, 128u);
            #pragma unroll
            for (uint j = 0; j < 4u; ++j)
                simdgroup_load(km[j], Kh + (k0 + j * 8u) * 128u + d * 8u, 128u, ulong2(0), true);
            #pragma unroll
            for (uint q = 0; q < 4u; ++q)
                for (uint j = 0; j < 4u; ++j)
                    simdgroup_multiply_accumulate(s[q][j], qm[q], km[j], s[q][j]);
        }
        #pragma unroll
        for (uint q = 0; q < 4u; ++q)
            for (uint j = 0; j < 4u; ++j)
                simdgroup_store(s[q][j], S_part[sgid] + (q * 8u) * 32u + j * 8u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. softmax so far, 8 rows per SIMD group
        uint flags = 0u;
        #pragma unroll
        for (uint r = 0; r < 8u; ++r) {
            const uint row = r_base + r, idx = row * 32u + lane;
            const bool seen = !edge || k0 + lane <= (p.causal ? place + row : p.S - 1u);
            const float sv = seen ? (S_part[0][idx] + S_part[1][idx] + S_part[2][idx] + S_part[3][idx]) * scale : -1e20f;
            const float m_blk = simd_max(sv);
            const float m_old = rm[r];
            const float m_new = max(m_old, m_blk);
            const bool  chg   = (m_new > m_old) && (m_old > -1e15f);
            const float a     = chg ? exp2(m_old - m_new) : 1.0f;
            const float pv    = seen ? exp2(sv - m_new) : 0.0f;
            const float l_blk = simd_sum(pv);
            const float l_new = rl[r] * a + l_blk;
            rm[r] = m_new;
            rl[r] = l_new;
            if (chg) flags |= 1u;
            if (chg || l_blk > p.skip_eps * l_new) flags |= 2u;
            if (lane == 0u) D_mat[sgid][r * 9u] = a;
            P_mat[idx] = half(pv);
        }
        if (lane == 0u) tg_flags[sgid] = flags;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. O += P V, unless this block of keys adds nothing that 16 bits could show
        if ((tg_flags[0] | tg_flags[1] | tg_flags[2] | tg_flags[3]) & 2u) {
            #pragma unroll
            for (uint q = 0; q < 4u; ++q) {
                if (tg_flags[q] & 1u) {
                    simdgroup_float8x8 da;
                    simdgroup_load(da, D_mat[q], 8u);
                    #pragma unroll
                    for (uint j = 0; j < 4u; ++j) simdgroup_multiply(o[q][j], da, o[q][j]);
                }
            }
            #pragma unroll
            for (uint kk = 0; kk < 4u; ++kk) {
                simdgroup_half8x8 pm[4], vm[4];
                #pragma unroll
                for (uint q = 0; q < 4u; ++q) simdgroup_load(pm[q], P_mat + (q * 8u) * 32u + kk * 8u, 32u);
                #pragma unroll
                for (uint j = 0; j < 4u; ++j) simdgroup_load(vm[j], Vh + (k0 + kk * 8u) * 128u + j * 8u, 128u);
                #pragma unroll
                for (uint q = 0; q < 4u; ++q)
                    for (uint j = 0; j < 4u; ++j)
                        simdgroup_multiply_accumulate(o[q][j], pm[q], vm[j], o[q][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane < 8u) D_mat[sgid][lane * 9u] = 1.0f / max(rl[lane], 1e-30f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint q = 0; q < 4u; ++q) {
        simdgroup_float8x8 dinv;
        simdgroup_load(dinv, D_mat[q], 8u);
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) {
            simdgroup_multiply(o[q][j], dinv, o[q][j]);
            simdgroup_store(o[q][j], S_part[sgid] + (q * 8u) * 32u + j * 8u, 32u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0; r < 32u; ++r)
        if (q0 + r < p.T) O[(q0 + r) * p.ld + d0 + lane] = half(S_part[sgid][r * 32u + lane] * p.out_scale);
}

// The same for heads that are 256 wide: 16 queries per threadgroup, 8 SIMD groups that each own 32 channels. Threadgroups (2 x tiles, 1), 256 threads.
kernel void trio_look_256(
    device const half   *Qh_ [[buffer(0)]], // [T, 256]
    device const half   *Kh_ [[buffer(1)]], // [S, 256]
    device const half   *Vh_ [[buffer(2)]],
    device half         *O [[buffer(3)]], // [T, ld]
    constant LookParams &p [[buffer(4)]],
    uint2 tgid             [[threadgroup_position_in_grid]],
    uint  sgid             [[simdgroup_index_in_threadgroup]],
    uint  lane             [[thread_index_in_simdgroup]])
{
    const uint q0 = (tgid.x + p.tile0 * 2u) * 16u;
    if (q0 >= p.T) return;

    const uint d0  = sgid * 32u;
    const float scale = p.scale * 1.4426950408889634f;
    device const half *Qh = Qh_ + d0;
    device const half *Kh = Kh_ + d0;
    device const half *Vh = Vh_ + d0;
    const uint place = p.causal ? p.S - p.T + q0 : q0;

    simdgroup_float8x8 o[2][4];
    #pragma unroll
    for (uint q = 0; q < 2u; ++q)
        for (uint j = 0; j < 4u; ++j)
            o[q][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float S_part[8][16 * 32];
    threadgroup half  P_mat[16 * 32];
    threadgroup float D_mat[2][64];
    threadgroup uint  tg_flags[2];
    if (sgid < 2u) {
        D_mat[sgid][lane]       = 0.0f;
        D_mat[sgid][lane + 32u] = 0.0f;
    }
    float rm[8], rl[8];
    #pragma unroll
    for (uint r = 0; r < 8u; ++r) { rm[r] = -1e20f; rl[r] = 0.0f; }

    const uint last = p.causal ? min(place + 15u, p.S - 1u) >> 5u : (p.S - 1u) >> 5u;
    const uint own  = p.causal ? last : place >> 5u;
    for (uint step = 0; step <= last; ++step) {
        const uint kb = own >= step ? own - step : own + last + 1u - step;
        const uint k0 = kb * 32u;
        const bool edge = k0 + 31u > (p.causal ? place : p.S - 1u);

        simdgroup_float8x8 s[2][4];
        #pragma unroll
        for (uint q = 0; q < 2u; ++q)
            for (uint j = 0; j < 4u; ++j)
                s[q][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint d = 0; d < 4u; ++d) {
            simdgroup_half8x8 qm[2], km[4];
            #pragma unroll
            for (uint q = 0; q < 2u; ++q)
                simdgroup_load(qm[q], Qh + (q0 + q * 8u) * 256u + d * 8u, 256u);
            #pragma unroll
            for (uint j = 0; j < 4u; ++j)
                simdgroup_load(km[j], Kh + (k0 + j * 8u) * 256u + d * 8u, 256u, ulong2(0), true);
            #pragma unroll
            for (uint q = 0; q < 2u; ++q)
                for (uint j = 0; j < 4u; ++j)
                    simdgroup_multiply_accumulate(s[q][j], qm[q], km[j], s[q][j]);
        }
        #pragma unroll
        for (uint q = 0; q < 2u; ++q)
            for (uint j = 0; j < 4u; ++j)
                simdgroup_store(s[q][j], S_part[sgid] + (q * 8u) * 32u + j * 8u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgid < 2u) {
            uint flags = 0u;
            #pragma unroll
            for (uint r = 0; r < 8u; ++r) {
                const uint row = sgid * 8u + r, idx = row * 32u + lane;
                const bool seen = !edge || k0 + lane <= (p.causal ? place + row : p.S - 1u);
                const float sum = S_part[0][idx] + S_part[1][idx] + S_part[2][idx] + S_part[3][idx] + S_part[4][idx] + S_part[5][idx] + S_part[6][idx] + S_part[7][idx];
                const float sv = seen ? sum * scale : -1e20f;
                const float m_blk = simd_max(sv);
                const float m_old = rm[r];
                const float m_new = max(m_old, m_blk);
                const bool  chg   = (m_new > m_old) && (m_old > -1e15f);
                const float a     = chg ? exp2(m_old - m_new) : 1.0f;
                const float pv    = seen ? exp2(sv - m_new) : 0.0f;
                const float l_blk = simd_sum(pv);
                const float l_new = rl[r] * a + l_blk;
                rm[r] = m_new;
                rl[r] = l_new;
                if (chg) flags |= 1u;
                if (chg || l_blk > p.skip_eps * l_new) flags |= 2u;
                if (lane == 0u) D_mat[sgid][r * 9u] = a;
                P_mat[idx] = half(pv);
            }
            if (lane == 0u) tg_flags[sgid] = flags;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if ((tg_flags[0] | tg_flags[1]) & 2u) {
            #pragma unroll
            for (uint q = 0; q < 2u; ++q) {
                if (tg_flags[q] & 1u) {
                    simdgroup_float8x8 da;
                    simdgroup_load(da, D_mat[q], 8u);
                    #pragma unroll
                    for (uint j = 0; j < 4u; ++j) simdgroup_multiply(o[q][j], da, o[q][j]);
                }
            }
            #pragma unroll
            for (uint kk = 0; kk < 4u; ++kk) {
                simdgroup_half8x8 pm[2], vm[4];
                #pragma unroll
                for (uint q = 0; q < 2u; ++q) simdgroup_load(pm[q], P_mat + (q * 8u) * 32u + kk * 8u, 32u);
                #pragma unroll
                for (uint j = 0; j < 4u; ++j) simdgroup_load(vm[j], Vh + (k0 + kk * 8u) * 256u + j * 8u, 256u);
                #pragma unroll
                for (uint q = 0; q < 2u; ++q)
                    for (uint j = 0; j < 4u; ++j)
                        simdgroup_multiply_accumulate(o[q][j], pm[q], vm[j], o[q][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sgid < 2u && lane < 8u) D_mat[sgid][lane * 9u] = 1.0f / max(rl[lane], 1e-30f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint q = 0; q < 2u; ++q) {
        simdgroup_float8x8 dinv;
        simdgroup_load(dinv, D_mat[q], 8u);
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) {
            simdgroup_multiply(o[q][j], dinv, o[q][j]);
            simdgroup_store(o[q][j], S_part[sgid] + (q * 8u) * 32u + j * 8u, 32u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0; r < 16u; ++r)
        if (q0 + r < p.T) O[(q0 + r) * p.ld + d0 + lane] = half(S_part[sgid][r * 32u + lane] * p.out_scale);
}
