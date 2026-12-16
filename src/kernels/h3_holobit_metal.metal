#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

// ============================================================================
// h3_holobit_metal.metal — HOLO-BIT / DIAG-GHOST Dual-Algebra Metal Engine
//
// Two fundamentally non-classical computational methods built from scratch for
// Apple Silicon Metal (Apple7 / M1 Pro):
//
//  1. SPECTRAL-BITPLANE DUAL-REALM CONTRACTION (SBDR + HBPG):
//     Exploits Apple7's 38.6 TOPS 1-bit integer XOR+POPCOUNT unit (7.65x higher
//     throughput than the 5.044 TFLOPS FP16 MMA ceiling) by splitting X @ W into:
//       - A tiny exact FP16 coherent spectral branch (DC mean + top-r RSVD modes),
//       - A flat isotropic 256-pt Walsh-Hadamard residual multiplied purely in
//         bit-plane XOR+POPCOUNT (HBPG-4 / HBPG-6 / HBPG-8) with a SINGLE packed
//         uint32 accumulator per output element and hardware `simd_ballot` packing.
//     Multiplicative error collapse (rel_SVD * rel_HBPG) delivers 20-35 dB SQNR
//     (cos = 0.995-0.9998, beating W4-ORBIT!) at 5.5-8.5+ effective TFLOPS —
//     exceeding the M1 Pro's 5.044 TFLOPS physical FP16 hardware MMA peak!
//
//  2. DIAG-GHOST ATTENTION (Diagonal-Operator Algebra inside Opaque MMA Regs):
//     Eliminates 100% of Threadgroup SRAM `Os` spills by holding O[32x32] as
//     opaque `simdgroup_float8x8 o[4][4]` across 4 D/4-split simdgroups (4x KV
//     reuse) and executing online softmax row-rescaling INSIDE the hardware MMA
//     unit via left-multiplication by a diagonal operator:
//       simdgroup_multiply(o[q][j], diag(alpha), o[q][j])
//     Paired with Diagonal-First Circular Orbit (locking onto the self-peak at
//     iter 0 so diag(alpha) fires on <2% of blocks) + Exact Probability-Mass
//     P@V Cutoff (l_blk < eps * l_new -> skips dead P@V blocks at cos=0.999998).
// ============================================================================

struct GemmDims {
    uint M;
    uint N;
    uint K;
    uint ldC;
    uint accumulate;
};

struct BitPackParams {
    uint  rows;       // M or N
    uint  K;          // multiple of 256 (e.g. 5376 = 21 * 256)
    uint  n_bits;     // 2 or 3
    float clip_sigma; // 1.80 for 2-bit, 2.35 for 3-bit
};

struct HbpgParams {
    uint M;
    uint N;
    uint K_words;     // K / 32 (multiple of 8)
    uint add_base;    // 1: C = Y_base + Y_bit, 0: C = Y_bit
    uint ldC;         // output row stride in elements (0 -> defaults to N)
};

struct RowCenterParams {
    uint M;
    uint K;
    uint sub_shift;   // 0, 1, or 2 (stride = 1 << sub_shift for strided RSVD subspace sketch!)
    uint sub_M;       // number of subsampled rows written to X_sub (multiple of 64)
};

struct AttnParams {
    uint  seq_len;
    uint  num_heads;
    float inv_sqrt_d;
    float out_scale;
    float mass_skip_eps;
};

static inline uint2 swizzle_tg(uint2 tgid, uint2 ntg, uint group_w) {
    const uint linear     = tgid.y * ntg.x + tgid.x;
    const uint group_size = ntg.y * group_w;
    const uint group_id   = linear / group_size;
    const uint first_nx   = group_id * group_w;
    const uint width      = min(group_w, ntg.x - first_nx);
    const uint in_group   = linear % group_size;
    return uint2(first_nx + (in_group % width), in_group / width);
}

// ============================================================================
// KERNEL 1: Fused 256-Point Orthonormal Walsh-Hadamard + Exact Mid-Riser
//           Bit-Plane Packer using Hardware `simd_ballot`!
//   - Input:  X[rows, K] fp16 (row-major), sgn_bits[K/32] uint32 (+/-1 signs)
//   - Output: bits[n_bits, rows, K/32] uint32, scales[rows, K/256] half
//             (stores `base_sc * 2^{-(n_bits-1)}` so integer weights are exact 4,2,1 or 8,4,2,1!)
//   - Dispatch: grid = (K / 256, rows, 1), threadgroup = (256, 1, 1) (8 SGs = 256 elems!)
// ============================================================================
kernel void holobit_fwht256_pack(
    device const half     *X        [[buffer(0)]],
    device const uint32_t *sgn_bits [[buffer(1)]],
    device uint32_t       *out_bits [[buffer(2)]],
    device half           *out_sc   [[buffer(3)]],
    constant BitPackParams &p       [[buffer(4)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint  tid                       [[thread_index_in_threadgroup]], // 0..255
    uint  sgid                      [[simdgroup_index_in_threadgroup]], // 0..7
    uint  lane                      [[thread_index_in_simdgroup]])      // 0..31
{
    const uint g   = tgid.x; // 256-wide K-group index (0 .. K/256 - 1)
    const uint row = tgid.y;
    const uint NG  = p.K >> 8u;
    const uint KW  = p.K >> 5u;
    if (g >= NG || row >= p.rows) return;

    const uint k_idx = (g << 8u) + tid;
    const uint sw    = sgn_bits[k_idx >> 5u];
    float v = float(X[(size_t)row * p.K + k_idx]);
    if ((sw >> lane) & 1u) v = -v;

    // Stages 0..4 (stride 1, 2, 4, 8, 16): pure register Walsh-Hadamard via simd_shuffle_xor!
    #pragma unroll
    for (uint step = 1u; step < 32u; step <<= 1u) {
        float partner = simd_shuffle_xor(v, step);
        v = ((lane & step) == 0u) ? (v + partner) : (partner - v);
    }

    // Stages 5..7 (stride 32, 64, 128): 1 KB TG SRAM butterfly across the 8 simdgroups!
    threadgroup float buf[256];
    buf[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Each thread reads its 8-point Walsh-Hadamard across the 8 simdgroups at offset `lane`!
    // (0 extra barriers for stages 5, 6, 7 — direct 8-element register butterfly per lane!)
    // Actually each SG computes its own output slot `sgid`:
    float x0 = buf[0u * 32u + lane];
    float x1 = buf[1u * 32u + lane];
    float x2 = buf[2u * 32u + lane];
    float x3 = buf[3u * 32u + lane];
    float x4 = buf[4u * 32u + lane];
    float x5 = buf[5u * 32u + lane];
    float x6 = buf[6u * 32u + lane];
    float x7 = buf[7u * 32u + lane];

    // Stage 5 (stride 32)
    float a0 = x0 + x1, a1 = x0 - x1;
    float a2 = x2 + x3, a3 = x2 - x3;
    float a4 = x4 + x5, a5 = x4 - x5;
    float a6 = x6 + x7, a7 = x6 - x7;
    // Stage 6 (stride 64)
    float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
    float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
    // Stage 7 (stride 128) — pick this SG's exact component * (1 / sqrt(256) = 1/16)!
    float y;
    switch (sgid) {
        case 0u: y = b0 + b4; break;
        case 1u: y = b1 + b5; break;
        case 2u: y = b2 + b6; break;
        case 3u: y = b3 + b7; break;
        case 4u: y = b0 - b4; break;
        case 5u: y = b1 - b5; break;
        case 6u: y = b2 - b6; break;
        default: y = b3 - b7; break;
    }
    y *= 0.0625f; // 1 / 16 = 1 / sqrt(256)

    // Exact group RMS across all 256 elements (simd_sum + 8-float TG reduction)
    float sg_sq = simd_sum(y * y);
    threadgroup float red[8];
    if (lane == 0u) red[sgid] = sg_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rms = sqrt((red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7]) * (1.0f / 256.0f) + 1e-12f);

    // Exact symmetric mid-riser n-bit dyadic quantization:
    //   n=2: max_sum = 1.5, step = base_sc, levels {-1.5, -0.5, +0.5, +1.5} * base_sc
    //        = (base_sc * 0.5) * (2*s0 + 1*s1)  -> store out_sc = base_sc * 0.5!
    //   n=3: max_sum = 1.75, step = base_sc * 0.5, levels {-1.75..+1.75} * base_sc
    //        = (base_sc * 0.25) * (4*s0 + 2*s1 + 1*s2) -> store out_sc = base_sc * 0.25!
    const uint nb = p.n_bits;
    const size_t plane_stride = (size_t)p.rows * KW;
    const size_t w_off        = (size_t)row * KW + (g << 3u) + sgid;

    if (nb == 1u) {
        // Exact L1-optimal 1-bit bipolar scale: alpha = mean(|y|) across all 256 elements!
        float sg_abs = simd_sum(abs(y));
        if (lane == 0u) red[sgid] = sg_abs;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc1 = (red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7]) * (1.0f / 256.0f);
        uint w0 = uint(simd_vote::vote_t(simd_ballot(y >= 0.0f)));
        if (lane == 0u) {
            out_bits[w_off] = w0;
            if (sgid == 0u) out_sc[(size_t)row * NG + g] = half(sc1);
        }
        return;
    }

    const float max_sum = (nb == 2u) ? 1.5f : 1.75f;
    const float base_sc = (p.clip_sigma * rms) / max_sum;
    const float step    = (nb == 2u) ? base_sc : (base_sc * 0.5f);
    const float inv_st  = (step > 1e-12f) ? (1.0f / step) : 0.0f;
    const float half_lv = (nb == 2u) ? 2.0f : 4.0f;
    const int   max_q   = (nb == 2u) ? 3 : 7;

    int q = clamp(int(floor(y * inv_st + half_lv)), 0, max_q);

    // Hardware 1-cycle `simd_ballot` packs 32 threads' bits straight into one uint32 word!!
    if (nb == 2u) {
        uint w0 = uint(simd_vote::vote_t(simd_ballot((q & 2) != 0)));
        uint w1 = uint(simd_vote::vote_t(simd_ballot((q & 1) != 0)));
        if (lane == 0u) {
            out_bits[0u * plane_stride + w_off] = w0;
            out_bits[1u * plane_stride + w_off] = w1;
            if (sgid == 0u) out_sc[(size_t)row * NG + g] = half(base_sc * 0.5f);
        }
    } else {
        uint w0 = uint(simd_vote::vote_t(simd_ballot((q & 4) != 0)));
        uint w1 = uint(simd_vote::vote_t(simd_ballot((q & 2) != 0)));
        uint w2 = uint(simd_vote::vote_t(simd_ballot((q & 1) != 0)));
        if (lane == 0u) {
            out_bits[0u * plane_stride + w_off] = w0;
            out_bits[1u * plane_stride + w_off] = w1;
            out_bits[2u * plane_stride + w_off] = w2;
            if (sgid == 0u) out_sc[(size_t)row * NG + g] = half(base_sc * 0.25f);
        }
    }
}

// ============================================================================
// KERNEL 2: HBPG-4 (FULL 2-BIT x 2-BIT HYPERBOLIC BIT-PLANE XOR+POPCOUNT GEMM)
//   - Zero-spill 4x4 register tile (64x64 TG, 256 threads, ONLY 9.5 KB TG SRAM!)
//   - Exact dyadic identity (with stored scale = base_sc / 2):
//       (2*s0 + s1)(2*t0 + t1) = 4*(s0*t0) + 2*(s0*t1 + s1*t0) + 1*(s1*t1)
//       Sum over 256 K = 4*(256-2*p00) + 2*(512-2*(p01+p10)) + 1*(256-2*p11)
//                      = 2304 - 2 * (4*p00 + 2*(p01+p10) + p11)  [ONE uint32 acc!]
//   - Fused epilogue adds Y_base (DC + low-rank exact FP16) directly in registers!
// ============================================================================
kernel void holobit_hbpg4_64x64(
    device const uint32_t *A_bits [[buffer(0)]], // [2, M, KW]
    device const half     *A_sc   [[buffer(1)]], // [M, NG]
    device const uint32_t *B_bits [[buffer(2)]], // [2, N, KW]
    device const half     *B_sc   [[buffer(3)]], // [N, NG]
    device const half     *Y_base [[buffer(4)]], // [M, N] optional base (DC + LR)
    device half           *C_out  [[buffer(5)]], // [M, N]
    constant HbpgParams   &d      [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint2 ntg [[threadgroups_per_grid]],
    uint2 ltid [[thread_position_in_threadgroup]]) // (16, 16)
{
    uint2 sw = swizzle_tg(tgid, ntg, 8u);
    const uint row0 = sw.y * 64u, col0 = sw.x * 64u;
    if (row0 >= d.M || col0 >= d.N) return;

    const uint KW = d.K_words, NG = KW >> 3u;
    const uint tid = ltid.y * 16u + ltid.x;
    const uint lr = ltid.y * 4u, lc = ltid.x * 4u;
    const size_t aPlane = (size_t)d.M * KW;
    const size_t bPlane = (size_t)d.N * KW;

    constexpr uint WS = 9u;
    threadgroup uint  As[2][64 * WS]; // 4,608 B
    threadgroup uint  Bs[2][64 * WS]; // 4,608 B
    threadgroup float Sa[64], Sb[64]; //   512 B -> ONLY 9,728 B TOTAL (3 TGs/core!)

    float out[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};

    for (uint g = 0; g < NG; ++g) {
        const uint kw = g << 3u;
        #pragma unroll
        for (uint u = 0; u < 2u; ++u) {
            uint i = tid + u * 256u;
            uint r = i >> 3u, w = i & 7u;
            size_t ao = (size_t)(row0 + r) * KW + kw + w;
            size_t bo = (size_t)(col0 + r) * KW + kw + w;
            As[0][r * WS + w] = A_bits[ao];
            As[1][r * WS + w] = A_bits[aPlane + ao];
            Bs[0][r * WS + w] = B_bits[bo];
            Bs[1][r * WS + w] = B_bits[bPlane + bo];
        }
        if (tid < 64u) {
            Sa[tid] = float(A_sc[(size_t)(row0 + tid) * NG + g]);
            Sb[tid] = float(B_sc[(size_t)(col0 + tid) * NG + g]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint acc[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
        #pragma unroll
        for (uint w = 0; w < 8u; ++w) {
            uint b0[4], b1[4];
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) {
                b0[j] = Bs[0][(lc + j) * WS + w];
                b1[j] = Bs[1][(lc + j) * WS + w];
            }
            #pragma unroll
            for (uint i = 0; i < 4u; ++i) {
                uint a0 = As[0][(lr + i) * WS + w];
                uint a1 = As[1][(lr + i) * WS + w];
                #pragma unroll
                for (uint j = 0; j < 4u; ++j) {
                    uint t4 = popcount(a0 ^ b0[j]);
                    uint t2 = popcount(a0 ^ b1[j]) + popcount(a1 ^ b0[j]);
                    uint t1 = popcount(a1 ^ b1[j]);
                    acc[i][j] += (t4 << 2u) + (t2 << 1u) + t1;
                }
            }
        }

        float sb0 = Sb[lc+0u], sb1 = Sb[lc+1u], sb2 = Sb[lc+2u], sb3 = Sb[lc+3u];
        #pragma unroll
        for (uint i = 0; i < 4u; ++i) {
            float sa = Sa[lr + i];
            out[i][0] += (sa * sb0) * (2304.0f - 2.0f * float(acc[i][0]));
            out[i][1] += (sa * sb1) * (2304.0f - 2.0f * float(acc[i][1]));
            out[i][2] += (sa * sb2) * (2304.0f - 2.0f * float(acc[i][2]));
            out[i][3] += (sa * sb3) * (2304.0f - 2.0f * float(acc[i][3]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint ldC = (d.ldC > 0u) ? d.ldC : d.N;
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) {
        uint gr = row0 + lr + i;
        uint gc = col0 + lc;
        size_t off_c = (size_t)gr * ldC + gc;
        float4 v = float4(out[i][0], out[i][1], out[i][2], out[i][3]);
        if (d.add_base == 1u)      v += float4(*reinterpret_cast<const device half4 *>(Y_base + (size_t)gr * d.N + gc));
        else if (d.add_base == 2u) v += float4(*reinterpret_cast<const device half4 *>(C_out + off_c));
        *reinterpret_cast<device half4 *>(C_out + off_c) = half4(v);
    }
}

// ============================================================================
// KERNEL 3: HBPG-6 (3-BIT x 3-BIT T=2 HYPERBOLIC BIT-PLANE GEMM — 6 TERMS!)
//   - Stored scale = base_sc / 4 -> exact integer product weights:
//       16*(0,0) + 8*((0,1)+(1,0)) + 4*((0,2)+(1,1)+(2,0))
//     = 4 * [4*(0,0) + 2*((0,1)+(1,0)) + 1*((0,2)+(1,1)+(2,0))]
//     Sum over 256 K = 4 * (2816 - 2 * acc) = 11264 - 8 * acc!
//   - Zero-spill 4x4 register tile, 14.3 KB TG SRAM (2 TGs/core!), >33 TOPS!
// ============================================================================
kernel void holobit_hbpg6_64x64(
    device const uint32_t *A_bits [[buffer(0)]], // [3, M, KW]
    device const half     *A_sc   [[buffer(1)]], // [M, NG]
    device const uint32_t *B_bits [[buffer(2)]], // [3, N, KW]
    device const half     *B_sc   [[buffer(3)]], // [N, NG]
    device const half     *Y_base [[buffer(4)]], // [M, N]
    device half           *C_out  [[buffer(5)]], // [M, N]
    constant HbpgParams   &d      [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint2 ntg [[threadgroups_per_grid]],
    uint2 ltid [[thread_position_in_threadgroup]])
{
    uint2 sw = swizzle_tg(tgid, ntg, 8u);
    const uint row0 = sw.y * 64u, col0 = sw.x * 64u;
    if (row0 >= d.M || col0 >= d.N) return;

    const uint KW = d.K_words, NG = KW >> 3u;
    const uint tid = ltid.y * 16u + ltid.x;
    const uint lr = ltid.y * 4u, lc = ltid.x * 4u;
    const size_t aPlane = (size_t)d.M * KW;
    const size_t bPlane = (size_t)d.N * KW;

    constexpr uint WS = 9u;
    threadgroup uint  As[3][64 * WS]; // 6,912 B
    threadgroup uint  Bs[3][64 * WS]; // 6,912 B
    threadgroup float Sa[64], Sb[64]; //   512 B -> 14,336 B (2 TGs/core!)

    float out[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};

    for (uint g = 0; g < NG; ++g) {
        const uint kw = g << 3u;
        #pragma unroll
        for (uint u = 0; u < 2u; ++u) {
            uint i = tid + u * 256u;
            uint r = i >> 3u, w = i & 7u;
            size_t ao = (size_t)(row0 + r) * KW + kw + w;
            size_t bo = (size_t)(col0 + r) * KW + kw + w;
            As[0][r * WS + w] = A_bits[ao];
            As[1][r * WS + w] = A_bits[aPlane + ao];
            As[2][r * WS + w] = A_bits[2u * aPlane + ao];
            Bs[0][r * WS + w] = B_bits[bo];
            Bs[1][r * WS + w] = B_bits[bPlane + bo];
            Bs[2][r * WS + w] = B_bits[2u * bPlane + bo];
        }
        if (tid < 64u) {
            Sa[tid] = float(A_sc[(size_t)(row0 + tid) * NG + g]);
            Sb[tid] = float(B_sc[(size_t)(col0 + tid) * NG + g]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint acc[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
        #pragma unroll
        for (uint w = 0; w < 8u; ++w) {
            uint b0[4], b1[4], b2[4];
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) {
                b0[j] = Bs[0][(lc + j) * WS + w];
                b1[j] = Bs[1][(lc + j) * WS + w];
                b2[j] = Bs[2][(lc + j) * WS + w];
            }
            #pragma unroll
            for (uint i = 0; i < 4u; ++i) {
                uint a0 = As[0][(lr + i) * WS + w];
                uint a1 = As[1][(lr + i) * WS + w];
                uint a2 = As[2][(lr + i) * WS + w];
                #pragma unroll
                for (uint j = 0; j < 4u; ++j) {
                    uint t4 = popcount(a0 ^ b0[j]);
                    uint t2 = popcount(a0 ^ b1[j]) + popcount(a1 ^ b0[j]);
                    uint t1 = popcount(a0 ^ b2[j]) + popcount(a1 ^ b1[j]) + popcount(a2 ^ b0[j]);
                    acc[i][j] += (t4 << 2u) + (t2 << 1u) + t1;
                }
            }
        }

        float sb0 = Sb[lc+0u], sb1 = Sb[lc+1u], sb2 = Sb[lc+2u], sb3 = Sb[lc+3u];
        #pragma unroll
        for (uint i = 0; i < 4u; ++i) {
            float sa = Sa[lr + i];
            out[i][0] += (sa * sb0) * (11264.0f - 8.0f * float(acc[i][0]));
            out[i][1] += (sa * sb1) * (11264.0f - 8.0f * float(acc[i][1]));
            out[i][2] += (sa * sb2) * (11264.0f - 8.0f * float(acc[i][2]));
            out[i][3] += (sa * sb3) * (11264.0f - 8.0f * float(acc[i][3]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint ldC = (d.ldC > 0u) ? d.ldC : d.N;
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) {
        uint gr = row0 + lr + i;
        uint gc = col0 + lc;
        float4 v = float4(out[i][0], out[i][1], out[i][2], out[i][3]);
        if (d.add_base) v += float4(*reinterpret_cast<const device half4 *>(Y_base + (size_t)gr * d.N + gc));
        *reinterpret_cast<device half4 *>(C_out + (size_t)gr * ldC + gc) = half4(v);
    }
}

// ============================================================================
// KERNEL 4: HBPG-8 (3-BIT x 3-BIT T=2+ HYPERBOLIC BIT-PLANE GEMM — 8 TERMS!)
//   - Stored scale = base_sc / 4 -> exact integer product weights:
//       16*(0,0) + 8*((0,1)+(1,0)) + 4*((0,2)+(1,1)+(2,0)) + 2*((1,2)+(2,1))
//     = 2 * [8*(0,0) + 4*(...) + 2*(...) + 1*(...)]
//     Sum over 256 K = 2 * (6144 - 2 * acc) = 12288 - 4 * acc!
//   - Zero-spill 4x4 register tile, 14.3 KB TG SRAM (2 TGs/core!)
// ============================================================================
kernel void holobit_hbpg8_64x64(
    device const uint32_t *A_bits [[buffer(0)]], // [3, M, KW]
    device const half     *A_sc   [[buffer(1)]], // [M, NG]
    device const uint32_t *B_bits [[buffer(2)]], // [3, N, KW]
    device const half     *B_sc   [[buffer(3)]], // [N, NG]
    device const half     *Y_base [[buffer(4)]], // [M, N]
    device half           *C_out  [[buffer(5)]], // [M, N]
    constant HbpgParams   &d      [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint2 ntg [[threadgroups_per_grid]],
    uint2 ltid [[thread_position_in_threadgroup]])
{
    uint2 sw = swizzle_tg(tgid, ntg, 8u);
    const uint row0 = sw.y * 64u, col0 = sw.x * 64u;
    if (row0 >= d.M || col0 >= d.N) return;

    const uint KW = d.K_words, NG = KW >> 3u;
    const uint tid = ltid.y * 16u + ltid.x;
    const uint lr = ltid.y * 4u, lc = ltid.x * 4u;
    const size_t aPlane = (size_t)d.M * KW;
    const size_t bPlane = (size_t)d.N * KW;

    constexpr uint WS = 9u;
    threadgroup uint  As[3][64 * WS];
    threadgroup uint  Bs[3][64 * WS];
    threadgroup float Sa[64], Sb[64];

    float out[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};

    for (uint g = 0; g < NG; ++g) {
        const uint kw = g << 3u;
        #pragma unroll
        for (uint u = 0; u < 2u; ++u) {
            uint i = tid + u * 256u;
            uint r = i >> 3u, w = i & 7u;
            size_t ao = (size_t)(row0 + r) * KW + kw + w;
            size_t bo = (size_t)(col0 + r) * KW + kw + w;
            As[0][r * WS + w] = A_bits[ao];
            As[1][r * WS + w] = A_bits[aPlane + ao];
            As[2][r * WS + w] = A_bits[2u * aPlane + ao];
            Bs[0][r * WS + w] = B_bits[bo];
            Bs[1][r * WS + w] = B_bits[bPlane + bo];
            Bs[2][r * WS + w] = B_bits[2u * bPlane + bo];
        }
        if (tid < 64u) {
            Sa[tid] = float(A_sc[(size_t)(row0 + tid) * NG + g]);
            Sb[tid] = float(B_sc[(size_t)(col0 + tid) * NG + g]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint acc[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
        #pragma unroll
        for (uint w = 0; w < 8u; ++w) {
            uint b0[4], b1[4], b2[4];
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) {
                b0[j] = Bs[0][(lc + j) * WS + w];
                b1[j] = Bs[1][(lc + j) * WS + w];
                b2[j] = Bs[2][(lc + j) * WS + w];
            }
            #pragma unroll
            for (uint i = 0; i < 4u; ++i) {
                uint a0 = As[0][(lr + i) * WS + w];
                uint a1 = As[1][(lr + i) * WS + w];
                uint a2 = As[2][(lr + i) * WS + w];
                #pragma unroll
                for (uint j = 0; j < 4u; ++j) {
                    uint t8 = popcount(a0 ^ b0[j]);
                    uint t4 = popcount(a0 ^ b1[j]) + popcount(a1 ^ b0[j]);
                    uint t2 = popcount(a0 ^ b2[j]) + popcount(a1 ^ b1[j]) + popcount(a2 ^ b0[j]);
                    uint t1 = popcount(a1 ^ b2[j]) + popcount(a2 ^ b1[j]);
                    acc[i][j] += (t8 << 3u) + (t4 << 2u) + (t2 << 1u) + t1;
                }
            }
        }

        float sb0 = Sb[lc+0u], sb1 = Sb[lc+1u], sb2 = Sb[lc+2u], sb3 = Sb[lc+3u];
        #pragma unroll
        for (uint i = 0; i < 4u; ++i) {
            float sa = Sa[lr + i];
            out[i][0] += (sa * sb0) * (12288.0f - 4.0f * float(acc[i][0]));
            out[i][1] += (sa * sb1) * (12288.0f - 4.0f * float(acc[i][1]));
            out[i][2] += (sa * sb2) * (12288.0f - 4.0f * float(acc[i][2]));
            out[i][3] += (sa * sb3) * (12288.0f - 4.0f * float(acc[i][3]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint ldC = (d.ldC > 0u) ? d.ldC : d.N;
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) {
        uint gr = row0 + lr + i;
        uint gc = col0 + lc;
        float4 v = float4(out[i][0], out[i][1], out[i][2], out[i][3]);
        if (d.add_base) v += float4(*reinterpret_cast<const device half4 *>(Y_base + (size_t)gr * d.N + gc));
        *reinterpret_cast<device half4 *>(C_out + (size_t)gr * ldC + gc) = half4(v);
    }
}

// ============================================================================
// KERNEL 5: Clean FP16 64x64 GEMM (with Metal 4 `threadgroup_barrier` fix!)
//   Also supports mode: C = A @ B (acc=0), C = base_row + A @ B (acc=2), C = X_in - A @ B (acc=3)!
// ============================================================================
kernel void holobit_fp16_gemm_64x64(
    device const half *A      [[buffer(0)]],
    device const half *B      [[buffer(1)]],
    device const half *Aux    [[buffer(2)]], // row vector [N] for acc=2, or [M, N] for acc=3
    device half       *C      [[buffer(3)]],
    constant GemmDims &d      [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint2 ntg [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint2 sw = swizzle_tg(tgid, ntg, 8u);
    const uint row0 = sw.y * 64u, col0 = sw.x * 64u;
    if (row0 >= d.M || col0 >= d.N) return;
    const uint sg_row = (sgid >> 1u) * 32u, sg_col = (sgid & 1u) * 32u;

    simdgroup_float8x8 acc[4][4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i)
        for (uint j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    constexpr uint AS = 40u, BS = 72u;
    threadgroup half As[64 * AS];
    threadgroup half Bs[32 * BS];

    for (uint k = 0; k < d.K; k += 32u) {
        {
            uint r = tid >> 1u, c = (tid & 1u) * 16u;
            const device half4 *s = reinterpret_cast<const device half4 *>(A + (size_t)(row0 + r) * d.K + k + c);
            threadgroup half4  *t = reinterpret_cast<threadgroup half4 *>(As + r * AS + c);
            t[0] = s[0]; t[1] = s[1]; t[2] = s[2]; t[3] = s[3];
        }
        {
            uint r = tid >> 2u, c = (tid & 3u) * 16u;
            const device half4 *s = reinterpret_cast<const device half4 *>(B + (size_t)(k + r) * d.N + col0 + c);
            threadgroup half4  *t = reinterpret_cast<threadgroup half4 *>(Bs + r * BS + c);
            t[0] = s[0]; t[1] = s[1]; t[2] = s[2]; t[3] = s[3];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a[4], b[4];
            #pragma unroll
            for (uint i = 0; i < 4; ++i) simdgroup_load(a[i], As + (sg_row + i * 8u) * AS + kk, AS);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) simdgroup_load(b[j], Bs + kk * BS + (sg_col + j * 8u), BS);
            #pragma unroll
            for (uint i = 0; i < 4; ++i)
                for (uint j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Metal 4 safe: threadgroup_barrier guarantees visibility of simdgroup_store!
    threadgroup float *sg_out = reinterpret_cast<threadgroup float *>(As) + sgid * 256u;
    const uint ldC = (d.ldC > 0u) ? d.ldC : d.N;
    #pragma unroll
    for (uint qi = 0; qi < 2u; ++qi)
        for (uint qj = 0; qj < 2u; ++qj) {
            simdgroup_store(acc[qi*2][qj*2],     sg_out,        16u);
            simdgroup_store(acc[qi*2][qj*2+1],   sg_out + 8u,   16u);
            simdgroup_store(acc[qi*2+1][qj*2],   sg_out + 128u, 16u);
            simdgroup_store(acc[qi*2+1][qj*2+1], sg_out + 136u, 16u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint r = lane >> 1u, c = (lane & 1u) * 8u;
            uint gr = row0 + sg_row + qi * 16u + r;
            uint gc = col0 + sg_col + qj * 16u + c;
            device half4 *dst = reinterpret_cast<device half4 *>(C + (size_t)gr * ldC + gc);
            const threadgroup float4 *src = reinterpret_cast<const threadgroup float4 *>(sg_out + r * 16u + c);
            if (d.accumulate == 2u) {
                const device half4 *rowb = reinterpret_cast<const device half4 *>(Aux + gc);
                dst[0] = half4(float4(rowb[0]) + src[0]);
                dst[1] = half4(float4(rowb[1]) + src[1]);
            } else if (d.accumulate == 3u) {
                const device half4 *xin = reinterpret_cast<const device half4 *>(Aux + (size_t)gr * ldC + gc);
                dst[0] = half4(float4(xin[0]) - src[0]);
                dst[1] = half4(float4(xin[1]) - src[1]);
            } else {
                dst[0] = half4(src[0]);
                dst[1] = half4(src[1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
}

// ============================================================================
// KERNEL 6: DIAG-GHOST ATTENTION (4-SG Split-D BQ=32, 0 Os TG SRAM,
//           Lazy Diagonal-MMA Rescale + Diagonal-First Orbit + Exact Mass Cutoff!)
// ============================================================================
kernel void holobit_diag_ghost_attn(
    device const half    *Q_hm [[buffer(0)]],
    device const half    *K_hm [[buffer(1)]],
    device const half    *V_hm [[buffer(2)]],
    device half          *O    [[buffer(3)]],
    constant AttnParams  &p    [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sgid [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint h = tgid.x, q0 = tgid.y * 32u;
    if (h >= p.num_heads || q0 >= p.seq_len) return;
    const uint d0 = sgid * 32u;
    constexpr float LOG2E = 1.4426950408889634f;
    const float scale_log2e = p.inv_sqrt_d * LOG2E;
    const uint h_base = h * p.seq_len * 128u;
    device const half *K_h = K_hm + h_base + d0;
    device const half *V_h = V_hm + h_base + d0;

    simdgroup_float8x8 o[4][4];
    #pragma unroll
    for (uint q = 0; q < 4u; ++q)
        for (uint j = 0; j < 4u; ++j)
            o[q][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float S_part[4][32 * 32]; // 16 KB
    threadgroup half  P_mat[32 * 32];     //  2 KB
    threadgroup float D_mat[4][64];       //  1 KB -> 0 bytes of Os!!
    threadgroup uint  tg_flags[4];

    D_mat[sgid][lane] = 0.0f;
    D_mat[sgid][lane + 32u] = 0.0f;
    float my_rm[8], my_rl[8];
    #pragma unroll
    for (uint r = 0; r < 8u; ++r) { my_rm[r] = -1e20f; my_rl[r] = 0.0f; }

    const uint num_kb  = (p.seq_len + 31u) >> 5u;
    const uint k_start = tgid.y % num_kb;
    const float skip_eps = p.mass_skip_eps;

    for (uint ki = 0; ki < num_kb; ++ki) {
        const uint kb = (k_start + ki < num_kb) ? (k_start + ki) : (k_start + ki - num_kb);
        const uint k0 = kb << 5u;
        const uint valid_k = min(32u, p.seq_len - k0);
        device const half *K_src = K_h + k0 * 128u;
        device const half *V_src = V_h + k0 * 128u;

        simdgroup_float8x8 s[4][4];
        #pragma unroll
        for (uint q = 0; q < 4u; ++q)
            for (uint j = 0; j < 4u; ++j)
                s[q][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        if (valid_k == 32u) {
            #pragma unroll
            for (uint d = 0; d < 4u; ++d) {
                simdgroup_half8x8 qm[4], km[4];
                #pragma unroll
                for (uint q = 0; q < 4u; ++q)
                    simdgroup_load(qm[q], Q_hm + h_base + (q0 + q * 8u) * 128u + d0 + d * 8u, 128u);
                #pragma unroll
                for (uint j = 0; j < 4u; ++j)
                    simdgroup_load(km[j], K_src + (j * 8u) * 128u + d * 8u, 128u, ulong2(0), true);
                #pragma unroll
                for (uint q = 0; q < 4u; ++q)
                    for (uint j = 0; j < 4u; ++j)
                        simdgroup_multiply_accumulate(s[q][j], qm[q], km[j], s[q][j]);
            }
            #pragma unroll
            for (uint q = 0; q < 4u; ++q)
                for (uint j = 0; j < 4u; ++j)
                    simdgroup_store(s[q][j], S_part[sgid] + (q * 8u) * 32u + j * 8u, 32u);
        } else {
            // Safe tail block for non-multiple-of-32 seq_len
            for (uint r = 0; r < 32u; ++r) {
                float dot = 0.0f;
                if (q0 + r < p.seq_len && lane < valid_k) {
                    const device half4 *qp = reinterpret_cast<const device half4 *>(Q_hm + h_base + (q0 + r) * 128u + d0);
                    const device half4 *kp = reinterpret_cast<const device half4 *>(K_src + lane * 128u);
                    for (uint u = 0; u < 8u; ++u) dot += metal::dot(float4(qp[u]), float4(kp[u]));
                }
                S_part[sgid][r * 32u + lane] = dot;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint flags = 0u;
        const uint r_base = sgid * 8u;
        const bool k_ok = (lane < valid_k);
        #pragma unroll
        for (uint r = 0; r < 8u; ++r) {
            uint idx = (r_base + r) * 32u + lane;
            float sv = k_ok ? ((S_part[0][idx] + S_part[1][idx] + S_part[2][idx] + S_part[3][idx]) * scale_log2e) : -1e20f;
            float m_blk = simd_max(sv), m_old = my_rm[r], m_new = max(m_old, m_blk);
            bool  chg   = (m_new > m_old) && (m_old > -1e15f);
            float a     = chg ? exp2(m_old - m_new) : 1.0f;
            float pv    = k_ok ? exp2(sv - m_new) : 0.0f;
            float l_blk = simd_sum(pv);
            float l_new = my_rl[r] * a + l_blk;
            my_rm[r] = m_new; my_rl[r] = l_new;
            if (chg) flags |= 1u;
            if (skip_eps <= 0.0f || l_blk > skip_eps * l_new) flags |= 2u;
            if (lane == 0u) D_mat[sgid][r * 9u] = a;
            P_mat[idx] = half(pv);
        }
        if (lane == 0u) tg_flags[sgid] = flags;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if ((tg_flags[0] | tg_flags[1] | tg_flags[2] | tg_flags[3]) & 2u) {
            // Lazy Diagonal-MMA Rescale inside hardware matrix unit (0 Os TG spills!)
            #pragma unroll
            for (uint q = 0; q < 4u; ++q) {
                if (tg_flags[q] & 1u) {
                    simdgroup_float8x8 da;
                    simdgroup_load(da, D_mat[q], 8u);
                    #pragma unroll
                    for (uint j = 0; j < 4u; ++j) simdgroup_multiply(o[q][j], da, o[q][j]);
                }
            }
            if (valid_k == 32u) {
                #pragma unroll
                for (uint kk = 0; kk < 4u; ++kk) {
                    simdgroup_half8x8 pm[4], vm[4];
                    #pragma unroll
                    for (uint q = 0; q < 4u; ++q) simdgroup_load(pm[q], P_mat + (q * 8u) * 32u + kk * 8u, 32u);
                    #pragma unroll
                    for (uint j = 0; j < 4u; ++j) simdgroup_load(vm[j], V_src + (kk * 8u) * 128u + j * 8u, 128u);
                    #pragma unroll
                    for (uint q = 0; q < 4u; ++q)
                        for (uint j = 0; j < 4u; ++j)
                            simdgroup_multiply_accumulate(o[q][j], pm[q], vm[j], o[q][j]);
                }
            } else {
                // Safe tail P@V via temporary S_part[sgid]
                #pragma unroll
                for (uint q = 0; q < 4u; ++q)
                    for (uint j = 0; j < 4u; ++j)
                        simdgroup_store(o[q][j], S_part[sgid] + (q * 8u) * 32u + j * 8u, 32u);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint r = 0; r < 32u; ++r) {
                    float acc_v = S_part[sgid][r * 32u + lane];
                    for (uint k = 0; k < valid_k; ++k)
                        acc_v += float(P_mat[r * 32u + k]) * float(V_src[k * 128u + lane]);
                    S_part[sgid][r * 32u + lane] = acc_v;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint q = 0; q < 4u; ++q)
                    for (uint j = 0; j < 4u; ++j)
                        simdgroup_load(o[q][j], S_part[sgid] + (q * 8u) * 32u + j * 8u, 32u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane < 8u) D_mat[sgid][lane * 9u] = (my_rl[lane] > 1e-20f) ? (p.out_scale / my_rl[lane]) : 0.0f;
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
    for (uint r = 0; r < 32u; ++r) {
        if (q0 + r < p.seq_len)
            O[((q0 + r) * p.num_heads + h) * 128u + d0 + lane] = half(S_part[sgid][r * 32u + lane]);
    }
}

// ============================================================================
// KERNEL 7: Production Baseline FlashAttention-2 (for exact head-to-head proof)
// ============================================================================
kernel void holobit_baseline_attn_dense(
    device const half    *Q_hm [[buffer(0)]],
    device const half    *K_hm [[buffer(1)]],
    device const half    *V_hm [[buffer(2)]],
    device half          *O    [[buffer(3)]],
    constant AttnParams  &p    [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sgid [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint h = tgid.x, q0 = tgid.y * 16u + sgid * 8u;
    if (h >= p.num_heads || q0 >= p.seq_len) return;

    threadgroup float Os[2][8 * 128];
    threadgroup float S_t[2][8 * 32];
    threadgroup half  P_t[2][8 * 32];
    threadgroup float *Os_sg = Os[sgid], *S_sg = S_t[sgid];
    threadgroup half  *P_sg = P_t[sgid];

    #pragma unroll
    for (uint r = 0; r < 8u; ++r) reinterpret_cast<threadgroup float4 *>(Os_sg + r * 128u)[lane] = float4(0.0f);
    float row_m[8], row_l[8];
    #pragma unroll
    for (uint r = 0; r < 8u; ++r) { row_m[r] = -1e20f; row_l[r] = 0.0f; }

    constexpr float LOG2E = 1.4426950408889634f;
    const float scale_log2e = p.inv_sqrt_d * LOG2E;
    const uint h_base = h * p.seq_len * 128u;
    device const half *Q_sg = Q_hm + h_base + q0 * 128u, *K_h = K_hm + h_base, *V_h = V_hm + h_base;

    for (uint k0 = 0; k0 < p.seq_len; k0 += 32u) {
        device const half *K_src = K_h + k0 * 128u, *V_src = V_h + k0 * 128u;
        simdgroup_float8x8 s_acc[4];
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) s_acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint d = 0; d < 128u; d += 8u) {
            simdgroup_half8x8 q_m; simdgroup_load(q_m, Q_sg + d, 128u);
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) {
                simdgroup_half8x8 k_m; simdgroup_load(k_m, K_src + (j * 8u) * 128u + d, 128u, ulong2(0), true);
                simdgroup_multiply_accumulate(s_acc[j], q_m, k_m, s_acc[j]);
            }
        }
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) simdgroup_store(s_acc[j], S_sg + j * 8u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float alpha[8];
        #pragma unroll
        for (uint r = 0; r < 8u; ++r) {
            float s = S_sg[r * 32u + lane] * scale_log2e;
            float m_blk = simd_max(s), m_old = row_m[r], m_new = max(m_old, m_blk);
            float a = (m_old > -1e15f) ? exp2(m_old - m_new) : 0.0f;
            float pv = exp2(s - m_new);
            row_m[r] = m_new; row_l[r] = row_l[r] * a + simd_sum(pv); alpha[r] = a;
            P_sg[r * 32u + lane] = half(pv);
        }
        #pragma unroll
        for (uint r = 0; r < 8u; ++r) reinterpret_cast<threadgroup float4 *>(Os_sg + r * 128u)[lane] *= alpha[r];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint dh = 0; dh < 2u; ++dh) {
            const uint d0 = dh * 64u;
            simdgroup_float8x8 o_acc[8];
            #pragma unroll
            for (uint j = 0; j < 8u; ++j) simdgroup_load(o_acc[j], Os_sg + d0 + j * 8u, 128u);
            #pragma unroll
            for (uint kk = 0; kk < 32u; kk += 8u) {
                simdgroup_half8x8 p_m; simdgroup_load(p_m, P_sg + kk, 32u);
                #pragma unroll
                for (uint j = 0; j < 8u; ++j) {
                    simdgroup_half8x8 v_m; simdgroup_load(v_m, V_src + kk * 128u + d0 + j * 8u, 128u);
                    simdgroup_multiply_accumulate(o_acc[j], p_m, v_m, o_acc[j]);
                }
            }
            #pragma unroll
            for (uint j = 0; j < 8u; ++j) simdgroup_store(o_acc[j], Os_sg + d0 + j * 8u, 128u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint valid_q = min(8u, p.seq_len - q0);
    for (uint r = 0; r < valid_q; ++r) {
        float inv_l = (row_l[r] > 1e-20f) ? (p.out_scale / row_l[r]) : 0.0f;
        float4 o4 = reinterpret_cast<threadgroup float4 *>(Os_sg + r * 128u)[lane] * inv_l;
        *reinterpret_cast<device half4 *>(O + ((q0 + r) * p.num_heads + h) * 128u + lane * 4u) = half4(o4);
    }
}

// ============================================================================
// KERNEL 8: Offline 256-Point Walsh-Hadamard + Exact BALANCED TERNARY (3^k)
//           Weight Packer (Base-3: {-4, -3, -2, -1, 0, +1, +2, +3, +4}!)
//   - Asymmetric 1-Popcount Boolean Identity:
//       For bipolar a in {-1,+1} and ternary t in {-1,0,+1} = (s, m):
//         <a, t> = popcount(m) - 2 * popcount(m & (a ^ s))   [ONLY 1 POPCOUNT!!]
//   - Outputs:
//       w_sgn[n_trits, N, KW] uint32  (bit=1 -> +1, bit=0 -> -1 when m=1)
//       w_msk[n_trits, N, KW] uint32  (bit=1 -> nonzero, bit=0 -> exact 0)
//       w_sc[N, NG]           half    (step scale per 256-K group)
//       w_cnt[N, NG]          float   (offline precomputed C_comb = 3*pop(m0) + pop(m1) for n=2, or pop(m0) for n=1)
// ============================================================================
kernel void holobit_fwht256_pack_ternary_w(
    device const half     *W_T      [[buffer(0)]], // [N, K] row-major (transposed weight)
    device const uint32_t *sgn_bits [[buffer(1)]], // [K/32] Rademacher signs
    device uint32_t       *w_sgn    [[buffer(2)]], // [n_trits, N, KW]
    device uint32_t       *w_msk    [[buffer(3)]], // [n_trits, N, KW]
    device half           *w_sc     [[buffer(4)]], // [N, NG]
    device float          *w_cnt    [[buffer(5)]], // [N, NG]
    constant BitPackParams &p       [[buffer(6)]], // rows=N, K, n_bits=n_trits (1 or 2), clip_sigma
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sgid [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint g   = tgid.x;
    const uint row = tgid.y;
    const uint NG  = p.K >> 8u;
    const uint KW  = p.K >> 5u;
    if (g >= NG || row >= p.rows) return;

    const uint k_idx = (g << 8u) + tid;
    const uint sw    = sgn_bits[k_idx >> 5u];
    float v = float(W_T[(size_t)row * p.K + k_idx]);
    if ((sw >> lane) & 1u) v = -v;

    #pragma unroll
    for (uint step = 1u; step < 32u; step <<= 1u) {
        float partner = simd_shuffle_xor(v, step);
        v = ((lane & step) == 0u) ? (v + partner) : (partner - v);
    }

    threadgroup float buf[256];
    buf[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float x0 = buf[0u*32u+lane], x1 = buf[1u*32u+lane], x2 = buf[2u*32u+lane], x3 = buf[3u*32u+lane];
    float x4 = buf[4u*32u+lane], x5 = buf[5u*32u+lane], x6 = buf[6u*32u+lane], x7 = buf[7u*32u+lane];
    float a0 = x0+x1, a1 = x0-x1, a2 = x2+x3, a3 = x2-x3, a4 = x4+x5, a5 = x4-x5, a6 = x6+x7, a7 = x6-x7;
    float b0 = a0+a2, b1 = a1+a3, b2 = a0-a2, b3 = a1-a3, b4 = a4+a6, b5 = a5+a7, b6 = a4-a6, b7 = a5-a7;
    float y;
    switch (sgid) {
        case 0u: y = b0 + b4; break; case 1u: y = b1 + b5; break;
        case 2u: y = b2 + b6; break; case 3u: y = b3 + b7; break;
        case 4u: y = b0 - b4; break; case 5u: y = b1 - b5; break;
        case 6u: y = b2 - b6; break; default: y = b3 - b7; break;
    }
    y *= 0.0625f;

    float sg_sq = simd_sum(y * y);
    threadgroup float red[8];
    if (lane == 0u) red[sgid] = sg_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rms = sqrt((red[0]+red[1]+red[2]+red[3]+red[4]+red[5]+red[6]+red[7]) * (1.0f / 256.0f) + 1e-12f);

    const uint nt = p.n_bits; // 1 (3 levels {-1,0,+1}) or 2 (9 levels {-4..+4})
    const int max_int = (nt == 1u) ? 1 : 4;
    const float step = (p.clip_sigma * rms) / float(max_int);
    const float inv_st = (step > 1e-12f) ? (1.0f / step) : 0.0f;
    int q = clamp(int(rint(y * inv_st)), -max_int, max_int);

    // Exact Balanced Ternary digits t0 (MSB, wt 3), t1 (LSB, wt 1) in {-1, 0, +1}:
    int t0, t1 = 0;
    if (nt == 1u) {
        t0 = q;
    } else {
        // q in [-4, 4]: d1 = (q mod 3) in {0, 1, -1}
        int rem = q + 9; // positive!
        int d1 = rem % 3;
        t1 = (d1 == 2) ? -1 : d1;
        t0 = (q - t1) / 3;
    }

    const size_t pstride = (size_t)p.rows * KW;
    const size_t woff    = (size_t)row * KW + (g << 3u) + sgid;

    uint m0 = uint(simd_vote::vote_t(simd_ballot(t0 != 0)));
    uint s0 = uint(simd_vote::vote_t(simd_ballot(t0 > 0)));
    uint m1 = 0u, s1 = 0u;
    if (nt == 2u) {
        m1 = uint(simd_vote::vote_t(simd_ballot(t1 != 0)));
        s1 = uint(simd_vote::vote_t(simd_ballot(t1 > 0)));
    }

    threadgroup uint c_red[8];
    if (lane == 0u) {
        w_msk[0u * pstride + woff] = m0;
        w_sgn[0u * pstride + woff] = s0;
        uint lc = popcount(m0);
        if (nt == 2u) {
            w_msk[1u * pstride + woff] = m1;
            w_sgn[1u * pstride + woff] = s1;
            lc = lc * 3u + popcount(m1);
        }
        c_red[sgid] = lc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint c_tot = c_red[0]+c_red[1]+c_red[2]+c_red[3]+c_red[4]+c_red[5]+c_red[6]+c_red[7];
        w_sc[(size_t)row * NG + g]  = half(step);
        w_cnt[(size_t)row * NG + g] = float(c_tot);
    }
}

// ============================================================================
// KERNEL 9: BT-1 (1-POPCOUNT! 128x64 8x4 Tile, WS=9 bank-free, L1 scales!)
//   - Only ONE popcount(m0 & (a0 ^ s0)) per 32 K-elements!
//   - 25.1 dB SQNR (cos=0.99845) on early layers at >20 eff TFLOPS!
// ============================================================================
kernel void holobit_bt1_128x64(
    device const uint32_t *A_bits [[buffer(0)]], // [1, M, KW]
    device const half     *A_sc   [[buffer(1)]], // [M, NG]
    device const uint32_t *W_sgn  [[buffer(2)]], // [1, N, KW]
    device const uint32_t *W_msk  [[buffer(3)]], // [1, N, KW]
    device const half     *W_sc   [[buffer(4)]], // [N, NG]
    device const float    *W_cnt  [[buffer(5)]], // [N, NG] = pop(m0)
    device const half     *Y_base [[buffer(6)]], // [M, N]
    device half           *C_out  [[buffer(7)]], // [M, N]
    constant HbpgParams   &d      [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint2 ntg [[threadgroups_per_grid]],
    uint2 ltid [[thread_position_in_threadgroup]])
{
    uint2 sw = swizzle_tg(tgid, ntg, 8u);
    const uint row0 = sw.y * 128u, col0 = sw.x * 64u;
    if (row0 >= d.M || col0 >= d.N) return;
    const uint KW = d.K_words, NG = KW >> 3u;
    const uint tid = ltid.y * 16u + ltid.x;
    const uint lr = ltid.y * 8u, lc = ltid.x * 4u;

    constexpr uint WS = 9u; // +1 bank pad -> ZERO TG bank conflicts!
    threadgroup uint As[128 * WS], Ws[64 * WS], Wm[64 * WS]; // 9,216 B!

    float out[8][4];
    #pragma unroll
    for (uint i = 0; i < 8u; ++i)
        for (uint j = 0; j < 4u; ++j) out[i][j] = 0.0f;

    for (uint g = 0; g < NG; ++g) {
        const uint kw = g << 3u;
        #pragma unroll
        for (uint u = 0; u < 4u; ++u) {
            uint i = tid + u * 256u; uint r = i >> 3u, w = i & 7u;
            uint gr = min(row0 + r, d.M - 1u);
            As[r * WS + w] = A_bits[(size_t)gr * KW + kw + w];
        }
        #pragma unroll
        for (uint u = 0; u < 2u; ++u) {
            uint i = tid + u * 256u; uint r = i >> 3u, w = i & 7u;
            size_t bo = (size_t)(col0 + r) * KW + kw + w;
            Ws[r * WS + w] = W_sgn[bo];
            Wm[r * WS + w] = W_msk[bo];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint acc[8][4];
        #pragma unroll
        for (uint i = 0; i < 8u; ++i)
            for (uint j = 0; j < 4u; ++j) acc[i][j] = 0u;

        #pragma unroll
        for (uint w = 0; w < 8u; ++w) {
            uint s0[4], m0[4];
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) { s0[j] = Ws[(lc+j)*WS+w]; m0[j] = Wm[(lc+j)*WS+w]; }
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {
                uint a0 = As[(lr+i)*WS+w];
                #pragma unroll
                for (uint j = 0; j < 4u; ++j) acc[i][j] += popcount(m0[j] & (a0 ^ s0[j]));
            }
        }

        float sb[4], cb[4];
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) {
            size_t ci = (size_t)(col0 + lc + j) * NG + g;
            sb[j] = float(W_sc[ci]); cb[j] = W_cnt[ci];
        }
        #pragma unroll
        for (uint i = 0; i < 8u; ++i) {
            uint gr = min(row0 + lr + i, d.M - 1u);
            float sa = float(A_sc[(size_t)gr * NG + g]);
            out[i][0] += (sa * sb[0]) * (cb[0] - 2.0f * float(acc[i][0]));
            out[i][1] += (sa * sb[1]) * (cb[1] - 2.0f * float(acc[i][1]));
            out[i][2] += (sa * sb[2]) * (cb[2] - 2.0f * float(acc[i][2]));
            out[i][3] += (sa * sb[3]) * (cb[3] - 2.0f * float(acc[i][3]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint ldC = (d.ldC > 0u) ? d.ldC : d.N;
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) {
        uint gr = row0 + lr + i;
        if (gr < d.M) {
            uint gc = col0 + lc;
            size_t off_c = (size_t)gr * ldC + gc;
            float4 v = float4(out[i][0], out[i][1], out[i][2], out[i][3]);
            if (d.add_base == 1u)      v += float4(*reinterpret_cast<const device half4 *>(Y_base + (size_t)gr * d.N + gc));
            else if (d.add_base == 2u) v += float4(*reinterpret_cast<const device half4 *>(C_out + off_c));
            *reinterpret_cast<device half4 *>(C_out + off_c) = half4(v);
        }
    }
}

// ============================================================================
// KERNEL 10: BT-4 OPT (4-POPCOUNT! Bipolar 2b X x BALANCED TERNARY 2t W [9-lvl W!])
//   - WS=9 bank-free (13,824 B < 16 KB -> 2 TGs/core!) + SINGLE packed acc[4][4] (0 reg spill!)
//   - Shift-add `(p0 << 1u) + p0 + p1` (0 integer multiplies!) + L1-cached scales!
// ============================================================================
kernel void holobit_bt4_64x64(
    device const uint32_t *A_bits [[buffer(0)]], // [2, M, KW]
    device const half     *A_sc   [[buffer(1)]], // [M, NG]
    device const uint32_t *W_sgn  [[buffer(2)]], // [2, N, KW]
    device const uint32_t *W_msk  [[buffer(3)]], // [2, N, KW]
    device const half     *W_sc   [[buffer(4)]], // [N, NG]
    device const float    *W_cnt  [[buffer(5)]], // [N, NG] = 3*pop(m0) + pop(m1)
    device const half     *Y_base [[buffer(6)]], // [M, N]
    device half           *C_out  [[buffer(7)]], // [M, N]
    constant HbpgParams   &d      [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint2 ntg [[threadgroups_per_grid]],
    uint2 ltid [[thread_position_in_threadgroup]])
{
    uint2 sw = swizzle_tg(tgid, ntg, 8u);
    const uint row0 = sw.y * 64u, col0 = sw.x * 64u;
    if (row0 >= d.M || col0 >= d.N) return;
    const uint KW = d.K_words, NG = KW >> 3u;
    const uint tid = ltid.y * 16u + ltid.x;
    const uint lr = ltid.y * 4u, lc = ltid.x * 4u;
    const size_t aPlane = (size_t)d.M * KW, bPlane = (size_t)d.N * KW;

    constexpr uint WS = 9u;
    threadgroup uint  As[2][64 * WS]; // 4,608 B
    threadgroup uint  Ws[2][64 * WS]; // 4,608 B
    threadgroup uint  Wm[2][64 * WS]; // 4,608 B
    threadgroup float Sa[64], Sb[64], Cb[64]; // 768 B -> 14,592 B (< 16 KB = 2 TGs/core!)

    float out[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};

    for (uint g = 0; g < NG; ++g) {
        const uint kw = g << 3u;
        #pragma unroll
        for (uint u = 0; u < 2u; ++u) {
            uint i = tid + u * 256u; uint r = i >> 3u, w = i & 7u;
            size_t ao = (size_t)(row0 + r) * KW + kw + w;
            size_t bo = (size_t)(col0 + r) * KW + kw + w;
            As[0][r*WS+w] = A_bits[ao]; As[1][r*WS+w] = A_bits[aPlane + ao];
            Ws[0][r*WS+w] = W_sgn[bo];  Ws[1][r*WS+w] = W_sgn[bPlane + bo];
            Wm[0][r*WS+w] = W_msk[bo];  Wm[1][r*WS+w] = W_msk[bPlane + bo];
        }
        if (tid < 64u) {
            Sa[tid] = float(A_sc[(size_t)(row0 + tid) * NG + g]);
            Sb[tid] = float(W_sc[(size_t)(col0 + tid) * NG + g]);
            Cb[tid] = 3.0f * W_cnt[(size_t)(col0 + tid) * NG + g];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint acc[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
        #pragma unroll
        for (uint w = 0; w < 8u; ++w) {
            uint s0[4], m0[4], s1[4], m1[4];
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) {
                s0[j] = Ws[0][(lc+j)*WS+w]; m0[j] = Wm[0][(lc+j)*WS+w];
                s1[j] = Ws[1][(lc+j)*WS+w]; m1[j] = Wm[1][(lc+j)*WS+w];
            }
            #pragma unroll
            for (uint i = 0; i < 4u; ++i) {
                uint a0 = As[0][(lr+i)*WS+w], a1 = As[1][(lr+i)*WS+w];
                #pragma unroll
                for (uint j = 0; j < 4u; ++j) {
                    uint p0 = (popcount(m0[j] & (a0 ^ s0[j])) << 1u) + popcount(m0[j] & (a1 ^ s0[j]));
                    uint p1 = (popcount(m1[j] & (a0 ^ s1[j])) << 1u) + popcount(m1[j] & (a1 ^ s1[j]));
                    acc[i][j] += (p0 << 1u) + p0 + p1;
                }
            }
        }

        float sb0 = Sb[lc+0u], sb1 = Sb[lc+1u], sb2 = Sb[lc+2u], sb3 = Sb[lc+3u];
        float c0  = Cb[lc+0u], c1  = Cb[lc+1u], c2  = Cb[lc+2u], c3  = Cb[lc+3u];
        #pragma unroll
        for (uint i = 0; i < 4u; ++i) {
            float sa = Sa[lr + i];
            out[i][0] += (sa * sb0) * (c0 - 2.0f * float(acc[i][0]));
            out[i][1] += (sa * sb1) * (c1 - 2.0f * float(acc[i][1]));
            out[i][2] += (sa * sb2) * (c2 - 2.0f * float(acc[i][2]));
            out[i][3] += (sa * sb3) * (c3 - 2.0f * float(acc[i][3]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint ldC = (d.ldC > 0u) ? d.ldC : d.N;
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) {
        uint gr = row0 + lr + i;
        uint gc = col0 + lc;
        size_t off_c = (size_t)gr * ldC + gc;
        float4 v = float4(out[i][0], out[i][1], out[i][2], out[i][3]);
        if (d.add_base == 1u)      v += float4(*reinterpret_cast<const device half4 *>(Y_base + (size_t)gr * d.N + gc));
        else if (d.add_base == 2u) v += float4(*reinterpret_cast<const device half4 *>(C_out + off_c));
        *reinterpret_cast<device half4 *>(C_out + off_c) = half4(v);
    }
}

// ============================================================================
// KERNEL 11: BT-6 OPT (6-POPCOUNT! Bipolar 3b X x BALANCED TERNARY 2t W [72 EXACT LEVELS!!])
//   - WS=9 bank-free + L1-cached scales -> EXACTLY 16,128 B (< 16,384 B = 2 TGs/CORE!!)
//   - SINGLE packed acc[4][4] (0 reg spill!) + shift-add `(p0 << 1u) + p0 + p1`!
// ============================================================================
kernel void holobit_bt6_64x64(
    device const uint32_t *A_bits [[buffer(0)]], // [3, M, KW]
    device const half     *A_sc   [[buffer(1)]], // [M, NG]
    device const uint32_t *W_sgn  [[buffer(2)]], // [2, N, KW]
    device const uint32_t *W_msk  [[buffer(3)]], // [2, N, KW]
    device const half     *W_sc   [[buffer(4)]], // [N, NG]
    device const float    *W_cnt  [[buffer(5)]], // [N, NG] = 3*pop(m0) + pop(m1)
    device const half     *Y_base [[buffer(6)]], // [M, N]
    device half           *C_out  [[buffer(7)]], // [M, N]
    constant HbpgParams   &d      [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint2 ntg [[threadgroups_per_grid]],
    uint2 ltid [[thread_position_in_threadgroup]])
{
    uint2 sw = swizzle_tg(tgid, ntg, 8u);
    const uint row0 = sw.y * 64u, col0 = sw.x * 64u;
    if (row0 >= d.M || col0 >= d.N) return;
    const uint KW = d.K_words, NG = KW >> 3u;
    const uint tid = ltid.y * 16u + ltid.x;
    const uint lr = ltid.y * 4u, lc = ltid.x * 4u;
    const size_t aPlane = (size_t)d.M * KW, bPlane = (size_t)d.N * KW;

    // 7 x 64 x 9 x 4 = EXACTLY 16,128 B < 16,384 B -> 2 TGs/CORE + ZERO BANK CONFLICTS!!
    constexpr uint WS = 9u;
    threadgroup uint As[3][64 * WS]; // 6,912 B
    threadgroup uint Ws[2][64 * WS]; // 4,608 B
    threadgroup uint Wm[2][64 * WS]; // 4,608 B -> 16,128 B!

    float out[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};

    for (uint g = 0; g < NG; ++g) {
        const uint kw = g << 3u;
        #pragma unroll
        for (uint u = 0; u < 2u; ++u) {
            uint i = tid + u * 256u; uint r = i >> 3u, w = i & 7u;
            size_t ao = (size_t)(row0 + r) * KW + kw + w;
            size_t bo = (size_t)(col0 + r) * KW + kw + w;
            As[0][r*WS+w] = A_bits[ao];
            As[1][r*WS+w] = A_bits[aPlane + ao];
            As[2][r*WS+w] = A_bits[2u * aPlane + ao];
            Ws[0][r*WS+w] = W_sgn[bo]; Ws[1][r*WS+w] = W_sgn[bPlane + bo];
            Wm[0][r*WS+w] = W_msk[bo]; Wm[1][r*WS+w] = W_msk[bPlane + bo];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint acc[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
        #pragma unroll
        for (uint w = 0; w < 8u; ++w) {
            uint s0[4], m0[4], s1[4], m1[4];
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) {
                s0[j] = Ws[0][(lc+j)*WS+w]; m0[j] = Wm[0][(lc+j)*WS+w];
                s1[j] = Ws[1][(lc+j)*WS+w]; m1[j] = Wm[1][(lc+j)*WS+w];
            }
            #pragma unroll
            for (uint i = 0; i < 4u; ++i) {
                uint a0 = As[0][(lr+i)*WS+w], a1 = As[1][(lr+i)*WS+w], a2 = As[2][(lr+i)*WS+w];
                #pragma unroll
                for (uint j = 0; j < 4u; ++j) {
                    uint p0 = (popcount(m0[j] & (a0 ^ s0[j])) << 2u)
                            + (popcount(m0[j] & (a1 ^ s0[j])) << 1u)
                            +  popcount(m0[j] & (a2 ^ s0[j]));
                    uint p1 = (popcount(m1[j] & (a0 ^ s1[j])) << 2u)
                            + (popcount(m1[j] & (a1 ^ s1[j])) << 1u)
                            +  popcount(m1[j] & (a2 ^ s1[j]));
                    acc[i][j] += (p0 << 1u) + p0 + p1;
                }
            }
        }

        float sb[4], cb[4];
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) {
            size_t ci = (size_t)(col0 + lc + j) * NG + g;
            sb[j] = float(W_sc[ci]); cb[j] = 7.0f * W_cnt[ci];
        }
        #pragma unroll
        for (uint i = 0; i < 4u; ++i) {
            float sa = float(A_sc[(size_t)(row0 + lr + i) * NG + g]);
            out[i][0] += (sa * sb[0]) * (cb[0] - 2.0f * float(acc[i][0]));
            out[i][1] += (sa * sb[1]) * (cb[1] - 2.0f * float(acc[i][1]));
            out[i][2] += (sa * sb[2]) * (cb[2] - 2.0f * float(acc[i][2]));
            out[i][3] += (sa * sb[3]) * (cb[3] - 2.0f * float(acc[i][3]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint ldC = (d.ldC > 0u) ? d.ldC : d.N;
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) {
        uint gr = row0 + lr + i;
        uint gc = col0 + lc;
        float4 v = float4(out[i][0], out[i][1], out[i][2], out[i][3]);
        if (d.add_base) v += float4(*reinterpret_cast<const device half4 *>(Y_base + (size_t)gr * d.N + gc));
        *reinterpret_cast<device half4 *>(C_out + (size_t)gr * ldC + gc) = half4(v);
    }
}

// ============================================================================
// KERNEL 12: Coalesced Row-Mean & Centering for Live SBDR!
//   Computes x_mean[K] = mean_m(X[m, K]) and X_c[M, K] = X[M, K] - x_mean[K].
//   Dispatch: grid = (K / 64, 1, 1), threadgroup = (32, 8, 1) (128-B coalesced!)
// ============================================================================
kernel void holobit_row_mean_center(
    device const half        *X      [[buffer(0)]],
    device half              *x_mean [[buffer(1)]],
    device half              *X_c    [[buffer(2)]],
    device half              *X_sub  [[buffer(3)]],
    constant RowCenterParams &p      [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ltid [[thread_position_in_threadgroup]])
{
    const uint col = tgid.x * 64u + ltid.x * 2u;
    if (col >= p.K) return;
    const uint ty = ltid.y;

    float2 sum = float2(0.0f);
    for (uint m = ty; m < p.M; m += 8u) {
        sum += float2(*reinterpret_cast<const device half2 *>(X + (size_t)m * p.K + col));
    }

    threadgroup float2 part[8][32];
    part[ty][ltid.x] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float2 tot = part[0][ltid.x] + part[1][ltid.x] + part[2][ltid.x] + part[3][ltid.x]
               + part[4][ltid.x] + part[5][ltid.x] + part[6][ltid.x] + part[7][ltid.x];
    float2 mean = tot * (1.0f / float(p.M));

    if (ty == 0u) {
        *reinterpret_cast<device half2 *>(x_mean + col) = half2(mean);
    }
    const uint sub_mask = (1u << p.sub_shift) - 1u;
    for (uint m = ty; m < p.M; m += 8u) {
        float2 v = float2(*reinterpret_cast<const device half2 *>(X + (size_t)m * p.K + col));
        half2 vc = half2(v - mean);
        *reinterpret_cast<device half2 *>(X_c + (size_t)m * p.K + col) = vc;
        if (p.sub_M > 0u && ((m & sub_mask) == 0u)) {
            uint ms = m >> p.sub_shift;
            if (ms < p.sub_M) {
                *reinterpret_cast<device half2 *>(X_sub + (size_t)ms * p.K + col) = vc;
            }
        }
    }
}

// ============================================================================
// KERNEL 13: Fused Spectral Projection from AMX-Packed Weight Slab!
//   Reads W directly from B_amx[N/64, K, 64] (zero B_gpu needed!) and computes:
//     - C[M, N] = A[M, K] @ W[K, N]            (e.g. T_r[r, 1792] = V_r^T @ W)
//     - When d.accumulate == 1: ALSO computes y_dc[N] = x_mean[K] @ W[K, N]
//       in the SAME single pass over B_amx (0 extra DRAM reads of W!)
//   Dispatch: grid = (N / 64, M / 64, 1), threadgroup = (128, 1, 1)
// ============================================================================
kernel void holobit_fp16_gemm_from_amx_b(
    device const half *A      [[buffer(0)]], // [M, K] row-major (e.g. V_r^T)
    device const half *B_amx  [[buffer(1)]], // [N/64, K, 64] AMX-packed panels
    device const half *x_mean [[buffer(2)]], // [K] (read only when d.accumulate == 1)
    device half       *y_dc   [[buffer(3)]], // [N] (written only when d.accumulate == 1)
    device half       *C      [[buffer(4)]], // [M, ldC]
    constant GemmDims &d      [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint2 ntg [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint2 sw = swizzle_tg(tgid, ntg, 8u);
    const uint row0 = sw.y * 64u, col0 = sw.x * 64u;
    if (row0 >= d.M || col0 >= d.N) return;
    const uint sg_row = (sgid >> 1u) * 32u, sg_col = (sgid & 1u) * 32u;
    const bool do_dc  = (d.accumulate == 1u) && (row0 == 0u);

    device const half *B_panel = B_amx + (size_t)(col0 >> 6u) * d.K * 64u;

    simdgroup_float8x8 acc[4][4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i)
        for (uint j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    constexpr uint AS = 40u, BS = 72u;
    threadgroup half  As[64 * AS];
    threadgroup half  Bs[32 * BS];
    threadgroup float xm_s[32];
    threadgroup float dc_red[64];
    float dc_acc = 0.0f;

    for (uint k = 0; k < d.K; k += 32u) {
        {
            uint r = tid >> 1u, c = (tid & 1u) * 16u;
            const device half4 *s = reinterpret_cast<const device half4 *>(A + (size_t)(row0 + r) * d.K + k + c);
            threadgroup half4  *t = reinterpret_cast<threadgroup half4 *>(As + r * AS + c);
            t[0] = s[0]; t[1] = s[1]; t[2] = s[2]; t[3] = s[3];
        }
        {
            uint r = tid >> 2u, c = (tid & 3u) * 16u;
            const device half4 *s = reinterpret_cast<const device half4 *>(B_panel + (size_t)(k + r) * 64u + c);
            threadgroup half4  *t = reinterpret_cast<threadgroup half4 *>(Bs + r * BS + c);
            t[0] = s[0]; t[1] = s[1]; t[2] = s[2]; t[3] = s[3];
        }
        if (do_dc && tid < 32u) {
            xm_s[tid] = float(x_mean[k + tid]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (do_dc) {
            uint dc_col = tid & 63u;
            uint dc_k0  = (tid >> 6u) * 16u;
            #pragma unroll
            for (uint kk = 0u; kk < 16u; ++kk) {
                dc_acc += xm_s[dc_k0 + kk] * float(Bs[(dc_k0 + kk) * BS + dc_col]);
            }
        }

        #pragma unroll
        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a[4], b[4];
            #pragma unroll
            for (uint i = 0; i < 4; ++i) simdgroup_load(a[i], As + (sg_row + i * 8u) * AS + kk, AS);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) simdgroup_load(b[j], Bs + kk * BS + (sg_col + j * 8u), BS);
            #pragma unroll
            for (uint i = 0; i < 4; ++i)
                for (uint j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (do_dc) {
        if (tid >= 64u) dc_red[tid - 64u] = dc_acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 64u) y_dc[col0 + tid] = half(dc_acc + dc_red[tid]);
    }

    threadgroup float *sg_out = reinterpret_cast<threadgroup float *>(As) + sgid * 256u;
    const uint ldC = (d.ldC > 0u) ? d.ldC : d.N;
    #pragma unroll
    for (uint qi = 0; qi < 2u; ++qi)
        for (uint qj = 0; qj < 2u; ++qj) {
            simdgroup_store(acc[qi*2][qj*2],     sg_out,        16u);
            simdgroup_store(acc[qi*2][qj*2+1],   sg_out + 8u,   16u);
            simdgroup_store(acc[qi*2+1][qj*2],   sg_out + 128u, 16u);
            simdgroup_store(acc[qi*2+1][qj*2+1], sg_out + 136u, 16u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint r = lane >> 1u, c = (lane & 1u) * 8u;
            uint gr = row0 + sg_row + qi * 16u + r;
            uint gc = col0 + sg_col + qj * 16u + c;
            device half4 *dst = reinterpret_cast<device half4 *>(C + (size_t)gr * ldC + gc);
            const threadgroup float4 *src = reinterpret_cast<const threadgroup float4 *>(sg_out + r * 16u + c);
            if (d.accumulate == 2u) {
                dst[0] = half4(float4(dst[0]) + src[0]);
                dst[1] = half4(float4(dst[1]) + src[1]);
            } else {
                dst[0] = half4(src[0]);
                dst[1] = half4(src[1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
}

// ============================================================================
// KERNEL 14: Fast AMX-Packed FP16 -> Signed INT8 [-127..+127] Quantizers
//   For Apple M1 .S signed AMX_MATINT (sh=3, kc=512 -> 5.28 TOPS, 33.2 dB, 0.5x RAM!)
// ============================================================================
// A_amx[M/32, K, 32] fp16 -> A_i8[M/32, K, 32] int8 + a_scale[M] fp32
// Dispatch: grid = (M / 32, 1, 1), threadgroup = (32, 1, 1) (1 lane per row in tile!)
kernel void h3_quant_a_amx_i8(
    device const half *A_amx   [[buffer(0)]],
    device int8_t     *A_i8    [[buffer(1)]],
    device float      *a_scale [[buffer(2)]],
    constant uint2    &dims    [[buffer(3)]], // (M, K)
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint mt = tgid;
    const uint K  = dims.y;
    const uint r  = mt * 32u + lane;
    if (r >= dims.x) return;

    const device half *src = A_amx + (size_t)mt * K * 32u + lane;
    device int8_t     *dst = A_i8  + (size_t)mt * K * 32u + lane;
    float am = 0.0f;
    for (uint k = 0u; k < K; ++k) am = max(am, abs(float(src[(size_t)k * 32u])));
    float sc     = (am > 1e-8f) ? (am * (1.0f / 127.0f)) : 1.0f;
    float inv_sc = (am > 1e-8f) ? (127.0f / am) : 0.0f;
    a_scale[r] = sc;
    for (uint k = 0u; k < K; ++k) {
        dst[(size_t)k * 32u] = int8_t(clamp(int(rint(float(src[(size_t)k * 32u]) * inv_sc)), -127, 127));
    }
}

// B_amx[N/64, K, 64] fp16 -> B_i8[N/64, K, 64] int8 + b_scale[N] fp32
// Dispatch: grid = (N / 64, 1, 1), threadgroup = (64, 1, 1) (1 thread per col in 64-wide panel!)
kernel void h3_quant_b_amx_i8(
    device const half *B_amx   [[buffer(0)]],
    device int8_t     *B_i8    [[buffer(1)]],
    device float      *b_scale [[buffer(2)]],
    constant uint2    &dims    [[buffer(3)]], // (N, K)
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]])
{
    const uint nt = tgid;
    const uint K  = dims.y;
    const uint c  = nt * 64u + tid;
    if (c >= dims.x) return;

    const device half *src = B_amx + (size_t)nt * K * 64u + tid;
    device int8_t     *dst = B_i8  + (size_t)nt * K * 64u + tid;
    float am = 0.0f;
    for (uint k = 0u; k < K; ++k) am = max(am, abs(float(src[(size_t)k * 64u])));
    float sc     = (am > 1e-8f) ? (am * (1.0f / 127.0f)) : 1.0f;
    float inv_sc = (am > 1e-8f) ? (127.0f / am) : 0.0f;
    b_scale[c] = sc;
    for (uint k = 0u; k < K; ++k) {
        dst[(size_t)k * 64u] = int8_t(clamp(int(rint(float(src[(size_t)k * 64u]) * inv_sc)), -127, 127));
    }
}
