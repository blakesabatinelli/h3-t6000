#include <metal_stdlib>

using namespace metal;

struct NormHadamardParams {
    uint  seq_len;
    uint  hidden_size; // 5376 = 168 * 32
    float eps;         // 1e-5
};

// ============================================================================
// Kernel 3: Fused MiniMax-H3 Inter-Sublayer Prologue/Epilogue
//   Single DRAM pass over [seq_len, 5376]:
//     1. Gated residual update: x = residual + gate[tag] * prev_out
//     2. Write updated residual stream x_out
//     3. RMSNorm(x, norm_weight, eps)
//     4. AdaLN modulation: y = rms_x * (1.0 + scale[tag]) + shift[tag]
//     5. OrbitQuant RPBH: multiply by +/-1 sign bit, then exact 32-point
//        Sylvester Walsh-Hadamard transform (H_32 / sqrt(32)) purely in
//        registers via 5 `simd_shuffle_xor` instructions (ZERO TG SRAM,
//        ZERO barriers inside the butterfly!)
//     6. Write rotated activation y_rot ready for W4 OrbitQuant MMA.
//
// Dispatch: 1 threadgroup (128 threads = 4 simdgroups) per token row.
// ============================================================================
kernel void h3_fused_res_rmsnorm_adaln_hadamard(
    device const half    *residual     [[buffer(0)]], // [S, D]
    device const half    *prev_out     [[buffer(1)]], // [S, D]
    device const half    *norm_weight  [[buffer(2)]], // [D]
    device const half    *adaln_gate   [[buffer(3)]], // [num_tags, D]
    device const half    *adaln_scale  [[buffer(4)]], // [num_tags, D]
    device const half    *adaln_shift  [[buffer(5)]], // [num_tags, D]
    device const uint8_t *adaln_idx    [[buffer(6)]], // [S] -> tag index
    device const uint32_t *rpbh_signs  [[buffer(7)]], // [D/32] 1 bit per dim (1 -> -1, 0 -> +1)
    device half          *residual_out [[buffer(8)]], // [S, D]
    device half          *y_rot_out    [[buffer(9)]], // [S, D]
    constant NormHadamardParams &p     [[buffer(10)]],
    uint tgid                          [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sgid                          [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]])
{
    if (tgid >= p.seq_len) return;

    const uint D   = p.hidden_size; // 5376 = 168 * 32
    const uint row = tgid;
    const uint tag = (uint)adaln_idx[row];

    const device half *res_row   = residual + row * D;
    const device half *prev_row  = prev_out + row * D;
    const device half *gate_row  = adaln_gate  + tag * D;
    const device half *scale_row = adaln_scale + tag * D;
    const device half *shift_row = adaln_shift + tag * D;
    device half       *res_dst   = residual_out + row * D;
    device half       *y_dst     = y_rot_out    + row * D;

    // Pass 1: Compute updated residual x, write residual_out, accumulate sum(x^2)
    // 4 simdgroups stride over blocks of 32 channels (168 blocks / 4 = 42 blocks per simdgroup)
    float local_sq = 0.0f;
    for (uint blk = sgid; blk < (D >> 5u); blk += 4u) {
        uint c = (blk << 5u) + lane;
        float x = float(res_row[c]) + float(gate_row[c]) * float(prev_row[c]);
        res_dst[c] = half(x);
        local_sq += x * x;
    }

    // Reduce sum-of-squares across all 128 threads using simd_sum + 16 B TG
    float sg_sq = simd_sum(local_sq);
    threadgroup float tg_sq[4];
    if (lane == 0u) tg_sq[sgid] = sg_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq = tg_sq[0] + tg_sq[1] + tg_sq[2] + tg_sq[3];
    float inv_rms  = rsqrt(total_sq / float(D) + p.eps);

    // Pass 2: RMSNorm + AdaLN + RPBH sign flip + 32-point register Walsh-Hadamard
    // Each simdgroup handles 32 contiguous channels [blk*32 .. blk*32+31]
    constexpr float INV_SQRT32 = 0.17677669529663687f;

    for (uint blk = sgid; blk < (D >> 5u); blk += 4u) {
        uint c = (blk << 5u) + lane;
        float x = float(res_dst[c]);
        float y = (x * inv_rms * float(norm_weight[c])) * (1.0f + float(scale_row[c])) + float(shift_row[c]);

        // RPBH randomized sign flip (+/- 1)
        uint32_t sign_word = rpbh_signs[blk];
        float sgn = ((sign_word >> lane) & 1u) ? -1.0f : 1.0f;
        float v = y * sgn;

        // Exact 32-point Sylvester Walsh-Hadamard butterfly purely in registers!
        #pragma unroll
        for (uint step = 1u; step < 32u; step <<= 1u) {
            float partner = simd_shuffle_xor(v, step);
            v = ((lane & step) == 0u) ? (v + partner) : (partner - v);
        }

        y_dst[c] = half(v * INV_SQRT32);
    }
}
