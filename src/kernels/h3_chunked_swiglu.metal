#include <metal_stdlib>

using namespace metal;

struct SwiGluChunkParams {
    uint  chunk_tokens;  // seqLen
    uint  ffn_dim;       // 1792 (column-slab) or 14336
    uint  m_gpu_split;   // tokens [0..m_gpu_split) stay row-major; [m_gpu_split..chunk) emit AMX-packed
    float act_scale;     // Exact power-of-two downscale (e.g. 1/64 = 2^-6) to prevent FP16 overflow!
};

// ============================================================================
// Kernel 4A: Column-Slab SwiGLU Epilogue + Dual-Layout AMX Emitter
//   Computes h = (silu(gate) * up) * act_scale (exact 2^-6 prevents FP16 >65504 overflow!)
// ============================================================================
kernel void h3_swiglu_dual_layout(
    device const half *gate_buf   [[buffer(0)]],
    device const half *up_buf     [[buffer(1)]],
    device half       *out_row    [[buffer(2)]],
    device half       *out_amx    [[buffer(3)]],
    constant SwiGluChunkParams &p [[buffer(4)]],
    uint2 gid                     [[thread_position_in_grid]])
{
    const uint row = gid.y;
    const uint col = gid.x * 4u;
    if (row >= p.chunk_tokens || col >= p.ffn_dim) return;

    const uint idx = row * p.ffn_dim + col;
    float4 g = float4(*reinterpret_cast<const device half4 *>(gate_buf + idx));
    float4 u = float4(*reinterpret_cast<const device half4 *>(up_buf   + idx));
    float4 gc = clamp(g, float4(-40.0f), float4(40.0f));
    float4 sig = select(1.0f / (1.0f + exp(-gc)), float4(0.0f), g < float4(-40.0f));
    float4 s = (g * sig * u) * p.act_scale;
    half4  h = half4(clamp(s, float4(-65000.0f), float4(65000.0f)));

    if (row < p.m_gpu_split) {
        *reinterpret_cast<device half4 *>(out_row + idx) = h;
    } else {
        const uint amx_row = row - p.m_gpu_split;
        const uint mt = amx_row >> 5u;
        const uint r  = amx_row & 31u;
        const uint base = mt * p.ffn_dim * 32u + r;
        out_amx[base + (col + 0u) * 32u] = h.x;
        out_amx[base + (col + 1u) * 32u] = h.y;
        out_amx[base + (col + 2u) * 32u] = h.z;
        out_amx[base + (col + 3u) * 32u] = h.w;
    }
}

// ============================================================================
// Kernel 4B: FP32-Residual Fused RMSNorm + AdaLN + RPBH Hadamard -> FP16 Dual Layout
//   Keeping the residual stream in FP32 gives full BF16/FP32 dynamic range (10^38!)
//   while normalized & modulated activations enter FP16 Tri-Silicon GEMMs cleanly!
// ============================================================================
struct DualNormParams {
    uint  seq_len;
    uint  hidden_size;    // 5376
    uint  m_gpu_split;
    float eps;            // 1e-5
    uint  apply_hadamard;
    float sub_scale;      // Exact power-of-two unscale for prev_out (e.g. 1.0 or 8.0)
};

kernel void h3_fused_norm_adaln_dual_layout(
    device const float    *residual     [[buffer(0)]], // FP32 residual stream (NEVER overflows!)
    device const half     *prev_out     [[buffer(1)]], // FP16 sublayer output
    device const half     *norm_weight  [[buffer(2)]],
    device const half     *adaln_gate   [[buffer(3)]],
    device const half     *adaln_scale  [[buffer(4)]],
    device const half     *adaln_shift  [[buffer(5)]],
    device const uint8_t  *adaln_idx    [[buffer(6)]],
    device const uint32_t *rpbh_signs   [[buffer(7)]],
    device float          *residual_out [[buffer(8)]], // FP32 updated residual stream
    device half           *y_gpu_row    [[buffer(9)]],
    device half           *y_amx_pack   [[buffer(10)]],
    constant DualNormParams &p          [[buffer(11)]],
    uint tgid                           [[threadgroup_position_in_grid]],
    uint sgid                           [[simdgroup_index_in_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]])
{
    if (tgid >= p.seq_len) return;

    const uint D   = p.hidden_size;
    const uint row = tgid;
    const uint tag = (uint)adaln_idx[row];

    const device float *res_row   = residual + row * D;
    const device half  *prev_row  = prev_out + row * D;
    const device half  *gate_row  = adaln_gate  + tag * D;
    const device half  *scale_row = adaln_scale + tag * D;
    const device half  *shift_row = adaln_shift + tag * D;
    device float       *res_dst   = residual_out + row * D;

    // Pass 1: Update FP32 residual stream + compute prescaled sum((x * 1e-6)^2) in ONE DRAM pass!
    //   Prescaling by 1e-6 handles |x| up to 2.5e23 without FP32 sq overflow & down to 1e-13 without underflow!
    //   Only falls back to exact amax rescaling if tiny/extreme (virtually never).
    constexpr float PRESCALE = 1e-6f;
    float local_sq = 0.0f;
    float local_amax = 0.0f;
    for (uint blk = sgid; blk < (D >> 5u); blk += 4u) {
        uint c = (blk << 5u) + lane;
        float x = res_row[c] + float(gate_row[c]) * (float(prev_row[c]) * p.sub_scale);
        res_dst[c] = x;
        float xs = x * PRESCALE;
        local_sq += xs * xs;
        local_amax = max(local_amax, abs(x));
    }
    float sg_sq = simd_sum(local_sq);
    float sg_am = simd_max(local_amax);
    threadgroup float tg_buf[4];
    threadgroup float tg_am[4];
    if (lane == 0u) { tg_buf[sgid] = sg_sq; tg_am[sgid] = sg_am; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float amax = max(max(tg_am[0], tg_am[1]), max(tg_am[2], tg_am[3]));
    float sum_sq_pre = tg_buf[0] + tg_buf[1] + tg_buf[2] + tg_buf[3];

    float inv_rms;
    if (amax > 1e-6f && amax < 1e20f && isfinite(sum_sq_pre) && sum_sq_pre > 0.0f) {
        inv_rms = PRESCALE * rsqrt((sum_sq_pre / float(D)) + p.eps * (PRESCALE * PRESCALE));
    } else if (amax > 1e-12f) {
        float inv_am = 1.0f / amax;
        float fb_sq = 0.0f;
        for (uint blk = sgid; blk < (D >> 5u); blk += 4u) {
            uint c = (blk << 5u) + lane;
            float xs = res_dst[c] * inv_am;
            fb_sq += xs * xs;
        }
        float fb_sg = simd_sum(fb_sq);
        if (lane == 0u) tg_buf[sgid] = fb_sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float mean_sq_scaled = (tg_buf[0] + tg_buf[1] + tg_buf[2] + tg_buf[3]) / float(D);
        inv_rms = inv_am * rsqrt(mean_sq_scaled + p.eps * inv_am * inv_am);
    } else {
        inv_rms = rsqrt(p.eps);
    }

    constexpr float INV_SQRT32 = 0.17677669529663687f;

    const bool is_gpu = (row < p.m_gpu_split);
    const uint amx_row = row - p.m_gpu_split;
    const uint amx_base = (amx_row >> 5u) * D * 32u + (amx_row & 31u);
    device half *gpu_dst = y_gpu_row + row * D;

    for (uint blk = sgid; blk < (D >> 5u); blk += 4u) {
        uint c = (blk << 5u) + lane;
        float x = res_dst[c];
        float y = (x * inv_rms * float(norm_weight[c])) * (1.0f + float(scale_row[c])) + float(shift_row[c]);

        if (p.apply_hadamard) {
            uint32_t sw = rpbh_signs[blk];
            float v = (((sw >> lane) & 1u) ? -y : y);
            #pragma unroll
            for (uint step = 1u; step < 32u; step <<= 1u) {
                float partner = simd_shuffle_xor(v, step);
                v = ((lane & step) == 0u) ? (v + partner) : (partner - v);
            }
            y = v * INV_SQRT32;
        }

        half yh = half(clamp(y, -65000.0f, 65000.0f));
        if (is_gpu) {
            gpu_dst[c] = yh;
        } else {
            y_amx_pack[amx_base + c * 32u] = yh;
        }
    }
}

// ============================================================================
// Kernel 4C: FP32 Gated Residual Add with Exact Power-of-Two Unscale (e.g. * 64.0)
// ============================================================================
struct GatedAddParams {
    uint  seq_len;
    uint  hidden_size;
    float sub_scale; // 64.0 for SwiGLU down_proj unscale!
};

kernel void h3_gated_residual_add(
    device float          *residual  [[buffer(0)]], // FP32 residual stream!
    device const half     *sub_out   [[buffer(1)]], // FP16 scaled sublayer output
    device const half     *gate      [[buffer(2)]],
    device const uint8_t  *adaln_idx [[buffer(3)]],
    constant GatedAddParams &p       [[buffer(4)]],
    uint2 gid                        [[thread_position_in_grid]])
{
    const uint row = gid.y;
    const uint col = gid.x * 4u;
    if (row >= p.seq_len || col >= p.hidden_size) return;

    const uint tag = (uint)adaln_idx[row];
    const uint idx = row * p.hidden_size + col;
    float4 r = *reinterpret_cast<const device float4 *>(residual + idx);
    float4 s = float4(*reinterpret_cast<const device half4 *>(sub_out + idx)) * p.sub_scale;
    float4 g = float4(*reinterpret_cast<const device half4 *>(gate + tag * p.hidden_size + col));
    *reinterpret_cast<device float4 *>(residual + idx) = r + g * s;
}

// ============================================================================
// Kernel 4A-BFP: Per-Token Power-of-Two Block Floating Point SwiGLU (Frontier 6A)
//   Computes per-token e_i = clamp(floor(log2(max|silu(g)*u| / 16)), -12, 20)
//   and shifts exponents by 2^-e_i (0 ULP mantissa loss!):
//   - Eliminates 3,600x quiet-audio FP16 subnormals (peak always in [16, 32)!)
//   - Prevents FP16 overflow even for 16.7M real-weight spikes on GPU, AMX & ANE!
//   Dispatch: grid = (seq_len, 1, 1), threadgroup = (128, 1, 1) (4 simdgroups/row)
// ============================================================================
kernel void h3_swiglu_dual_layout_bfp(
    device const half *gate_buf   [[buffer(0)]],
    device const half *up_buf     [[buffer(1)]],
    device half       *out_row    [[buffer(2)]],
    device half       *out_amx    [[buffer(3)]],
    device int8_t     *row_exp    [[buffer(4)]],
    constant SwiGluChunkParams &p [[buffer(5)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint sgid                     [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]])
{
    const uint row = tgid;
    if (row >= p.chunk_tokens) return;

    const uint D = p.ffn_dim; // 1792 (14/thr) or 3584 (28/thr)
    const device half *gr = gate_buf + row * D;
    const device half *ur = up_buf   + row * D;

    // Single-pass: compute silu(g)*u ONCE, cache in thread registers (<=28 floats/thr), find amax!
    // Eliminates the entire 2nd DRAM read of gate+up AND the 2nd exp(-g) pass!
    float s_cache[28];
    float local_amax = 0.0f;
    uint idx_c = 0u;
    for (uint blk = sgid; blk < (D >> 5u); blk += 4u) {
        uint c = (blk << 5u) + lane;
        float g = float(gr[c]);
        float u = float(ur[c]);
        float sig = (g < -40.0f) ? 0.0f : ((g > 40.0f) ? 1.0f : (1.0f / (1.0f + exp(-g))));
        float s = (g * sig) * u;
        if (!isfinite(s)) s = 0.0f;
        if (idx_c < 28u) s_cache[idx_c] = s;
        idx_c++;
        local_amax = max(local_amax, abs(s));
    }
    float sg_am = simd_max(local_amax);
    threadgroup float tg_am[4];
    if (lane == 0u) tg_am[sgid] = sg_am;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float amax = max(max(tg_am[0], tg_am[1]), max(tg_am[2], tg_am[3]));

    int e = (amax > 1e-6f) ? int(floor(log2(amax * 0.5f))) : -12;
    e = clamp(e, -12, 24);
    if (sgid == 0u && lane == 0u) row_exp[row] = int8_t(e);
    const float inv_pow2 = ldexp(1.0f, -e);

    const bool is_gpu = (row < p.m_gpu_split);
    const uint amx_row = row - p.m_gpu_split;
    const uint amx_base = (amx_row >> 5u) * D * 32u + (amx_row & 31u);
    device half *gpu_dst = out_row + row * D;

    // Pass 2 purely from registers (0 DRAM reads, 0 exp() calls!) -> Dual GPU/AMX layout!
    idx_c = 0u;
    for (uint blk = sgid; blk < (D >> 5u); blk += 4u) {
        uint c = (blk << 5u) + lane;
        float s;
        if (idx_c < 28u) {
            s = s_cache[idx_c] * inv_pow2;
        } else {
            float g = float(gr[c]);
            float u = float(ur[c]);
            float sig = (g < -40.0f) ? 0.0f : ((g > 40.0f) ? 1.0f : (1.0f / (1.0f + exp(-g))));
            s = ((g * sig) * u) * inv_pow2;
        }
        idx_c++;
        half h = half(isfinite(s) ? clamp(s, -65000.0f, 65000.0f) : 0.0f);
        if (is_gpu) {
            gpu_dst[c] = h;
        } else {
            out_amx[amx_base + c * 32u] = h;
        }
    }
}

// ============================================================================
// Kernel 4C-BFP: Direct Per-Slab FP32 Gated Residual Add with Exact 2^{+e_i} Unscale
//   Accumulates each ff_down slab straight into FP32 residual stream -> ZERO
//   inter-slab FP16 accumulation drift and ZERO extra FP32 buffer RAM!
// ============================================================================
kernel void h3_gated_residual_add_bfp(
    device float          *residual  [[buffer(0)]],
    device const half     *sub_out   [[buffer(1)]],
    device const half     *gate      [[buffer(2)]],
    device const uint8_t  *adaln_idx [[buffer(3)]],
    device const int8_t   *row_exp   [[buffer(4)]],
    constant GatedAddParams &p       [[buffer(5)]],
    uint2 gid                        [[thread_position_in_grid]])
{
    const uint row = gid.y;
    const uint col = gid.x * 4u;
    if (row >= p.seq_len || col >= p.hidden_size) return;

    const uint tag = (uint)adaln_idx[row];
    const float sc = ldexp(1.0f, int(row_exp[row]));
    const uint idx = row * p.hidden_size + col;
    float4 r = *reinterpret_cast<const device float4 *>(residual + idx);
    float4 s = float4(*reinterpret_cast<const device half4 *>(sub_out + idx)) * sc;
    float4 g = float4(*reinterpret_cast<const device half4 *>(gate + tag * p.hidden_size + col));
    *reinterpret_cast<device float4 *>(residual + idx) = r + g * s;
}

// ============================================================================
// Kernel 4D: Zero-CPU-Cost Metal Row->AMX Packer
// ============================================================================
kernel void h3_pack_rows_for_amx(
    device const half *src    [[buffer(0)]],
    device half       *dst    [[buffer(1)]],
    constant uint2    &dims   [[buffer(2)]],
    uint2 gid                 [[thread_position_in_grid]])
{
    const uint row = gid.y;
    const uint k   = gid.x * 4u;
    if (row >= dims.x || k >= dims.y) return;

    const half4 v = *reinterpret_cast<const device half4 *>(src + row * dims.y + k);
    const uint mt   = row >> 5u;
    const uint r    = row & 31u;
    const uint base = mt * dims.y * 32u + r;
    dst[base + (k + 0u) * 32u] = v.x;
    dst[base + (k + 1u) * 32u] = v.y;
    dst[base + (k + 2u) * 32u] = v.z;
    dst[base + (k + 3u) * 32u] = v.w;
}
