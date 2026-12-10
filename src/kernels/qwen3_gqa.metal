#include <metal_stdlib>

using namespace metal;

struct QwenNormParams {
    uint  seq_len;
    uint  hidden_size; // 5120
    float eps;         // 1e-6
};

struct QwenRopeParams {
    uint  seq_len;
    uint  num_q_heads;    // 64
    uint  num_kv_heads;   // 8
    float eps;            // 1e-6
    float rope_theta;     // 5000000.0
    uint  use_rope_table; // 0 = 1D RoPE, 1 = precomputed 3D interleaved mRoPE table [T, 64]
};

struct QwenAttnParams {
    uint  seq_len;
    uint  num_q_heads;  // 64
    uint  num_kv_heads; // 8
    float inv_sqrt_d;   // 1 / sqrt(128)
};

// ============================================================================
// 1. Qwen3 Overflow-Proof FP32-Residual RMSNorm: y_f16 = (x_f32 / rms) * weight
//    Dispatch: grid = (seq_len, 1, 1), threadgroup = (128, 1, 1)
// ============================================================================
kernel void qwen3_rmsnorm(
    device const float      *x      [[buffer(0)]], // [T, 5120] FP32 residual stream!
    device const half       *weight [[buffer(1)]], // [5120]
    device half             *y      [[buffer(2)]], // [T, 5120] FP16 GEMM input
    constant QwenNormParams &p      [[buffer(3)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint sgid                       [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    if (tgid >= p.seq_len) return;
    const uint D = p.hidden_size;
    const device float *xr = x + tgid * D;
    device half        *yr = y + tgid * D;

    // Pass 1: Max-abs scaling prevents x^2 overflow on BF16 massive activations!
    float amax = 0.0f;
    for (uint blk = sgid; blk < (D >> 5u); blk += 4u) {
        amax = max(amax, fabs(xr[(blk << 5u) + lane]));
    }
    float sg_mx = simd_max(amax);
    threadgroup float tg_buf[4];
    if (lane == 0u) tg_buf[sgid] = sg_mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float row_max = max(max(tg_buf[0], tg_buf[1]), max(tg_buf[2], tg_buf[3]));
    float inv_max = (row_max > 1e-12f) ? (1.0f / row_max) : 1.0f;

    float sq = 0.0f;
    for (uint blk = sgid; blk < (D >> 5u); blk += 4u) {
        float v = xr[(blk << 5u) + lane] * inv_max;
        sq += v * v;
    }
    float sg_sq = simd_sum(sq);
    if (lane == 0u) tg_buf[sgid] = sg_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float scaled_ms = (tg_buf[0] + tg_buf[1] + tg_buf[2] + tg_buf[3]) / float(D);
    float inv = inv_max * rsqrt(scaled_ms + p.eps * inv_max * inv_max);
    for (uint blk = sgid; blk < (D >> 5u); blk += 4u) {
        uint c = (blk << 5u) + lane;
        float val = xr[c] * inv * float(weight[c]);
        yr[c] = half(clamp(val, -65000.0f, 65000.0f));
    }
}

// ============================================================================
// 2. Qwen3 Per-Head QK-RMSNorm + Full 128-dim rotate_half(64) 1-D RoPE (theta=5e6)
//    Dispatch: grid = (num_q_heads=64, seq_len, 1), threadgroup = (32, 1, 1)
// ============================================================================
kernel void qwen3_qk_norm_rope(
    device half             *Q        [[buffer(0)]], // [T, 64, 128] in-place
    device half             *K        [[buffer(1)]], // [T, 8,  128] in-place
    device const half       *q_norm   [[buffer(2)]], // [128]
    device const half       *k_norm   [[buffer(3)]], // [128]
    device const float      *rope_cos [[buffer(4)]], // [T, 64] (used when use_rope_table != 0)
    device const float      *rope_sin [[buffer(5)]], // [T, 64] (used when use_rope_table != 0)
    constant QwenRopeParams &p        [[buffer(6)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint  lane                        [[thread_index_in_simdgroup]])
{
    const uint h = tgid.x;
    const uint s = tgid.y;
    if (h >= p.num_q_heads || s >= p.seq_len) return;

    // Helper lambda-equivalent: normalize + rotate 128-dim head in 512 B TG SRAM
    threadgroup float buf[128];

    // Q head h
    {
        device half *qp = Q + (s * p.num_q_heads + h) * 128u;
        float v0 = float(qp[lane]);
        float v1 = float(qp[lane + 32u]);
        float v2 = float(qp[lane + 64u]);
        float v3 = float(qp[lane + 96u]);
        float inv = rsqrt(simd_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3) * (1.0f / 128.0f) + p.eps);

        buf[lane]       = v0 * inv * float(q_norm[lane]);
        buf[lane + 32u] = v1 * inv * float(q_norm[lane + 32u]);
        buf[lane + 64u] = v2 * inv * float(q_norm[lane + 64u]);
        buf[lane + 96u] = v3 * inv * float(q_norm[lane + 96u]);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // rotate_half(64): pair (i, i+64) for i = 0..63 (2 pairs per lane!)
        #pragma unroll
        for (uint pass = 0; pass < 2u; ++pass) {
            uint i = pass * 32u + lane; // 0..63
            float c, sn;
            if (p.use_rope_table != 0u) {
                c  = rope_cos[s * 64u + i];
                sn = rope_sin[s * 64u + i];
            } else {
                float inv_freq = 1.0f / pow(p.rope_theta, float(2u * i) / 128.0f);
                float ang = float(s) * inv_freq;
                c = cos(ang); sn = sin(ang);
            }
            float a = buf[i], b = buf[i + 64u];
            qp[i]       = half(a * c - b * sn);
            qp[i + 64u] = half(b * c + a * sn);
        }
    }

    // K head h (only for h < num_kv_heads = 8)
    if (h < p.num_kv_heads) {
        device half *kp = K + (s * p.num_kv_heads + h) * 128u;
        float v0 = float(kp[lane]);
        float v1 = float(kp[lane + 32u]);
        float v2 = float(kp[lane + 64u]);
        float v3 = float(kp[lane + 96u]);
        float inv = rsqrt(simd_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3) * (1.0f / 128.0f) + p.eps);

        buf[lane]       = v0 * inv * float(k_norm[lane]);
        buf[lane + 32u] = v1 * inv * float(k_norm[lane + 32u]);
        buf[lane + 64u] = v2 * inv * float(k_norm[lane + 64u]);
        buf[lane + 96u] = v3 * inv * float(k_norm[lane + 96u]);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint pass = 0; pass < 2u; ++pass) {
            uint i = pass * 32u + lane;
            float c, sn;
            if (p.use_rope_table != 0u) {
                c  = rope_cos[s * 64u + i];
                sn = rope_sin[s * 64u + i];
            } else {
                float inv_freq = 1.0f / pow(p.rope_theta, float(2u * i) / 128.0f);
                float ang = float(s) * inv_freq;
                c = cos(ang); sn = sin(ang);
            }
            float a = buf[i], b = buf[i + 64u];
            kp[i]       = half(a * c - b * sn);
            kp[i + 64u] = half(b * c + a * sn);
        }
    }
}

// ============================================================================
// 3. Qwen3 Causal GQA Attention (64 Q heads : 8 KV heads, dh=128, online softmax)
//    Optimized for prompt lengths T <= 2048: 1 simdgroup (32 lanes) per (q_head, q_pos).
//    Each lane owns 4 dims of the 128-dim head!
// ============================================================================
kernel void qwen3_causal_gqa_attn(
    device const half       *Q [[buffer(0)]], // [T, 64, 128]
    device const half       *K [[buffer(1)]], // [T, 8,  128]
    device const half       *V [[buffer(2)]], // [T, 8,  128]
    device half             *O [[buffer(3)]], // [T, 64, 128]
    constant QwenAttnParams &p [[buffer(4)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint  lane                 [[thread_index_in_simdgroup]])
{
    const uint qh = tgid.x;
    const uint qi = tgid.y;
    if (qh >= p.num_q_heads || qi >= p.seq_len) return;

    const uint kvh = qh / (p.num_q_heads / p.num_kv_heads); // 64 / 8 = 8
    const device half4 *qp = reinterpret_cast<const device half4 *>(Q + (qi * p.num_q_heads + qh) * 128u);
    const float4 qv = float4(qp[lane]);

    float m = -1e20f;
    float l = 0.0f;
    float4 o_acc = float4(0.0f);

    // Causal loop: kj = 0 .. qi
    for (uint kj = 0; kj <= qi; ++kj) {
        const device half4 *kp = reinterpret_cast<const device half4 *>(K + (kj * p.num_kv_heads + kvh) * 128u);
        const device half4 *vp = reinterpret_cast<const device half4 *>(V + (kj * p.num_kv_heads + kvh) * 128u);
        float score = simd_sum(metal::dot(qv, float4(kp[lane]))) * p.inv_sqrt_d;
        float m_new = max(m, score);
        float alpha = (m > -1e15f) ? exp(m - m_new) : 0.0f;
        float w     = exp(score - m_new);
        o_acc = o_acc * alpha + w * float4(vp[lane]);
        l     = l * alpha + w;
        m     = m_new;
    }

    device half4 *op = reinterpret_cast<device half4 *>(O + (qi * p.num_q_heads + qh) * 128u);
    op[lane] = half4(o_acc / max(l, 1e-30f));
}

// ============================================================================
// 4. Qwen3 Overflow-Proof Clamped SwiGLU (scaled by 2^-6) & FP32 Residual Add
// ============================================================================
struct QwenScaleParams {
    uint  n4;
    float scale;
};

kernel void qwen3_swiglu(
    device const half       *gate [[buffer(0)]],
    device const half       *up   [[buffer(1)]],
    device half             *out  [[buffer(2)]],
    constant QwenScaleParams &p   [[buffer(3)]],
    uint gid                      [[thread_position_in_grid]])
{
    if (gid >= p.n4) return;
    float4 g  = float4(reinterpret_cast<const device half4 *>(gate)[gid]);
    float4 u  = float4(reinterpret_cast<const device half4 *>(up)[gid]);
    float4 gc = clamp(g, float4(-40.0f), float4(40.0f));
    float4 sig = select(1.0f / (1.0f + exp(-gc)), float4(0.0f), g < float4(-40.0f));
    float4 s  = (g * sig * u) * p.scale;
    reinterpret_cast<device half4 *>(out)[gid] = half4(clamp(s, float4(-65000.0f), float4(65000.0f)));
}

kernel void qwen3_add_inplace(
    device float            *dst [[buffer(0)]], // FP32 residual stream!
    device const half       *src [[buffer(1)]], // FP16 sublayer output
    constant QwenScaleParams &p  [[buffer(2)]],
    uint gid                     [[thread_position_in_grid]])
{
    if (gid >= p.n4) return;
    device float4 *d = reinterpret_cast<device float4 *>(dst);
    const device half4 *s = reinterpret_cast<const device half4 *>(src);
    d[gid] = d[gid] + float4(s[gid]) * p.scale;
}
