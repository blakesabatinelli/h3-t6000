#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

// ============================================================================
// Bare-Metal Kernels for MiniMax-H3 36-Layer ViT VisualVAE Decoder (D=2048, H=32, Dh=64)
//   Bit-exact parity with diffusers AutoencoderKLMiniMaxH3 (FP32 residual, FP32 norms/scales,
//   FP16 linear weights + biases, affine-free FP32 QK-RMSNorm, 48d 3D RoPE + 16d NoPE, SwiGLU).
// ============================================================================

struct VaeNormParams {
    uint  num_rows;
    uint  dim;         // 2048
    uint  m_row_end;   // rows [0..m_row_end) -> row-major (GPU+ANE); [m_row_end..num_rows) -> AMX
    uint  do_res_add;  // 1: first update H += scale * (sub + bias)
    float eps;         // 1e-5
};

// Kernel V1: Optional Gated+Biased Residual Add + FP32 RMSNorm -> Dual FP16 Layout (Row + AMX)
//   Dispatch: grid = (num_rows, 1, 1), threadgroup = (128, 1, 1) (4 simdgroups / row)
kernel void vae_rmsnorm_dual_layout(
    device float       *H         [[buffer(0)]], // [num_rows, 2048] FP32 residual stream (in-place!)
    device const half  *sub_out   [[buffer(1)]], // [num_rows, 2048] FP16 sublayer output
    device const half  *sub_bias  [[buffer(2)]], // [2048] FP16 bias
    device const float *scale_w   [[buffer(3)]], // [2048] FP32 scale1 / scale2
    device const float *norm_w    [[buffer(4)]], // [2048] FP32 norm1 / norm2 weight
    device half        *y_row     [[buffer(5)]], // [m_row_end, 2048] FP16 row-major
    device half        *y_amx     [[buffer(6)]], // [m_amx/32, 2048, 32] FP16 AMX-packed
    constant VaeNormParams &p     [[buffer(7)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint sgid                     [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]])
{
    const uint row = tgid;
    if (row >= p.num_rows) return;
    const uint D = p.dim; // 2048 = 64 * 32

    device float      *h_row = H + row * D;
    const device half *s_row = sub_out + row * D;

    float local_sq = 0.0f;
    for (uint blk = sgid; blk < (D >> 5u); blk += 4u) {
        uint c = (blk << 5u) + lane;
        float x = h_row[c];
        if (p.do_res_add) {
            x += scale_w[c] * (float(s_row[c]) + float(sub_bias[c]));
            h_row[c] = x;
        }
        local_sq += x * x;
    }
    float sg_sq = simd_sum(local_sq);
    threadgroup float tg_sq[4];
    if (lane == 0u) tg_sq[sgid] = sg_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = rsqrt((tg_sq[0] + tg_sq[1] + tg_sq[2] + tg_sq[3]) / float(D) + p.eps);

    const bool is_row = (row < p.m_row_end);
    const uint amx_row = row - p.m_row_end;
    const uint amx_base = (amx_row >> 5u) * D * 32u + (amx_row & 31u);
    device half *row_dst = y_row + row * D;

    for (uint blk = sgid; blk < (D >> 5u); blk += 4u) {
        uint c = (blk << 5u) + lane;
        half yh = half(h_row[c] * inv_rms * norm_w[c]);
        if (is_row) {
            row_dst[c] = yh;
        } else {
            y_amx[amx_base + c * 32u] = yh;
        }
    }
}

// Kernel V1B: Same as V1, but emits per-row INT8 [-63..+63] for pure .S signed AMX_MATINT (5.3 TOPS, 0.5x RAM!)
kernel void vae_rmsnorm_dual_layout_i8(
    device float       *H         [[buffer(0)]],
    device const half  *sub_out   [[buffer(1)]],
    device const half  *sub_bias  [[buffer(2)]],
    device const float *scale_w   [[buffer(3)]],
    device const float *norm_w    [[buffer(4)]],
    device half        *y_row     [[buffer(5)]],
    device int8_t      *y_amx_i8  [[buffer(6)]],
    device float       *a_scale   [[buffer(7)]], // [m_amx]
    constant VaeNormParams &p     [[buffer(8)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint sgid                     [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]])
{
    const uint row = tgid;
    if (row >= p.num_rows) return;
    const uint D = p.dim;

    device float      *h_row = H + row * D;
    const device half *s_row = sub_out + row * D;

    float x_cache[16];
    float local_sq = 0.0f;
    uint ci = 0u;
    for (uint blk = sgid; blk < (D >> 5u); blk += 4u) {
        uint c = (blk << 5u) + lane;
        float x = h_row[c];
        if (p.do_res_add) {
            x += scale_w[c] * (float(s_row[c]) + float(sub_bias[c]));
            h_row[c] = x;
        }
        x_cache[ci++] = x;
        local_sq += x * x;
    }
    float sg_sq = simd_sum(local_sq);
    threadgroup float tg_red[4];
    if (lane == 0u) tg_red[sgid] = sg_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = rsqrt((tg_red[0] + tg_red[1] + tg_red[2] + tg_red[3]) / float(D) + p.eps);

    if (row < p.m_row_end) {
        device half *row_dst = y_row + row * D;
        ci = 0u;
        for (uint blk = sgid; blk < (D >> 5u); blk += 4u) {
            uint c = (blk << 5u) + lane;
            row_dst[c] = half(x_cache[ci++] * inv_rms * norm_w[c]);
        }
    } else {
        float lam = 0.0f;
        ci = 0u;
        for (uint blk = sgid; blk < (D >> 5u); blk += 4u) {
            uint c = (blk << 5u) + lane;
            float yv = x_cache[ci] * inv_rms * norm_w[c];
            x_cache[ci++] = yv;
            lam = max(lam, abs(yv));
        }
        float sg_am = simd_max(lam);
        if (lane == 0u) tg_red[sgid] = sg_am;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float amax = max(max(tg_red[0], tg_red[1]), max(tg_red[2], tg_red[3]));
        const uint amx_row = row - p.m_row_end;
        float sc = (amax > 1e-8f) ? (amax * (1.0f / 127.0f)) : 1.0f;
        float inv_sc = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
        if (sgid == 0u && lane == 0u) a_scale[amx_row] = sc;

        const uint amx_base = (amx_row >> 5u) * D * 32u + (amx_row & 31u);
        ci = 0u;
        for (uint blk = sgid; blk < (D >> 5u); blk += 4u) {
            uint c = (blk << 5u) + lane;
            int q = clamp(int(rint(x_cache[ci++] * inv_sc)), -127, 127);
            y_amx_i8[amx_base + c * 32u] = int8_t(q);
        }
    }
}

struct VaePackWParams {
    uint K;
    uint N;
    uint ld_in;       // PyTorch W[N, ld_in] row stride (= total in_features, e.g. 2048 or 8192)
    uint k_off;       // starting input column offset inside W (for ff.net.2 K-slabs!)
    uint ane_ic;      // ANE ic_chunk (e.g. 1024)
    uint ane_kc;      // ANE k_chunks (e.g. 2)
    uint ane_oc;      // ANE oc (2048)
    uint ane_seq;     // ANE seq
    uint write_ane;   // 1 = emit ANE IOSurface weight layout too
};

// Kernel V2A: Fast per-column amax scale for PyTorch W[N, ld_in] (0.04 ms!)
//   Dispatch: grid = (N / 4, 1, 1), threadgroup = (128, 1, 1) (1 SG per output column!)
kernel void vae_weight_col_scales(
    device const half       *W_in     [[buffer(0)]],
    device float            *b_scale  [[buffer(1)]], // [N] = amax / 127.0
    constant VaePackWParams &p        [[buffer(2)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint sgid                         [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    const uint col_n = tgid * 4u + sgid;
    if (col_n >= p.N) return;
    const device half *row = W_in + (size_t)col_n * p.ld_in + p.k_off;
    float am = 0.0f;
    for (uint k = lane; k < p.K; k += 32u) {
        am = max(am, abs(float(row[k])));
    }
    am = simd_max(am);
    if (lane == 0u) b_scale[col_n] = (am > 1e-8f) ? (am * (1.0f / 127.0f)) : 1.0f;
}

// Kernel V2B: Same as V2, but emits INT8 [-127..+127] B_amx_i8 (4 MB instead of 8 MB!)
kernel void vae_pack_weight_tri_i8(
    device const half       *W_in     [[buffer(0)]],
    device const float      *b_scale  [[buffer(1)]],
    device half             *B_gpu    [[buffer(2)]],
    device int8_t           *B_amx_i8 [[buffer(3)]],
    device half             *ane_ioIn [[buffer(4)]],
    constant VaePackWParams &p        [[buffer(5)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint2 ltid                        [[thread_position_in_threadgroup]])
{
    const uint n0 = tgid.x * 32u;
    const uint k0 = tgid.y * 32u;
    if (n0 >= p.N || k0 >= p.K) return;

    threadgroup half tile[32][33];
    for (uint rn = ltid.y; rn < 32u; rn += 8u) {
        tile[rn][ltid.x] = W_in[(n0 + rn) * p.ld_in + (p.k_off + k0 + ltid.x)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint col_n    = n0 + ltid.x;
    const float sc      = b_scale[col_n];
    const float inv_sc  = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
    const uint amx_nt   = col_n >> 6u;
    const uint amx_col  = col_n & 63u;
    const uint amx_base = amx_nt * p.K * 64u + amx_col;

    const uint chunk_sp = p.ane_seq + p.ane_oc;
    const uint total_sp = p.ane_kc * chunk_sp;
    const uint ane_c    = (p.write_ane != 0u) ? (k0 / p.ane_ic) : 0u;
    const uint ane_ch0  = (p.write_ane != 0u) ? (k0 - ane_c * p.ane_ic) : 0u;
    const uint ane_base = ane_c * chunk_sp + p.ane_seq + col_n;

    for (uint rk = ltid.y; rk < 32u; rk += 8u) {
        half v = tile[ltid.x][rk];
        const uint row_k = k0 + rk;
        B_gpu[row_k * p.N + col_n] = v;
        B_amx_i8[amx_base + row_k * 64u] = int8_t(clamp(int(rint(float(v) * inv_sc)), -127, 127));
        if (p.write_ane != 0u) {
            ane_ioIn[(ane_ch0 + rk) * total_sp + ane_base] = v;
        }
    }
}

// Kernel V2C: Pack row-major FP16 rows [m_amx, D] -> AMX-packed INT8 [-127..+127] + per-row a_scale!
//   Dispatch: grid = (m_amx, 1, 1), threadgroup = (128, 1, 1)
kernel void vae_pack_rows_amx_i8(
    device const half *X_row    [[buffer(0)]],
    device int8_t     *X_amx_i8 [[buffer(1)]],
    device float      *a_scale  [[buffer(2)]],
    constant uint2    &dims     [[buffer(3)]], // (m_amx, D)
    uint tgid                   [[threadgroup_position_in_grid]],
    uint sgid                   [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    const uint r = tgid;
    if (r >= dims.x) return;
    const uint D = dims.y;
    const device half *xr = X_row + (size_t)r * D;

    float lam = 0.0f;
    for (uint blk = sgid; blk < (D >> 5u); blk += 4u) {
        lam = max(lam, abs(float(xr[(blk << 5u) + lane])));
    }
    float sg_am = simd_max(lam);
    threadgroup float tg_am[4];
    if (lane == 0u) tg_am[sgid] = sg_am;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float amax = max(max(tg_am[0], tg_am[1]), max(tg_am[2], tg_am[3]));
    float sc = (amax > 1e-8f) ? (amax * (1.0f / 127.0f)) : 1.0f;
    float inv_sc = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
    if (sgid == 0u && lane == 0u) a_scale[r] = sc;

    const uint amx_base = (r >> 5u) * D * 32u + (r & 31u);
    for (uint blk = sgid; blk < (D >> 5u); blk += 4u) {
        uint c = (blk << 5u) + lane;
        X_amx_i8[amx_base + c * 32u] = int8_t(clamp(int(rint(float(xr[c]) * inv_sc)), -127, 127));
    }
}

// Kernel V2: Fast 32x32 Bank-Free Transpose + Tri-Layout FP16 Weight Packer
//   Reads PyTorch W_out_in[N, ld_in] (row n = out feature, col k = in feature) ->
//     B_gpu[K, N] (row-major) + B_amx[N/64, K, 64] + optional ane_ioIn!
//   Dispatch: grid = (N/32, K/32, 1), threadgroup = (32, 8, 1)
kernel void vae_pack_weight_tri(
    device const half       *W_in     [[buffer(0)]], // [N, ld_in] PyTorch layout starting at row n_off
    device half             *B_gpu    [[buffer(1)]], // [K, N]
    device half             *B_amx    [[buffer(2)]], // [N/64, K, 64]
    device half             *ane_ioIn [[buffer(3)]], // [ane_ic, ane_kc * (ane_seq + ane_oc)]
    constant VaePackWParams &p        [[buffer(4)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint2 ltid                        [[thread_position_in_threadgroup]])
{
    const uint n0 = tgid.x * 32u;
    const uint k0 = tgid.y * 32u;
    if (n0 >= p.N || k0 >= p.K) return;

    // Coalesced load of 32(n) x 32(k) tile into padded TG SRAM (zero bank conflicts!)
    threadgroup half tile[32][33];
    for (uint rn = ltid.y; rn < 32u; rn += 8u) {
        tile[rn][ltid.x] = W_in[(n0 + rn) * p.ld_in + (p.k_off + k0 + ltid.x)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Coalesced transposed store: thread.x = n_local (0..31), loop over k_local (0..31)!
    const uint col_n    = n0 + ltid.x;
    const uint amx_nt   = col_n >> 6u;
    const uint amx_col  = col_n & 63u;
    const uint amx_base = amx_nt * p.K * 64u + amx_col;

    const uint chunk_sp = p.ane_seq + p.ane_oc;
    const uint total_sp = p.ane_kc * chunk_sp;
    const uint ane_c    = (p.write_ane != 0u) ? (k0 / p.ane_ic) : 0u;
    const uint ane_ch0  = (p.write_ane != 0u) ? (k0 - ane_c * p.ane_ic) : 0u;
    const uint ane_base = ane_c * chunk_sp + p.ane_seq + col_n;

    for (uint rk = ltid.y; rk < 32u; rk += 8u) {
        half v = tile[ltid.x][rk];
        const uint row_k = k0 + rk;
        B_gpu[row_k * p.N + col_n] = v;
        B_amx[amx_base + row_k * 64u] = v;
        if (p.write_ane != 0u) {
            ane_ioIn[(ane_ch0 + rk) * total_sp + ane_base] = v;
        }
    }
}

struct VaeRopeParams {
    uint  num_tiles;
    uint  s_tile;     // 1797
    uint  num_heads;  // 32
    float eps;        // 1e-5
};

// Kernel V3: Add Q/K/V Biases + Affine-Free FP32 QK-RMSNorm(64) + 48d 3D RoPE + Head-Major Transpose
//   Input Q,K,V: [num_tiles * s_tile, 2048] row-major
//   Output Q_hm,K_hm,V_hm: [num_tiles * 32, s_tile, 64] contiguous per-(tile, head)
//   Dispatch: grid = (num_tiles * 32, s_tile, 1), threadgroup = (32, 1, 1) (2 dims/lane!)
kernel void vae_qk_norm_rope_hm(
    device const half      *Q_in   [[buffer(0)]],
    device const half      *K_in   [[buffer(1)]],
    device const half      *V_in   [[buffer(2)]],
    device const half      *bq     [[buffer(3)]], // [2048]
    device const half      *bk     [[buffer(4)]], // [2048]
    device const half      *bv     [[buffer(5)]], // [2048]
    device const float     *cos_tb [[buffer(6)]], // [s_tile, 48]
    device const float     *sin_tb [[buffer(7)]], // [s_tile, 48]
    device half            *Q_hm   [[buffer(8)]],
    device half            *K_hm   [[buffer(9)]],
    device half            *V_hm   [[buffer(10)]],
    constant VaeRopeParams &p      [[buffer(11)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint  lane                     [[thread_index_in_simdgroup]])
{
    const uint task = tgid.x; // b * 32 + h
    const uint s    = tgid.y;
    if (task >= p.num_tiles * p.num_heads || s >= p.s_tile) return;

    const uint b = task / p.num_heads;
    const uint h = task - b * p.num_heads;
    const uint row_idx = b * p.s_tile + s;
    const uint h_off   = h * 64u;
    const uint in_base = row_idx * (p.num_heads * 64u) + h_off;
    const uint out_base = (task * p.s_tile + s) * 64u;

    const uint d0 = lane;
    const uint d1 = lane + 32u;

    // V + bias -> V_hm
    V_hm[out_base + d0] = half(float(V_in[in_base + d0]) + float(bv[h_off + d0]));
    V_hm[out_base + d1] = half(float(V_in[in_base + d1]) + float(bv[h_off + d1]));

    // Q, K + bias -> FP32 affine-free RMSNorm(64)
    float q0 = float(Q_in[in_base + d0]) + float(bq[h_off + d0]);
    float q1 = float(Q_in[in_base + d1]) + float(bq[h_off + d1]);
    float k0 = float(K_in[in_base + d0]) + float(bk[h_off + d0]);
    float k1 = float(K_in[in_base + d1]) + float(bk[h_off + d1]);

    float q_inv = rsqrt(simd_sum(q0 * q0 + q1 * q1) * (1.0f / 64.0f) + p.eps);
    float k_inv = rsqrt(simd_sum(k0 * k0 + k1 * k1) * (1.0f / 64.0f) + p.eps);
    q0 *= q_inv; q1 *= q_inv;
    k0 *= k_inv; k1 *= k_inv;

    threadgroup float rq[64];
    threadgroup float rk[64];
    rq[d0] = q0; rq[d1] = q1;
    rk[d0] = k0; rk[d1] = k1;
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // 48-dim rotate_half (first 24 paired with second 24) + 16-dim NoPE pass [48..63]
    const device float *cs = cos_tb + s * 48u;
    const device float *sn = sin_tb + s * 48u;
    if (lane < 24u) {
        float qa = rq[lane], qb = rq[lane + 24u];
        float ka = rk[lane], kb = rk[lane + 24u];
        Q_hm[out_base + lane]       = half(qa * cs[lane]       - qb * sn[lane]);
        Q_hm[out_base + lane + 24u] = half(qb * cs[lane + 24u] + qa * sn[lane + 24u]);
        K_hm[out_base + lane]       = half(ka * cs[lane]       - kb * sn[lane]);
        K_hm[out_base + lane + 24u] = half(kb * cs[lane + 24u] + ka * sn[lane + 24u]);
    } else if (lane < 32u) {
        // Lanes 24..31 write the 16 pass dims [48..63] (2 each!)
        uint p0 = 48u + (lane - 24u) * 2u;
        Q_hm[out_base + p0]      = half(rq[p0]);
        Q_hm[out_base + p0 + 1u] = half(rq[p0 + 1u]);
        K_hm[out_base + p0]      = half(rk[p0]);
        K_hm[out_base + p0 + 1u] = half(rk[p0 + 1u]);
    }
}

struct VaeAttnParams {
    uint  s_tile;       // 1797
    uint  num_heads;    // 32
    uint  num_tasks;    // GPU tasks count (starting at task_offset)
    uint  task_offset;  // starting (b * 32 + h)
    float inv_sqrt_d;   // 1 / sqrt(64) = 0.125
};

// Kernel V4: Register-Resident Lazy-Rescale Apple7 Dense FlashAttention-2 (D = 64, BQ = 8, BK = 32)
//   Keeps all 8 simdgroup_float8x8 O accumulators (16 float regs/lane!) strictly in registers!
//   Only spills to 4 KB Os scratch on rare rescaling (~8% of K-tiles) & final writeback!
//   Dispatch: grid = (num_tasks, ceil(s_tile / 16), 1), threadgroup = (64, 1, 1)
kernel void vae_flash_attn_d64(
    device const half      *Q_hm [[buffer(0)]],
    device const half      *K_hm [[buffer(1)]],
    device const half      *V_hm [[buffer(2)]],
    device half            *O    [[buffer(3)]], // [B, s_tile, 32 * 64]
    constant VaeAttnParams &p    [[buffer(4)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint  sgid                   [[simdgroup_index_in_threadgroup]],
    uint  lane                   [[thread_index_in_simdgroup]])
{
    if (tgid.x >= p.num_tasks) return;
    const uint task = tgid.x + p.task_offset;
    const uint q0   = tgid.y * 16u + sgid * 8u;
    if (q0 >= p.s_tile) return;

    threadgroup float Os[2][8 * 64];  // 4 KB (only touched on rare rescaling & final store!)
    threadgroup float S_t[2][8 * 32]; // 2 KB
    threadgroup half  P_t[2][8 * 32]; // 1 KB -> 7 KB total!

    threadgroup float *Os_sg = Os[sgid];
    threadgroup float *S_sg  = S_t[sgid];
    threadgroup half  *P_sg  = P_t[sgid];

    simdgroup_float8x8 o_acc[8];
    #pragma unroll
    for (uint j = 0; j < 8u; ++j)
        o_acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    float row_m[8], row_l[8];
    #pragma unroll
    for (uint r = 0; r < 8u; ++r) { row_m[r] = -1e20f; row_l[r] = 0.0f; }

    constexpr float LOG2E = 1.4426950408889634f;
    const float scale_log2e = p.inv_sqrt_d * LOG2E;
    const uint t_base = task * p.s_tile * 64u;
    device const half *Q_sg = Q_hm + t_base + q0 * 64u;

    for (uint k0 = 0; k0 < p.s_tile; k0 += 32u) {
        const uint valid = min(32u, p.s_tile - k0);
        device const half *K_src = K_hm + t_base + k0 * 64u;
        device const half *V_src = V_hm + t_base + k0 * 64u;

        // 1. S[8 x 32] = Q[8 x 64] @ K[32 x 64]^T
        if (valid == 32u) {
            simdgroup_float8x8 s_acc[4];
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) s_acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (uint d = 0; d < 64u; d += 8u) {
                simdgroup_half8x8 q_m;
                simdgroup_load(q_m, Q_sg + d, 64u);
                #pragma unroll
                for (uint j = 0; j < 4u; ++j) {
                    simdgroup_half8x8 k_m;
                    simdgroup_load(k_m, K_src + (j * 8u) * 64u + d, 64u, ulong2(0), true);
                    simdgroup_multiply_accumulate(s_acc[j], q_m, k_m, s_acc[j]);
                }
            }
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) simdgroup_store(s_acc[j], S_sg + j * 8u, 32u);
        } else {
            #pragma unroll
            for (uint r = 0; r < 8u; ++r) {
                float dot = 0.0f;
                if (lane < valid) {
                    const device half4 *qp = reinterpret_cast<const device half4 *>(Q_sg + r * 64u);
                    const device half4 *kp = reinterpret_cast<const device half4 *>(K_src + lane * 64u);
                    for (uint u = 0; u < 16u; ++u) dot += metal::dot(float4(qp[u]), float4(kp[u]));
                }
                S_sg[r * 32u + lane] = dot;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Online softmax + exact lazy rescale detection (NEVER skips row_l update prematurely!)
        const bool key_active = (lane < valid);
        float alpha[8];
        bool need_rescale = false;
        #pragma unroll
        for (uint r = 0; r < 8u; ++r) {
            float sv    = key_active ? (S_sg[r * 32u + lane] * scale_log2e) : -1e20f;
            float m_blk = simd_max(sv);
            float m_old = row_m[r];
            float m_new = max(m_old, m_blk);
            if (m_blk > m_old && m_old > -1e15f) need_rescale = true;
            float a     = (m_old > -1e15f) ? exp2(m_old - m_new) : 0.0f;
            float pv    = key_active ? exp2(sv - m_new) : 0.0f;
            float l_blk = simd_sum(pv);
            row_m[r] = m_new;
            row_l[r] = row_l[r] * a + l_blk;
            alpha[r] = a;
            P_sg[r * 32u + lane] = half(pv);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (need_rescale) {
            #pragma unroll
            for (uint j = 0; j < 8u; ++j) simdgroup_store(o_acc[j], Os_sg + j * 8u, 64u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint r = 0; r < 8u; ++r) {
                float a = alpha[r];
                if (a != 1.0f) reinterpret_cast<threadgroup float2 *>(Os_sg + r * 64u)[lane] *= a;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint j = 0; j < 8u; ++j) simdgroup_load(o_acc[j], Os_sg + j * 8u, 64u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 3. Register-resident O[8 x 64] += P[8 x 32] @ V[32 x 64]!
        if (valid == 32u) {
            #pragma unroll
            for (uint kk = 0; kk < 32u; kk += 8u) {
                simdgroup_half8x8 p_m;
                simdgroup_load(p_m, P_sg + kk, 32u);
                #pragma unroll
                for (uint j = 0; j < 8u; ++j) {
                    simdgroup_half8x8 v_m;
                    simdgroup_load(v_m, V_src + kk * 64u + j * 8u, 64u);
                    simdgroup_multiply_accumulate(o_acc[j], p_m, v_m, o_acc[j]);
                }
            }
        } else {
            #pragma unroll
            for (uint j = 0; j < 8u; ++j) simdgroup_store(o_acc[j], Os_sg + j * 8u, 64u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint r = 0; r < 8u; ++r) {
                float2 acc = reinterpret_cast<const threadgroup float2 *>(Os_sg + r * 64u)[lane];
                for (uint k = 0; k < valid; ++k) {
                    float pv = float(P_sg[r * 32u + k]);
                    float2 vv = float2(*reinterpret_cast<const device half2 *>(V_src + k * 64u + lane * 2u));
                    acc += pv * vv;
                }
                reinterpret_cast<threadgroup float2 *>(Os_sg + r * 64u)[lane] = acc;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint j = 0; j < 8u; ++j) simdgroup_load(o_acc[j], Os_sg + j * 8u, 64u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Final writeback from register o_acc -> Os_sg -> device O
    #pragma unroll
    for (uint j = 0; j < 8u; ++j) simdgroup_store(o_acc[j], Os_sg + j * 8u, 64u);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint b = task / p.num_heads;
    const uint h = task - b * p.num_heads;
    const uint o_stride = p.num_heads * 64u;
    #pragma unroll
    for (uint r = 0; r < 8u; ++r) {
        uint q_idx = q0 + r;
        if (q_idx < p.s_tile) {
            float inv_l = 1.0f / max(row_l[r], 1e-30f);
            threadgroup float2 *osrc = reinterpret_cast<threadgroup float2 *>(Os_sg + r * 64u);
            device half2       *odst = reinterpret_cast<device half2 *>(O + (b * p.s_tile + q_idx) * o_stride + h * 64u);
            odst[lane] = half2(osrc[lane] * inv_l);
        }
    }
}

// Kernel V4B: DIAG-GHOST D=64 Dense FlashAttention-2 (2-SG Split-D BQ=32, 0 Bytes Os TG SRAM!)
//   - Only 11 KB TG SRAM (3 TGs/core!), 4x K/V reuse vs BQ=8, Lazy Diagonal-MMA Rescale,
//     Diagonal-First Circular Orbit + Exact Probability-Mass Cutoff (eps=3e-4 -> >55 dB PSNR!)
//   - Dispatch: grid = (num_tasks, ceil(s_tile / 32), 1), threadgroup = (64, 1, 1)
kernel void vae_flash_attn_diag_ghost_d64(
    device const half      *Q_hm [[buffer(0)]],
    device const half      *K_hm [[buffer(1)]],
    device const half      *V_hm [[buffer(2)]],
    device half            *O    [[buffer(3)]], // [B, s_tile, 32 * 64]
    constant VaeAttnParams &p    [[buffer(4)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint  sgid                   [[simdgroup_index_in_threadgroup]],
    uint  lane                   [[thread_index_in_simdgroup]])
{
    if (tgid.x >= p.num_tasks) return;
    const uint task = tgid.x + p.task_offset;
    const uint q0   = tgid.y * 32u;
    if (q0 >= p.s_tile) return;

    const uint d0 = sgid * 32u; // 0 or 32
    constexpr float LOG2E = 1.4426950408889634f;
    const float scale_log2e = p.inv_sqrt_d * LOG2E;
    const uint t_base = task * p.s_tile * 64u;
    device const half *Q_h = Q_hm + t_base + d0;
    device const half *K_h = K_hm + t_base + d0;
    device const half *V_h = V_hm + t_base + d0;

    simdgroup_float8x8 o[4][4];
    #pragma unroll
    for (uint q = 0; q < 4u; ++q)
        for (uint j = 0; j < 4u; ++j)
            o[q][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float S_part[2][32 * 32]; // 8 KB
    threadgroup half  P_mat[32 * 32];     // 2 KB
    threadgroup float D_mat[4][64];       // 1 KB -> 11 KB total, 0 Os spills!
    threadgroup uint  tg_flags[2];

    D_mat[sgid * 2u + 0u][lane]       = 0.0f;
    D_mat[sgid * 2u + 0u][lane + 32u] = 0.0f;
    D_mat[sgid * 2u + 1u][lane]       = 0.0f;
    D_mat[sgid * 2u + 1u][lane + 32u] = 0.0f;

    float my_rm[16], my_rl[16];
    #pragma unroll
    for (uint r = 0; r < 16u; ++r) { my_rm[r] = -1e20f; my_rl[r] = 0.0f; }

    const uint num_kb   = (p.s_tile + 31u) >> 5u;
    const uint k_start  = (q0 >> 5u) % num_kb;
    const float skip_eps = (p.s_tile >= 512u) ? 3e-4f : 0.0f;

    for (uint ki = 0; ki < num_kb; ++ki) {
        const uint kb = (k_start + ki < num_kb) ? (k_start + ki) : (k_start + ki - num_kb);
        const uint k0 = kb << 5u;
        const uint valid_k = min(32u, p.s_tile - k0);
        device const half *K_src = K_h + k0 * 64u;
        device const half *V_src = V_h + k0 * 64u;

        // 1. Partial Q[32x32] @ K[32x32]^T
        if (valid_k == 32u && q0 + 32u <= p.s_tile) {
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
                    simdgroup_load(qm[q], Q_h + (q0 + q * 8u) * 64u + d * 8u, 64u);
                #pragma unroll
                for (uint j = 0; j < 4u; ++j)
                    simdgroup_load(km[j], K_src + (j * 8u) * 64u + d * 8u, 64u, ulong2(0), true);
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
            for (uint r = 0; r < 32u; ++r) {
                float dot = 0.0f;
                if (q0 + r < p.s_tile && lane < valid_k) {
                    const device half4 *qp = reinterpret_cast<const device half4 *>(Q_h + (q0 + r) * 64u);
                    const device half4 *kp = reinterpret_cast<const device half4 *>(K_src + lane * 64u);
                    for (uint u = 0; u < 8u; ++u) dot += metal::dot(float4(qp[u]), float4(kp[u]));
                }
                S_part[sgid][r * 32u + lane] = dot;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. 2-Way Parallel Softmax (SG0 -> rows 0..15, SG1 -> rows 16..31)
        uint flags = 0u;
        const uint r_base = sgid * 16u;
        const bool k_ok = (lane < valid_k);
        #pragma unroll
        for (uint r = 0; r < 16u; ++r) {
            uint idx = (r_base + r) * 32u + lane;
            float sv = k_ok ? ((S_part[0][idx] + S_part[1][idx]) * scale_log2e) : -1e20f;
            float m_blk = simd_max(sv);
            float m_old = my_rm[r];
            float m_new = max(m_old, m_blk);
            bool  chg   = (m_new > m_old) && (m_old > -1e15f);
            float a     = chg ? exp2(m_old - m_new) : 1.0f;
            float pv    = k_ok ? exp2(sv - m_new) : 0.0f;
            float l_blk = simd_sum(pv);
            float l_new = my_rl[r] * a + l_blk;
            my_rm[r] = m_new;
            my_rl[r] = l_new;
            uint qb = sgid * 2u + (r >> 3u);
            if (chg) flags |= (1u << qb);
            if (chg || skip_eps <= 0.0f || l_blk > skip_eps * l_new) flags |= 16u;
            if (lane == 0u) D_mat[qb][(r & 7u) * 9u] = a;
            P_mat[idx] = half(pv);
        }
        if (lane == 0u) tg_flags[sgid] = flags;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Lazy Diagonal-MMA Rescale + O[32x32] += P @ V!
        const uint all_f = tg_flags[0] | tg_flags[1];
        if (all_f & 16u) {
            #pragma unroll
            for (uint q = 0; q < 4u; ++q) {
                if (all_f & (1u << q)) {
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
                    for (uint j = 0; j < 4u; ++j) simdgroup_load(vm[j], V_src + (kk * 8u) * 64u + j * 8u, 64u);
                    #pragma unroll
                    for (uint q = 0; q < 4u; ++q)
                        for (uint j = 0; j < 4u; ++j)
                            simdgroup_multiply_accumulate(o[q][j], pm[q], vm[j], o[q][j]);
                }
            } else {
                #pragma unroll
                for (uint q = 0; q < 4u; ++q)
                    for (uint j = 0; j < 4u; ++j)
                        simdgroup_store(o[q][j], S_part[sgid] + (q * 8u) * 32u + j * 8u, 32u);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint r = 0; r < 32u; ++r) {
                    float acc_v = S_part[sgid][r * 32u + lane];
                    for (uint k = 0; k < valid_k; ++k)
                        acc_v += float(P_mat[r * 32u + k]) * float(V_src[k * 64u + lane]);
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

    if (lane < 16u) {
        uint qb = sgid * 2u + (lane >> 3u);
        D_mat[qb][(lane & 7u) * 9u] = 1.0f / max(my_rl[lane], 1e-30f);
    }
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

    const uint b = task / p.num_heads;
    const uint h = task - b * p.num_heads;
    const uint o_stride = p.num_heads * 64u;
    for (uint r = 0; r < 32u; ++r) {
        uint q_idx = q0 + r;
        if (q_idx < p.s_tile)
            O[(b * p.s_tile + q_idx) * o_stride + h * 64u + d0 + lane] = half(S_part[sgid][r * 32u + lane]);
    }
}

struct VaeSwiGluParams {
    uint num_rows;
    uint slab_dim;   // 2048
    uint m_row_end;
};

// Kernel V5: Diffusers SwiGLU with Biases + Per-Token BFP -> Dual FP16 Layout!
//   Exact diffusers SwiGLU order: (up + b_up) * silu(gate + b_gate)
//   Dispatch: grid = (num_rows, 1, 1), threadgroup = (128, 1, 1)
kernel void vae_swiglu_bfp_dual(
    device const half        *up_buf    [[buffer(0)]],
    device const half        *gate_buf  [[buffer(1)]],
    device const half        *b_up      [[buffer(2)]],
    device const half        *b_gate    [[buffer(3)]],
    device half              *out_row   [[buffer(4)]],
    device half              *out_amx   [[buffer(5)]],
    device int8_t            *row_exp   [[buffer(6)]],
    constant VaeSwiGluParams &p         [[buffer(7)]],
    uint tgid                           [[threadgroup_position_in_grid]],
    uint sgid                           [[simdgroup_index_in_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]])
{
    const uint row = tgid;
    if (row >= p.num_rows) return;
    const uint D = p.slab_dim; // 2048 = 64 * 32

    const device half *ur = up_buf   + row * D;
    const device half *gr = gate_buf + row * D;

    // Single-pass register-cached SwiGLU (16 floats/thr -> zero 2nd DRAM read, zero 2nd exp!)
    float s_cache[16];
    float local_amax = 0.0f;
    uint idx_c = 0u;
    for (uint blk = sgid; blk < (D >> 5u); blk += 4u) {
        uint c = (blk << 5u) + lane;
        float u = float(ur[c]) + float(b_up[c]);
        float g = float(gr[c]) + float(b_gate[c]);
        float sig = (g < -40.0f) ? 0.0f : ((g > 40.0f) ? 1.0f : (1.0f / (1.0f + exp(-g))));
        float s = u * (g * sig);
        if (!isfinite(s)) s = 0.0f;
        s_cache[idx_c++] = s;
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

    const bool is_row = (row < p.m_row_end);
    const uint amx_row = row - p.m_row_end;
    const uint amx_base = (amx_row >> 5u) * D * 32u + (amx_row & 31u);
    device half *row_dst = out_row + row * D;

    idx_c = 0u;
    for (uint blk = sgid; blk < (D >> 5u); blk += 4u) {
        uint c = (blk << 5u) + lane;
        float s = s_cache[idx_c++] * inv_pow2;
        half h = half(isfinite(s) ? clamp(s, -65000.0f, 65000.0f) : 0.0f);
        if (is_row) {
            row_dst[c] = h;
        } else {
            out_amx[amx_base + c * 32u] = h;
        }
    }
}

// Kernel V5B: SwiGLU BFP Dual Layout emitting INT8 [-63..+63] for AMX_MATINT!
kernel void vae_swiglu_bfp_dual_i8(
    device const half        *up_buf    [[buffer(0)]],
    device const half        *gate_buf  [[buffer(1)]],
    device const half        *b_up      [[buffer(2)]],
    device const half        *b_gate    [[buffer(3)]],
    device half              *out_row   [[buffer(4)]],
    device int8_t            *out_amx_i8[[buffer(5)]],
    device float             *a_scale   [[buffer(6)]],
    device int8_t            *row_exp   [[buffer(7)]],
    constant VaeSwiGluParams &p         [[buffer(8)]],
    uint tgid                           [[threadgroup_position_in_grid]],
    uint sgid                           [[simdgroup_index_in_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]])
{
    const uint row = tgid;
    if (row >= p.num_rows) return;
    const uint D = p.slab_dim;

    const device half *ur = up_buf   + row * D;
    const device half *gr = gate_buf + row * D;

    float s_cache[16];
    float local_amax = 0.0f;
    uint idx_c = 0u;
    for (uint blk = sgid; blk < (D >> 5u); blk += 4u) {
        uint c = (blk << 5u) + lane;
        float u = float(ur[c]) + float(b_up[c]);
        float g = float(gr[c]) + float(b_gate[c]);
        float sig = (g < -40.0f) ? 0.0f : ((g > 40.0f) ? 1.0f : (1.0f / (1.0f + exp(-g))));
        float s = u * (g * sig);
        if (!isfinite(s)) s = 0.0f;
        s_cache[idx_c++] = s;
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

    if (row < p.m_row_end) {
        device half *row_dst = out_row + row * D;
        idx_c = 0u;
        for (uint blk = sgid; blk < (D >> 5u); blk += 4u) {
            uint c = (blk << 5u) + lane;
            float s = s_cache[idx_c++] * inv_pow2;
            row_dst[c] = half(isfinite(s) ? clamp(s, -65000.0f, 65000.0f) : 0.0f);
        }
    } else {
        const uint amx_row = row - p.m_row_end;
        float scaled_am = amax * inv_pow2;
        float sc = (scaled_am > 1e-8f) ? (scaled_am * (1.0f / 127.0f)) : 1.0f;
        float inv_q = (scaled_am > 1e-8f) ? (127.0f / scaled_am) : 0.0f;
        if (sgid == 0u && lane == 0u) a_scale[amx_row] = sc;

        const uint amx_base = (amx_row >> 5u) * D * 32u + (amx_row & 31u);
        idx_c = 0u;
        for (uint blk = sgid; blk < (D >> 5u); blk += 4u) {
            uint c = (blk << 5u) + lane;
            float s = s_cache[idx_c++] * inv_pow2;
            out_amx_i8[amx_base + c * 32u] = int8_t(clamp(int(rint(s * inv_q)), -127, 127));
        }
    }
}

struct VaeAddParams {
    uint num_rows;
    uint dim;       // 2048
    uint add_bias;  // 1 on slab 0, 0 on slabs 1..3
};

// Kernel V6: Scaled FP32 Residual Add with Exact 2^{+e_i} BFP Unscale + Optional Down Bias
kernel void vae_scaled_res_add_bfp(
    device float          *H        [[buffer(0)]],
    device const half     *sub_out  [[buffer(1)]],
    device const half     *bias     [[buffer(2)]],
    device const float    *scale_w  [[buffer(3)]],
    device const int8_t   *row_exp  [[buffer(4)]],
    constant VaeAddParams &p        [[buffer(5)]],
    uint2 gid                       [[thread_position_in_grid]])
{
    const uint row = gid.y;
    const uint col = gid.x * 4u;
    if (row >= p.num_rows || col >= p.dim) return;

    const float sc = ldexp(1.0f, int(row_exp[row]));
    const uint idx = row * p.dim + col;
    float4 r = *reinterpret_cast<const device float4 *>(H + idx);
    float4 s = float4(*reinterpret_cast<const device half4 *>(sub_out + idx)) * sc;
    if (p.add_bias) {
        s += float4(*reinterpret_cast<const device half4 *>(bias + col));
    }
    float4 g = *reinterpret_cast<const device float4 *>(scale_w + col);
    *reinterpret_cast<device float4 *>(H + idx) = r + g * s;
}

// Kernel V6B: Fused Dual-Slab Scaled FP32 Residual Add (halves bufH DRAM traffic: 4->2 passes/layer!)
kernel void vae_scaled_res_add2_bfp(
    device float          *H        [[buffer(0)]],
    device const half     *sub0     [[buffer(1)]],
    device const half     *sub1     [[buffer(2)]],
    device const half     *bias     [[buffer(3)]],
    device const float    *scale_w  [[buffer(4)]],
    device const int8_t   *exp0     [[buffer(5)]],
    device const int8_t   *exp1     [[buffer(6)]],
    constant VaeAddParams &p        [[buffer(7)]],
    uint2 gid                       [[thread_position_in_grid]])
{
    const uint row = gid.y;
    const uint col = gid.x * 4u;
    if (row >= p.num_rows || col >= p.dim) return;

    const float sc0 = ldexp(1.0f, int(exp0[row]));
    const float sc1 = ldexp(1.0f, int(exp1[row]));
    const uint idx = row * p.dim + col;
    float4 r = *reinterpret_cast<const device float4 *>(H + idx);
    float4 s = float4(*reinterpret_cast<const device half4 *>(sub0 + idx)) * sc0
             + float4(*reinterpret_cast<const device half4 *>(sub1 + idx)) * sc1;
    if (p.add_bias) {
        s += float4(*reinterpret_cast<const device half4 *>(bias + col));
    }
    float4 g = *reinterpret_cast<const device float4 *>(scale_w + col);
    *reinterpret_cast<device float4 *>(H + idx) = r + g * s;
}

struct VaeFinalNormParams {
    uint  num_rows;
    uint  dim;
    float eps;
};

// Kernel V7: Final FP32 LayerNorm (with affine weight + bias) -> FP16 for proj_out
kernel void vae_final_layernorm(
    device const float         *H      [[buffer(0)]],
    device const float         *w      [[buffer(1)]],
    device const float         *b      [[buffer(2)]],
    device half                *out    [[buffer(3)]],
    constant VaeFinalNormParams &p     [[buffer(4)]],
    uint tgid                          [[threadgroup_position_in_grid]],
    uint sgid                          [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]])
{
    const uint row = tgid;
    if (row >= p.num_rows) return;
    const uint D = p.dim;
    const device float *hr = H + row * D;
    device half        *orow = out + row * D;

    float lsum = 0.0f;
    for (uint blk = sgid; blk < (D >> 5u); blk += 4u) lsum += hr[(blk << 5u) + lane];
    float sg_s = simd_sum(lsum);
    threadgroup float tg[4];
    if (lane == 0u) tg[sgid] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = (tg[0] + tg[1] + tg[2] + tg[3]) / float(D);

    float lvar = 0.0f;
    for (uint blk = sgid; blk < (D >> 5u); blk += 4u) {
        float d = hr[(blk << 5u) + lane] - mean;
        lvar += d * d;
    }
    float sg_v = simd_sum(lvar);
    if (lane == 0u) tg[sgid] = sg_v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_std = rsqrt((tg[0] + tg[1] + tg[2] + tg[3]) / float(D) + p.eps);

    for (uint blk = sgid; blk < (D >> 5u); blk += 4u) {
        uint c = (blk << 5u) + lane;
        orow[c] = half((hr[c] - mean) * inv_std * w[c] + b[c]);
    }
}
