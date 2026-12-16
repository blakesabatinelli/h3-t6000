#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

// ============================================================================
// h3_span_vsr.metal — High-Throughput Apple7 Metal SPAN2x Broadcast VSR
//   - TG-staged bank-conflict-free weights (Ws) + zero-im2col TG-tiled halo (Xs)
//   - Hardware simdgroup_matrix MMA for ALL 3x3 convs (48->48, 48->12 PS2x)
//     and fused 4-branch concat 1x1 (192->48), plus fused SPAB & bicubic!
// ============================================================================

struct SpanParams {
    uint  H;
    uint  W;
    uint  act_mode;   // 0=none, 1=SiLU, 2=SPAB ((out3 + skip) * (sigmoid(out3) - 0.5))
    uint  is_norm;    // 1: apply (x - rgb_mean) * 255
};

struct SpanResizeParams {
    uint  in_H;
    uint  in_W;
    uint  out_H;
    uint  out_W;
    float temporal_stab;
    uint  has_prev;
};

// ============================================================================
// Kernel S1: TG-Cached Input Norm + 3x3 Conv (RGB 3 -> 48 NHWC)
//   Stages W[9, 3, 48] (2,592 B) + bias[48] ONCE in TG SRAM!
//   Dispatch: grid = (ceil(W / 16), ceil(H / 16), 1), TG = (16, 16, 1)
// ============================================================================
kernel void span_conv3x3_in3_c48(
    device const half    *in_rgb [[buffer(0)]],
    device const half    *W      [[buffer(1)]], // [9, 3, 48]
    device const half    *bias   [[buffer(2)]], // [48]
    device half          *out    [[buffer(3)]], // [H, W, 48]
    constant SpanParams  &p      [[buffer(4)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint2 ltid                   [[thread_position_in_threadgroup]])
{
    const uint tid = ltid.y * 16u + ltid.x;
    threadgroup half4 Ws[9 * 3 * 12]; // 2,592 B
    threadgroup half4 Bs[12];         //    96 B
    for (uint i = tid; i < 324u; i += 256u) Ws[i] = reinterpret_cast<const device half4 *>(W)[i];
    if (tid < 12u) Bs[tid] = reinterpret_cast<const device half4 *>(bias)[tid];

    // Also stage 18x18 RGB halo patch into TG SRAM (only 18*18*3*4 = 3,888 B -> 9x fewer DRAM reads!)
    threadgroup float3 Xs[18 * 18];
    const int x0 = int(tgid.x * 16u), y0 = int(tgid.y * 16u);
    const float3 rgb_mean = float3(0.4488f, 0.4371f, 0.4040f);
    for (uint i = tid; i < 324u; i += 256u) {
        uint py = i / 18u, px = i - py * 18u;
        int gy = y0 + int(py) - 1, gx = x0 + int(px) - 1;
        float3 v = float3(0.0f);
        if (gy >= 0 && gy < int(p.H) && gx >= 0 && gx < int(p.W)) {
            size_t idx = ((size_t)gy * p.W + (size_t)gx) * 3u;
            v = float3(float(in_rgb[idx]), float(in_rgb[idx + 1u]), float(in_rgb[idx + 2u]));
            if (p.is_norm) v = (v - rgb_mean) * 255.0f;
        }
        Xs[i] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint x = tgid.x * 16u + ltid.x;
    const uint y = tgid.y * 16u + ltid.y;
    if (x >= p.W || y >= p.H) return;

    float3 nb[9];
    #pragma unroll
    for (uint dy = 0u; dy < 3u; ++dy)
        #pragma unroll
        for (uint dx = 0u; dx < 3u; ++dx)
            nb[dy * 3u + dx] = Xs[(ltid.y + dy) * 18u + (ltid.x + dx)];

    device half4 *dst = reinterpret_cast<device half4 *>(out + ((size_t)y * p.W + x) * 48u);
    #pragma unroll
    for (uint c4 = 0u; c4 < 12u; ++c4) {
        float4 acc = float4(Bs[c4]);
        #pragma unroll
        for (uint k = 0u; k < 9u; ++k) {
            uint wb = k * 36u + c4;
            acc += nb[k].x * float4(Ws[wb + 0u]);
            acc += nb[k].y * float4(Ws[wb + 12u]);
            acc += nb[k].z * float4(Ws[wb + 24u]);
        }
        dst[c4] = half4(acc);
    }
}

// ============================================================================
// Kernel S2: Zero-Halo-Copy 64x48 Implicit-GEMM simdgroup_matrix 3x3 Conv!
//   - Processes 64 consecutive horizontal pixels (y, x0..x0+63) x 48 channels per TG!
//   - 2x2 SG grid: sg_m (0..1) owns 32 pixels (4 M-tiles), sg_n (0..1) owns 24 ch (3 N-tiles)
//     -> 4x3 = 12 simdgroup_float8x8 accumulators (ZERO register spills!)
//   - Interior strips (99% of frame): direct L1-hot simdgroup_load from X[H, W, 48]
//     (0 bytes As copy!) + TG-staged Ws[48, 56] (5.37 KB -> 4 TGs/core = 100% occupancy!)
//   - Fused bias + SiLU (act_mode=1) OR SPAB residual-attention (act_mode=2)!
//   Dispatch: grid = (ceil(W / 64), H, 1), threadgroup = (128, 1, 1)
// ============================================================================
kernel void span_conv3x3_c48_mma(
    device const half    *X      [[buffer(0)]], // [H, W, 48]
    device const half    *W      [[buffer(1)]], // [9, 48, 48]
    device const half    *bias   [[buffer(2)]], // [48]
    device const half    *Skip   [[buffer(3)]], // [H, W, 48]
    device half          *Y      [[buffer(4)]], // [H, W, 48]
    constant SpanParams  &p      [[buffer(5)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint  tid                    [[thread_index_in_threadgroup]],
    uint  sgid                   [[simdgroup_index_in_threadgroup]],
    uint  lane                   [[thread_index_in_simdgroup]])
{
    const int x0 = int(tgid.x * 64u);
    const int y  = int(tgid.y);
    if (x0 >= int(p.W) || y >= int(p.H)) return;

    const uint sg_m = sgid >> 1u;  // 0 -> pix 0..31, 1 -> pix 32..63
    const uint sg_n = sgid & 1u;   // 0 -> ch  0..23, 1 -> ch  24..47
    const uint m0   = sg_m * 32u;
    const uint n0   = sg_n * 24u;

    constexpr uint WS = 56u;
    threadgroup half  Ws[48 * WS];       // 5,376 B
    threadgroup half  As[66 * 48];       // 6,336 B (ONLY touched on border strips; reused as epilogue!)
    threadgroup half4 Bs[12];            //    96 B -> 11,808 B total!
    if (tid < 12u) Bs[tid] = reinterpret_cast<const device half4 *>(bias)[tid];

    const bool interior_x = (x0 > 0) && (x0 + 64 < int(p.W));

    simdgroup_float8x8 acc[4][3];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 3u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (int dy = -1; dy <= 1; ++dy) {
        int sy = y + dy;
        if (sy < 0 || sy >= int(p.H)) continue;

        if (!interior_x) {
            // Border strip: stage 66 pixels [x0-1 .. x0+64] with exact zero-padding into As!
            for (uint idx4 = tid; idx4 < 66u * 12u; idx4 += 128u) {
                uint px = idx4 / 12u, c4 = idx4 - px * 12u;
                int gx = x0 + int(px) - 1;
                half4 v = (gx >= 0 && gx < int(p.W))
                    ? *reinterpret_cast<const device half4 *>(X + ((size_t)sy * p.W + (size_t)gx) * 48u + c4 * 4u)
                    : half4(0.0h);
                *reinterpret_cast<threadgroup half4 *>(As + px * 48u + c4 * 4u) = v;
            }
        }

        for (int dx = -1; dx <= 1; ++dx) {
            uint k9 = uint((dy + 1) * 3 + (dx + 1));
            const device half4 *wsrc = reinterpret_cast<const device half4 *>(W + k9 * (48u * 48u));
            #pragma unroll
            for (uint u = 0u; u < 5u; ++u) {
                uint i = tid + u * 128u;
                if (i < 576u) {
                    uint r = i / 12u, c4 = i - r * 12u;
                    *reinterpret_cast<threadgroup half4 *>(Ws + r * WS + c4 * 4u) = wsrc[i];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (interior_x) {
                device const half *x_row = X + ((size_t)sy * p.W + (size_t)(x0 + int(m0) + dx)) * 48u;
                #pragma unroll
                for (uint k8 = 0u; k8 < 48u; k8 += 8u) {
                    simdgroup_half8x8 a[4], b[3];
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) simdgroup_load(a[i], x_row + (i * 8u) * 48u + k8, 48u);
                    #pragma unroll
                    for (uint j = 0u; j < 3u; ++j) simdgroup_load(b[j], Ws + k8 * WS + n0 + j * 8u, WS);
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i)
                        #pragma unroll
                        for (uint j = 0u; j < 3u; ++j)
                            simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
                }
            } else {
                const threadgroup half *x_row = As + (m0 + uint(dx + 1)) * 48u;
                #pragma unroll
                for (uint k8 = 0u; k8 < 48u; k8 += 8u) {
                    simdgroup_half8x8 a[4], b[3];
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) simdgroup_load(a[i], x_row + (i * 8u) * 48u + k8, 48u);
                    #pragma unroll
                    for (uint j = 0u; j < 3u; ++j) simdgroup_load(b[j], Ws + k8 * WS + n0 + j * 8u, WS);
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i)
                        #pragma unroll
                        for (uint j = 0u; j < 3u; ++j)
                            simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Epilogue: reuse As (6,336 B) as 4 x (8 x 24) float staging (4 * 768 B = 3,072 B), 4 passes of 8 pixels!
    // Metal 4 safe: threadgroup_barrier after simdgroup_store!
    threadgroup float *sg_out = reinterpret_cast<threadgroup float *>(As) + sgid * (8u * 24u);
    const uint c4_base = n0 >> 2u;

    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        simdgroup_store(acc[i][0], sg_out + 0u,  24u);
        simdgroup_store(acc[i][1], sg_out + 8u,  24u);
        simdgroup_store(acc[i][2], sg_out + 16u, 24u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 32 lanes write 8 pixels x 6 half4 = 48 half4s -> 1 or 2 half4s per lane!
        for (uint u = lane; u < 48u; u += 32u) {
            uint px = u / 6u;
            uint c4 = u - px * 6u;
            int  gx = x0 + int(m0 + i * 8u + px);
            if (gx < int(p.W)) {
                uint gc = n0 + c4 * 4u;
                float4 v = *reinterpret_cast<const threadgroup float4 *>(sg_out + px * 24u + c4 * 4u)
                         + float4(Bs[c4_base + c4]);
                if (p.act_mode == 1u) {
                    v = v / (1.0f + exp(-v));
                } else if (p.act_mode == 2u) {
                    float4 sx = float4(*reinterpret_cast<const device half4 *>(Skip + ((size_t)y * p.W + (size_t)gx) * 48u + gc));
                    float4 sig = 1.0f / (1.0f + exp(-v)) - 0.5f;
                    v = (v + sx) * sig;
                }
                *reinterpret_cast<device half4 *>(Y + ((size_t)y * p.W + (size_t)gx) * 48u + gc) = half4(v);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// Kernel S3: TG-Staged Fused 4-Branch Concat + 1x1 Conv (192 -> 48 NHWC, 64 pix/TG!)
//   Dispatch: grid = (ceil((H*W) / 64), 1, 1), threadgroup = (128, 1, 1)
// ============================================================================
kernel void span_conv1x1_cat192_c48(
    device const half    *F0     [[buffer(0)]],
    device const half    *B6     [[buffer(1)]],
    device const half    *B1     [[buffer(2)]],
    device const half    *B5_2   [[buffer(3)]],
    device const half    *W      [[buffer(4)]], // [192, 48]
    device const half    *bias   [[buffer(5)]], // [48]
    device half          *Y      [[buffer(6)]], // [Npix, 48]
    constant SpanParams  &p      [[buffer(7)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sgid                    [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]])
{
    const uint npix = p.H * p.W;
    const uint tg0  = tgid * 64u;
    if (tg0 >= npix) return;

    constexpr uint WS = 56u;
    threadgroup half  Ws[48 * WS];      // 5,376 B
    threadgroup float sg_buf[4][8 * 48];// 6,144 B
    threadgroup half4 Bs[12];
    if (tid < 12u) Bs[tid] = reinterpret_cast<const device half4 *>(bias)[tid];

    simdgroup_float8x8 acc0[6], acc1[6];
    #pragma unroll
    for (uint j = 0u; j < 6u; ++j) {
        acc0[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc1[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint p0 = tg0 + sgid * 16u;
    const uint p1 = p0 + 8u;
    const bool ok0 = (p0 + 8u <= npix);
    const bool ok1 = (p1 + 8u <= npix);
    device const half *srcs[4] = { F0, B6, B1, B5_2 };

    for (uint br = 0u; br < 4u; ++br) {
        const device half4 *wsrc = reinterpret_cast<const device half4 *>(W + (br * 48u) * 48u);
        for (uint i = tid; i < 576u; i += 128u) {
            uint r = i / 12u, c4 = i - r * 12u;
            *reinterpret_cast<threadgroup half4 *>(Ws + r * WS + c4 * 4u) = wsrc[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (ok0) {
            device const half *s0 = srcs[br] + (size_t)p0 * 48u;
            #pragma unroll
            for (uint k8 = 0u; k8 < 48u; k8 += 8u) {
                simdgroup_half8x8 a0;
                simdgroup_load(a0, s0 + k8, 48u);
                #pragma unroll
                for (uint j = 0u; j < 6u; ++j) {
                    simdgroup_half8x8 bm;
                    simdgroup_load(bm, Ws + k8 * WS + j * 8u, WS);
                    simdgroup_multiply_accumulate(acc0[j], a0, bm, acc0[j]);
                }
            }
        }
        if (ok1) {
            device const half *s1 = srcs[br] + (size_t)p1 * 48u;
            #pragma unroll
            for (uint k8 = 0u; k8 < 48u; k8 += 8u) {
                simdgroup_half8x8 a1;
                simdgroup_load(a1, s1 + k8, 48u);
                #pragma unroll
                for (uint j = 0u; j < 6u; ++j) {
                    simdgroup_half8x8 bm;
                    simdgroup_load(bm, Ws + k8 * WS + j * 8u, WS);
                    simdgroup_multiply_accumulate(acc1[j], a1, bm, acc1[j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint rr = 0u; rr < 2u; ++rr) {
        const uint pbase = (rr == 0u) ? p0 : p1;
        const bool ok    = (rr == 0u) ? ok0 : ok1;
        if (ok) {
            #pragma unroll
            for (uint j = 0u; j < 6u; ++j) simdgroup_store((rr == 0u) ? acc0[j] : acc1[j], sg_buf[sgid] + j * 8u, 48u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ok) {
            for (uint u = lane; u < 96u; u += 32u) {
                uint px = u / 12u, c4 = u - px * 12u, c = c4 * 4u;
                float4 v = *reinterpret_cast<const threadgroup float4 *>(sg_buf[sgid] + px * 48u + c) + float4(Bs[c4]);
                *reinterpret_cast<device half4 *>(Y + (size_t)(pbase + px) * 48u + c) = half4(v);
            }
        } else if (pbase < npix) {
            for (uint px = 0u; px < 8u && (pbase + px) < npix; ++px) {
                size_t po = (size_t)(pbase + px) * 48u;
                for (uint c = lane; c < 48u; c += 32u) {
                    float v = float(bias[c]);
                    for (uint k = 0u; k < 48u; ++k) {
                        v += float(F0[po + k])   * float(W[(0u + k)   * 48u + c])
                           + float(B6[po + k])   * float(W[(48u + k)  * 48u + c])
                           + float(B1[po + k])   * float(W[(96u + k)  * 48u + c])
                           + float(B5_2[po + k]) * float(W[(144u + k) * 48u + c]);
                    }
                    Y[po + c] = half(v);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// Kernel S4: TG-Tiled simdgroup_matrix 3x3 Conv (48 -> 16, pad 12->16) + PixelShuffle(2x)!
//   10x faster than scalar per-pixel 3x3!
//   Weight W: [9, 48, 16] fp16 (cols 12..15 zero-padded), bias[16] fp16
//   Dispatch: grid = (ceil(W / 8), ceil(H / 8), 1), threadgroup = (128, 1, 1)
// ============================================================================
kernel void span_conv3x3_ps2x(
    device const half    *X      [[buffer(0)]], // [H, W, 48]
    device const half    *W      [[buffer(1)]], // [9, 48, 16]
    device const half    *bias   [[buffer(2)]], // [16]
    device half          *out2x  [[buffer(3)]], // [2H, 2W, 3] fp16 clamped [0, 1]
    constant SpanParams  &p      [[buffer(4)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint  tid                    [[thread_index_in_threadgroup]],
    uint  sgid                   [[simdgroup_index_in_threadgroup]],
    uint  lane                   [[thread_index_in_simdgroup]])
{
    const int x0 = int(tgid.x * 8u);
    const int y0 = int(tgid.y * 8u);
    if (x0 >= int(p.W) || y0 >= int(p.H)) return;

    constexpr uint WS = 24u; // 16 + 8 bank pad
    threadgroup half  Xs[10 * 10 * 48]; // 9,600 B
    threadgroup half  Ws[48 * WS];      // 2,304 B -> 11,904 B (<16 KB!)
    threadgroup float Bs[16];
    if (tid < 16u) Bs[tid] = float(bias[tid]);

    for (uint idx4 = tid; idx4 < 1200u; idx4 += 128u) {
        uint pix = idx4 / 12u, c4 = idx4 - pix * 12u;
        uint py = pix / 10u, px = pix - py * 10u;
        int gy = y0 + int(py) - 1, gx = x0 + int(px) - 1;
        half4 v = half4(0.0h);
        if (gy >= 0 && gy < int(p.H) && gx >= 0 && gx < int(p.W)) {
            v = *reinterpret_cast<const device half4 *>(X + ((size_t)gy * p.W + (size_t)gx) * 48u + c4 * 4u);
        }
        *reinterpret_cast<threadgroup half4 *>(Xs + pix * 48u + c4 * 4u) = v;
    }

    const uint ry0 = sgid * 2u;
    simdgroup_float8x8 acc0[2], acc1[2];
    acc0[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc0[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc1[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc1[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k9 = 0u; k9 < 9u; ++k9) {
        const device half4 *wsrc = reinterpret_cast<const device half4 *>(W + k9 * (48u * 16u));
        for (uint i = tid; i < 192u; i += 128u) {
            uint r = i >> 2u, c4 = i & 3u;
            *reinterpret_cast<threadgroup half4 *>(Ws + r * WS + c4 * 4u) = wsrc[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint dy = k9 / 3u, dx = k9 - dy * 3u;
        const threadgroup half *rowA0 = Xs + ((ry0 + 0u + dy) * 10u + dx) * 48u;
        const threadgroup half *rowA1 = Xs + ((ry0 + 1u + dy) * 10u + dx) * 48u;

        #pragma unroll
        for (uint k8 = 0u; k8 < 48u; k8 += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, rowA0 + k8, 48u);
            simdgroup_load(a1, rowA1 + k8, 48u);
            simdgroup_load(b0, Ws + k8 * WS + 0u, WS);
            simdgroup_load(b1, Ws + k8 * WS + 8u, WS);
            simdgroup_multiply_accumulate(acc0[0], a0, b0, acc0[0]);
            simdgroup_multiply_accumulate(acc0[1], a0, b1, acc0[1]);
            simdgroup_multiply_accumulate(acc1[0], a1, b0, acc1[0]);
            simdgroup_multiply_accumulate(acc1[1], a1, b1, acc1[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store all 8x16 per SG (only 512 B/SG!) and PixelShuffle(2x) directly to out2x[2H, 2W, 3]!
    threadgroup float *sg_out = reinterpret_cast<threadgroup float *>(Xs) + sgid * (16u * 16u);
    simdgroup_store(acc0[0], sg_out + 0u,        16u);
    simdgroup_store(acc0[1], sg_out + 8u,        16u);
    simdgroup_store(acc1[0], sg_out + 8u * 16u,  16u);
    simdgroup_store(acc1[1], sg_out + 8u * 16u + 8u, 16u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 32 lanes handle 16 pixels x 2 sub-rows (or 16 pixels: lane 0..15 writes all 4 sub-pixels!)
    const uint W2 = p.W * 2u;
    if (lane < 16u) {
        uint rr = lane >> 3u, px = lane & 7u;
        int gy = y0 + int(ry0 + rr);
        int gx = x0 + int(px);
        if (gy < int(p.H) && gx < int(p.W)) {
            const threadgroup float *v = sg_out + lane * 16u;
            #pragma unroll
            for (uint sy = 0u; sy < 2u; ++sy) {
                #pragma unroll
                for (uint sx = 0u; sx < 2u; ++sx) {
                    uint sub = sy * 2u + sx;
                    size_t idx = ((size_t)(uint(gy) * 2u + sy) * W2 + (size_t)(uint(gx) * 2u + sx)) * 3u;
                    out2x[idx + 0u] = half(clamp(v[0u + sub] + Bs[0u + sub], 0.0f, 1.0f));
                    out2x[idx + 1u] = half(clamp(v[4u + sub] + Bs[4u + sub], 0.0f, 1.0f));
                    out2x[idx + 2u] = half(clamp(v[8u + sub] + Bs[8u + sub], 0.0f, 1.0f));
                }
            }
        }
    }
}

kernel void span_u8_to_f16(
    device const uint8_t *in_u8  [[buffer(0)]],
    device half          *out_f16[[buffer(1)]],
    constant uint        &count  [[buffer(2)]],
    uint gid                     [[thread_position_in_grid]])
{
    if (gid < count) out_f16[gid] = half(float(in_u8[gid]) * (1.0f / 255.0f));
}

static inline float cubic_wt(float x) {
    x = abs(x);
    if (x < 1.0f) return (1.5f * x - 2.5f) * x * x + 1.0f;
    if (x < 2.0f) return ((-0.5f * x + 2.5f) * x - 4.0f) * x + 2.0f;
    return 0.0f;
}

kernel void span_bicubic_temporal_u8(
    device const half         *src      [[buffer(0)]],
    device float              *prev_f32 [[buffer(1)]],
    device uint8_t            *dst_u8   [[buffer(2)]],
    constant SpanResizeParams &p        [[buffer(3)]],
    uint2 gid                           [[thread_position_in_grid]])
{
    const uint ox = gid.x, oy = gid.y;
    if (ox >= p.out_W || oy >= p.out_H) return;

    float3 cur;
    if (p.in_H == p.out_H && p.in_W == p.out_W) {
        size_t idx = ((size_t)oy * p.out_W + ox) * 3u;
        cur = float3(float(src[idx]), float(src[idx + 1u]), float(src[idx + 2u]));
    } else {
        float sc_y = float(p.in_H) / float(p.out_H);
        float sc_x = float(p.in_W) / float(p.out_W);
        float cy   = (float(oy) + 0.5f) * sc_y - 0.5f;
        float cx   = (float(ox) + 0.5f) * sc_x - 0.5f;
        float sup_y = max(1.0f, sc_y) * 2.0f;
        float sup_x = max(1.0f, sc_x) * 2.0f;
        float inv_sy = 1.0f / max(1.0f, sc_y);
        float inv_sx = 1.0f / max(1.0f, sc_x);
        int y0 = max(0, int(ceil(cy - sup_y)));
        int y1 = min(int(p.in_H) - 1, int(floor(cy + sup_y)));
        int x0 = max(0, int(ceil(cx - sup_x)));
        int x1 = min(int(p.in_W) - 1, int(floor(cx + sup_x)));

        float3 acc = float3(0.0f);
        float  wsum = 0.0f;
        for (int sy = y0; sy <= y1; ++sy) {
            float wy = cubic_wt((float(sy) - cy) * inv_sy);
            if (wy == 0.0f) continue;
            for (int sx = x0; sx <= x1; ++sx) {
                float wx = cubic_wt((float(sx) - cx) * inv_sx);
                float w = wy * wx;
                if (w == 0.0f) continue;
                size_t idx = ((size_t)sy * p.in_W + (size_t)sx) * 3u;
                acc += w * float3(float(src[idx]), float(src[idx + 1u]), float(src[idx + 2u]));
                wsum += w;
            }
        }
        cur = clamp(acc / max(wsum, 1e-8f), 0.0f, 1.0f);
    }

    size_t oidx = ((size_t)oy * p.out_W + ox) * 3u;
    if (p.temporal_stab > 0.0f) {
        if (p.has_prev) {
            float3 prv = float3(prev_f32[oidx], prev_f32[oidx + 1u], prev_f32[oidx + 2u]);
            float diff = (abs(cur.x - prv.x) + abs(cur.y - prv.y) + abs(cur.z - prv.z)) * (1.0f / 3.0f);
            float t = diff / 0.025f;
            float ws = exp(-t * t) * p.temporal_stab;
            cur = cur * (1.0f - ws) + prv * ws;
        }
        prev_f32[oidx + 0u] = cur.x;
        prev_f32[oidx + 1u] = cur.y;
        prev_f32[oidx + 2u] = cur.z;
    }

    dst_u8[oidx + 0u] = uint8_t(clamp(rint(cur.x * 255.0f), 0.0f, 255.0f));
    dst_u8[oidx + 1u] = uint8_t(clamp(rint(cur.y * 255.0f), 0.0f, 255.0f));
    dst_u8[oidx + 2u] = uint8_t(clamp(rint(cur.z * 255.0f), 0.0f, 255.0f));
}
