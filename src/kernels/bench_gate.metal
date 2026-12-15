#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

struct GemmDims {
    uint M;
    uint N;
    uint K;
    uint ldC;        // Output row stride (equals N for contiguous, or full N_total for SLC slab writes)
    uint accumulate; // 0: C = A @ B, 1: C += A @ B (for Column-Slab SwiGLU down_proj reduction!)
};

// ============================================================================
// Kernel 1A: Apple7 32x32 GEMM (1 simdgroup = 32 threads, 4 KB TG)
// ============================================================================
kernel void gemm_f16_acc32_32x32(
    device const half *A [[buffer(0)]],
    device const half *B [[buffer(1)]],
    device half       *C [[buffer(2)]],
    constant GemmDims &d [[buffer(3)]],
    uint2 tgid           [[threadgroup_position_in_grid]],
    uint  lane           [[thread_index_in_simdgroup]])
{
    const uint row0 = tgid.y * 32u;
    const uint col0 = tgid.x * 32u;
    if (row0 >= d.M || col0 >= d.N) return;

    simdgroup_float8x8 acc[4][4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i)
        for (uint j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint K = d.K;
    const uint N = d.N;

    for (uint k = 0; k < K; k += 16u) {
        simdgroup_half8x8 a0[4], b0[4];
        #pragma unroll
        for (uint i = 0; i < 4; ++i) simdgroup_load(a0[i], A + (row0 + i * 8u) * K + k, K);
        #pragma unroll
        for (uint j = 0; j < 4; ++j) simdgroup_load(b0[j], B + k * N + (col0 + j * 8u), N);
        #pragma unroll
        for (uint i = 0; i < 4; ++i)
            for (uint j = 0; j < 4; ++j)
                simdgroup_multiply_accumulate(acc[i][j], a0[i], b0[j], acc[i][j]);

        const uint k1 = k + 8u;
        simdgroup_half8x8 a1[4], b1[4];
        #pragma unroll
        for (uint i = 0; i < 4; ++i) simdgroup_load(a1[i], A + (row0 + i * 8u) * K + k1, K);
        #pragma unroll
        for (uint j = 0; j < 4; ++j) simdgroup_load(b1[j], B + k1 * N + (col0 + j * 8u), N);
        #pragma unroll
        for (uint i = 0; i < 4; ++i)
            for (uint j = 0; j < 4; ++j)
                simdgroup_multiply_accumulate(acc[i][j], a1[i], b1[j], acc[i][j]);
    }

    threadgroup float out_tile[32 * 32];
    #pragma unroll
    for (uint i = 0; i < 4; ++i)
        for (uint j = 0; j < 4; ++j)
            simdgroup_store(acc[i][j], out_tile + (i * 8u) * 32u + (j * 8u), 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint ldC = (d.ldC > 0u) ? d.ldC : N;
    device half *c_row = C + (row0 + lane) * ldC + col0;
    const threadgroup float *s_row = out_tile + lane * 32u;
    #pragma unroll
    for (uint j = 0; j < 32u; j += 4u) {
        float4 v = *reinterpret_cast<const threadgroup float4 *>(s_row + j);
        *reinterpret_cast<device half4 *>(c_row + j) = half4(v);
    }
}

// ============================================================================
// Kernel 1B: SLC-Swizzled 64x64 Staged GEMM (4 simdgroups = 128 threads, 8 KB TG)
//   - N-grouped L2/SLC swizzle (8-column N-stripes) keeps B hot in 24 MB SLC!
//   - Padded TG strides (+8 halfs) eliminate 32-bank conflicts during simdgroup_load!
//   - Zero extra scratch allocation for output (reuses As+Bs)!
// ============================================================================
kernel void gemm_f16_acc32_64x64_staged(
    device const half *A [[buffer(0)]],
    device const half *B [[buffer(1)]],
    device half       *C [[buffer(2)]],
    constant GemmDims &d [[buffer(3)]],
    uint2 tgid           [[threadgroup_position_in_grid]],
    uint2 ntg            [[threadgroups_per_grid]],
    uint  tid            [[thread_index_in_threadgroup]],
    uint  sgid           [[simdgroup_index_in_threadgroup]],
    uint  lane           [[thread_index_in_simdgroup]])
{
    // Swizzle threadgroups into 8-wide N-stripes so consecutive TGs share B tiles in SLC
    const uint linear = tgid.y * ntg.x + tgid.x;
    const uint group_w = 8u;
    const uint group_size = ntg.y * group_w;
    const uint group_id = linear / group_size;
    const uint first_nx = group_id * group_w;
    const uint width = min(group_w, ntg.x - first_nx);
    const uint in_group = linear % group_size;
    const uint tx = first_nx + (in_group % width);
    const uint ty = in_group / width;

    const uint row0 = ty * 64u;
    const uint col0 = tx * 64u;
    if (row0 >= d.M || col0 >= d.N) return;

    const uint sg_row = (sgid >> 1u) * 32u;
    const uint sg_col = (sgid & 1u) * 32u;

    simdgroup_float8x8 acc[4][4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i)
        for (uint j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    // Padded strides (+8 halfs = 16 B) prevent bank conflicts on simdgroup_load
    constexpr uint AS_STRIDE = 40u; // 32 + 8
    constexpr uint BS_STRIDE = 72u; // 64 + 8
    threadgroup half As[64 * AS_STRIDE]; // 5,120 B
    threadgroup half Bs[32 * BS_STRIDE]; // 4,608 B  (total 9.5 KB)

    const uint K = d.K;
    const uint N = d.N;

    for (uint k = 0; k < K; k += 32u) {
        // 128 threads load 64x32 A (2 threads/row, 4x half4 = 16 halfs each)
        {
            uint a_r = tid >> 1u;
            uint a_c = (tid & 1u) * 16u;
            const device half4 *src = reinterpret_cast<const device half4 *>(A + (row0 + a_r) * K + k + a_c);
            threadgroup half4  *dst = reinterpret_cast<threadgroup half4 *>(As + a_r * AS_STRIDE + a_c);
            dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; dst[3] = src[3];
        }
        // 128 threads load 32x64 B (4 threads/row, 4x half4 = 16 halfs each)
        {
            uint b_r = tid >> 2u;
            uint b_c = (tid & 3u) * 16u;
            const device half4 *src = reinterpret_cast<const device half4 *>(B + (k + b_r) * N + col0 + b_c);
            threadgroup half4  *dst = reinterpret_cast<threadgroup half4 *>(Bs + b_r * BS_STRIDE + b_c);
            dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; dst[3] = src[3];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Prefetch k=0 fragments, pipeline inner K loop
        simdgroup_half8x8 a[4], b[4];
        #pragma unroll
        for (uint kk = 0; kk < 32u; kk += 8u) {
            #pragma unroll
            for (uint i = 0; i < 4; ++i)
                simdgroup_load(a[i], As + (sg_row + i * 8u) * AS_STRIDE + kk, AS_STRIDE);
            #pragma unroll
            for (uint j = 0; j < 4; ++j)
                simdgroup_load(b[j], Bs + kk * BS_STRIDE + (sg_col + j * 8u), BS_STRIDE);
            #pragma unroll
            for (uint i = 0; i < 4; ++i)
                for (uint j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reuse As (5,120 B = 1,280 floats -> 4 simdgroups x 256 floats = 4 x 16x16 tiles!)
    // Store each simdgroup's 4 quadrants (16x16 = 256 floats) in parallel!
    threadgroup float *sg_out = reinterpret_cast<threadgroup float *>(As) + sgid * 256u;
    #pragma unroll
    for (uint qi = 0; qi < 2u; ++qi) {
        #pragma unroll
        for (uint qj = 0; qj < 2u; ++qj) {
            simdgroup_store(acc[qi * 2u + 0u][qj * 2u + 0u], sg_out + 0u * 16u + 0u, 16u);
            simdgroup_store(acc[qi * 2u + 0u][qj * 2u + 1u], sg_out + 0u * 16u + 8u, 16u);
            simdgroup_store(acc[qi * 2u + 1u][qj * 2u + 0u], sg_out + 8u * 16u + 0u, 16u);
            simdgroup_store(acc[qi * 2u + 1u][qj * 2u + 1u], sg_out + 8u * 16u + 8u, 16u);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 32 lanes write 16x16 = 256 elems -> 2 lanes/row, 8 elems (2x half4) per lane
            uint r = lane >> 1u;
            uint c = (lane & 1u) * 8u;
            const uint ldC = (d.ldC > 0u) ? d.ldC : N;
            device half4 *dst = reinterpret_cast<device half4 *>(
                C + (row0 + sg_row + qi * 16u + r) * ldC + (col0 + sg_col + qj * 16u + c));
            const threadgroup float4 *src = reinterpret_cast<const threadgroup float4 *>(sg_out + r * 16u + c);
            if (d.accumulate) {
                dst[0] = half4(float4(dst[0]) + src[0]);
                dst[1] = half4(float4(dst[1]) + src[1]);
            } else {
                dst[0] = half4(src[0]);
                dst[1] = half4(src[1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ============================================================================
// Kernel 1C: DRAM Sustained Bandwidth Microbenchmark (float4 streaming copy)
// ============================================================================
kernel void dram_bw_copy(
    device const float4 *src [[buffer(0)]],
    device float4       *dst [[buffer(1)]],
    uint gid                 [[thread_position_in_grid]])
{
    dst[gid] = src[gid];
}
