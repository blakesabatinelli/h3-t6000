#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

struct W4GemmDims {
    uint M;
    uint N;
    uint K;
    uint num_k_tiles;   // K / 32 (slab K tiles)
    uint kt_offset;     // Starting k-tile index inside full W4 matrix (0 for full-K)
    uint total_k_tiles; // Total k-tiles per n-tile in full W4 matrix (0 -> defaults to num_k_tiles)
};

// ============================================================================
// Kernel 2A: OrbitQuant W4 Lloyd-Max simd_shuffle LUT GEMM (32x32, 1 simdgroup)
// ============================================================================
kernel void h3_w4_orbit_gemm_32x32(
    device const half     *A        [[buffer(0)]],
    device const uint32_t *B_w4     [[buffer(1)]],
    device const half     *B_scales [[buffer(2)]],
    constant half         *codebook [[buffer(3)]],
    device half           *C        [[buffer(4)]],
    constant W4GemmDims   &d        [[buffer(5)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint  lane                      [[thread_index_in_simdgroup]])
{
    const uint row0   = tgid.y * 32u;
    const uint n_tile = tgid.x;
    const uint col0   = n_tile * 32u;
    if (row0 >= d.M || col0 >= d.N) return;

    const half my_cb = (lane < 16u) ? codebook[lane] : half(0.0h);

    simdgroup_float8x8 acc[4][4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i)
        for (uint j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup half Bs[32 * 32];

    const uint K      = d.K;
    const uint N      = d.N;
    const uint num_kt = d.num_k_tiles;
    const uint tile_row_base = n_tile * num_kt;

    for (uint kt = 0; kt < num_kt; ++kt) {
        const uint tile_idx = tile_row_base + kt;
        const half scale    = B_scales[tile_idx * 32u + lane];
        const device uint32_t *wp = B_w4 + tile_idx * 128u + lane;

        const uint32_t w0 = wp[0u], w1 = wp[32u], w2 = wp[64u], w3 = wp[96u];

        #pragma unroll
        for (uint b = 0; b < 8u; ++b) {
            Bs[b * 32u + lane]        = simd_shuffle(my_cb, (w0 >> (b * 4u)) & 0xFu) * scale;
            Bs[(8u + b) * 32u + lane] = simd_shuffle(my_cb, (w1 >> (b * 4u)) & 0xFu) * scale;
            Bs[(16u + b) * 32u + lane]= simd_shuffle(my_cb, (w2 >> (b * 4u)) & 0xFu) * scale;
            Bs[(24u + b) * 32u + lane]= simd_shuffle(my_cb, (w3 >> (b * 4u)) & 0xFu) * scale;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const uint k_base = kt * 32u;
        #pragma unroll
        for (uint k8 = 0; k8 < 32u; k8 += 8u) {
            simdgroup_half8x8 a[4], b[4];
            #pragma unroll
            for (uint i = 0; i < 4; ++i)
                simdgroup_load(a[i], A + (row0 + i * 8u) * K + (k_base + k8), K);
            #pragma unroll
            for (uint j = 0; j < 4; ++j)
                simdgroup_load(b[j], Bs + k8 * 32u + j * 8u, 32u);
            #pragma unroll
            for (uint i = 0; i < 4; ++i)
                for (uint j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *out_half = reinterpret_cast<threadgroup float *>(Bs);
    for (uint half_i = 0; half_i < 2u; ++half_i) {
        #pragma unroll
        for (uint i = 0; i < 2u; ++i)
            for (uint j = 0; j < 4u; ++j)
                simdgroup_store(acc[half_i * 2u + i][j], out_half + (i * 8u) * 32u + (j * 8u), 32u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        uint r = lane >> 1u;
        uint c = (lane & 1u) * 16u;
        device half4 *dst = reinterpret_cast<device half4 *>(C + (row0 + half_i * 16u + r) * N + col0 + c);
        const threadgroup float4 *src = reinterpret_cast<const threadgroup float4 *>(out_half + r * 32u + c);
        dst[0] = half4(src[0]); dst[1] = half4(src[1]);
        dst[2] = half4(src[2]); dst[3] = half4(src[3]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// Kernel 2B: SLC-Swizzled 64x64 Cooperative W4 OrbitQuant GEMM (4 simdgroups)
//   - 4 simdgroups cooperatively unpack 2x 32x32 W4 tiles (= 32x64 B) into TG,
//     with EACH simdgroup unpacking only 16 rows (2 uint32s/thread!) -> 2x
//     less dequant work per FLOP AND 2x reuse across the 64 M rows!
//   - Cooperative staged A (64x32) + padded TG strides -> bank-conflict-free!
// ============================================================================
kernel void h3_w4_orbit_gemm_64x64(
    device const half     *A        [[buffer(0)]],
    device const uint32_t *B_w4     [[buffer(1)]],
    device const half     *B_scales [[buffer(2)]],
    constant half         *codebook [[buffer(3)]],
    device half           *C        [[buffer(4)]],
    constant W4GemmDims   &d        [[buffer(5)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint2 ntg                       [[threadgroups_per_grid]],
    uint  tid                       [[thread_index_in_threadgroup]],
    uint  sgid                      [[simdgroup_index_in_threadgroup]],
    uint  lane                      [[thread_index_in_simdgroup]])
{
    // Swizzle TGs into 8-wide N-stripes for SLC residency
    const uint linear = tgid.y * ntg.x + tgid.x;
    const uint group_w = 8u;
    const uint group_size = ntg.y * group_w;
    const uint group_id = linear / group_size;
    const uint first_nx = group_id * group_w;
    const uint width = min(group_w, ntg.x - first_nx);
    const uint in_group = linear % group_size;
    const uint tx = first_nx + (in_group % width);
    const uint ty = in_group / width;

    const uint row0    = ty * 64u;
    const uint n_tile0 = tx * 2u; // Covers two 32-wide W4 tiles: n_tile0 and n_tile0 + 1
    const uint col0    = n_tile0 * 32u;
    if (row0 >= d.M || col0 >= d.N) return;

    const half my_cb = (lane < 16u) ? codebook[lane] : half(0.0h);

    const uint sg_row = (sgid >> 1u) * 32u;
    const uint sg_col = (sgid & 1u) * 32u;

    simdgroup_float8x8 acc[4][4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i)
        for (uint j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    constexpr uint AS_STRIDE = 40u;
    constexpr uint BS_STRIDE = 72u;
    threadgroup half As[64 * AS_STRIDE]; // 5,120 B
    threadgroup half Bs[32 * BS_STRIDE]; // 4,608 B

    const uint K      = d.K;
    const uint N      = d.N;
    const uint num_kt = d.num_k_tiles;

    // Split the 4 simdgroups across the 2 W4 tiles x 2 halves of K (16 rows each!):
    //   sgid 0: n_tile0,     words 0..1 (kr 0..15)
    //   sgid 1: n_tile0,     words 2..3 (kr 16..31)
    //   sgid 2: n_tile0 + 1, words 0..1 (kr 0..15)
    //   sgid 3: n_tile0 + 1, words 2..3 (kr 16..31)
    const uint my_nt_off  = sgid >> 1u;        // 0 or 1
    const uint my_w_off   = (sgid & 1u) * 2u;  // 0 or 2
    const uint my_kr0     = (sgid & 1u) * 16u; // 0 or 16
    const uint my_col_off = my_nt_off * 32u + lane;
    const uint my_nt_base = (n_tile0 + my_nt_off) * num_kt;

    for (uint kt = 0; kt < num_kt; ++kt) {
        const uint k_base = kt * 32u;

        // 1. All 128 threads cooperatively stage A[row0..row0+63, k_base..k_base+31]
        {
            uint a_r = tid >> 1u;
            uint a_c = (tid & 1u) * 16u;
            const device half4 *src = reinterpret_cast<const device half4 *>(A + (row0 + a_r) * K + k_base + a_c);
            threadgroup half4  *dst = reinterpret_cast<threadgroup half4 *>(As + a_r * AS_STRIDE + a_c);
            dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; dst[3] = src[3];
        }

        // 2. All 4 simdgroups cooperatively unpack 32x64 W4 -> Bs (only 2 uint32s/thread!)
        {
            const uint tile_idx = my_nt_base + kt;
            const half scale    = B_scales[tile_idx * 32u + lane];
            const device uint32_t *wp = B_w4 + tile_idx * 128u + my_w_off * 32u + lane;
            const uint32_t w0 = wp[0u];
            const uint32_t w1 = wp[32u];

            #pragma unroll
            for (uint b = 0; b < 8u; ++b) {
                Bs[(my_kr0 + b) * BS_STRIDE + my_col_off]      = simd_shuffle(my_cb, (w0 >> (b * 4u)) & 0xFu) * scale;
                Bs[(my_kr0 + 8u + b) * BS_STRIDE + my_col_off] = simd_shuffle(my_cb, (w1 >> (b * 4u)) & 0xFu) * scale;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. 4 inner K-steps of 8 -> 64 MMAs per simdgroup (256 MMAs/TG!)
        #pragma unroll
        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a[4], b[4];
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

    // Reuse As (5,120 B) as 4 x 256-float per-simdgroup 16x16 staging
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

            uint r = lane >> 1u;
            uint c = (lane & 1u) * 8u;
            device half4 *dst = reinterpret_cast<device half4 *>(
                C + (row0 + sg_row + qi * 16u + r) * N + (col0 + sg_col + qj * 16u + c));
            const threadgroup float4 *src = reinterpret_cast<const threadgroup float4 *>(sg_out + r * 16u + c);
            dst[0] = half4(src[0]);
            dst[1] = half4(src[1]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ============================================================================
// Kernel 2C: Fast Standalone W4 -> FP16 Slab Dequantizer (for SLC Tri-Silicon)
// ============================================================================
kernel void h3_w4_dequant_slab(
    device const uint32_t *B_w4     [[buffer(0)]],
    device const half     *B_scales [[buffer(1)]],
    constant half         *codebook [[buffer(2)]],
    device half           *B_fp16   [[buffer(3)]],
    constant W4GemmDims   &d        [[buffer(4)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint  lane                      [[thread_index_in_simdgroup]])
{
    const uint n_tile = tgid.x;
    const uint kt     = tgid.y;
    if (n_tile * 32u >= d.N || kt >= d.num_k_tiles) return;

    const half my_cb = (lane < 16u) ? codebook[lane] : half(0.0h);
    const uint stride_kt = (d.total_k_tiles > 0u) ? d.total_k_tiles : d.num_k_tiles;
    const uint tile_idx  = n_tile * stride_kt + (d.kt_offset + kt);
    const half scale = B_scales[tile_idx * 32u + lane];
    const device uint32_t *wp = B_w4 + tile_idx * 128u + lane;

    const uint32_t w0 = wp[0u], w1 = wp[32u], w2 = wp[64u], w3 = wp[96u];
    const uint k0 = kt * 32u;
    const uint c0 = n_tile * 32u + lane;
    const uint N  = d.N;

    #pragma unroll
    for (uint b = 0; b < 8u; ++b) {
        B_fp16[(k0 + b) * N + c0]       = simd_shuffle(my_cb, (w0 >> (b * 4u)) & 0xFu) * scale;
        B_fp16[(k0 + 8u + b) * N + c0]  = simd_shuffle(my_cb, (w1 >> (b * 4u)) & 0xFu) * scale;
        B_fp16[(k0 + 16u + b) * N + c0] = simd_shuffle(my_cb, (w2 >> (b * 4u)) & 0xFu) * scale;
        B_fp16[(k0 + 24u + b) * N + c0] = simd_shuffle(my_cb, (w3 >> (b * 4u)) & 0xFu) * scale;
    }
}

// ============================================================================
// Kernel 2D: Dual-Layout W4 -> FP16 Slab Unpacker (GPU Row-Major + AMX [N/64,K,64]!)
//   Unpacks one W4 weight slab ONCE into both GPU row-major and AMX L1D-packed
//   panels simultaneously -> 0.00 ms CPU packing overhead!
// ============================================================================
kernel void h3_w4_dequant_slab_dual(
    device const uint32_t *B_w4     [[buffer(0)]],
    device const half     *B_scales [[buffer(1)]],
    constant half         *codebook [[buffer(2)]],
    device half           *B_gpu    [[buffer(3)]], // [K, N_slab] row-major
    device half           *B_amx    [[buffer(4)]], // [N_slab/64, K, 64] AMX panels
    constant W4GemmDims   &d        [[buffer(5)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint  lane                      [[thread_index_in_simdgroup]])
{
    const uint n_tile = tgid.x;
    const uint kt     = tgid.y;
    if (n_tile * 32u >= d.N || kt >= d.num_k_tiles) return;

    const half my_cb = (lane < 16u) ? codebook[lane] : half(0.0h);
    const uint stride_kt = (d.total_k_tiles > 0u) ? d.total_k_tiles : d.num_k_tiles;
    const uint tile_idx  = n_tile * stride_kt + (d.kt_offset + kt);
    const half scale = B_scales[tile_idx * 32u + lane];
    const device uint32_t *wp = B_w4 + tile_idx * 128u + lane;

    const uint32_t w0 = wp[0u], w1 = wp[32u], w2 = wp[64u], w3 = wp[96u];
    const uint k0 = kt * 32u;
    const uint c0 = n_tile * 32u + lane;
    const uint N  = d.N;
    const uint K  = d.K;

    // AMX panel index = c0 / 64, col inside 64-wide panel = c0 % 64
    const uint amx_nt   = n_tile >> 1u;
    const uint amx_col  = ((n_tile & 1u) << 5u) + lane;
    const uint amx_base = amx_nt * K * 64u + amx_col;

    #pragma unroll
    for (uint b = 0; b < 8u; ++b) {
        half v0 = simd_shuffle(my_cb, (w0 >> (b * 4u)) & 0xFu) * scale;
        half v1 = simd_shuffle(my_cb, (w1 >> (b * 4u)) & 0xFu) * scale;
        half v2 = simd_shuffle(my_cb, (w2 >> (b * 4u)) & 0xFu) * scale;
        half v3 = simd_shuffle(my_cb, (w3 >> (b * 4u)) & 0xFu) * scale;

        B_gpu[(k0 + b) * N + c0]       = v0;
        B_gpu[(k0 + 8u + b) * N + c0]  = v1;
        B_gpu[(k0 + 16u + b) * N + c0] = v2;
        B_gpu[(k0 + 24u + b) * N + c0] = v3;

        B_amx[amx_base + (k0 + b) * 64u]       = v0;
        B_amx[amx_base + (k0 + 8u + b) * 64u]  = v1;
        B_amx[amx_base + (k0 + 16u + b) * 64u] = v2;
        B_amx[amx_base + (k0 + 24u + b) * 64u] = v3;
    }
}

// ============================================================================
// Kernel 2E: Dual-Layout W8 (Symmetric Group-32 INT8) -> FP16 Slab Unpacker
//   - Zero LUT, zero simd_shuffle: coalesced char4 -> half4 * scale!
//   - Layout: B_w8[num_nt, total_kt, 8(word), 32(lane)] uint32 (each word = 4 int8 K-rows)
// ============================================================================
kernel void h3_w8_dequant_slab_dual(
    device const uint32_t *B_w8     [[buffer(0)]],
    device const half     *B_scales [[buffer(1)]],
    device half           *B_gpu    [[buffer(2)]], // [K, N_slab] row-major
    device half           *B_amx    [[buffer(3)]], // [N_slab/64, K, 64] AMX panels
    constant W4GemmDims   &d        [[buffer(4)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint  lane                      [[thread_index_in_simdgroup]])
{
    const uint n_tile = tgid.x;
    const uint kt     = tgid.y;
    if (n_tile * 32u >= d.N || kt >= d.num_k_tiles) return;

    const uint stride_kt = (d.total_k_tiles > 0u) ? d.total_k_tiles : d.num_k_tiles;
    const uint tile_idx  = n_tile * stride_kt + (d.kt_offset + kt);
    const half scale     = B_scales[tile_idx * 32u + lane];
    const device uint32_t *wp = B_w8 + tile_idx * 256u + lane;

    const uint k0 = kt * 32u;
    const uint c0 = n_tile * 32u + lane;
    const uint N  = d.N;
    const uint K  = d.K;

    const uint amx_nt   = n_tile >> 1u;
    const uint amx_col  = ((n_tile & 1u) << 5u) + lane;
    const uint amx_base = amx_nt * K * 64u + amx_col;

    #pragma unroll
    for (uint w = 0; w < 8u; ++w) {
        char4 q = as_type<char4>(wp[w * 32u]);
        half4 v = half4(q) * scale;
        const uint kr = k0 + w * 4u;
        B_gpu[(kr + 0u) * N + c0] = v.x;
        B_gpu[(kr + 1u) * N + c0] = v.y;
        B_gpu[(kr + 2u) * N + c0] = v.z;
        B_gpu[(kr + 3u) * N + c0] = v.w;

        B_amx[amx_base + (kr + 0u) * 64u] = v.x;
        B_amx[amx_base + (kr + 1u) * 64u] = v.y;
        B_amx[amx_base + (kr + 2u) * 64u] = v.z;
        B_amx[amx_base + (kr + 3u) * 64u] = v.w;
    }
}

// ============================================================================
// Kernel 2G: Tri-Layout W4 -> FP16 Slab Unpacker (GPU + AMX + ANE IOSurface!)
//   Eliminates the separate h3_ane_pack_w DRAM read/write pass (~110 GB/step!)
// ============================================================================
struct TriDequantDims {
    uint M;
    uint N;
    uint K;
    uint num_k_tiles;
    uint kt_offset;
    uint total_k_tiles;
    uint ane_ic_chunk;
    uint ane_k_chunks;
    uint ane_oc;
    uint ane_seq;
};

kernel void h3_w4_dequant_slab_tri(
    device const uint32_t    *B_w4     [[buffer(0)]],
    device const half        *B_scales [[buffer(1)]],
    constant half            *codebook [[buffer(2)]],
    device half              *B_gpu    [[buffer(3)]], // [K, N_slab] row-major
    device half              *B_amx    [[buffer(4)]], // [N_slab/64, K, 64] AMX panels
    device half              *ane_ioIn [[buffer(5)]], // [ic_chunk, k_chunks * (seq + oc)] ANE IOSurface
    constant TriDequantDims  &d        [[buffer(6)]],
    uint2 tgid                         [[threadgroup_position_in_grid]],
    uint  lane                         [[thread_index_in_simdgroup]])
{
    const uint n_tile = tgid.x;
    const uint kt     = tgid.y;
    if (n_tile * 32u >= d.N || kt >= d.num_k_tiles) return;

    const half my_cb = (lane < 16u) ? codebook[lane] : half(0.0h);
    const uint stride_kt = (d.total_k_tiles > 0u) ? d.total_k_tiles : d.num_k_tiles;
    const uint tile_idx  = n_tile * stride_kt + (d.kt_offset + kt);
    const half scale = B_scales[tile_idx * 32u + lane];
    const device uint32_t *wp = B_w4 + tile_idx * 128u + lane;

    const uint32_t w0 = wp[0u], w1 = wp[32u], w2 = wp[64u], w3 = wp[96u];
    const uint k0 = kt * 32u;
    const uint c0 = n_tile * 32u + lane;
    const uint N  = d.N;
    const uint K  = d.K;

    const uint amx_nt   = n_tile >> 1u;
    const uint amx_col  = ((n_tile & 1u) << 5u) + lane;
    const uint amx_base = amx_nt * K * 64u + amx_col;

    const uint ic       = d.ane_ic_chunk;
    const uint chunk_sp = d.ane_seq + d.ane_oc;
    const uint total_sp = d.ane_k_chunks * chunk_sp;
    // Note: ane_ic_chunk is always a multiple of 32 (896, 1344, 1792), so all 32 K-rows share chunk c!
    const uint ane_c    = k0 / ic;
    const uint ane_ch0  = k0 - ane_c * ic;
    const uint ane_base = ane_c * chunk_sp + d.ane_seq + c0;

    #pragma unroll
    for (uint b = 0; b < 8u; ++b) {
        half v0 = simd_shuffle(my_cb, (w0 >> (b * 4u)) & 0xFu) * scale;
        half v1 = simd_shuffle(my_cb, (w1 >> (b * 4u)) & 0xFu) * scale;
        half v2 = simd_shuffle(my_cb, (w2 >> (b * 4u)) & 0xFu) * scale;
        half v3 = simd_shuffle(my_cb, (w3 >> (b * 4u)) & 0xFu) * scale;

        const uint r0 = k0 + b;
        const uint r1 = k0 + 8u + b;
        const uint r2 = k0 + 16u + b;
        const uint r3 = k0 + 24u + b;

        B_gpu[r0 * N + c0] = v0;
        B_gpu[r1 * N + c0] = v1;
        B_gpu[r2 * N + c0] = v2;
        B_gpu[r3 * N + c0] = v3;

        B_amx[amx_base + r0 * 64u] = v0;
        B_amx[amx_base + r1 * 64u] = v1;
        B_amx[amx_base + r2 * 64u] = v2;
        B_amx[amx_base + r3 * 64u] = v3;

        ane_ioIn[(ane_ch0 + b)        * total_sp + ane_base] = v0;
        ane_ioIn[(ane_ch0 + 8u + b)   * total_sp + ane_base] = v1;
        ane_ioIn[(ane_ch0 + 16u + b)  * total_sp + ane_base] = v2;
        ane_ioIn[(ane_ch0 + 24u + b)  * total_sp + ane_base] = v3;
    }
}

// ============================================================================
// Kernel 2H: Tri-Layout W8 (Symmetric Group-32 INT8) -> GPU + AMX + ANE!
// ============================================================================
kernel void h3_w8_dequant_slab_tri(
    device const uint32_t    *B_w8     [[buffer(0)]],
    device const half        *B_scales [[buffer(1)]],
    device half              *B_gpu    [[buffer(2)]],
    device half              *B_amx    [[buffer(3)]],
    device half              *ane_ioIn [[buffer(4)]],
    constant TriDequantDims  &d        [[buffer(5)]],
    uint2 tgid                         [[threadgroup_position_in_grid]],
    uint  lane                         [[thread_index_in_simdgroup]])
{
    const uint n_tile = tgid.x;
    const uint kt     = tgid.y;
    if (n_tile * 32u >= d.N || kt >= d.num_k_tiles) return;

    const uint stride_kt = (d.total_k_tiles > 0u) ? d.total_k_tiles : d.num_k_tiles;
    const uint tile_idx  = n_tile * stride_kt + (d.kt_offset + kt);
    const half scale     = B_scales[tile_idx * 32u + lane];
    const device uint32_t *wp = B_w8 + tile_idx * 256u + lane;

    const uint k0 = kt * 32u;
    const uint c0 = n_tile * 32u + lane;
    const uint N  = d.N;
    const uint K  = d.K;

    const uint amx_nt   = n_tile >> 1u;
    const uint amx_col  = ((n_tile & 1u) << 5u) + lane;
    const uint amx_base = amx_nt * K * 64u + amx_col;

    const uint ic       = d.ane_ic_chunk;
    const uint chunk_sp = d.ane_seq + d.ane_oc;
    const uint total_sp = d.ane_k_chunks * chunk_sp;
    const uint ane_c    = k0 / ic;
    const uint ane_ch0  = k0 - ane_c * ic;
    const uint ane_base = ane_c * chunk_sp + d.ane_seq + c0;

    #pragma unroll
    for (uint w = 0; w < 8u; ++w) {
        char4 q = as_type<char4>(wp[w * 32u]);
        half4 v = half4(q) * scale;
        const uint kr  = k0 + w * 4u;
        const uint ach = ane_ch0 + w * 4u;

        B_gpu[(kr + 0u) * N + c0] = v.x;
        B_gpu[(kr + 1u) * N + c0] = v.y;
        B_gpu[(kr + 2u) * N + c0] = v.z;
        B_gpu[(kr + 3u) * N + c0] = v.w;

        B_amx[amx_base + (kr + 0u) * 64u] = v.x;
        B_amx[amx_base + (kr + 1u) * 64u] = v.y;
        B_amx[amx_base + (kr + 2u) * 64u] = v.z;
        B_amx[amx_base + (kr + 3u) * 64u] = v.w;

        ane_ioIn[(ach + 0u) * total_sp + ane_base] = v.x;
        ane_ioIn[(ach + 1u) * total_sp + ane_base] = v.y;
        ane_ioIn[(ach + 2u) * total_sp + ane_base] = v.z;
        ane_ioIn[(ach + 3u) * total_sp + ane_base] = v.w;
    }
}

// ============================================================================
// Kernel 2I: AMX + ANE-Only W4 Slab Unpacker (skips B_gpu on HOLO-BIT slabs!
//   Saves 33% dequant DRAM writes in Tri-Silicon and 50% in Dual-Silicon!)
// ============================================================================
kernel void h3_w4_dequant_slab_amx_ane(
    device const uint32_t    *B_w4     [[buffer(0)]],
    device const half        *B_scales [[buffer(1)]],
    constant half            *codebook [[buffer(2)]],
    device half              *B_amx    [[buffer(3)]], // [N_slab/64, K, 64] AMX panels
    device half              *ane_ioIn [[buffer(4)]], // [ic_chunk, k_chunks * (seq + oc)] (unused when ane_seq==0)
    constant TriDequantDims  &d        [[buffer(5)]],
    uint2 tgid                         [[threadgroup_position_in_grid]],
    uint  lane                         [[thread_index_in_simdgroup]])
{
    const uint n_tile = tgid.x;
    const uint kt     = tgid.y;
    if (n_tile * 32u >= d.N || kt >= d.num_k_tiles) return;

    const half my_cb = (lane < 16u) ? codebook[lane] : half(0.0h);
    const uint stride_kt = (d.total_k_tiles > 0u) ? d.total_k_tiles : d.num_k_tiles;
    const uint tile_idx  = n_tile * stride_kt + (d.kt_offset + kt);
    const half scale = B_scales[tile_idx * 32u + lane];
    const device uint32_t *wp = B_w4 + tile_idx * 128u + lane;

    const uint32_t w0 = wp[0u], w1 = wp[32u], w2 = wp[64u], w3 = wp[96u];
    const uint k0 = kt * 32u;
    const uint c0 = n_tile * 32u + lane;
    const uint K  = d.K;

    const uint amx_nt   = n_tile >> 1u;
    const uint amx_col  = ((n_tile & 1u) << 5u) + lane;
    const uint amx_base = amx_nt * K * 64u + amx_col;

    const bool do_ane   = (d.ane_seq > 0u);
    const uint ic       = do_ane ? d.ane_ic_chunk : 1u;
    const uint chunk_sp = d.ane_seq + d.ane_oc;
    const uint total_sp = d.ane_k_chunks * chunk_sp;
    const uint ane_c    = do_ane ? (k0 / ic) : 0u;
    const uint ane_ch0  = do_ane ? (k0 - ane_c * ic) : 0u;
    const uint ane_base = ane_c * chunk_sp + d.ane_seq + c0;

    #pragma unroll
    for (uint b = 0; b < 8u; ++b) {
        half v0 = simd_shuffle(my_cb, (w0 >> (b * 4u)) & 0xFu) * scale;
        half v1 = simd_shuffle(my_cb, (w1 >> (b * 4u)) & 0xFu) * scale;
        half v2 = simd_shuffle(my_cb, (w2 >> (b * 4u)) & 0xFu) * scale;
        half v3 = simd_shuffle(my_cb, (w3 >> (b * 4u)) & 0xFu) * scale;

        const uint r0 = k0 + b;
        const uint r1 = k0 + 8u + b;
        const uint r2 = k0 + 16u + b;
        const uint r3 = k0 + 24u + b;

        B_amx[amx_base + r0 * 64u] = v0;
        B_amx[amx_base + r1 * 64u] = v1;
        B_amx[amx_base + r2 * 64u] = v2;
        B_amx[amx_base + r3 * 64u] = v3;

        if (do_ane) {
            ane_ioIn[(ane_ch0 + b)       * total_sp + ane_base] = v0;
            ane_ioIn[(ane_ch0 + 8u + b)  * total_sp + ane_base] = v1;
            ane_ioIn[(ane_ch0 + 16u + b) * total_sp + ane_base] = v2;
            ane_ioIn[(ane_ch0 + 24u + b) * total_sp + ane_base] = v3;
        }
    }
}

// ============================================================================
// Kernel 2J: AMX + ANE-Only W8 Slab Unpacker (skips B_gpu on HOLO-BIT slabs!)
// ============================================================================
kernel void h3_w8_dequant_slab_amx_ane(
    device const uint32_t    *B_w8     [[buffer(0)]],
    device const half        *B_scales [[buffer(1)]],
    device half              *B_amx    [[buffer(2)]],
    device half              *ane_ioIn [[buffer(3)]],
    constant TriDequantDims  &d        [[buffer(4)]],
    uint2 tgid                         [[threadgroup_position_in_grid]],
    uint  lane                         [[thread_index_in_simdgroup]])
{
    const uint n_tile = tgid.x;
    const uint kt     = tgid.y;
    if (n_tile * 32u >= d.N || kt >= d.num_k_tiles) return;

    const uint stride_kt = (d.total_k_tiles > 0u) ? d.total_k_tiles : d.num_k_tiles;
    const uint tile_idx  = n_tile * stride_kt + (d.kt_offset + kt);
    const half scale     = B_scales[tile_idx * 32u + lane];
    const device uint32_t *wp = B_w8 + tile_idx * 256u + lane;

    const uint k0 = kt * 32u;
    const uint c0 = n_tile * 32u + lane;
    const uint K  = d.K;

    const uint amx_nt   = n_tile >> 1u;
    const uint amx_col  = ((n_tile & 1u) << 5u) + lane;
    const uint amx_base = amx_nt * K * 64u + amx_col;

    const bool do_ane   = (d.ane_seq > 0u);
    const uint ic       = do_ane ? d.ane_ic_chunk : 1u;
    const uint chunk_sp = d.ane_seq + d.ane_oc;
    const uint total_sp = d.ane_k_chunks * chunk_sp;
    const uint ane_c    = do_ane ? (k0 / ic) : 0u;
    const uint ane_ch0  = do_ane ? (k0 - ane_c * ic) : 0u;
    const uint ane_base = ane_c * chunk_sp + d.ane_seq + c0;

    #pragma unroll
    for (uint w = 0; w < 8u; ++w) {
        char4 q = as_type<char4>(wp[w * 32u]);
        half4 v = half4(q) * scale;
        const uint kr  = k0 + w * 4u;
        const uint ach = ane_ch0 + w * 4u;

        B_amx[amx_base + (kr + 0u) * 64u] = v.x;
        B_amx[amx_base + (kr + 1u) * 64u] = v.y;
        B_amx[amx_base + (kr + 2u) * 64u] = v.z;
        B_amx[amx_base + (kr + 3u) * 64u] = v.w;

        if (do_ane) {
            ane_ioIn[(ach + 0u) * total_sp + ane_base] = v.x;
            ane_ioIn[(ach + 1u) * total_sp + ane_base] = v.y;
            ane_ioIn[(ach + 2u) * total_sp + ane_base] = v.z;
            ane_ioIn[(ach + 3u) * total_sp + ane_base] = v.w;
        }
    }
}

// ============================================================================
// Kernel 2F: Direct W8 (Symmetric Group-32 INT8) 32x32 MMA GEMM (for Refiner!)
// ============================================================================
kernel void h3_w8_gemm_32x32(
    device const half     *A        [[buffer(0)]],
    device const uint32_t *B_w8     [[buffer(1)]],
    device const half     *B_scales [[buffer(2)]],
    device half           *C        [[buffer(3)]],
    constant W4GemmDims   &d        [[buffer(4)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint  lane                      [[thread_index_in_simdgroup]])
{
    const uint row0   = tgid.y * 32u;
    const uint n_tile = tgid.x;
    const uint col0   = n_tile * 32u;
    if (row0 >= d.M || col0 >= d.N) return;

    simdgroup_float8x8 acc[4][4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i)
        for (uint j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup half Bs[32 * 32];
    const uint K      = d.K;
    const uint N      = d.N;
    const uint num_kt = d.num_k_tiles;
    const uint tile_row_base = n_tile * num_kt;

    for (uint kt = 0; kt < num_kt; ++kt) {
        const uint tile_idx = tile_row_base + kt;
        const half scale    = B_scales[tile_idx * 32u + lane];
        const device uint32_t *wp = B_w8 + tile_idx * 256u + lane;

        #pragma unroll
        for (uint w = 0; w < 8u; ++w) {
            char4 q = as_type<char4>(wp[w * 32u]);
            half4 v = half4(q) * scale;
            const uint kr = w * 4u;
            Bs[(kr + 0u) * 32u + lane] = v.x;
            Bs[(kr + 1u) * 32u + lane] = v.y;
            Bs[(kr + 2u) * 32u + lane] = v.z;
            Bs[(kr + 3u) * 32u + lane] = v.w;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const uint k_base = kt * 32u;
        #pragma unroll
        for (uint k8 = 0; k8 < 32u; k8 += 8u) {
            simdgroup_half8x8 a[4], b[4];
            #pragma unroll
            for (uint i = 0; i < 4; ++i)
                simdgroup_load(a[i], A + (row0 + i * 8u) * K + (k_base + k8), K);
            #pragma unroll
            for (uint j = 0; j < 4; ++j)
                simdgroup_load(b[j], Bs + k8 * 32u + j * 8u, 32u);
            #pragma unroll
            for (uint i = 0; i < 4; ++i)
                for (uint j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *out_half = reinterpret_cast<threadgroup float *>(Bs);
    for (uint half_i = 0; half_i < 2u; ++half_i) {
        #pragma unroll
        for (uint i = 0; i < 2u; ++i)
            for (uint j = 0; j < 4u; ++j)
                simdgroup_store(acc[half_i * 2u + i][j], out_half + (i * 8u) * 32u + (j * 8u), 32u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        uint r = lane >> 1u;
        uint c = (lane & 1u) * 16u;
        device half4 *dst = reinterpret_cast<device half4 *>(C + (row0 + half_i * 16u + r) * N + col0 + c);
        const threadgroup float4 *src = reinterpret_cast<const threadgroup float4 *>(out_half + r * 32u + c);
        dst[0] = half4(src[0]); dst[1] = half4(src[1]);
        dst[2] = half4(src[2]); dst[3] = half4(src[3]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}
