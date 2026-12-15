#include <metal_stdlib>

using namespace metal;

struct AneBridgeParams {
    uint ic_chunk;
    uint k_chunks;
    uint oc;
    uint seq;
    uint ld_mat;     // row stride of X (K), W (oc), or C (ldC)
    uint accumulate; // for unpack_y: 0=overwrite, 1=add
};

// ============================================================================
// Zero-Copy Metal -> ANE IOSurface Input Packers (runs at ~130 GB/s, <0.15 ms!)
//   ioIn layout: [ic_chunk, k_chunks * (seq + oc)] half
// ============================================================================
kernel void h3_ane_pack_x(
    device const half        *X_row [[buffer(0)]], // [seq, K] row-major (starting at m_ane0)
    device half              *ioIn  [[buffer(1)]], // zero-copy wrapped ANE IOSurface!
    constant AneBridgeParams &p     [[buffer(2)]],
    uint2 gid                       [[thread_position_in_grid]]) // (s, k)
{
    const uint s = gid.x;
    const uint k = gid.y;
    const uint K = p.ic_chunk * p.k_chunks;
    if (s >= p.seq || k >= K) return;

    const uint c        = k / p.ic_chunk;
    const uint ch       = k - c * p.ic_chunk;
    const uint chunk_sp = p.seq + p.oc;
    const uint total_sp = p.k_chunks * chunk_sp;

    ioIn[ch * total_sp + c * chunk_sp + s] = X_row[s * p.ld_mat + k];
}

// Coalesced 32x32 bank-free tiled transpose: packs X_row[seq, K] -> BOTH ping-pong ANE IOSurfaces!
//   Dispatch: grid = (seq/32, K/32, 1), threadgroup = (32, 8, 1)
kernel void h3_ane_pack_x_dual(
    device const half        *X_row [[buffer(0)]],
    device half              *ioIn0 [[buffer(1)]],
    device half              *ioIn1 [[buffer(2)]],
    constant AneBridgeParams &p     [[buffer(3)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint2 ltid                      [[thread_position_in_threadgroup]])
{
    const uint s0 = tgid.x * 32u;
    const uint k0 = tgid.y * 32u;
    const uint K  = p.ic_chunk * p.k_chunks;
    if (s0 >= p.seq || k0 >= K) return;

    // Coalesced load of 32(s) x 32(k) tile into bank-free padded TG SRAM
    threadgroup half tile[32][33];
    for (uint rs = ltid.y; rs < 32u; rs += 8u) {
        tile[rs][ltid.x] = X_row[(s0 + rs) * p.ld_mat + (k0 + ltid.x)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Coalesced transposed store: ltid.x = s_local (0..31) contiguous along spatial axis!
    const uint c        = k0 / p.ic_chunk; // ic_chunk is always multiple of 32
    const uint ch0      = k0 - c * p.ic_chunk;
    const uint chunk_sp = p.seq + p.oc;
    const uint total_sp = p.k_chunks * chunk_sp;
    const uint sp_col   = c * chunk_sp + s0 + ltid.x;

    for (uint rk = ltid.y; rk < 32u; rk += 8u) {
        half v = tile[ltid.x][rk];
        uint dst_idx = (ch0 + rk) * total_sp + sp_col;
        ioIn0[dst_idx] = v;
        ioIn1[dst_idx] = v;
    }
}

// Single-slot coalesced 32x32 bank-free tiled transpose (for 1-slab batches: zero wasted slot-1 writes!)
kernel void h3_ane_pack_x_tiled(
    device const half        *X_row [[buffer(0)]],
    device half              *ioIn0 [[buffer(1)]],
    constant AneBridgeParams &p     [[buffer(2)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint2 ltid                      [[thread_position_in_threadgroup]])
{
    const uint s0 = tgid.x * 32u;
    const uint k0 = tgid.y * 32u;
    const uint K  = p.ic_chunk * p.k_chunks;
    if (s0 >= p.seq || k0 >= K) return;

    threadgroup half tile[32][33];
    for (uint rs = ltid.y; rs < 32u; rs += 8u) {
        tile[rs][ltid.x] = X_row[(s0 + rs) * p.ld_mat + (k0 + ltid.x)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint c        = k0 / p.ic_chunk;
    const uint ch0      = k0 - c * p.ic_chunk;
    const uint chunk_sp = p.seq + p.oc;
    const uint total_sp = p.k_chunks * chunk_sp;
    const uint sp_col   = c * chunk_sp + s0 + ltid.x;

    for (uint rk = ltid.y; rk < 32u; rk += 8u) {
        ioIn0[(ch0 + rk) * total_sp + sp_col] = tile[ltid.x][rk];
    }
}

kernel void h3_ane_pack_w(
    device const half        *W_row [[buffer(0)]], // [K, oc] row-major from _bufSlabGpu
    device half              *ioIn  [[buffer(1)]], // zero-copy wrapped ANE IOSurface!
    constant AneBridgeParams &p     [[buffer(2)]],
    uint2 gid                       [[thread_position_in_grid]]) // (o/4, k)
{
    const uint o = gid.x * 4u;
    const uint k = gid.y;
    const uint K = p.ic_chunk * p.k_chunks;
    if (o >= p.oc || k >= K) return;

    const uint c        = k / p.ic_chunk;
    const uint ch       = k - c * p.ic_chunk;
    const uint chunk_sp = p.seq + p.oc;
    const uint total_sp = p.k_chunks * chunk_sp;

    const half4 v = *reinterpret_cast<const device half4 *>(W_row + k * p.ld_mat + o);
    *reinterpret_cast<device half4 *>(ioIn + ch * total_sp + c * chunk_sp + p.seq + o) = v;
}

// ============================================================================
// Coalesced 32x32 Bank-Free Tiled ANE IOSurface -> Metal Output Unpacker
//   Transposes ioOut[oc, seq] -> C_row[seq, ldC] with 100% coalesced 64B reads & writes!
//   Dispatch: grid = (oc/32, seq/32, 1), threadgroup = (32, 8, 1)
// ============================================================================
kernel void h3_ane_unpack_y(
    device const half        *ioOut [[buffer(0)]], // [oc, seq] zero-copy ANE IOSurface!
    device half              *C_row [[buffer(1)]], // [seq, ldC] starting at (m_ane0, col0)
    constant AneBridgeParams &p     [[buffer(2)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint2 ltid                      [[thread_position_in_threadgroup]])
{
    const uint o0 = tgid.x * 32u;
    const uint s0 = tgid.y * 32u;
    if (o0 >= p.oc || s0 >= p.seq) return;

    // Coalesced load of 32(o) x 32(s) tile from ioOut[o, s]
    threadgroup half tile[32][33];
    for (uint ro = ltid.y; ro < 32u; ro += 8u) {
        tile[ro][ltid.x] = ioOut[(o0 + ro) * p.seq + (s0 + ltid.x)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Coalesced transposed store: ltid.x = o_local (0..31) contiguous along C_row columns!
    const uint col_o = o0 + ltid.x;
    for (uint rs = ltid.y; rs < 32u; rs += 8u) {
        half val = tile[ltid.x][rs];
        device half *dst = C_row + (s0 + rs) * p.ld_mat + col_o;
        if (p.accumulate) {
            *dst = half(float(*dst) + float(val));
        } else {
            *dst = val;
        }
    }
}
