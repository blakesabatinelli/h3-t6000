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
// Zero-Copy ANE IOSurface -> Metal Output Unpacker (transposes [oc, seq] -> [seq, ldC])
// ============================================================================
kernel void h3_ane_unpack_y(
    device const half        *ioOut [[buffer(0)]], // [oc, seq] zero-copy ANE IOSurface!
    device half              *C_row [[buffer(1)]], // [seq, ldC] starting at (m_ane0, col0)
    constant AneBridgeParams &p     [[buffer(2)]],
    uint2 gid                       [[thread_position_in_grid]]) // (o, s)
{
    const uint o = gid.x;
    const uint s = gid.y;
    if (o >= p.oc || s >= p.seq) return;

    half val = ioOut[o * p.seq + s];
    device half *dst = C_row + s * p.ld_mat + o;
    if (p.accumulate) {
        *dst = half(float(*dst) + float(val));
    } else {
        *dst = val;
    }
}
