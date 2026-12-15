#pragma once

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include "h3_common.h"

// ============================================================================
// .h3bt — HOLO-BIT / Balanced-Ternary Side-Car Weight Container (16 KB aligned)
//   Stores pre-packed FWHT-256 bit-plane slabs for the 5 K=5376 matrices of
//   every MiniMax-H3 block: to_q(4 slabs), to_k(4), to_v(4), ff_gate(8), ff_up(8)
//   (= 28 slabs x 1792 cols = 70% of all linear FLOPs!).
//
//   Each 1792-wide slab is stored 100% CONTIGUOUSLY so Metal binds it at a
//   single byte offset (`mat_off + slab_idx * slab_stride`) directly into
//   `holobit_bt1_128x64`, `holobit_hbpg4_64x64`, or `holobit_bt4_64x64`!
// ============================================================================

#define H3BT_MAGIC        0x54423348u  // "H3BT" little-endian
#define H3BT_VERSION      1u
#define H3BT_PAGE_ALIGN   16384ULL
#define H3BT_SLAB_N       1792u
#define H3BT_K            5376u
#define H3BT_KW           (H3BT_K / 32u)   // 168 uint32 words
#define H3BT_NG           (H3BT_K / 256u)  // 21 groups of 256 K

#define H3BT_MODE_NONE    0u
#define H3BT_MODE_BT1     1u  // 1-popcount: 1b bipolar X x 1t ternary W (25.1 dB early L, 12+ TF GPU!)
#define H3BT_MODE_HBPG4   2u  // 4-popcount: 2b bipolar X x 2b bipolar W (20.1-30 dB, 7.3+ TF GPU!)
#define H3BT_MODE_BT4     3u  // 4-popcount: 2b bipolar X x 2t balanced-ternary W (20.2-32.1 dB, 5.9 TF GPU!)

static inline uint64_t h3bt_align_up(uint64_t x, uint64_t align) {
    return (x + align - 1ULL) & ~(align - 1ULL);
}

// Per-slab sub-offsets inside one contiguous 1792-wide slab blob:
typedef struct {
    uint64_t off_bits0;   // HBPG4: w_bits[2, 1792, 168] | BT1/BT4: w_sgn[nt, 1792, 168]
    uint64_t off_bits1;   // HBPG4: 0 (unused)          | BT1/BT4: w_msk[nt, 1792, 168]
    uint64_t off_sc;      // w_sc[1792, 21] half
    uint64_t off_cnt;     // HBPG4: 0 (unused)          | BT1/BT4: w_cnt[1792, 21] float
    uint64_t slab_bytes;  // 128-byte aligned total bytes for one 1792-wide slab
} H3BTSlabLayout;

static inline H3BTSlabLayout h3bt_compute_slab_layout(uint32_t mode) {
    H3BTSlabLayout S;
    memset(&S, 0, sizeof(S));
    const uint64_t one_plane = (uint64_t)H3BT_SLAB_N * H3BT_KW * 4ULL; // 1,204,224 B
    const uint64_t sc_bytes  = (uint64_t)H3BT_SLAB_N * H3BT_NG * 2ULL; //    75,264 B
    const uint64_t cnt_bytes = (uint64_t)H3BT_SLAB_N * H3BT_NG * 4ULL; //   150,528 B
    uint64_t cur = 0;

    if (mode == H3BT_MODE_HBPG4) {
        S.off_bits0 = cur; cur = h3bt_align_up(cur + 2ULL * one_plane, 128ULL);
        S.off_bits1 = 0;
        S.off_sc    = cur; cur = h3bt_align_up(cur + sc_bytes, 128ULL);
        S.off_cnt   = 0;
    } else if (mode == H3BT_MODE_BT1) {
        S.off_bits0 = cur; cur = h3bt_align_up(cur + 1ULL * one_plane, 128ULL);
        S.off_bits1 = cur; cur = h3bt_align_up(cur + 1ULL * one_plane, 128ULL);
        S.off_sc    = cur; cur = h3bt_align_up(cur + sc_bytes, 128ULL);
        S.off_cnt   = cur; cur = h3bt_align_up(cur + cnt_bytes, 128ULL);
    } else if (mode == H3BT_MODE_BT4) {
        S.off_bits0 = cur; cur = h3bt_align_up(cur + 2ULL * one_plane, 128ULL);
        S.off_bits1 = cur; cur = h3bt_align_up(cur + 2ULL * one_plane, 128ULL);
        S.off_sc    = cur; cur = h3bt_align_up(cur + sc_bytes, 128ULL);
        S.off_cnt   = cur; cur = h3bt_align_up(cur + cnt_bytes, 128ULL);
    }
    S.slab_bytes = h3bt_align_up(cur, 128ULL);
    return S;
}

// 28 slabs per block: 0..3=to_q, 4..7=to_k, 8..11=to_v, 12..19=ff_gate, 20..27=ff_up
#define H3BT_SLABS_PER_BLOCK 28u
#define H3BT_SLAB_TO_Q       0u
#define H3BT_SLAB_TO_K       4u
#define H3BT_SLAB_TO_V       8u
#define H3BT_SLAB_FF_GATE    12u
#define H3BT_SLAB_FF_UP      20u

typedef struct {
    uint32_t magic;            // H3BT_MAGIC
    uint32_t version;          // H3BT_VERSION
    uint32_t num_layers;       // 50
    uint32_t hidden_size;      // 5376
    uint32_t early_layers;     // layers [0..early_layers) use early_mode (e.g. BT1), rest use deep_mode
    uint32_t early_mode;       // H3BT_MODE_BT1 / HBPG4 / BT4
    uint32_t deep_mode;        // H3BT_MODE_HBPG4 / BT4
    uint32_t src_quant_type;   // source .h3m1 quant_type (1=W4, 2=W8)
    uint32_t src_apply_hadamard;
    uint32_t rsvd;

    uint64_t off_blocks;       // 16 KB aligned
    uint64_t block_stride;     // uniform 16 KB aligned stride (covers max of early/deep block size)
    uint64_t total_file_bytes;

    uint32_t sgn_bits[H3BT_KW];// Exact 5376-bit Rademacher sign vector used for FWHT-256!
    uint8_t  layer_mode[64];   // Per-layer mode (H3BT_MODE_*)
    uint8_t  layer_rank[64];   // Recommended SBDR spectral rank r / 4 (e.g. 32 -> r=128, 48 -> r=192)
} H3BTHeader;
