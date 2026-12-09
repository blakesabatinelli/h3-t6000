#pragma once

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include "h3_common.h"

// ============================================================================
// .h3m1 Single-File Binary Container Format (16 KB Apple Silicon Page-Aligned)
//   Layout:
//     [0]            : H3M1Header (16 KB)
//     [off_globals]  : H3M1GlobalsLayout (TimeEmbedder, V_r, proj_in/out, norm_out, context_embedder)
//     [off_refiner]  : 2 x H3M1BlockLayout (token_refiner.refiner_blocks.0..1, no AdaLN)
//     [off_blocks]   : num_layers (50) x H3M1BlockLayout (each 208.6 MiB contiguous for QD8 DMA)
// ============================================================================
#define H3M1_MAGIC          0x314D3348u  // "H3M1" little-endian
#define H3M1_VERSION        2u
#define H3M1_PAGE_ALIGN     16384ULL
#define H3M1_QUANT_W4_ORBIT 1u
#define H3M1_QUANT_W8_SYM   2u

#define H3_VIDEO_PATCH_DIM  96u          // 24 * 1 * 2 * 2
#define H3_AUDIO_CHANNELS   32u
#define H3_TEXT_DIM         5120u

static inline uint64_t h3m1_align_up(uint64_t x, uint64_t align) {
    return (x + align - 1ULL) & ~(align - 1ULL);
}

// Exact sub-offsets inside the globals blob (all 128-byte aligned!)
typedef struct {
    uint64_t off_te_w1;             // [5376, 256] fp32
    uint64_t off_te_b1;             // [5376] fp32
    uint64_t off_te_w2;             // [2688, 5376] fp32
    uint64_t off_te_b2;             // [2688] fp32
    uint64_t off_adaln_vr;          // [rank, 2688] fp32
    uint64_t off_proj_in_w;         // [5376, 96] fp32
    uint64_t off_proj_in_b;         // [5376] fp32
    uint64_t off_audio_proj_in_w;   // [5376, 32] fp32
    uint64_t off_audio_proj_in_b;   // [5376] fp32
    uint64_t off_ctx_emb_w;         // [5376, 5120] fp16
    uint64_t off_ctx_emb_b;         // [5376] fp16
    uint64_t off_refiner_final_norm;// [5376] fp16
    uint64_t off_norm_out_norm;     // [5376] fp16
    uint64_t off_norm_out_lin_w;    // [10752, 2688] fp16
    uint64_t off_norm_out_lin_b;    // [10752] fp16
    uint64_t off_proj_out_w;        // [96, 5376] fp32
    uint64_t off_proj_out_b;        // [96] fp32
    uint64_t off_audio_proj_out_w;  // [32, 5376] fp32
    uint64_t off_audio_proj_out_b;  // [32] fp32
    uint64_t total_globals_bytes;   // 16 KB aligned
} H3M1GlobalsLayout;

static inline H3M1GlobalsLayout h3m1_compute_globals_layout(uint32_t adaln_rank) {
    H3M1GlobalsLayout G;
    memset(&G, 0, sizeof(G));
    uint64_t cur = 0;

    G.off_te_w1              = cur; cur = h3m1_align_up(cur + (uint64_t)H3_HIDDEN_SIZE * 256ULL * 4ULL, 128ULL);
    G.off_te_b1              = cur; cur = h3m1_align_up(cur + (uint64_t)H3_HIDDEN_SIZE * 4ULL, 128ULL);
    G.off_te_w2              = cur; cur = h3m1_align_up(cur + (uint64_t)H3_TIME_EMBED_DIM * H3_HIDDEN_SIZE * 4ULL, 128ULL);
    G.off_te_b2              = cur; cur = h3m1_align_up(cur + (uint64_t)H3_TIME_EMBED_DIM * 4ULL, 128ULL);
    G.off_adaln_vr           = cur; cur = h3m1_align_up(cur + (uint64_t)adaln_rank * H3_TIME_EMBED_DIM * 4ULL, 128ULL);

    G.off_proj_in_w          = cur; cur = h3m1_align_up(cur + (uint64_t)H3_HIDDEN_SIZE * H3_VIDEO_PATCH_DIM * 4ULL, 128ULL);
    G.off_proj_in_b          = cur; cur = h3m1_align_up(cur + (uint64_t)H3_HIDDEN_SIZE * 4ULL, 128ULL);
    G.off_audio_proj_in_w    = cur; cur = h3m1_align_up(cur + (uint64_t)H3_HIDDEN_SIZE * H3_AUDIO_CHANNELS * 4ULL, 128ULL);
    G.off_audio_proj_in_b    = cur; cur = h3m1_align_up(cur + (uint64_t)H3_HIDDEN_SIZE * 4ULL, 128ULL);
    G.off_ctx_emb_w          = cur; cur = h3m1_align_up(cur + (uint64_t)H3_HIDDEN_SIZE * H3_TEXT_DIM * 2ULL, 128ULL);
    G.off_ctx_emb_b          = cur; cur = h3m1_align_up(cur + (uint64_t)H3_HIDDEN_SIZE * 2ULL, 128ULL);
    G.off_refiner_final_norm = cur; cur = h3m1_align_up(cur + (uint64_t)H3_HIDDEN_SIZE * 2ULL, 128ULL);

    G.off_norm_out_norm      = cur; cur = h3m1_align_up(cur + (uint64_t)H3_HIDDEN_SIZE * 2ULL, 128ULL);
    G.off_norm_out_lin_w     = cur; cur = h3m1_align_up(cur + (uint64_t)(2ULL * H3_HIDDEN_SIZE) * H3_TIME_EMBED_DIM * 2ULL, 128ULL);
    G.off_norm_out_lin_b     = cur; cur = h3m1_align_up(cur + (uint64_t)(2ULL * H3_HIDDEN_SIZE) * 2ULL, 128ULL);

    G.off_proj_out_w         = cur; cur = h3m1_align_up(cur + (uint64_t)H3_VIDEO_PATCH_DIM * H3_HIDDEN_SIZE * 4ULL, 128ULL);
    G.off_proj_out_b         = cur; cur = h3m1_align_up(cur + (uint64_t)H3_VIDEO_PATCH_DIM * 4ULL, 128ULL);
    G.off_audio_proj_out_w   = cur; cur = h3m1_align_up(cur + (uint64_t)H3_AUDIO_CHANNELS * H3_HIDDEN_SIZE * 4ULL, 128ULL);
    G.off_audio_proj_out_b   = cur; cur = h3m1_align_up(cur + (uint64_t)H3_AUDIO_CHANNELS * 4ULL, 128ULL);

    G.total_globals_bytes    = h3m1_align_up(cur, H3M1_PAGE_ALIGN);
    return G;
}

// Exact sub-offsets inside ONE contiguous block blob (all 128-byte aligned!)
typedef struct {
    uint64_t off_to_q_w4;      uint64_t off_to_q_sc;
    uint64_t off_to_k_w4;      uint64_t off_to_k_sc;
    uint64_t off_to_v_w4;      uint64_t off_to_v_sc;
    uint64_t off_to_out_w4;    uint64_t off_to_out_sc;
    uint64_t off_ff_gate_w4;   uint64_t off_ff_gate_sc;
    uint64_t off_ff_up_w4;     uint64_t off_ff_up_sc;
    uint64_t off_ff_down_w4;   uint64_t off_ff_down_sc;
    uint64_t off_norm1_w;      // [5376] fp16
    uint64_t off_norm2_w;      // [5376] fp16
    uint64_t off_norm_q;       // [128]  fp16
    uint64_t off_norm_k;       // [128]  fp16
    uint64_t off_rpbh_signs;   // [5376/32] uint32
    uint64_t off_adaln_q8;     // [96768 * rank] int8
    uint64_t off_adaln_scale;  // [96768] fp16
    uint64_t off_adaln_bias;   // [96768] fp16
    uint64_t total_block_bytes;// 16 KB page-aligned!
} H3M1BlockLayout;

static inline H3M1BlockLayout h3m1_compute_block_layout_q(uint32_t adaln_rank, uint32_t quant_type) {
    H3M1BlockLayout L;
    memset(&L, 0, sizeof(L));
    uint64_t cur = 0;
    const uint64_t qkv_w4 = (quant_type == H3M1_QUANT_W8_SYM)
                          ? ((uint64_t)H3_HIDDEN_SIZE * H3_ATTN_INNER_DIM)
                          : (((uint64_t)H3_HIDDEN_SIZE * H3_ATTN_INNER_DIM) / 2ULL);
    const uint64_t qkv_sc = ((uint64_t)H3_HIDDEN_SIZE * H3_ATTN_INNER_DIM / 32ULL) * 2ULL;
    const uint64_t ffn_w4 = (quant_type == H3M1_QUANT_W8_SYM)
                          ? ((uint64_t)H3_HIDDEN_SIZE * H3_FFN_DIM)
                          : (((uint64_t)H3_HIDDEN_SIZE * H3_FFN_DIM) / 2ULL);
    const uint64_t ffn_sc = ((uint64_t)H3_HIDDEN_SIZE * H3_FFN_DIM / 32ULL) * 2ULL;

    L.off_to_q_w4    = cur; cur = h3m1_align_up(cur + qkv_w4, 128ULL);
    L.off_to_q_sc    = cur; cur = h3m1_align_up(cur + qkv_sc, 128ULL);
    L.off_to_k_w4    = cur; cur = h3m1_align_up(cur + qkv_w4, 128ULL);
    L.off_to_k_sc    = cur; cur = h3m1_align_up(cur + qkv_sc, 128ULL);
    L.off_to_v_w4    = cur; cur = h3m1_align_up(cur + qkv_w4, 128ULL);
    L.off_to_v_sc    = cur; cur = h3m1_align_up(cur + qkv_sc, 128ULL);
    L.off_to_out_w4  = cur; cur = h3m1_align_up(cur + qkv_w4, 128ULL);
    L.off_to_out_sc  = cur; cur = h3m1_align_up(cur + qkv_sc, 128ULL);

    L.off_ff_gate_w4 = cur; cur = h3m1_align_up(cur + ffn_w4, 128ULL);
    L.off_ff_gate_sc = cur; cur = h3m1_align_up(cur + ffn_sc, 128ULL);
    L.off_ff_up_w4   = cur; cur = h3m1_align_up(cur + ffn_w4, 128ULL);
    L.off_ff_up_sc   = cur; cur = h3m1_align_up(cur + ffn_sc, 128ULL);
    L.off_ff_down_w4 = cur; cur = h3m1_align_up(cur + ffn_w4, 128ULL);
    L.off_ff_down_sc = cur; cur = h3m1_align_up(cur + ffn_sc, 128ULL);

    L.off_norm1_w    = cur; cur = h3m1_align_up(cur + H3_HIDDEN_SIZE * 2ULL, 128ULL);
    L.off_norm2_w    = cur; cur = h3m1_align_up(cur + H3_HIDDEN_SIZE * 2ULL, 128ULL);
    L.off_norm_q     = cur; cur = h3m1_align_up(cur + H3_HEAD_DIM * 2ULL, 128ULL);
    L.off_norm_k     = cur; cur = h3m1_align_up(cur + H3_HEAD_DIM * 2ULL, 128ULL);
    L.off_rpbh_signs = cur; cur = h3m1_align_up(cur + (H3_HIDDEN_SIZE / 32ULL) * 4ULL, 128ULL);

    const uint64_t adaln_out = 6ULL * H3_HIDDEN_SIZE * H3_MODALITY_NUM;
    L.off_adaln_q8    = cur; cur = h3m1_align_up(cur + adaln_out * adaln_rank, 128ULL);
    L.off_adaln_scale = cur; cur = h3m1_align_up(cur + adaln_out * 2ULL, 128ULL);
    L.off_adaln_bias  = cur; cur = h3m1_align_up(cur + adaln_out * 2ULL, 128ULL);

    L.total_block_bytes = h3m1_align_up(cur, H3M1_PAGE_ALIGN);
    return L;
}

static inline H3M1BlockLayout h3m1_compute_block_layout(uint32_t adaln_rank) {
    return h3m1_compute_block_layout_q(adaln_rank, H3M1_QUANT_W4_ORBIT);
}

typedef struct {
    uint32_t magic;            // H3M1_MAGIC
    uint32_t version;          // H3M1_VERSION (2)
    uint32_t num_layers;       // 50
    uint32_t logical_layers;   // 50
    uint32_t num_refiner;      // 2
    uint32_t hidden_size;      // 5376
    uint32_t num_heads;        // 56
    uint32_t head_dim;         // 128
    uint32_t ffn_dim;          // 14336
    uint32_t adaln_rank;       // 16
    uint32_t quant_type;       // H3M1_QUANT_W4_ORBIT
    uint32_t apply_hadamard;   // 1 if weights are RPBH pre-rotated
    uint32_t flags;            // bit 0: turbo_lora_merged, bit 1: synthetic_test
    uint32_t reserved;

    uint64_t off_globals;
    uint64_t size_globals;
    uint64_t off_refiner;      // 2 x block_stride
    uint64_t off_blocks;       // num_layers x block_stride
    uint64_t block_stride;
    uint64_t total_file_bytes;

    float    codebook[16];
} H3M1Header;
