#pragma once

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include "h3m1_format.h"

// ============================================================================
// .h3enc Single-File Streaming Format for Qwen3-VL-32B (Layers 0..49 ONLY)
//   - Lazy SSD FP16 embed_tokens (0 MiB wired RAM; pread() reads only prompt rows!)
//   - 50 contiguous 16 KB page-aligned W4 Lloyd-Max layers (~262 MiB/layer -> 12.8 GiB)
//     using the exact same [N/32, K/32, 4, 32] SoA W4 layout as h3_t6000!
//   - Streams 1 layer at a time via 2-slot MTLIOCommandQueue ring (< 1.2 GiB RAM!)
// ============================================================================
#define H3ENC_MAGIC        0x4E453348u  // "H3EN"
#define H3ENC_VERSION      1u

#define QWEN3_HIDDEN       5120u
#define QWEN3_FFN          25600u
#define QWEN3_Q_HEADS      64u
#define QWEN3_KV_HEADS     8u
#define QWEN3_HEAD_DIM     128u
#define QWEN3_Q_DIM        8192u        // 64 * 128
#define QWEN3_KV_DIM       1024u        // 8 * 128
#define QWEN3_LAYERS       50u          // MiniMax-H3 reads unnormalized hidden_states[50]!
#define QWEN3_VOCAB        151936u
#define QWEN3_ROPE_THETA   5000000.0f
#define QWEN3_RMS_EPS      1e-6f

typedef struct {
    uint64_t off_q_w4;     uint64_t off_q_sc;     // 5120 -> 8192
    uint64_t off_k_w4;     uint64_t off_k_sc;     // 5120 -> 1024
    uint64_t off_v_w4;     uint64_t off_v_sc;     // 5120 -> 1024
    uint64_t off_o_w4;     uint64_t off_o_sc;     // 8192 -> 5120
    uint64_t off_gate_w4;  uint64_t off_gate_sc;  // 5120 -> 25600
    uint64_t off_up_w4;    uint64_t off_up_sc;    // 5120 -> 25600
    uint64_t off_down_w4;  uint64_t off_down_sc;  // 25600 -> 5120
    uint64_t off_in_norm;  // [5120] fp16
    uint64_t off_post_norm;// [5120] fp16
    uint64_t off_q_norm;   // [128]  fp16
    uint64_t off_k_norm;   // [128]  fp16
    uint64_t total_layer_bytes;
} H3EncLayerLayout;

static inline H3EncLayerLayout h3enc_compute_layer_layout(void) {
    H3EncLayerLayout L;
    memset(&L, 0, sizeof(L));
    uint64_t cur = 0;

    const uint64_t q_w4   = ((uint64_t)QWEN3_HIDDEN * QWEN3_Q_DIM) / 2ULL;
    const uint64_t q_sc   = ((uint64_t)QWEN3_HIDDEN * QWEN3_Q_DIM / 32ULL) * 2ULL;
    const uint64_t kv_w4  = ((uint64_t)QWEN3_HIDDEN * QWEN3_KV_DIM) / 2ULL;
    const uint64_t kv_sc  = ((uint64_t)QWEN3_HIDDEN * QWEN3_KV_DIM / 32ULL) * 2ULL;
    const uint64_t ffn_w4 = ((uint64_t)QWEN3_HIDDEN * QWEN3_FFN) / 2ULL;
    const uint64_t ffn_sc = ((uint64_t)QWEN3_HIDDEN * QWEN3_FFN / 32ULL) * 2ULL;

    L.off_q_w4    = cur; cur = h3m1_align_up(cur + q_w4,   128ULL);
    L.off_q_sc    = cur; cur = h3m1_align_up(cur + q_sc,   128ULL);
    L.off_k_w4    = cur; cur = h3m1_align_up(cur + kv_w4,  128ULL);
    L.off_k_sc    = cur; cur = h3m1_align_up(cur + kv_sc,  128ULL);
    L.off_v_w4    = cur; cur = h3m1_align_up(cur + kv_w4,  128ULL);
    L.off_v_sc    = cur; cur = h3m1_align_up(cur + kv_sc,  128ULL);
    L.off_o_w4    = cur; cur = h3m1_align_up(cur + q_w4,   128ULL);
    L.off_o_sc    = cur; cur = h3m1_align_up(cur + q_sc,   128ULL);
    L.off_gate_w4 = cur; cur = h3m1_align_up(cur + ffn_w4, 128ULL);
    L.off_gate_sc = cur; cur = h3m1_align_up(cur + ffn_sc, 128ULL);
    L.off_up_w4   = cur; cur = h3m1_align_up(cur + ffn_w4, 128ULL);
    L.off_up_sc   = cur; cur = h3m1_align_up(cur + ffn_sc, 128ULL);
    L.off_down_w4 = cur; cur = h3m1_align_up(cur + ffn_w4, 128ULL);
    L.off_down_sc = cur; cur = h3m1_align_up(cur + ffn_sc, 128ULL);

    L.off_in_norm   = cur; cur = h3m1_align_up(cur + QWEN3_HIDDEN * 2ULL, 128ULL);
    L.off_post_norm = cur; cur = h3m1_align_up(cur + QWEN3_HIDDEN * 2ULL, 128ULL);
    L.off_q_norm    = cur; cur = h3m1_align_up(cur + QWEN3_HEAD_DIM * 2ULL, 128ULL);
    L.off_k_norm    = cur; cur = h3m1_align_up(cur + QWEN3_HEAD_DIM * 2ULL, 128ULL);

    L.total_layer_bytes = h3m1_align_up(cur, H3M1_PAGE_ALIGN);
    return L;
}

typedef struct {
    uint32_t magic;            // H3ENC_MAGIC
    uint32_t version;          // H3ENC_VERSION
    uint32_t num_layers;       // 50
    uint32_t hidden_size;      // 5120
    uint32_t ffn_dim;          // 25600
    uint32_t num_q_heads;      // 64
    uint32_t num_kv_heads;     // 8
    uint32_t head_dim;         // 128
    uint32_t vocab_size;       // 151936
    float    rope_theta;       // 5000000.0
    float    rms_eps;          // 1e-6
    uint32_t reserved;

    uint64_t off_embed;        // [151936, 5120] fp16 (lazy pread on demand!)
    uint64_t size_embed;
    uint64_t off_layers;       // 50 x layer_stride
    uint64_t layer_stride;
    uint64_t total_file_bytes;

    float    codebook[16];
} H3EncHeader;
