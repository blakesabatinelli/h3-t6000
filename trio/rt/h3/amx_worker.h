#pragma once

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// Pack row-major A[M, K] (fp16) into AMX tile layout A_pack[M/32, K, 32] (fp16)
void h3_amx_pack_a_f16(const __fp16 *A, __fp16 *A_pack, uint32_t M, uint32_t K);

// Pack row-major B[K, N] (fp16) into L1D-contiguous AMX panels B_pack[N/64, K, 64] (fp16)
void h3_amx_pack_b_f16(const __fp16 *B, __fp16 *B_pack, uint32_t K, uint32_t N);

// Bare-metal Dual-Cluster AMX_FMA16 GEMM on row-major B (FP16 accumulate, 32x64 tiles)
void h3_amx_gemm_f16(const __fp16 *A_pack, const __fp16 *B, __fp16 *C,
                     uint32_t M, uint32_t N, uint32_t K, int num_threads);

// Bare-metal Dual-Cluster AMX_FMA16 GEMM on L1D-packed B_pack[N/64, K, 64] (100% sequential 128B loads!)
void h3_amx_gemm_f16_packed(const __fp16 *A_pack, const __fp16 *B_pack, __fp16 *C,
                            uint32_t M, uint32_t N, uint32_t K, int num_threads);

// K-Chunked FP16->FP32 AMX_FMA16 GEMM on packed B_pack[N/64, K, 64] with output row stride ldC:
//   Backed by pure hand-scheduled double-buffered AArch64 + AMX .S assembly (src/amx_kernels.S)!
void h3_amx_gemm_f16_kchunk(const __fp16 *A_pack, const __fp16 *B_pack, __fp16 *C,
                            uint32_t M, uint32_t N, uint32_t K, uint32_t ldC,
                            int accumulate, int num_threads);

// Pure AArch64 + undocumented AMX_MATINT (op=20, signed i8xi8->i16: 2,048 MACs/inst!) INT8 GEMM:
//   A_i8[M/32, K, 32], B_i8[N/64, K, 64], per-row a_scale[M], per-col b_scale[N] -> fp16 C[M, ldC]!
//   rshift (0..7) uses M1's hardware product right-shifter with exact unbiased floor-bias compensation
//   (rshift=3, k_chunk=512 -> 0 overflow, 33.2 dB / cos=0.99976, 5.28 TOPS at 0.5x memory traffic!).
void h3_amx_gemm_i8_matint(const int8_t *A_i8, const float *a_scale,
                           const int8_t *B_i8, const float *b_scale,
                           __fp16 *C, uint32_t M, uint32_t N, uint32_t K,
                           uint32_t ldC, uint32_t k_chunk, uint32_t rshift,
                           int accumulate, int num_threads);

// Bare-metal Dual-Cluster AMX_FMA16 GEMM (FP32 accumulate via bit 62 + STZI, 32x32 tiles)
void h3_amx_gemm_f16_acc32(const __fp16 *A_pack, const __fp16 *B, float *C_f32,
                           uint32_t M, uint32_t N, uint32_t K, int num_threads);

// Accelerate cblas_sgemm reference (FP32 AMX via Apple vecLib)
void h3_accelerate_sgemm(const float *A, const float *B, float *C,
                         uint32_t M, uint32_t N, uint32_t K);

// MiniMax-H3 NoPE-32 / Full-128d Semantic Block Scout (Zero GCD oversubscription: pure bare-metal AMX_FMA16!)
// Pins local cube neighborhood (q-1, q, q+1) + all audio/text cubes [pin_start_cube..real_cubes),
// and selects remaining Top-K strictly from real video cubes [0..pin_start_cube) (never padded cubes!).
void h3_nope32_scout_amx(const __fp16 *Q_nope_pack, const __fp16 *K_nope_pack,
                         __fp16 *scores_scratch, uint16_t *topk_idx,
                         uint32_t H, uint32_t pad_cubes, uint32_t real_cubes,
                         uint32_t pin_start_cube, uint32_t topk,
                         int num_threads);

// Bare-Metal 8-Thread Dual-AMX Exact Dense FlashAttention-2 (D=128, BQ=32, BK=64)
//   Executes heads [h_begin .. h_end) concurrently alongside Metal GPU heads [0 .. h_begin)!
//   K_pack_scratch must hold at least ((seq_len + 63)/64) * 128 * 64 * 2 bytes (1 head L2-hot!).
void h3_amx_flash_attn_dense(const __fp16 *Q_hm, const __fp16 *K_hm, const __fp16 *V_hm,
                             __fp16 *O_out, __fp16 *K_pack_scratch,
                             uint32_t seq_len, uint32_t num_heads,
                             uint32_t h_begin, uint32_t h_end,
                             float inv_sqrt_d, float out_scale, int num_threads);

// Bare-Metal 8-Thread Dual-AMX Exact Dense FlashAttention-2 for D=64 (MiniMax-H3 36L ViT VisualVAE!)
//   Executes independent (tile, head) slices [task_begin .. task_end) from batched [N_tasks, S, 64]
//   head-major Q/K/V into packed row-major O_out[batch, S, heads * 64]! Zero per-head barrier sync!
void h3_amx_flash_attn_d64(const __fp16 *Q_hm, const __fp16 *K_hm, const __fp16 *V_hm,
                           __fp16 *O_out,
                           uint32_t seq_len, uint32_t num_heads,
                           uint32_t task_begin, uint32_t task_end,
                           float inv_sqrt_d, int num_threads);

typedef struct {
    uint32_t prompt_k0;
    uint32_t prompt_k1;
    uint32_t prompt_q_end;
    float    prompt_bias_log2e;
} H3AmxPromptGain;

// Bare-metal Dual-AMX Audio/Keyframe-Exact Block-Sparse (or Dense when topk_idx==NULL) FlashAttention-2
//   - Queries touching >= pin_start_tok (audio + text + keyframes) execute 100% EXACT DENSE!
//   - Optional `pg` applies annealed prompt-key logit bias strictly on video queries (NULL = off)!
// SVG-EAR (ECCV 2026) Error-Aware Top-K Cube Selector (8-thread parallel over 56 heads!)
//   Pins all audio+text+keyframe cubes [pin_start_cube .. real_cubes) + local 3D Morton neighbors,
//   then routes remaining budget to video cubes with highest FP32 log2 error `err_scores`!
void h3_svgear_select_topk_cpu(const float *err_scores, uint16_t *topk_idx,
                               uint32_t H, uint32_t pad_cubes, uint32_t real_cubes,
                               uint32_t pin_start_cube, uint32_t topk,
                               int num_threads);

// Bare-metal Dual-AMX Audio/Keyframe-Exact Block-Sparse FlashAttention-2 with optional
// SVG-EAR Parameter-Free Linear Centroid Compensation (K_sum, V_sum) & Prompt-Key Logit Gain!
// Only the first `rows` rows ask (0 = all). Every row can still be looked at. Used when the conditioning rows are frozen.
void h3_amx_set_query_rows(uint32_t rows);
void h3_amx_flash_attn_ear(const __fp16 *Q_hm, const __fp16 *K_hm, const __fp16 *V_hm,
                           const uint16_t *topk_idx,
                           const __fp16 *K_sum, const __fp16 *V_sum,
                           __fp16 *O_out, __fp16 *K_pack_scratch,
                           uint32_t seq_len, uint32_t num_heads,
                           uint32_t pad_cubes, uint32_t topk_cubes, uint32_t pin_start_tok,
                           uint32_t h_begin, uint32_t h_end,
                           float inv_sqrt_d, float out_scale,
                           const H3AmxPromptGain *pg, int num_threads);

void h3_amx_flash_attn_sparse_pg(const __fp16 *Q_hm, const __fp16 *K_hm, const __fp16 *V_hm,
                                 const uint16_t *topk_idx,
                                 __fp16 *O_out, __fp16 *K_pack_scratch,
                                 uint32_t seq_len, uint32_t num_heads,
                                 uint32_t pad_cubes, uint32_t topk_cubes, uint32_t pin_start_tok,
                                 uint32_t h_begin, uint32_t h_end,
                                 float inv_sqrt_d, float out_scale,
                                 const H3AmxPromptGain *pg, int num_threads);

void h3_amx_flash_attn_sparse(const __fp16 *Q_hm, const __fp16 *K_hm, const __fp16 *V_hm,
                              const uint16_t *topk_idx,
                              __fp16 *O_out, __fp16 *K_pack_scratch,
                              uint32_t seq_len, uint32_t num_heads,
                              uint32_t pad_cubes, uint32_t topk_cubes, uint32_t pin_start_tok,
                              uint32_t h_begin, uint32_t h_end,
                              float inv_sqrt_d, float out_scale, int num_threads);

#ifdef __cplusplus
}
#endif
