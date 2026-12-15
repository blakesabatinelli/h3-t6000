#pragma once

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct H3AneKernel H3AneKernel;

// Compile a reusable weight-free dynamic matmul MIL kernel on the Apple Neural Engine:
//   Computes Y[seq, oc] = X[seq, ic] @ W[ic, oc]  (all FP16, zero recompilation per weight swap!)
//   Single IOSurface input layout: [1, ic, 1, seq + oc]
//     - channel c, spatial [0 .. seq-1]       = X^T[c, s] = X[s, c]
//     - channel c, spatial [seq .. seq+oc-1]  = W[c, o]
//   Single IOSurface output layout: [1, oc, 1, seq] -> Y^T[o, s] = Y[s, o]
//   `k_chunks`: if > 1, splits K = ic_total into `k_chunks` separate matmul ops of width ic_chunk
//               summed via MIL add() so every operand obeys M1's <=2MB SRAM wall while amortizing dispatch!
H3AneKernel *h3_ane_compile_dyn_matmul(uint32_t ic_chunk, uint32_t k_chunks,
                                       uint32_t oc, uint32_t seq);

// Pack X[seq, K] and W[K, oc] into the kernel's IOSurface input (K = ic_chunk * k_chunks)
void h3_ane_load_inputs(H3AneKernel *k, const __fp16 *X_rowmajor, uint32_t ldX,
                        const __fp16 *W_rowmajor, uint32_t ldW);

// Load only W (keeps X resident) or only X (keeps W resident!) for zero-copy streaming!
void h3_ane_load_x_only(H3AneKernel *k, const __fp16 *X_rowmajor, uint32_t ldX);
void h3_ane_load_w_only(H3AneKernel *k, const __fp16 *W_rowmajor, uint32_t ldW);

// Execute compiled kernel on ANE hardware (QoS 21)
int h3_ane_eval(H3AneKernel *k);
int h3_ane_eval_slot(H3AneKernel *k, int slot);

// Read Y[seq, oc] out of the kernel's output IOSurface (transpose [oc, seq] -> row-major [seq, oc])
void h3_ane_read_output(H3AneKernel *k, __fp16 *Y_rowmajor, uint32_t ldY, int accumulate);

// Direct raw base-pointer access to IOSurface (for zero-copy Metal <-> ANE sharing!)
// Each kernel owns 2 ping-pong IOSurface slots (0 and 1) for race-free async double-buffering!
void *h3_ane_input_iosurface(H3AneKernel *k);
void *h3_ane_output_iosurface(H3AneKernel *k);
void *h3_ane_input_iosurface_slot(H3AneKernel *k, int slot);
void *h3_ane_output_iosurface_slot(H3AneKernel *k, int slot);

// Compile a reusable weight-free dynamic exact dense FlashAttention-2 MIL kernel on ANE:
//   Input IOSurface:  [1, head_dim, 1, 3 * seq_pad] fp16 = concat(Q^T, K^T, V^T) along spatial axis
//   Output IOSurface: [1, head_dim, 1, seq_pad] fp16     = (softmax(Q @ K^T * scale) @ V)^T * out_scale
//   Executes ONE complete head per ANE dispatch by tiling Q in chunks of `bq` inside MIL!
H3AneKernel *h3_ane_compile_dyn_attn(uint32_t head_dim, uint32_t seq_pad, uint32_t bq,
                                     float inv_sqrt_d, float out_scale);
H3AneKernel *h3_ane_compile_dyn_attn_ex(uint32_t head_dim, uint32_t seq_pad, uint32_t bq,
                                        uint32_t kv_chunks, int sm_axis1,
                                        float inv_sqrt_d, float out_scale);

// Execute exact dense FlashAttention-2 heads [h_begin .. h_end) on Direct ANE (zero GPU contention!)
int h3_ane_run_attn_heads(H3AneKernel *k,
                          const __fp16 *Q_hm, const __fp16 *K_hm, const __fp16 *V_hm,
                          __fp16 *O_out,
                          uint32_t validS, uint32_t num_heads,
                          uint32_t h_begin, uint32_t h_end,
                          uint32_t prompt_k0, uint32_t prompt_k1, uint32_t prompt_q_end,
                          float prompt_gain);

// Compile a reusable weight-free dynamic gathered SVG-EAR sparse attention MIL kernel on ANE:
//   Processes `batch_sc` super-cubes per ANE dispatch, each with `bq` queries attending to
//   `k_eff` gathered key/value tokens (selected exact cubes + pinned tokens + unselected centroids).
//   Uses the same 2-coord D+2 augmentation to fold prompt_gain, centroid ln(cnt_c) bias, and masks.
H3AneKernel *h3_ane_compile_dyn_sparse_attn(uint32_t head_dim, uint32_t bq,
                                            uint32_t k_eff, uint32_t batch_sc,
                                            int use_4d_batch,
                                            float inv_sqrt_d, float out_scale);

// Execute gathered SVG-EAR super-cube sparse attention for video tokens [0 .. pin_cubes*64)
// on heads [h_begin .. h_end) using Direct ANE. Pinned audio/text/kf rows (>= pin_cubes*64)
// are left untouched so GPU/AMX can run them 100% exact dense in <0.6 ms!
int h3_ane_run_attn_ear_heads(H3AneKernel *k,
                              const __fp16 *Q_hm, const __fp16 *K_hm, const __fp16 *V_hm,
                              const __fp16 *K_sum, const __fp16 *V_sum,
                              const float *ear_scores,
                              __fp16 *O_out,
                              uint32_t validS, uint32_t num_heads,
                              uint32_t pad_cubes, uint32_t pin_cubes,
                              uint32_t topk_cubes,
                              uint32_t h_begin, uint32_t h_end,
                              uint32_t prompt_k0, uint32_t prompt_k1, uint32_t prompt_q_end,
                              float prompt_gain);

void h3_ane_destroy(H3AneKernel *k);

#ifdef __cplusplus
}
#endif
