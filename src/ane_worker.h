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

// Read Y[seq, oc] out of the kernel's output IOSurface (transpose [oc, seq] -> row-major [seq, oc])
void h3_ane_read_output(H3AneKernel *k, __fp16 *Y_rowmajor, uint32_t ldY, int accumulate);

// Direct raw base-pointer access to IOSurface (for zero-copy Metal <-> ANE sharing!)
void *h3_ane_input_iosurface(H3AneKernel *k);
void *h3_ane_output_iosurface(H3AneKernel *k);

void h3_ane_destroy(H3AneKernel *k);

#ifdef __cplusplus
}
#endif
