// The CPU's kernels, see look_cpu.c and trio_cpu.c
#pragma once
#include "look_cpu.h"

enum { TRIO_MLX4 = 0, TRIO_MLX8 = 1, TRIO_H3W8 = 2, TRIO_MLX2 = 3, TRIO_HALF = 4, TRIO_THREE = 5 };       // weight formats

typedef struct {                                            // a piece of a stored matrix that becomes columns of a slab
    const void *w, *s, *b;                                  // weights, scales, biases
    uint32_t fmt, group, bf16, N;                           // N: outputs of the whole matrix
    uint32_t n0, cols, at;                                  // outputs [n0, n0 + cols) go to columns at .. of the slab
    uint32_t k0, all;                                       // the slab's rows are inputs k0 .. of the `all` inputs of the matrix
} TrioPart;

#ifdef __cplusplus
extern "C" {
#endif
// slab [K][oc] -> panels [oc / 64][K][64] in float16
void trio_unpack_cpu(const TrioPart *part, int parts, uint32_t K, __fp16 *panels, int threads);
// X[rows][ld] -> [rows / 32][K][32]; rows a multiple of 32
void trio_pack_rows(const __fp16 *X, size_t ld, uint32_t rows, uint32_t K, __fp16 *A, int threads);
#ifdef __cplusplus
}
#endif
