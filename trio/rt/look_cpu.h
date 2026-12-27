// Attention on the CPU's matrix unit, see look_cpu.c
#pragma once
#include <stddef.h>
#include <stdint.h>

typedef struct {
    // queries [nq][T][d], keys and values [nkv][S][d], d 128 or 256 (0: 128): 16-bit numbers, float16 or (all three) bfloat16.
    // *_row, *_head: values from one row or head to the next, so both [row, head * d] and [head, row, d] work.
    const uint16_t *Q, *K, *V;
    size_t q_row, q_head, k_row, k_head, v_row, v_head;
    int    bf16;
    // done on the way in, if set: q = turn(rms(q) * q_norm), the same for k
    const __fp16 *q_norm, *k_norm;           // [d]
    float  eps;
    const float *cos, *sin;                  // one row of angles per key: [S][angle_row], the first turned / 2 are used
    size_t   angle_row;
    uint32_t turned;                         // the first `turned` channels are turned, channel d together with d + turned / 2
    __fp16  *O;                              // answers of head h0 + i, row t at O[i * o_head + t * o_row]
    size_t   o_row, o_head;
    float    scale, out_scale;               // scores are q k * scale; answers are multiplied by out_scale
    uint32_t T, S, nq, nkv;
    uint32_t h0, h1, t0, t1;                 // the heads and the queries to do
    int      causal;                         // query t sees keys 0 .. S - T + t; otherwise every key
    int      keys_ready;                     // keys come from a cache: already normalized and turned
    uint64_t tag;                            // if not 0: same tag, head and S as in the last call means same keys and values, already packed
    int      no_center;                      // for tests
    uint32_t d;
} TrioLook;

#ifdef __cplusplus
extern "C"
#endif
void trio_look_cpu(const TrioLook *a, int threads);
