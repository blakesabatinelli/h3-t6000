#pragma once

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <math.h>
#include <mach/mach_time.h>

// ============================================================================
// MiniMax-H3 Exact Architectural Constants (from transformer_minimax_h3.py)
// ============================================================================
#define H3_HIDDEN_SIZE       5376u   // 168 * 32 (exact multiple of simdgroup width 32)
#define H3_NUM_HEADS         56u
#define H3_HEAD_DIM          128u
#define H3_ATTN_INNER_DIM    7168u   // 56 * 128 = 224 * 32
#define H3_FFN_DIM           14336u  // 448 * 32
#define H3_NUM_LAYERS        50u
#define H3_ROPE_FREQ_DIM     16u     // 2 * 3 * 16 = 96 rotated channels
#define H3_ROPE_DIM          96u
#define H3_NOPE_DIM          32u     // Trailing 32 channels are unrotated NoPE!
#define H3_TIME_EMBED_DIM    2688u
#define H3_MODALITY_NUM      3u      // 0=video, 1=text, 2=audio
#define H3_NORM_EPS          1e-5f

// OrbitQuant unit-sphere 4-bit Lloyd-Max optimal Gaussian codebook (N(0,1), 16 levels)
// Symmetric around 0; pre-scaled for unit-variance rotated weight coordinates.
static const float H3_LLOYD_MAX_4BIT[16] = {
    -2.7326f, -2.0690f, -1.6180f, -1.2562f,
    -0.9423f, -0.6568f, -0.3881f, -0.1284f,
     0.1284f,  0.3881f,  0.6568f,  0.9423f,
     1.2562f,  1.6180f,  2.0690f,  2.7326f
};

// Monotonic high-resolution timer (seconds)
static inline double h3_now_sec(void) {
    static mach_timebase_info_data_t tb = {0, 0};
    if (tb.denom == 0) {
        mach_timebase_info(&tb);
    }
    uint64_t t = mach_absolute_time();
    return (double)t * (double)tb.numer / ((double)tb.denom * 1e9);
}

// Fast deterministic PRNG (xoshiro/splitmix64 style) for repeatable test tensors
static inline uint64_t h3_splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline float h3_rand_uniform(uint64_t *state, float lo, float hi) {
    uint32_t r = (uint32_t)(h3_splitmix64(state) >> 40); // 24 bits
    float u = (float)r * (1.0f / 16777216.0f);
    return lo + u * (hi - lo);
}

// 16-byte / 128-byte aligned host allocation helper
static inline void *h3_alloc_aligned(size_t alignment, size_t size) {
    void *ptr = NULL;
    size_t padded = (size + alignment - 1) & ~(alignment - 1);
    if (posix_memalign(&ptr, alignment, padded) != 0) return NULL;
    return ptr;
}
