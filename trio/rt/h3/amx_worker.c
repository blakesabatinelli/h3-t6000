#include "amx_worker.h"
#include "h3_common.h"

#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
#include <pthread.h>
#include <stdatomic.h>
#include <string.h>
#include <stdlib.h>

// ============================================================================
// Persistent 8-Thread USER_INTERACTIVE Worker Pool (Zero per-slab pthread churn!)
//   Workers 1..7 stay hot across all 11,600+ slabs/heads per clip; spin briefly
//   (~200 us) for <1 us wakeup during active steps, then sleep cleanly on condvar.
// ============================================================================
typedef void *(*H3PoolFn)(void *);

typedef struct {
    pthread_t        threads[7];
    pthread_mutex_t  mu;
    pthread_cond_t   cv;
    _Atomic uint64_t gen;
    _Atomic int      active_workers; // number of background workers (n_threads - 1)
    _Atomic int      done_count;
    _Atomic int      sleeping;
    int              initialized;
    H3PoolFn         fn;
    void            *arg_ptrs[8];
} H3AmxPool;

static H3AmxPool g_amx_pool = {
    .mu = PTHREAD_MUTEX_INITIALIZER,
    .cv = PTHREAD_COND_INITIALIZER,
};

static void *amx_pool_worker(void *arg) {
    int id = (int)(intptr_t)arg; // 1..7
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);

    uint64_t my_gen = 0;
    for (;;) {
        uint64_t cur = atomic_load_explicit(&g_amx_pool.gen, memory_order_acquire);
        if (cur == my_gen) {
            int spun = 0;
            while ((cur = atomic_load_explicit(&g_amx_pool.gen, memory_order_acquire)) == my_gen && spun < 4000) {
                __asm__ volatile("yield");
                spun++;
            }
            if (cur == my_gen) {
                pthread_mutex_lock(&g_amx_pool.mu);
                atomic_fetch_add_explicit(&g_amx_pool.sleeping, 1, memory_order_seq_cst);
                while ((cur = atomic_load_explicit(&g_amx_pool.gen, memory_order_seq_cst)) == my_gen) {
                    pthread_cond_wait(&g_amx_pool.cv, &g_amx_pool.mu);
                }
                atomic_fetch_sub_explicit(&g_amx_pool.sleeping, 1, memory_order_seq_cst);
                pthread_mutex_unlock(&g_amx_pool.mu);
            }
        }
        my_gen = cur;
        int n_bg = atomic_load_explicit(&g_amx_pool.active_workers, memory_order_relaxed);
        if (id <= n_bg) {
            g_amx_pool.fn(g_amx_pool.arg_ptrs[id]);
        }
        atomic_fetch_add_explicit(&g_amx_pool.done_count, 1, memory_order_release);
    }
    return NULL;
}

static void amx_pool_ensure_init(void) {
    if (__builtin_expect(g_amx_pool.initialized, 1)) return;
    pthread_mutex_lock(&g_amx_pool.mu);
    if (!g_amx_pool.initialized) {
        atomic_init(&g_amx_pool.gen, 0);
        atomic_init(&g_amx_pool.active_workers, 0);
        atomic_init(&g_amx_pool.done_count, 0);
        atomic_init(&g_amx_pool.sleeping, 0);
        for (int i = 1; i < 8; ++i) {
            pthread_create(&g_amx_pool.threads[i - 1], NULL, amx_pool_worker, (void *)(intptr_t)i);
        }
        g_amx_pool.initialized = 1;
    }
    pthread_mutex_unlock(&g_amx_pool.mu);
}

static void amx_pool_run(H3PoolFn fn, void *jobs_base, size_t job_stride, int num_threads) {
    if (num_threads <= 1) {
        fn(jobs_base);
        return;
    }
    if (num_threads > 8) num_threads = 8;
    amx_pool_ensure_init();

    const int n_bg = num_threads - 1;
    g_amx_pool.fn = fn;
    for (int t = 0; t < num_threads; ++t) {
        g_amx_pool.arg_ptrs[t] = (uint8_t *)jobs_base + (size_t)t * job_stride;
    }
    atomic_store_explicit(&g_amx_pool.active_workers, n_bg, memory_order_relaxed);
    atomic_store_explicit(&g_amx_pool.done_count, 0, memory_order_relaxed);

    // Dekker seq_cst fence guarantees no sleeping worker misses the wakeup!
    atomic_fetch_add_explicit(&g_amx_pool.gen, 1, memory_order_seq_cst);
    if (atomic_load_explicit(&g_amx_pool.sleeping, memory_order_seq_cst) > 0) {
        pthread_mutex_lock(&g_amx_pool.mu);
        pthread_cond_broadcast(&g_amx_pool.cv);
        pthread_mutex_unlock(&g_amx_pool.mu);
    }

    // Run slot 0 on calling thread
    fn(g_amx_pool.arg_ptrs[0]);

    // Strict full-generation barrier across all 7 persistent workers
    while (atomic_load_explicit(&g_amx_pool.done_count, memory_order_acquire) < 7) {
        __asm__ volatile("yield");
    }
}

// ============================================================================
// Apple M1 (AMX v2) Undocumented AArch64 Coprocessor Macros (corsix/amx spec)
// ============================================================================
#define AMX_NOP_OP_IMM5(op, imm5) \
    __asm__ volatile("nop\nnop\nnop\n.word (0x201000 + (%0 << 5) + %1)" : : "i"(op), "i"(imm5) : "memory")

#define AMX_OP_GPR(op, gpr) \
    __asm__ volatile(".word (0x201000 + (%0 << 5) + 0%1 - ((0%1 >> 4) * 6))" : : "i"(op), "r"((uint64_t)(gpr)) : "memory")

#define AMX_LDX(gpr)    AMX_OP_GPR( 0, gpr)
#define AMX_LDY(gpr)    AMX_OP_GPR( 1, gpr)
#define AMX_STZ(gpr)    AMX_OP_GPR( 5, gpr)
#define AMX_STZI(gpr)   AMX_OP_GPR( 7, gpr)
#define AMX_FMA16(gpr)  AMX_OP_GPR(15, gpr)
#define AMX_SET()       AMX_NOP_OP_IMM5(17, 0)
#define AMX_CLR()       AMX_NOP_OP_IMM5(17, 1)

static inline uint64_t amx_ldst_op(uint64_t reg, const void *ptr, int pair) {
    return ((uint64_t)(pair ? 1ULL : 0ULL) << 62) | ((reg & 0x3FULL) << 56) | ((uint64_t)(uintptr_t)ptr & 0x00FFFFFFFFFFFFFFULL);
}

static inline uint64_t amx_fma16_op(uint64_t x_reg, uint64_t y_reg, uint64_t z_row, int skip_z, int z_f32) {
    return ((uint64_t)(z_f32 ? 1ULL : 0ULL) << 62)
         | ((uint64_t)(skip_z ? 1ULL : 0ULL) << 27)
         | ((z_row & 0x3FULL) << 20)
         | (((x_reg * 64ULL) & 0x1FFULL) << 10)
         | ((y_reg * 64ULL) & 0x1FFULL);
}

void h3_amx_pack_a_f16(const __fp16 *A, __fp16 *A_pack, uint32_t M, uint32_t K) {
    const uint32_t mtiles = M / 32u;
    for (uint32_t mt = 0; mt < mtiles; ++mt) {
        const __fp16 *src_block = A + (size_t)(mt * 32u) * K;
        __fp16 *dst_block = A_pack + (size_t)mt * K * 32u;
        for (uint32_t k = 0; k < K; ++k) {
            __fp16 *dst = dst_block + (size_t)k * 32u;
            for (uint32_t r = 0; r < 32u; ++r) {
                dst[r] = src_block[(size_t)r * K + k];
            }
        }
    }
}

void h3_amx_pack_b_f16(const __fp16 *B, __fp16 *B_pack, uint32_t K, uint32_t N) {
    const uint32_t ntiles = N / 64u;
    for (uint32_t nt = 0; nt < ntiles; ++nt) {
        __fp16 *dst = B_pack + (size_t)nt * K * 64u;
        const __fp16 *src_col = B + nt * 64u;
        for (uint32_t k = 0; k < K; ++k) {
            memcpy(dst + (size_t)k * 64u, src_col + (size_t)k * N, 64u * sizeof(__fp16));
        }
    }
}

// ============================================================================
// Worker 1A: AMX_FMA16 on row-major B (zero-copy direct from GPU slab!)
// ============================================================================
typedef struct {
    const __fp16 *A_pack;
    const __fp16 *B;
    __fp16       *C;
    uint32_t      M, N, K, ldC;
    uint32_t      mt_begin, mt_end;
    int           b_is_packed;
    int           accumulate;
} AmxF16Job;

static void *amx_f16_thread(void *arg) {
    AmxF16Job *job = (AmxF16Job *)arg;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);

    const uint32_t N = job->N;
    const uint32_t K = job->K;
    const uint32_t ntiles = N / 64u;
    const int packed = job->b_is_packed;

    AMX_SET();

    if (packed) {
        // 100% sequential 128-byte loads for BOTH A_pack and B_pack!
        // Loop nt outer over small 4-tile M-blocks so B_pack stays hot in L2 across M tiles!
        for (uint32_t nt = 0; nt < ntiles; ++nt) {
            const uint32_t n0 = nt * 64u;
            const __fp16 *b_panel = job->B + (size_t)nt * K * 64u;

            for (uint32_t mt = job->mt_begin; mt < job->mt_end; ++mt) {
                const __fp16 *a_tile = job->A_pack + (size_t)mt * K * 32u;
                const uint32_t m0 = mt * 32u;

                // Prime k = 0..3 with skip_z = 1 on k = 0
                AMX_LDY(amx_ldst_op(0, a_tile,        1));
                AMX_LDY(amx_ldst_op(2, a_tile + 64u,  1));
                AMX_LDX(amx_ldst_op(0, b_panel,       1));
                AMX_LDX(amx_ldst_op(2, b_panel + 64u, 1));
                AMX_LDX(amx_ldst_op(4, b_panel + 128u,1));
                AMX_LDX(amx_ldst_op(6, b_panel + 192u,1));

                AMX_FMA16(amx_fma16_op(0, 0, 0, 1, 0));
                AMX_FMA16(amx_fma16_op(1, 0, 1, 1, 0));
                AMX_FMA16(amx_fma16_op(2, 1, 0, 0, 0));
                AMX_FMA16(amx_fma16_op(3, 1, 1, 0, 0));
                AMX_FMA16(amx_fma16_op(4, 2, 0, 0, 0));
                AMX_FMA16(amx_fma16_op(5, 2, 1, 0, 0));
                AMX_FMA16(amx_fma16_op(6, 3, 0, 0, 0));
                AMX_FMA16(amx_fma16_op(7, 3, 1, 0, 0));

                // Unroll 8 K-steps using double-buffered X/Y registers!
                // (Y0..3 + X0..3 compute while Y4..7 + X4..7 load!)
                uint32_t k = 4u;
                for (; k + 4u <= K; k += 4u) {
                    const __fp16 *ap = a_tile  + (size_t)k * 32u;
                    const __fp16 *bp = b_panel + (size_t)k * 64u;

                    AMX_LDY(amx_ldst_op(0, ap,        1));
                    AMX_LDX(amx_ldst_op(0, bp,        1));
                    AMX_LDX(amx_ldst_op(2, bp + 64u,  1));
                    AMX_LDY(amx_ldst_op(2, ap + 64u,  1));
                    AMX_FMA16(amx_fma16_op(0, 0, 0, 0, 0));
                    AMX_FMA16(amx_fma16_op(1, 0, 1, 0, 0));
                    AMX_LDX(amx_ldst_op(4, bp + 128u, 1));
                    AMX_FMA16(amx_fma16_op(2, 1, 0, 0, 0));
                    AMX_FMA16(amx_fma16_op(3, 1, 1, 0, 0));
                    AMX_LDX(amx_ldst_op(6, bp + 192u, 1));
                    AMX_FMA16(amx_fma16_op(4, 2, 0, 0, 0));
                    AMX_FMA16(amx_fma16_op(5, 2, 1, 0, 0));
                    AMX_FMA16(amx_fma16_op(6, 3, 0, 0, 0));
                    AMX_FMA16(amx_fma16_op(7, 3, 1, 0, 0));
                }

                __fp16 *c_tile = job->C + (size_t)m0 * N + n0;
                for (uint32_t j = 0; j < 32u; ++j) {
                    AMX_STZ(amx_ldst_op(2u * j, c_tile + (size_t)j * N, 1));
                }
            }
        }
    } else {
        for (uint32_t mt = job->mt_begin; mt < job->mt_end; ++mt) {
            const __fp16 *a_tile = job->A_pack + (size_t)mt * K * 32u;
            const uint32_t m0 = mt * 32u;

            for (uint32_t nt = 0; nt < ntiles; ++nt) {
                const uint32_t n0 = nt * 64u;
                const __fp16 *b_col = job->B + n0;

                AMX_LDY(amx_ldst_op(0, a_tile,        1));
                AMX_LDY(amx_ldst_op(2, a_tile + 64u,  1));
                AMX_LDX(amx_ldst_op(0, b_col + 0u * N, 1));
                AMX_LDX(amx_ldst_op(2, b_col + 1u * N, 1));
                AMX_LDX(amx_ldst_op(4, b_col + 2u * N, 1));
                AMX_LDX(amx_ldst_op(6, b_col + 3u * N, 1));

                AMX_FMA16(amx_fma16_op(0, 0, 0, 1, 0));
                AMX_FMA16(amx_fma16_op(1, 0, 1, 1, 0));
                AMX_FMA16(amx_fma16_op(2, 1, 0, 0, 0));
                AMX_FMA16(amx_fma16_op(3, 1, 1, 0, 0));
                AMX_FMA16(amx_fma16_op(4, 2, 0, 0, 0));
                AMX_FMA16(amx_fma16_op(5, 2, 1, 0, 0));
                AMX_FMA16(amx_fma16_op(6, 3, 0, 0, 0));
                AMX_FMA16(amx_fma16_op(7, 3, 1, 0, 0));

                for (uint32_t k = 4u; k < K; k += 4u) {
                    const __fp16 *ap = a_tile + (size_t)k * 32u;
                    const __fp16 *bp = b_col  + (size_t)k * N;

                    AMX_LDY(amx_ldst_op(0, ap,       1));
                    AMX_LDX(amx_ldst_op(0, bp,            1));
                    AMX_LDX(amx_ldst_op(2, bp + 1u * N,   1));
                    AMX_LDY(amx_ldst_op(2, ap + 64u, 1));
                    AMX_FMA16(amx_fma16_op(0, 0, 0, 0, 0));
                    AMX_FMA16(amx_fma16_op(1, 0, 1, 0, 0));
                    AMX_LDX(amx_ldst_op(4, bp + 2u * N,   1));
                    AMX_FMA16(amx_fma16_op(2, 1, 0, 0, 0));
                    AMX_FMA16(amx_fma16_op(3, 1, 1, 0, 0));
                    AMX_LDX(amx_ldst_op(6, bp + 3u * N,   1));
                    AMX_FMA16(amx_fma16_op(4, 2, 0, 0, 0));
                    AMX_FMA16(amx_fma16_op(5, 2, 1, 0, 0));
                    AMX_FMA16(amx_fma16_op(6, 3, 0, 0, 0));
                    AMX_FMA16(amx_fma16_op(7, 3, 1, 0, 0));
                }

                __fp16 *c_tile = job->C + (size_t)m0 * N + n0;
                for (uint32_t j = 0; j < 32u; ++j) {
                    AMX_STZ(amx_ldst_op(2u * j, c_tile + (size_t)j * N, 1));
                }
            }
        }
    }

    AMX_CLR();
    return NULL;
}

static void run_amx_f16_dispatch(const __fp16 *A_pack, const __fp16 *B, __fp16 *C,
                                 uint32_t M, uint32_t N, uint32_t K, int num_threads, int b_packed)
{
    if (num_threads < 1) num_threads = 1;
    if (num_threads > 8) num_threads = 8;
    const uint32_t mtiles = M / 32u;
    if ((uint32_t)num_threads > mtiles) num_threads = (int)mtiles;

    AmxF16Job jobs[8];

    uint32_t base = 0;
    for (int t = 0; t < num_threads; ++t) {
        uint32_t count = mtiles / (uint32_t)num_threads + ((uint32_t)t < (mtiles % (uint32_t)num_threads) ? 1u : 0u);
        jobs[t] = (AmxF16Job){ A_pack, B, C, M, N, K, N, base, base + count, b_packed, 0 };
        base += count;
    }

    amx_pool_run(amx_f16_thread, jobs, sizeof(AmxF16Job), num_threads);
}

void h3_amx_gemm_f16(const __fp16 *A_pack, const __fp16 *B, __fp16 *C,
                     uint32_t M, uint32_t N, uint32_t K, int num_threads)
{
    run_amx_f16_dispatch(A_pack, B, C, M, N, K, num_threads, 0);
}

void h3_amx_gemm_f16_packed(const __fp16 *A_pack, const __fp16 *B_pack, __fp16 *C,
                            uint32_t M, uint32_t N, uint32_t K, int num_threads)
{
    run_amx_f16_dispatch(A_pack, B_pack, C, M, N, K, num_threads, 1);
}

// External pure AArch64 + Apple AMX v2 + NEON assembly micro-kernels (src/amx_kernels.S)
extern void h3_amx_f16_kchunk_tile_asm(const __fp16 *a_tile, const __fp16 *b_panel,
                                       float *acc_f32, uint32_t K, __fp16 *tmp_f16);
extern void h3_amx_matint_i8_kchunk_tile_asm(const int8_t *a_tile, const int8_t *b_panel,
                                             float *acc_f32, uint32_t K, uint32_t k_chunk,
                                             int16_t *tmp_i16, uint32_t rshift);

// ============================================================================
// Worker 1B: Pure .S Assembly Double-Buffered K-Chunked FP16->FP32 AMX_FMA16 GEMM
// ============================================================================
static void *amx_f16_kchunk_thread(void *arg) {
    AmxF16Job *job = (AmxF16Job *)arg;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);

    const uint32_t N = job->N;
    const uint32_t K = job->K;
    const uint32_t ntiles = N / 64u;

    // Tiny L1D-resident accumulators on stack (4 KB f16 + 8 KB f32 = 12 KB << 128 KB L1D!)
    __attribute__((aligned(128))) __fp16 tmp_f16[32 * 64];
    __attribute__((aligned(128))) float  acc_f32[32 * 64];

    AMX_SET();

    for (uint32_t nt = 0; nt < ntiles; ++nt) {
        const uint32_t n0 = nt * 64u;
        const __fp16 *b_panel = job->B + (size_t)nt * K * 64u;

        for (uint32_t mt = job->mt_begin; mt < job->mt_end; ++mt) {
            const __fp16 *a_tile = job->A_pack + (size_t)mt * K * 32u;
            const uint32_t m0 = mt * 32u;

            // Execute pure hand-scheduled double-buffered AArch64 + AMX + NEON .S micro-kernel!
            h3_amx_f16_kchunk_tile_asm(a_tile, b_panel, acc_f32, K, tmp_f16);

            // Convert final FP32 tile back to FP16 and write (or accumulate) into row-major C
            const uint32_t ldC = job->ldC;
            const int accum = job->accumulate;
            __fp16 *c_tile = job->C + (size_t)m0 * ldC + n0;
            for (uint32_t j = 0; j < 32u; ++j) {
                const float *src = acc_f32 + j * 64u;
                __fp16      *dst = c_tile + (size_t)j * ldC;
                if (accum) {
                    for (uint32_t c = 0; c < 64u; c += 8u) {
                        float16x8_t cur = vld1q_f16(dst + c);
                        float32x4_t s0 = vaddq_f32(vcvt_f32_f16(vget_low_f16(cur)),  vld1q_f32(src + c));
                        float32x4_t s1 = vaddq_f32(vcvt_f32_f16(vget_high_f16(cur)), vld1q_f32(src + c + 4u));
                        vst1q_f16(dst + c, vcombine_f16(vcvt_f16_f32(s0), vcvt_f16_f32(s1)));
                    }
                } else {
                    for (uint32_t c = 0; c < 64u; c += 8u) {
                        float16x4_t lo = vcvt_f16_f32(vld1q_f32(src + c));
                        float16x4_t hi = vcvt_f16_f32(vld1q_f32(src + c + 4u));
                        vst1q_f16(dst + c, vcombine_f16(lo, hi));
                    }
                }
            }
        }
    }

    AMX_CLR();
    return NULL;
}

typedef struct {
    const int8_t *A_i8;
    const float  *a_scale;
    const int8_t *B_i8;
    const float  *b_scale;
    __fp16       *C;
    uint32_t      M, N, K, ldC, k_chunk, rshift;
    uint32_t      mt_begin, mt_end;
    int           accumulate;
} AmxI8Job;

static void *amx_i8_matint_thread(void *arg) {
    AmxI8Job *job = (AmxI8Job *)arg;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);

    const uint32_t N = job->N, K = job->K, ldC = job->ldC, kc = job->k_chunk, sh = job->rshift & 7u;
    const uint32_t ntiles = N / 64u;
    const int accum = job->accumulate;
    // Exact unbiased compensation for M1 hardware floor shift (a*b)>>sh:
    //   E[floor(p / 2^sh)] = p / 2^sh - (2^sh - 1) / 2^(sh+1) -> add bias_add, multiply by 2^sh!
    const float sh_mult = (float)(1u << sh);
    const float bias_add = (sh > 0u) ? ((float)((1u << sh) - 1u) / (float)(1u << (sh + 1u)) * (float)K) : 0.0f;
    const float32x4_t vbias = vdupq_n_f32(bias_add);

    __attribute__((aligned(128))) int16_t tmp_i16[64 * 32];
    __attribute__((aligned(128))) float   acc_f32[32 * 64];

    AMX_SET();
    for (uint32_t nt = 0; nt < ntiles; ++nt) {
        const uint32_t n0 = nt * 64u;
        const int8_t *b_panel = job->B_i8 + (size_t)nt * K * 64u;
        const float  *bs      = job->b_scale ? (job->b_scale + n0) : NULL;

        for (uint32_t mt = job->mt_begin; mt < job->mt_end; ++mt) {
            const uint32_t m0 = mt * 32u;
            const int8_t *a_tile = job->A_i8 + (size_t)mt * K * 32u;
            const float  *as     = job->a_scale ? (job->a_scale + m0) : NULL;

            h3_amx_matint_i8_kchunk_tile_asm(a_tile, b_panel, acc_f32, K, kc, tmp_i16, sh);

            __fp16 *c_tile = job->C + (size_t)m0 * ldC + n0;
            for (uint32_t j = 0; j < 32u; ++j) {
                const float *src = acc_f32 + j * 64u;
                __fp16      *dst = c_tile + (size_t)j * ldC;
                float sa = (as ? as[j] : 1.0f) * sh_mult;
                float32x4_t vsa = vdupq_n_f32(sa);
                for (uint32_t c = 0; c < 64u; c += 8u) {
                    float32x4_t v0 = vmulq_f32(vaddq_f32(vld1q_f32(src + c),      vbias), vsa);
                    float32x4_t v1 = vmulq_f32(vaddq_f32(vld1q_f32(src + c + 4u), vbias), vsa);
                    if (bs) {
                        v0 = vmulq_f32(v0, vld1q_f32(bs + c));
                        v1 = vmulq_f32(v1, vld1q_f32(bs + c + 4u));
                    }
                    if (accum) {
                        float16x8_t cur = vld1q_f16(dst + c);
                        v0 = vaddq_f32(v0, vcvt_f32_f16(vget_low_f16(cur)));
                        v1 = vaddq_f32(v1, vcvt_f32_f16(vget_high_f16(cur)));
                    }
                    vst1q_f16(dst + c, vcombine_f16(vcvt_f16_f32(v0), vcvt_f16_f32(v1)));
                }
            }
        }
    }
    AMX_CLR();
    return NULL;
}

void h3_amx_gemm_i8_matint(const int8_t *A_i8, const float *a_scale,
                           const int8_t *B_i8, const float *b_scale,
                           __fp16 *C, uint32_t M, uint32_t N, uint32_t K,
                           uint32_t ldC, uint32_t k_chunk, uint32_t rshift,
                           int accumulate, int num_threads)
{
    if (num_threads < 1) num_threads = 1;
    if (num_threads > 8) num_threads = 8;
    const uint32_t mtiles = M / 32u;
    if ((uint32_t)num_threads > mtiles) num_threads = (int)mtiles;
    if (ldC == 0u) ldC = N;
    if (k_chunk < 8u) k_chunk = 512u;
    k_chunk &= ~7u;

    AmxI8Job jobs[8];
    uint32_t base = 0;
    for (int t = 0; t < num_threads; ++t) {
        uint32_t count = mtiles / (uint32_t)num_threads + ((uint32_t)t < (mtiles % (uint32_t)num_threads) ? 1u : 0u);
        jobs[t] = (AmxI8Job){ A_i8, a_scale, B_i8, b_scale, C, M, N, K, ldC, k_chunk, rshift & 7u, base, base + count, accumulate };
        base += count;
    }
    amx_pool_run(amx_i8_matint_thread, jobs, sizeof(AmxI8Job), num_threads);
}

void h3_amx_gemm_f16_kchunk(const __fp16 *A_pack, const __fp16 *B_pack, __fp16 *C,
                            uint32_t M, uint32_t N, uint32_t K, uint32_t ldC,
                            int accumulate, int num_threads)
{
    if (num_threads < 1) num_threads = 1;
    if (num_threads > 8) num_threads = 8;
    const uint32_t mtiles = M / 32u;
    if ((uint32_t)num_threads > mtiles) num_threads = (int)mtiles;
    if (ldC == 0u) ldC = N;

    AmxF16Job jobs[8];

    uint32_t base = 0;
    for (int t = 0; t < num_threads; ++t) {
        uint32_t count = mtiles / (uint32_t)num_threads + ((uint32_t)t < (mtiles % (uint32_t)num_threads) ? 1u : 0u);
        jobs[t] = (AmxF16Job){ A_pack, B_pack, C, M, N, K, ldC, base, base + count, 1, accumulate };
        base += count;
    }

    amx_pool_run(amx_f16_kchunk_thread, jobs, sizeof(AmxF16Job), num_threads);
}

// ============================================================================
// Worker 2: AMX_FMA16 (FP32 accumulate via bit 62 + STZI, 32x32 tile)
// ============================================================================
typedef struct {
    const __fp16 *A_pack;
    const __fp16 *B;
    float        *C;
    uint32_t      M, N, K;
    uint32_t      mt_begin, mt_end;
} AmxF16Acc32Job;

static void *amx_f16_acc32_thread(void *arg) {
    AmxF16Acc32Job *job = (AmxF16Acc32Job *)arg;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);

    const uint32_t N = job->N;
    const uint32_t K = job->K;
    const uint32_t ntiles = N / 32u;

    AMX_SET();

    for (uint32_t mt = job->mt_begin; mt < job->mt_end; ++mt) {
        const __fp16 *a_tile = job->A_pack + (size_t)mt * K * 32u;
        const uint32_t m0 = mt * 32u;

        for (uint32_t nt = 0; nt < ntiles; ++nt) {
            const uint32_t n0 = nt * 32u;
            const __fp16 *b_col = job->B + n0;

            AMX_LDY(amx_ldst_op(0, a_tile,        1));
            AMX_LDY(amx_ldst_op(2, a_tile + 64u,  1));
            AMX_LDX(amx_ldst_op(0, b_col + 0u * N, 0));
            AMX_LDX(amx_ldst_op(1, b_col + 1u * N, 0));
            AMX_LDX(amx_ldst_op(2, b_col + 2u * N, 0));
            AMX_LDX(amx_ldst_op(3, b_col + 3u * N, 0));

            AMX_FMA16(amx_fma16_op(0, 0, 0, 1, 1));
            AMX_FMA16(amx_fma16_op(1, 1, 0, 0, 1));
            AMX_FMA16(amx_fma16_op(2, 2, 0, 0, 1));
            AMX_FMA16(amx_fma16_op(3, 3, 0, 0, 1));

            for (uint32_t k = 4u; k < K; k += 4u) {
                const __fp16 *ap = a_tile + (size_t)k * 32u;
                const __fp16 *bp = b_col  + (size_t)k * N;

                AMX_LDY(amx_ldst_op(0, ap,       1));
                AMX_LDX(amx_ldst_op(0, bp,            0));
                AMX_LDX(amx_ldst_op(1, bp + 1u * N,   0));
                AMX_LDY(amx_ldst_op(2, ap + 64u, 1));
                AMX_FMA16(amx_fma16_op(0, 0, 0, 0, 1));
                AMX_FMA16(amx_fma16_op(1, 1, 0, 0, 1));
                AMX_LDX(amx_ldst_op(2, bp + 2u * N,   0));
                AMX_LDX(amx_ldst_op(3, bp + 3u * N,   0));
                AMX_FMA16(amx_fma16_op(2, 2, 0, 0, 1));
                AMX_FMA16(amx_fma16_op(3, 3, 0, 0, 1));
            }

            float *c_tile = job->C + (size_t)m0 * N + n0;
            for (uint32_t j = 0; j < 32u; ++j) {
                float *row_ptr = c_tile + (size_t)j * N;
                AMX_STZI(amx_ldst_op(2u * j,      row_ptr,       0));
                AMX_STZI(amx_ldst_op(2u * j + 1u, row_ptr + 16u, 0));
            }
        }
    }

    AMX_CLR();
    return NULL;
}

void h3_amx_gemm_f16_acc32(const __fp16 *A_pack, const __fp16 *B, float *C_f32,
                           uint32_t M, uint32_t N, uint32_t K, int num_threads)
{
    if (num_threads < 1) num_threads = 1;
    if (num_threads > 8) num_threads = 8;
    const uint32_t mtiles = M / 32u;
    if ((uint32_t)num_threads > mtiles) num_threads = (int)mtiles;

    AmxF16Acc32Job jobs[8];

    uint32_t base = 0;
    for (int t = 0; t < num_threads; ++t) {
        uint32_t count = mtiles / (uint32_t)num_threads + ((uint32_t)t < (mtiles % (uint32_t)num_threads) ? 1u : 0u);
        jobs[t] = (AmxF16Acc32Job){ A_pack, B, C_f32, M, N, K, base, base + count };
        base += count;
    }

    amx_pool_run(amx_f16_acc32_thread, jobs, sizeof(AmxF16Acc32Job), num_threads);
}

void h3_accelerate_sgemm(const float *A, const float *B, float *C,
                         uint32_t M, uint32_t N, uint32_t K)
{
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                (int)M, (int)N, (int)K,
                1.0f, A, (int)K, B, (int)N, 0.0f, C, (int)N);
}

// ============================================================================
// Worker 3: Bare-Metal AMX_FMA16 NoPE-32 Semantic Block Scout
//   Zero cblas/GCD thread thrashing! Runs pure AMX_FMA16 (K=32, 32x64 tiles!)
//   directly across all 56 heads + fast O(C log K) binary min-heap top-K!
// ============================================================================
typedef struct {
    const __fp16 *Q_pack; // [H, C_pad/32, 32, 32]
    const __fp16 *K_pack; // [H, C_pad/64, 32, 64]
    __fp16       *scores; // [H, C_pad, C_pad]
    uint16_t     *topk_idx;
    uint32_t      num_cubes;      // padded multiple of 64 for AMX tiling
    uint32_t      real_cubes;     // exact non-padded cube count
    uint32_t      pin_start_cube; // cubes [pin_start_cube .. real_cubes) ALWAYS pinned (audio + text!)
    uint32_t      topk;
    uint32_t      h_begin, h_end;
} NopeScoutAmxJob;

static inline void heap_sift_down(float *hv, uint16_t *hi, uint32_t n, uint32_t i) {
    float v = hv[i];
    uint16_t idx = hi[i];
    for (;;) {
        uint32_t l = (i << 1u) + 1u;
        if (l >= n) break;
        uint32_t r = l + 1u;
        uint32_t sm = (r < n && hv[r] < hv[l]) ? r : l;
        if (v <= hv[sm]) break;
        hv[i] = hv[sm];
        hi[i] = hi[sm];
        i = sm;
    }
    hv[i] = v;
    hi[i] = idx;
}

static void *nope32_scout_amx_thread(void *arg) {
    NopeScoutAmxJob *job = (NopeScoutAmxJob *)arg;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);

    const uint32_t C      = job->num_cubes;
    const uint32_t R      = job->real_cubes;
    const uint32_t P0     = (job->pin_start_cube < R) ? job->pin_start_cube : R;
    const uint32_t mtiles = C / 32u;
    const uint32_t ntiles = C / 64u;
    const uint32_t Ktop   = job->topk;

    float    *hv = (float    *)malloc((size_t)(Ktop + 1u) * sizeof(float));
    uint16_t *hi = (uint16_t *)malloc((size_t)(Ktop + 1u) * sizeof(uint16_t));
    if (!hv || !hi) { free(hv); free(hi); return NULL; }

    AMX_SET();

    for (uint32_t h = job->h_begin; h < job->h_end; ++h) {
        const __fp16 *qh = job->Q_pack + (size_t)h * C * 128u;
        const __fp16 *kh = job->K_pack + (size_t)h * C * 128u;
        __fp16       *sh = job->scores + (size_t)h * C * C;

        // Pure AMX_FMA16 [C, 128] @ [128, C] -> [C, C] in 32x64 tiles (Full RoPE-96 + NoPE-32!)
        for (uint32_t mt = 0; mt < mtiles; ++mt) {
            const __fp16 *a_tile = qh + (size_t)mt * 128u * 32u;
            const uint32_t m0 = mt * 32u;
            for (uint32_t nt = 0; nt < ntiles; ++nt) {
                const __fp16 *b_panel = kh + (size_t)nt * 128u * 64u;
                const uint32_t n0 = nt * 64u;

                AMX_LDY(amx_ldst_op(0, a_tile,        1));
                AMX_LDY(amx_ldst_op(2, a_tile + 64u,  1));
                AMX_LDX(amx_ldst_op(0, b_panel,       1));
                AMX_LDX(amx_ldst_op(2, b_panel + 64u, 1));
                AMX_LDX(amx_ldst_op(4, b_panel + 128u,1));
                AMX_LDX(amx_ldst_op(6, b_panel + 192u,1));

                AMX_FMA16(amx_fma16_op(0, 0, 0, 1, 0));
                AMX_FMA16(amx_fma16_op(1, 0, 1, 1, 0));
                AMX_FMA16(amx_fma16_op(2, 1, 0, 0, 0));
                AMX_FMA16(amx_fma16_op(3, 1, 1, 0, 0));
                AMX_FMA16(amx_fma16_op(4, 2, 0, 0, 0));
                AMX_FMA16(amx_fma16_op(5, 2, 1, 0, 0));
                AMX_FMA16(amx_fma16_op(6, 3, 0, 0, 0));
                AMX_FMA16(amx_fma16_op(7, 3, 1, 0, 0));

                for (uint32_t k = 4u; k < 128u; k += 4u) {
                    const __fp16 *ap = a_tile  + (size_t)k * 32u;
                    const __fp16 *bp = b_panel + (size_t)k * 64u;
                    AMX_LDY(amx_ldst_op(0, ap,        1));
                    AMX_LDY(amx_ldst_op(2, ap + 64u,  1));
                    AMX_LDX(amx_ldst_op(0, bp,        1));
                    AMX_LDX(amx_ldst_op(2, bp + 64u,  1));
                    AMX_LDX(amx_ldst_op(4, bp + 128u, 1));
                    AMX_LDX(amx_ldst_op(6, bp + 192u, 1));

                    AMX_FMA16(amx_fma16_op(0, 0, 0, 0, 0));
                    AMX_FMA16(amx_fma16_op(1, 0, 1, 0, 0));
                    AMX_FMA16(amx_fma16_op(2, 1, 0, 0, 0));
                    AMX_FMA16(amx_fma16_op(3, 1, 1, 0, 0));
                    AMX_FMA16(amx_fma16_op(4, 2, 0, 0, 0));
                    AMX_FMA16(amx_fma16_op(5, 2, 1, 0, 0));
                    AMX_FMA16(amx_fma16_op(6, 3, 0, 0, 0));
                    AMX_FMA16(amx_fma16_op(7, 3, 1, 0, 0));
                }

                __fp16 *c_tile = sh + (size_t)m0 * C + n0;
                for (uint32_t j = 0; j < 32u; ++j) {
                    AMX_STZ(amx_ldst_op(2u * j, c_tile + (size_t)j * C, 1));
                }
            }
        }

        // Exact Pinned + Real-Cube Top-K Selection (NEVER selects padded cubes >= R!)
        uint16_t *out_h = job->topk_idx + (size_t)h * C * Ktop;
        for (uint32_t q = 0; q < R; ++q) {
            const __fp16 *row = sh + (size_t)q * C;
            uint16_t *dst = out_h + (size_t)q * Ktop;
            uint32_t pinned = 0u;

            // 1. Always pin ALL audio + text cubes [P0 .. R) so every query sees full prompt & audio!
            for (uint32_t c = P0; c < R && pinned < Ktop; ++c) {
                dst[pinned++] = (uint16_t)c;
            }
            // 2. Always pin local 3D Morton cube neighborhood (q, q-1, q+1) inside video range [0 .. P0)
            uint32_t loc[3];
            uint32_t nloc = 0u;
            if (q < P0) {
                loc[nloc++] = q;
                if (q > 0u)      loc[nloc++] = q - 1u;
                if (q + 1u < P0) loc[nloc++] = q + 1u;
            }
            for (uint32_t i = 0; i < nloc && pinned < Ktop; ++i) {
                dst[pinned++] = (uint16_t)loc[i];
            }

            // 3. Fill remaining (Ktop - pinned) slots via min-heap over unpinned video cubes [0 .. P0)
            uint32_t rem = Ktop - pinned;
            if (rem > 0u) {
                uint32_t hsz = 0u;
                for (uint32_t j = 0; j < P0; ++j) {
                    int is_loc = 0;
                    for (uint32_t i = 0; i < nloc; ++i) {
                        if (j == loc[i]) { is_loc = 1; break; }
                    }
                    if (is_loc) continue;
                    float v = (float)row[j];
                    if (hsz < rem) {
                        hv[hsz] = v;
                        hi[hsz] = (uint16_t)j;
                        hsz++;
                        if (hsz == rem) {
                            for (int i = (int)(rem / 2u) - 1; i >= 0; --i)
                                heap_sift_down(hv, hi, rem, (uint32_t)i);
                        }
                    } else if (v > hv[0]) {
                        hv[0] = v;
                        hi[0] = (uint16_t)j;
                        heap_sift_down(hv, hi, rem, 0u);
                    }
                }
                for (uint32_t i = 0; i < hsz; ++i) dst[pinned++] = hi[i];
            }
            while (pinned < Ktop) dst[pinned++] = (uint16_t)R;
        }
    }

    AMX_CLR();
    free(hv);
    free(hi);
    return NULL;
}

void h3_nope32_scout_amx(const __fp16 *Q_nope_pack, const __fp16 *K_nope_pack,
                         __fp16 *scores_scratch, uint16_t *topk_idx,
                         uint32_t H, uint32_t pad_cubes, uint32_t real_cubes,
                         uint32_t pin_start_cube, uint32_t topk,
                         int num_threads)
{
    if (num_threads < 1) num_threads = 1;
    if (num_threads > 8) num_threads = 8;
    if (real_cubes == 0u || real_cubes > pad_cubes) real_cubes = pad_cubes;
    if (topk > real_cubes) topk = real_cubes;

    NopeScoutAmxJob jobs[8];

    uint32_t base = 0;
    for (int t = 0; t < num_threads; ++t) {
        uint32_t count = H / (uint32_t)num_threads + ((uint32_t)t < (H % (uint32_t)num_threads) ? 1u : 0u);
        jobs[t] = (NopeScoutAmxJob){ Q_nope_pack, K_nope_pack, scores_scratch, topk_idx,
                                     pad_cubes, real_cubes, pin_start_cube, topk, base, base + count };
        base += count;
    }

    amx_pool_run(nope32_scout_amx_thread, jobs, sizeof(NopeScoutAmxJob), num_threads);
}

// ============================================================================
// Worker 3B: SVG-EAR (ECCV 2026) Error-Aware Top-K Selector (FP32 err_scores)
// ============================================================================
typedef struct {
    const float *err_scores; // [H, pad_cubes, pad_cubes]
    uint16_t    *topk_idx;   // [H, pad_cubes, topk]
    uint32_t     pad_cubes;
    uint32_t     real_cubes;
    uint32_t     pin_start_cube;
    uint32_t     topk;
    uint32_t     h_begin, h_end;
} EarSelectJob;

static void *svgear_select_thread(void *arg) {
    EarSelectJob *job = (EarSelectJob *)arg;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);

    const uint32_t C    = job->pad_cubes;
    const uint32_t R    = job->real_cubes;
    const uint32_t P0   = (job->pin_start_cube < R) ? job->pin_start_cube : R;
    const uint32_t Ktop = job->topk;

    float    *hv = (float    *)malloc((size_t)(Ktop + 1u) * sizeof(float));
    uint16_t *hi = (uint16_t *)malloc((size_t)(Ktop + 1u) * sizeof(uint16_t));
    if (!hv || !hi) { free(hv); free(hi); return NULL; }

    for (uint32_t h = job->h_begin; h < job->h_end; ++h) {
        const float *eh = job->err_scores + (size_t)h * C * C;
        uint16_t    *oh = job->topk_idx   + (size_t)h * C * Ktop;

        for (uint32_t q = 0; q < R; ++q) {
            const float *row = eh + (size_t)q * C;
            uint16_t    *dst = oh + (size_t)q * Ktop;
            uint32_t pinned = 0u;

            // 1. Always pin ALL audio + text + vision + keyframe cubes [P0 .. R)
            for (uint32_t c = P0; c < R && pinned < Ktop; ++c) dst[pinned++] = (uint16_t)c;

            // 2. Always pin local 3D Morton cube neighborhood (q, q-1, q+1) inside video [0 .. P0)
            uint32_t loc[3], nloc = 0u;
            if (q < P0) {
                loc[nloc++] = q;
                if (q > 0u)      loc[nloc++] = q - 1u;
                if (q + 1u < P0) loc[nloc++] = q + 1u;
            }
            for (uint32_t i = 0; i < nloc && pinned < Ktop; ++i) dst[pinned++] = (uint16_t)loc[i];

            // 3. Fill remaining budget with video cubes having HIGHEST SVG-EAR compensation error!
            uint32_t rem = Ktop - pinned;
            if (rem > 0u && q < P0) {
                uint32_t hsz = 0u;
                for (uint32_t j = 0; j < P0; ++j) {
                    int is_loc = 0;
                    for (uint32_t i = 0; i < nloc; ++i) {
                        if (j == loc[i]) { is_loc = 1; break; }
                    }
                    if (is_loc) continue;
                    float v = row[j];
                    if (hsz < rem) {
                        hv[hsz] = v;
                        hi[hsz] = (uint16_t)j;
                        hsz++;
                        if (hsz == rem) {
                            for (int i = (int)(rem / 2u) - 1; i >= 0; --i)
                                heap_sift_down(hv, hi, rem, (uint32_t)i);
                        }
                    } else if (v > hv[0]) {
                        hv[0] = v;
                        hi[0] = (uint16_t)j;
                        heap_sift_down(hv, hi, rem, 0u);
                    }
                }
                for (uint32_t i = 0; i < hsz; ++i) dst[pinned++] = hi[i];
            }
            while (pinned < Ktop) dst[pinned++] = (uint16_t)R;
        }
    }

    free(hv);
    free(hi);
    return NULL;
}

void h3_svgear_select_topk_cpu(const float *err_scores, uint16_t *topk_idx,
                               uint32_t H, uint32_t pad_cubes, uint32_t real_cubes,
                               uint32_t pin_start_cube, uint32_t topk,
                               int num_threads)
{
    if (num_threads < 1) num_threads = 1;
    if (num_threads > 8) num_threads = 8;
    if (real_cubes == 0u || real_cubes > pad_cubes) real_cubes = pad_cubes;
    if (topk > real_cubes) topk = real_cubes;

    EarSelectJob jobs[8];
    uint32_t base = 0;
    for (int t = 0; t < num_threads; ++t) {
        uint32_t cnt = H / (uint32_t)num_threads + ((uint32_t)t < (H % (uint32_t)num_threads) ? 1u : 0u);
        jobs[t] = (EarSelectJob){ err_scores, topk_idx, pad_cubes, real_cubes, pin_start_cube, topk, base, base + cnt };
        base += cnt;
    }
    amx_pool_run(svgear_select_thread, jobs, sizeof(EarSelectJob), num_threads);
}

// ============================================================================
// Worker 4: Bare-Metal Dual-AMX Exact Dense FlashAttention-2 (D=128, BQ=32, BK=64)
//   - Runs heads [h_begin..h_end) concurrently with Metal GPU heads [0..h_begin)!
//   - Processes 1 head at a time across all 8 P-core threads so K_pack + V_hm
//     (~4.8 MB at S=9472) stay 100% hot in Apple M1 Pro's 12 MB L2 cache!
//   - Degree-5 NEON minimax exp2 (<2e-7 rel err) + FP32 O accumulator!
// ============================================================================
static inline float32x4_t neon_exp2_f32(float32x4_t x) {
    // Clamp to avoid denormal / underflow bit-wrap
    x = vmaxq_f32(x, vdupq_n_f32(-126.0f));
    x = vminq_f32(x, vdupq_n_f32(0.0f));
    float32x4_t n = vrndnq_f32(x);
    float32x4_t f = vsubq_f32(x, n); // f in [-0.5, 0.5]
    // 2^f via Horner degree-5 Taylor/minimax (<2e-7 max rel err!)
    float32x4_t p = vdupq_n_f32(0.00133335581f);
    p = vfmaq_f32(vdupq_n_f32(0.00961812911f), p, f);
    p = vfmaq_f32(vdupq_n_f32(0.05550410866f), p, f);
    p = vfmaq_f32(vdupq_n_f32(0.24022650696f), p, f);
    p = vfmaq_f32(vdupq_n_f32(0.69314718056f), p, f);
    p = vfmaq_f32(vdupq_n_f32(1.0f),           p, f);
    int32x4_t ni = vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127));
    float32x4_t pow2n = vreinterpretq_f32_s32(vshlq_n_s32(ni, 23));
    return vmulq_f32(p, pow2n);
}

static inline void neon_transpose_8x8_f16(const __fp16 *src, size_t src_stride,
                                          __fp16 *dst, size_t dst_stride)
{
    uint16x8_t r0 = vld1q_u16((const uint16_t *)(src + 0u * src_stride));
    uint16x8_t r1 = vld1q_u16((const uint16_t *)(src + 1u * src_stride));
    uint16x8_t r2 = vld1q_u16((const uint16_t *)(src + 2u * src_stride));
    uint16x8_t r3 = vld1q_u16((const uint16_t *)(src + 3u * src_stride));
    uint16x8_t r4 = vld1q_u16((const uint16_t *)(src + 4u * src_stride));
    uint16x8_t r5 = vld1q_u16((const uint16_t *)(src + 5u * src_stride));
    uint16x8_t r6 = vld1q_u16((const uint16_t *)(src + 6u * src_stride));
    uint16x8_t r7 = vld1q_u16((const uint16_t *)(src + 7u * src_stride));

    uint16x8_t a0 = vtrn1q_u16(r0, r1), a1 = vtrn2q_u16(r0, r1);
    uint16x8_t a2 = vtrn1q_u16(r2, r3), a3 = vtrn2q_u16(r2, r3);
    uint16x8_t a4 = vtrn1q_u16(r4, r5), a5 = vtrn2q_u16(r4, r5);
    uint16x8_t a6 = vtrn1q_u16(r6, r7), a7 = vtrn2q_u16(r6, r7);

    uint32x4_t b0 = vtrn1q_u32(vreinterpretq_u32_u16(a0), vreinterpretq_u32_u16(a2));
    uint32x4_t b1 = vtrn2q_u32(vreinterpretq_u32_u16(a0), vreinterpretq_u32_u16(a2));
    uint32x4_t b2 = vtrn1q_u32(vreinterpretq_u32_u16(a1), vreinterpretq_u32_u16(a3));
    uint32x4_t b3 = vtrn2q_u32(vreinterpretq_u32_u16(a1), vreinterpretq_u32_u16(a3));
    uint32x4_t b4 = vtrn1q_u32(vreinterpretq_u32_u16(a4), vreinterpretq_u32_u16(a6));
    uint32x4_t b5 = vtrn2q_u32(vreinterpretq_u32_u16(a4), vreinterpretq_u32_u16(a6));
    uint32x4_t b6 = vtrn1q_u32(vreinterpretq_u32_u16(a5), vreinterpretq_u32_u16(a7));
    uint32x4_t b7 = vtrn2q_u32(vreinterpretq_u32_u16(a5), vreinterpretq_u32_u16(a7));

    uint64x2_t c0 = vtrn1q_u64(vreinterpretq_u64_u32(b0), vreinterpretq_u64_u32(b4));
    uint64x2_t c4 = vtrn2q_u64(vreinterpretq_u64_u32(b0), vreinterpretq_u64_u32(b4));
    uint64x2_t c1 = vtrn1q_u64(vreinterpretq_u64_u32(b2), vreinterpretq_u64_u32(b6));
    uint64x2_t c5 = vtrn2q_u64(vreinterpretq_u64_u32(b2), vreinterpretq_u64_u32(b6));
    uint64x2_t c2 = vtrn1q_u64(vreinterpretq_u64_u32(b1), vreinterpretq_u64_u32(b5));
    uint64x2_t c6 = vtrn2q_u64(vreinterpretq_u64_u32(b1), vreinterpretq_u64_u32(b5));
    uint64x2_t c3 = vtrn1q_u64(vreinterpretq_u64_u32(b3), vreinterpretq_u64_u32(b7));
    uint64x2_t c7 = vtrn2q_u64(vreinterpretq_u64_u32(b3), vreinterpretq_u64_u32(b7));

    vst1q_u16((uint16_t *)(dst + 0u * dst_stride), vreinterpretq_u16_u64(c0));
    vst1q_u16((uint16_t *)(dst + 1u * dst_stride), vreinterpretq_u16_u64(c1));
    vst1q_u16((uint16_t *)(dst + 2u * dst_stride), vreinterpretq_u16_u64(c2));
    vst1q_u16((uint16_t *)(dst + 3u * dst_stride), vreinterpretq_u16_u64(c3));
    vst1q_u16((uint16_t *)(dst + 4u * dst_stride), vreinterpretq_u16_u64(c4));
    vst1q_u16((uint16_t *)(dst + 5u * dst_stride), vreinterpretq_u16_u64(c5));
    vst1q_u16((uint16_t *)(dst + 6u * dst_stride), vreinterpretq_u16_u64(c6));
    vst1q_u16((uint16_t *)(dst + 7u * dst_stride), vreinterpretq_u16_u64(c7));
}

typedef struct {
    const __fp16   *Q_h;     // [S, 128]
    const __fp16   *K_pack;  // [K_tiles, 128, 64]
    const __fp16   *V_pack;  // [K_tiles, 2, 64, 64] sequential 128B AMX panels (pre-padded!)
    const uint16_t *topk_idx; // Optional: [H, pad_cubes, topk_cubes] (NULL = dense!)
    const __fp16   *K_sum_h; // Optional SVG-EAR centroids [pad_cubes, 128]
    const __fp16   *V_sum_h; // Optional SVG-EAR centroids [pad_cubes, 128]
    __fp16         *O_out;   // [S, num_heads * 128]
    uint32_t        seq_len;
    uint32_t        num_heads;
    uint32_t        head_idx;
    uint32_t        pad_cubes;
    uint32_t        topk_cubes;
    uint32_t        pin_start_tok;
    uint32_t        qt_begin, qt_end;
    float           inv_sqrt_d;
    float           out_scale;
    uint32_t        prompt_k0;
    uint32_t        prompt_k1;
    uint32_t        prompt_q_end;
    float           prompt_bias_log2e;
} AmxFlashHeadJob;

static void *amx_flash_head_thread(void *arg) {
    AmxFlashHeadJob *job = (AmxFlashHeadJob *)arg;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);

    const uint32_t S       = job->seq_len;
    const uint32_t ktiles  = (S + 63u) / 64u;
    const uint32_t oStride = job->num_heads * 128u;
    const uint32_t hOff    = job->head_idx * 128u;
    const float    inv_sd  = job->inv_sqrt_d;
    const float    log2e   = 1.4426950408889634f;

    // 100% L1D-resident working tiles (~52 KB << 128 KB L1D!)
    __attribute__((aligned(128))) __fp16 Qp[128 * 32];     // 8 KB
    __attribute__((aligned(128))) __fp16 S_f16[32 * 64];   // 4 KB
    __attribute__((aligned(128))) __fp16 P_row[32 * 64];   // 4 KB contiguous NEON output
    __attribute__((aligned(128))) __fp16 Pp[64 * 32];      // 4 KB NEON-transposed AMX input
    __attribute__((aligned(128))) __fp16 dO_f16[32 * 64];  // 4 KB
    __attribute__((aligned(128))) __fp16 V_pad[64 * 128];  // 16 KB (used only by EAR centroid tail)
    __attribute__((aligned(128))) float  O_f32[32 * 128];  // 16 KB
    __attribute__((aligned(64)))  float  row_m[32];
    __attribute__((aligned(64)))  float  row_l[32];

    AMX_SET();

    for (uint32_t qt = job->qt_begin; qt < job->qt_end; ++qt) {
        const uint32_t q0 = qt * 32u;
        const uint32_t valid_q = (q0 + 32u <= S) ? 32u : (S - q0);

        // Pack & pre-scale Q[q0..q0+31, 0..127] * (1/sqrt(128)) -> Qp[128, 32] via NEON 8x8 transpose!
        __attribute__((aligned(128))) __fp16 Q_sc[32 * 128];
        const float32x4_t v_isd = vdupq_n_f32(inv_sd);
        for (uint32_t r = 0; r < valid_q; ++r) {
            const __fp16 *qr = job->Q_h + (size_t)(q0 + r) * 128u;
            __fp16       *qd = Q_sc + r * 128u;
            for (uint32_t d = 0; d < 128u; d += 8u) {
                float16x8_t h = vld1q_f16(qr + d);
                float16x4_t lo = vcvt_f16_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(h)),  v_isd));
                float16x4_t hi = vcvt_f16_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(h)), v_isd));
                vst1q_f16(qd + d, vcombine_f16(lo, hi));
            }
        }
        if (valid_q < 32u) memset(Q_sc + valid_q * 128u, 0, (32u - valid_q) * 128u * sizeof(__fp16));
        for (uint32_t rb = 0; rb < 32u; rb += 8u) {
            for (uint32_t db = 0; db < 128u; db += 8u) {
                neon_transpose_8x8_f16(Q_sc + rb * 128u + db, 128u, Qp + db * 32u + rb, 32u);
            }
        }

        memset(O_f32, 0, sizeof(O_f32));
        for (uint32_t r = 0; r < 32u; ++r) { row_m[r] = -1e20f; row_l[r] = 0.0f; }

        const int is_sparse = (job->topk_idx != NULL && job->topk_cubes > 0u &&
                               (job->pin_start_tok == 0u || (q0 + 31u) < job->pin_start_tok));
        const uint32_t q_cube = q0 >> 6u;
        const uint16_t *sel = is_sparse
            ? (job->topk_idx + ((size_t)job->head_idx * job->pad_cubes + q_cube) * job->topk_cubes)
            : NULL;
        const uint32_t num_iters = is_sparse ? job->topk_cubes : ktiles;

        // Fast exact-dense BK=128 double-K path: halves AMX_STZ, O_f32 rescaling, and NEON FP32 flushes!
        __attribute__((aligned(128))) __fp16 S_f16_1[32 * 64];
        __attribute__((aligned(128))) __fp16 P_row_1[32 * 64];
        __attribute__((aligned(128))) __fp16 Pp_1[64 * 32];

        for (uint32_t it = 0; it < num_iters; ) {
            const uint32_t kt = is_sparse ? (uint32_t)sel[it] : it;
            if (kt >= ktiles) { it++; continue; }
            const uint32_t k0 = kt * 64u;
            const uint32_t valid_k = (k0 + 64u <= S) ? 64u : (S - k0);
            uint32_t kt1 = ktiles;
            if (it + 1u < num_iters) kt1 = is_sparse ? (uint32_t)sel[it + 1u] : (it + 1u);
            const int do_pair = (kt1 < ktiles && valid_k == 64u && (kt1 * 64u + 64u <= S) &&
                                 (job->prompt_bias_log2e == 0.0f || !is_sparse));

            // 1. S_f16[32 x 64] = Q @ K[kt]^T (+ S_f16_1 = Q @ K[kt1]^T when do_pair!)
            const uint32_t pair_n = do_pair ? 2u : 1u;
            for (uint32_t pi = 0; pi < pair_n; ++pi) {
                const uint32_t kti = (pi == 0u) ? kt : kt1;
                const __fp16 *Kp = job->K_pack + (size_t)kti * 128u * 64u;
                __fp16 *S_dst = (pi == 0u) ? S_f16 : S_f16_1;
                AMX_LDY(amx_ldst_op(0, Qp,        1));
                AMX_LDY(amx_ldst_op(2, Qp + 64u,  1));
                AMX_LDX(amx_ldst_op(0, Kp,        1));
                AMX_LDX(amx_ldst_op(2, Kp + 64u,  1));
                AMX_LDX(amx_ldst_op(4, Kp + 128u, 1));
                AMX_LDX(amx_ldst_op(6, Kp + 192u, 1));

                AMX_FMA16(amx_fma16_op(0, 0, 0, 1, 0));
                AMX_FMA16(amx_fma16_op(1, 0, 1, 1, 0));
                AMX_FMA16(amx_fma16_op(2, 1, 0, 0, 0));
                AMX_FMA16(amx_fma16_op(3, 1, 1, 0, 0));
                AMX_FMA16(amx_fma16_op(4, 2, 0, 0, 0));
                AMX_FMA16(amx_fma16_op(5, 2, 1, 0, 0));
                AMX_FMA16(amx_fma16_op(6, 3, 0, 0, 0));
                AMX_FMA16(amx_fma16_op(7, 3, 1, 0, 0));

                for (uint32_t d = 4u; d < 128u; d += 4u) {
                    const __fp16 *ap = Qp + (size_t)d * 32u;
                    const __fp16 *bp = Kp + (size_t)d * 64u;
                    AMX_LDY(amx_ldst_op(0, ap,        1));
                    AMX_LDX(amx_ldst_op(0, bp,        1));
                    AMX_LDX(amx_ldst_op(2, bp + 64u,  1));
                    AMX_LDY(amx_ldst_op(2, ap + 64u,  1));
                    AMX_FMA16(amx_fma16_op(0, 0, 0, 0, 0));
                    AMX_FMA16(amx_fma16_op(1, 0, 1, 0, 0));
                    AMX_LDX(amx_ldst_op(4, bp + 128u, 1));
                    AMX_FMA16(amx_fma16_op(2, 1, 0, 0, 0));
                    AMX_FMA16(amx_fma16_op(3, 1, 1, 0, 0));
                    AMX_LDX(amx_ldst_op(6, bp + 192u, 1));
                    AMX_FMA16(amx_fma16_op(4, 2, 0, 0, 0));
                    AMX_FMA16(amx_fma16_op(5, 2, 1, 0, 0));
                    AMX_FMA16(amx_fma16_op(6, 3, 0, 0, 0));
                    AMX_FMA16(amx_fma16_op(7, 3, 1, 0, 0));
                }
                for (uint32_t j = 0; j < 32u; ++j) {
                    AMX_STZ(amx_ldst_op(2u * j, S_dst + j * 64u, 1));
                }
            }

            // 2. Vectorized NEON Online Softmax over 128 (do_pair) or 64 keys!
            const float32x4_t v_sc = vdupq_n_f32(log2e);
            const float32x4_t v_lo = vdupq_n_f32(-60000.0f);
            const float32x4_t v_hi = vdupq_n_f32(60000.0f);
            const uint32_t span_k = do_pair ? 128u : valid_k;
            const float pb_val = (job->prompt_bias_log2e != 0.0f && job->prompt_k0 < job->prompt_k1 &&
                                  k0 + span_k > job->prompt_k0 && k0 < job->prompt_k1)
                                 ? job->prompt_bias_log2e : 0.0f;

            if (do_pair) {
                int any_contrib = 0;
                for (uint32_t r = 0; r < valid_q; ++r) {
                    const __fp16 *sr0 = S_f16   + r * 64u;
                    const __fp16 *sr1 = S_f16_1 + r * 64u;
                    __fp16       *pr0 = P_row   + r * 64u;
                    __fp16       *pr1 = P_row_1 + r * 64u;
                    float s_buf[128];
                    float32x4_t vmax_v = vdupq_n_f32(-1e20f);
                    const int row_pb = (pb_val != 0.0f && (q0 + r) < job->prompt_q_end);
                    if (!row_pb) {
                        for (uint32_t c = 0; c < 64u; c += 8u) {
                            float16x8_t h0 = vld1q_f16(sr0 + c);
                            float32x4_t a0 = vminq_f32(vmaxq_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(h0)),  v_sc), v_lo), v_hi);
                            float32x4_t a1 = vminq_f32(vmaxq_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(h0)), v_sc), v_lo), v_hi);
                            vst1q_f32(s_buf + c,      a0);
                            vst1q_f32(s_buf + c + 4u, a1);
                            float16x8_t h1 = vld1q_f16(sr1 + c);
                            float32x4_t b0 = vminq_f32(vmaxq_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(h1)),  v_sc), v_lo), v_hi);
                            float32x4_t b1 = vminq_f32(vmaxq_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(h1)), v_sc), v_lo), v_hi);
                            vst1q_f32(s_buf + 64u + c,      b0);
                            vst1q_f32(s_buf + 64u + c + 4u, b1);
                            vmax_v = vmaxq_f32(vmax_v, vmaxq_f32(vmaxq_f32(a0, a1), vmaxq_f32(b0, b1)));
                        }
                    } else {
                        for (uint32_t c = 0; c < 128u; ++c) {
                            float sv = (float)((c < 64u) ? sr0[c] : sr1[c - 64u]) * log2e;
                            uint32_t ka = k0 + c;
                            if (ka >= job->prompt_k0 && ka < job->prompt_k1) sv += pb_val;
                            if (sv > 60000.0f) sv = 60000.0f;
                            if (sv < -60000.0f) sv = -60000.0f;
                            s_buf[c] = sv;
                        }
                        for (uint32_t c = 0; c < 128u; c += 4u)
                            vmax_v = vmaxq_f32(vmax_v, vld1q_f32(s_buf + c));
                    }
                    float m_blk = vmaxvq_f32(vmax_v);
                    float m_old = row_m[r];
                    if (m_blk <= m_old - 24.0f) {
                        memset(pr0, 0, 64u * sizeof(__fp16));
                        memset(pr1, 0, 64u * sizeof(__fp16));
                        continue;
                    }
                    any_contrib = 1;
                    float m_new = (m_blk > m_old) ? m_blk : m_old;
                    float alpha = (m_old > -1e15f) ? exp2f(m_old - m_new) : 0.0f;
                    if (alpha != 1.0f && it > 0u) {
                        float *orow = O_f32 + r * 128u;
                        float32x4_t va = vdupq_n_f32(alpha);
                        for (uint32_t d = 0; d < 128u; d += 16u) {
                            vst1q_f32(orow + d +  0u, vmulq_f32(vld1q_f32(orow + d +  0u), va));
                            vst1q_f32(orow + d +  4u, vmulq_f32(vld1q_f32(orow + d +  4u), va));
                            vst1q_f32(orow + d +  8u, vmulq_f32(vld1q_f32(orow + d +  8u), va));
                            vst1q_f32(orow + d + 12u, vmulq_f32(vld1q_f32(orow + d + 12u), va));
                        }
                    }
                    float32x4_t vmn = vdupq_n_f32(m_new);
                    float32x4_t vsum = vdupq_n_f32(0.0f);
                    for (uint32_t c = 0; c < 64u; c += 8u) {
                        float32x4_t p0 = neon_exp2_f32(vsubq_f32(vld1q_f32(s_buf + c),             vmn));
                        float32x4_t p1 = neon_exp2_f32(vsubq_f32(vld1q_f32(s_buf + c + 4u),        vmn));
                        float32x4_t p2 = neon_exp2_f32(vsubq_f32(vld1q_f32(s_buf + 64u + c),       vmn));
                        float32x4_t p3 = neon_exp2_f32(vsubq_f32(vld1q_f32(s_buf + 64u + c + 4u),  vmn));
                        vsum = vaddq_f32(vsum, vaddq_f32(vaddq_f32(p0, p1), vaddq_f32(p2, p3)));
                        vst1q_f16(pr0 + c, vcombine_f16(vcvt_f16_f32(p0), vcvt_f16_f32(p1)));
                        vst1q_f16(pr1 + c, vcombine_f16(vcvt_f16_f32(p2), vcvt_f16_f32(p3)));
                    }
                    row_l[r] = row_l[r] * alpha + vaddvq_f32(vsum);
                    row_m[r] = m_new;
                }
                if (!any_contrib) { it += 2u; continue; }
                if (valid_q < 32u) {
                    memset(P_row   + valid_q * 64u, 0, (32u - valid_q) * 64u * sizeof(__fp16));
                    memset(P_row_1 + valid_q * 64u, 0, (32u - valid_q) * 64u * sizeof(__fp16));
                }
                for (uint32_t rb = 0; rb < 32u; rb += 8u) {
                    for (uint32_t cb = 0; cb < 64u; cb += 8u) {
                        neon_transpose_8x8_f16(P_row   + rb * 64u + cb, 64u, Pp   + cb * 32u + rb, 32u);
                        neon_transpose_8x8_f16(P_row_1 + rb * 64u + cb, 64u, Pp_1 + cb * 32u + rb, 32u);
                    }
                }
                // Single K=128 AMX_FMA16 pass per dh=0,1 -> halves AMX_STZ & O_f32 NEON flushes!
                for (uint32_t dh = 0; dh < 2u; ++dh) {
                    const __fp16 *Vp0 = job->V_pack + ((size_t)kt  * 2u + dh) * 64u * 64u;
                    const __fp16 *Vp1 = job->V_pack + ((size_t)kt1 * 2u + dh) * 64u * 64u;
                    AMX_LDY(amx_ldst_op(0, Pp,        1));
                    AMX_LDY(amx_ldst_op(2, Pp + 64u,  1));
                    AMX_LDX(amx_ldst_op(0, Vp0,       1));
                    AMX_LDX(amx_ldst_op(2, Vp0 + 64u, 1));
                    AMX_LDX(amx_ldst_op(4, Vp0 + 128u,1));
                    AMX_LDX(amx_ldst_op(6, Vp0 + 192u,1));
                    AMX_FMA16(amx_fma16_op(0, 0, 0, 1, 0));
                    AMX_FMA16(amx_fma16_op(1, 0, 1, 1, 0));
                    AMX_FMA16(amx_fma16_op(2, 1, 0, 0, 0));
                    AMX_FMA16(amx_fma16_op(3, 1, 1, 0, 0));
                    AMX_FMA16(amx_fma16_op(4, 2, 0, 0, 0));
                    AMX_FMA16(amx_fma16_op(5, 2, 1, 0, 0));
                    AMX_FMA16(amx_fma16_op(6, 3, 0, 0, 0));
                    AMX_FMA16(amx_fma16_op(7, 3, 1, 0, 0));
                    for (uint32_t k = 4u; k < 64u; k += 4u) {
                        const __fp16 *ap = Pp  + (size_t)k * 32u;
                        const __fp16 *vp = Vp0 + (size_t)k * 64u;
                        AMX_LDY(amx_ldst_op(0, ap,       1));
                        AMX_LDX(amx_ldst_op(0, vp,       1));
                        AMX_LDX(amx_ldst_op(2, vp + 64u, 1));
                        AMX_LDY(amx_ldst_op(2, ap + 64u, 1));
                        AMX_FMA16(amx_fma16_op(0, 0, 0, 0, 0));
                        AMX_FMA16(amx_fma16_op(1, 0, 1, 0, 0));
                        AMX_LDX(amx_ldst_op(4, vp + 128u,1));
                        AMX_FMA16(amx_fma16_op(2, 1, 0, 0, 0));
                        AMX_FMA16(amx_fma16_op(3, 1, 1, 0, 0));
                        AMX_LDX(amx_ldst_op(6, vp + 192u,1));
                        AMX_FMA16(amx_fma16_op(4, 2, 0, 0, 0));
                        AMX_FMA16(amx_fma16_op(5, 2, 1, 0, 0));
                        AMX_FMA16(amx_fma16_op(6, 3, 0, 0, 0));
                        AMX_FMA16(amx_fma16_op(7, 3, 1, 0, 0));
                    }
                    // Continue directly into second 64-key tile (skip_z = 0 -> accumulates in Z!)
                    for (uint32_t k = 0u; k < 64u; k += 4u) {
                        const __fp16 *ap = Pp_1 + (size_t)k * 32u;
                        const __fp16 *vp = Vp1  + (size_t)k * 64u;
                        AMX_LDY(amx_ldst_op(0, ap,       1));
                        AMX_LDX(amx_ldst_op(0, vp,       1));
                        AMX_LDX(amx_ldst_op(2, vp + 64u, 1));
                        AMX_LDY(amx_ldst_op(2, ap + 64u, 1));
                        AMX_FMA16(amx_fma16_op(0, 0, 0, 0, 0));
                        AMX_FMA16(amx_fma16_op(1, 0, 1, 0, 0));
                        AMX_LDX(amx_ldst_op(4, vp + 128u,1));
                        AMX_FMA16(amx_fma16_op(2, 1, 0, 0, 0));
                        AMX_FMA16(amx_fma16_op(3, 1, 1, 0, 0));
                        AMX_LDX(amx_ldst_op(6, vp + 192u,1));
                        AMX_FMA16(amx_fma16_op(4, 2, 0, 0, 0));
                        AMX_FMA16(amx_fma16_op(5, 2, 1, 0, 0));
                        AMX_FMA16(amx_fma16_op(6, 3, 0, 0, 0));
                        AMX_FMA16(amx_fma16_op(7, 3, 1, 0, 0));
                    }
                    for (uint32_t j = 0; j < 32u; ++j)
                        AMX_STZ(amx_ldst_op(2u * j, dO_f16 + j * 64u, 1));
                    for (uint32_t r = 0; r < valid_q; ++r) {
                        const __fp16 *src = dO_f16 + r * 64u;
                        float        *dst = O_f32  + r * 128u + dh * 64u;
                        for (uint32_t c = 0; c < 64u; c += 8u) {
                            float16x8_t h = vld1q_f16(src + c);
                            vst1q_f32(dst + c,      vaddq_f32(vld1q_f32(dst + c),      vcvt_f32_f16(vget_low_f16(h))));
                            vst1q_f32(dst + c + 4u, vaddq_f32(vld1q_f32(dst + c + 4u), vcvt_f32_f16(vget_high_f16(h))));
                        }
                    }
                }
                it += 2u;
                continue;
            }

            int any_contrib = 0;
            for (uint32_t r = 0; r < valid_q; ++r) {
                const __fp16 *sr = S_f16 + r * 64u;
                __fp16       *pr = P_row + r * 64u;
                float s_buf[64];
                float32x4_t vmax_v = vdupq_n_f32(-1e20f);
                const int row_pb = (pb_val != 0.0f && (q0 + r) < job->prompt_q_end);
                if (valid_k == 64u && !row_pb) {
                    for (uint32_t c = 0; c < 64u; c += 8u) {
                        float16x8_t h = vld1q_f16(sr + c);
                        float32x4_t s0 = vminq_f32(vmaxq_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(h)),  v_sc), v_lo), v_hi);
                        float32x4_t s1 = vminq_f32(vmaxq_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(h)), v_sc), v_lo), v_hi);
                        vst1q_f32(s_buf + c,      s0);
                        vst1q_f32(s_buf + c + 4u, s1);
                        vmax_v = vmaxq_f32(vmax_v, vmaxq_f32(s0, s1));
                    }
                } else {
                    for (uint32_t c = 0; c < valid_k; ++c) {
                        float sv = (float)sr[c] * log2e;
                        if (row_pb) {
                            uint32_t ka = k0 + c;
                            if (ka >= job->prompt_k0 && ka < job->prompt_k1) sv += pb_val;
                        }
                        if (sv > 60000.0f) sv = 60000.0f;
                        if (sv < -60000.0f) sv = -60000.0f;
                        s_buf[c] = sv;
                    }
                    for (uint32_t c = valid_k; c < 64u; ++c) s_buf[c] = -1e20f;
                    for (uint32_t c = 0; c < 64u; c += 4u)
                        vmax_v = vmaxq_f32(vmax_v, vld1q_f32(s_buf + c));
                }
                float m_blk = vmaxvq_f32(vmax_v);
                float m_old = row_m[r];
                if (m_blk <= m_old - 24.0f) {
                    memset(pr, 0, 64u * sizeof(__fp16));
                    continue;
                }
                any_contrib = 1;
                float m_new = (m_blk > m_old) ? m_blk : m_old;
                float alpha = (m_old > -1e15f) ? exp2f(m_old - m_new) : 0.0f;

                if (alpha != 1.0f && it > 0u) {
                    float *orow = O_f32 + r * 128u;
                    float32x4_t va = vdupq_n_f32(alpha);
                    for (uint32_t d = 0; d < 128u; d += 16u) {
                        vst1q_f32(orow + d +  0u, vmulq_f32(vld1q_f32(orow + d +  0u), va));
                        vst1q_f32(orow + d +  4u, vmulq_f32(vld1q_f32(orow + d +  4u), va));
                        vst1q_f32(orow + d +  8u, vmulq_f32(vld1q_f32(orow + d +  8u), va));
                        vst1q_f32(orow + d + 12u, vmulq_f32(vld1q_f32(orow + d + 12u), va));
                    }
                }

                float32x4_t vmn = vdupq_n_f32(m_new);
                float32x4_t vsum = vdupq_n_f32(0.0f);
                if (valid_k == 64u) {
                    for (uint32_t c = 0; c < 64u; c += 8u) {
                        float32x4_t p0 = neon_exp2_f32(vsubq_f32(vld1q_f32(s_buf + c),      vmn));
                        float32x4_t p1 = neon_exp2_f32(vsubq_f32(vld1q_f32(s_buf + c + 4u), vmn));
                        vsum = vaddq_f32(vsum, vaddq_f32(p0, p1));
                        vst1q_f16(pr + c, vcombine_f16(vcvt_f16_f32(p0), vcvt_f16_f32(p1)));
                    }
                    row_l[r] = row_l[r] * alpha + vaddvq_f32(vsum);
                } else {
                    float l_blk = 0.0f;
                    for (uint32_t c = 0; c < valid_k; ++c) {
                        float pv = exp2f(fmaxf(s_buf[c] - m_new, -126.0f));
                        l_blk += pv;
                        pr[c] = (__fp16)pv;
                    }
                    for (uint32_t c = valid_k; c < 64u; ++c) pr[c] = (__fp16)0.0f;
                    row_l[r] = row_l[r] * alpha + l_blk;
                }
                row_m[r] = m_new;
            }
            if (!any_contrib) { it++; continue; }
            if (valid_q < 32u) memset(P_row + valid_q * 64u, 0, (32u - valid_q) * 64u * sizeof(__fp16));

            for (uint32_t rb = 0; rb < 32u; rb += 8u) {
                for (uint32_t cb = 0; cb < 64u; cb += 8u) {
                    neon_transpose_8x8_f16(P_row + rb * 64u + cb, 64u, Pp + cb * 32u + rb, 32u);
                }
            }

            // 3. O_f32[32 x 128] += P[32 x 64] @ V_pack[2, 64, 64]
            for (uint32_t dh = 0; dh < 2u; ++dh) {
                const __fp16 *Vp0 = job->V_pack + ((size_t)kt * 2u + dh) * 64u * 64u;
                AMX_LDY(amx_ldst_op(0, Pp,        1));
                AMX_LDY(amx_ldst_op(2, Pp + 64u,  1));
                AMX_LDX(amx_ldst_op(0, Vp0,       1));
                AMX_LDX(amx_ldst_op(2, Vp0 + 64u, 1));
                AMX_LDX(amx_ldst_op(4, Vp0 + 128u,1));
                AMX_LDX(amx_ldst_op(6, Vp0 + 192u,1));

                AMX_FMA16(amx_fma16_op(0, 0, 0, 1, 0));
                AMX_FMA16(amx_fma16_op(1, 0, 1, 1, 0));
                AMX_FMA16(amx_fma16_op(2, 1, 0, 0, 0));
                AMX_FMA16(amx_fma16_op(3, 1, 1, 0, 0));
                AMX_FMA16(amx_fma16_op(4, 2, 0, 0, 0));
                AMX_FMA16(amx_fma16_op(5, 2, 1, 0, 0));
                AMX_FMA16(amx_fma16_op(6, 3, 0, 0, 0));
                AMX_FMA16(amx_fma16_op(7, 3, 1, 0, 0));

                for (uint32_t k = 4u; k < 64u; k += 4u) {
                    const __fp16 *ap = Pp  + (size_t)k * 32u;
                    const __fp16 *vp = Vp0 + (size_t)k * 64u;
                    AMX_LDY(amx_ldst_op(0, ap,       1));
                    AMX_LDX(amx_ldst_op(0, vp,       1));
                    AMX_LDX(amx_ldst_op(2, vp + 64u, 1));
                    AMX_LDY(amx_ldst_op(2, ap + 64u, 1));
                    AMX_FMA16(amx_fma16_op(0, 0, 0, 0, 0));
                    AMX_FMA16(amx_fma16_op(1, 0, 1, 0, 0));
                    AMX_LDX(amx_ldst_op(4, vp + 128u,1));
                    AMX_FMA16(amx_fma16_op(2, 1, 0, 0, 0));
                    AMX_FMA16(amx_fma16_op(3, 1, 1, 0, 0));
                    AMX_LDX(amx_ldst_op(6, vp + 192u,1));
                    AMX_FMA16(amx_fma16_op(4, 2, 0, 0, 0));
                    AMX_FMA16(amx_fma16_op(5, 2, 1, 0, 0));
                    AMX_FMA16(amx_fma16_op(6, 3, 0, 0, 0));
                    AMX_FMA16(amx_fma16_op(7, 3, 1, 0, 0));
                }

                for (uint32_t j = 0; j < 32u; ++j) {
                    AMX_STZ(amx_ldst_op(2u * j, dO_f16 + j * 64u, 1));
                }

                for (uint32_t r = 0; r < valid_q; ++r) {
                    const __fp16 *src = dO_f16 + r * 64u;
                    float        *dst = O_f32  + r * 128u + dh * 64u;
                    for (uint32_t c = 0; c < 64u; c += 8u) {
                        float16x8_t h = vld1q_f16(src + c);
                        float32x4_t a0 = vaddq_f32(vld1q_f32(dst + c),      vcvt_f32_f16(vget_low_f16(h)));
                        float32x4_t a1 = vaddq_f32(vld1q_f32(dst + c + 4u), vcvt_f32_f16(vget_high_f16(h)));
                        vst1q_f32(dst + c,      a0);
                        vst1q_f32(dst + c + 4u, a1);
                    }
                }
            }
            it++;
        }

        // SVG-EAR (ECCV 2026) Parameter-Free Linear Centroid Compensation for unselected video cubes!
        // Matches GPU h3_flash_attn_nope32_sparse mathematically (O(1) AMX tiles per query cube!).
        if (is_sparse && job->K_sum_h != NULL && job->V_sum_h != NULL) {
            uint32_t sel_mask[32];
            memset(sel_mask, 0, sizeof(sel_mask));
            for (uint32_t ti = 0; ti < job->topk_cubes; ++ti) {
                uint32_t kc = (uint32_t)sel[ti];
                if (kc < 1024u) sel_mask[kc >> 5u] |= (1u << (kc & 31u));
            }
            const uint32_t pin_c = (job->pin_start_tok > 0u) ? (job->pin_start_tok >> 6u) : ktiles;
            const uint32_t comp_cubes = (pin_c < ktiles) ? pin_c : ktiles;

            __attribute__((aligned(128))) __fp16 Kc_pack[128 * 64]; // 16 KB L1D
            float c_bias_batch[64];
            uint32_t c_cur = 0u;

            while (c_cur < comp_cubes) {
                uint32_t bcnt = 0u;
                memset(Kc_pack, 0, sizeof(Kc_pack));
                memset(V_pad,   0, sizeof(V_pad));
                while (c_cur < comp_cubes && bcnt < 64u) {
                    uint32_t kc = c_cur++;
                    if (kc < 1024u && ((sel_mask[kc >> 5u] >> (kc & 31u)) & 1u)) continue;
                    const __fp16 *ks = job->K_sum_h + (size_t)kc * 128u;
                    const __fp16 *vs = job->V_sum_h + (size_t)kc * 128u;
                    for (uint32_t d = 0; d < 128u; ++d) Kc_pack[d * 64u + bcnt] = ks[d];
                    memcpy(V_pad + (size_t)bcnt * 128u, vs, 128u * sizeof(__fp16));
                    uint32_t k0 = kc * 64u;
                    uint32_t cnt_c = (k0 + 64u <= S) ? 64u : (S - k0);
                    c_bias_batch[bcnt] = log2f((float)(cnt_c > 0u ? cnt_c : 1u));
                    bcnt++;
                }
                if (bcnt == 0u) break;

                // 1. S_f16[32 x 64] = Qp[32 x 128] @ Kc_pack[128 x 64] via AMX_FMA16
                AMX_LDY(amx_ldst_op(0, Qp,            1));
                AMX_LDY(amx_ldst_op(2, Qp + 64u,      1));
                AMX_LDX(amx_ldst_op(0, Kc_pack,       1));
                AMX_LDX(amx_ldst_op(2, Kc_pack + 64u, 1));
                AMX_LDX(amx_ldst_op(4, Kc_pack + 128u,1));
                AMX_LDX(amx_ldst_op(6, Kc_pack + 192u,1));
                AMX_FMA16(amx_fma16_op(0, 0, 0, 1, 0));
                AMX_FMA16(amx_fma16_op(1, 0, 1, 1, 0));
                AMX_FMA16(amx_fma16_op(2, 1, 0, 0, 0));
                AMX_FMA16(amx_fma16_op(3, 1, 1, 0, 0));
                AMX_FMA16(amx_fma16_op(4, 2, 0, 0, 0));
                AMX_FMA16(amx_fma16_op(5, 2, 1, 0, 0));
                AMX_FMA16(amx_fma16_op(6, 3, 0, 0, 0));
                AMX_FMA16(amx_fma16_op(7, 3, 1, 0, 0));
                for (uint32_t d = 4u; d < 128u; d += 4u) {
                    const __fp16 *ap = Qp + (size_t)d * 32u;
                    const __fp16 *bp = Kc_pack + (size_t)d * 64u;
                    AMX_LDY(amx_ldst_op(0, ap,        1));
                    AMX_LDX(amx_ldst_op(0, bp,        1));
                    AMX_LDX(amx_ldst_op(2, bp + 64u,  1));
                    AMX_LDY(amx_ldst_op(2, ap + 64u,  1));
                    AMX_FMA16(amx_fma16_op(0, 0, 0, 0, 0));
                    AMX_FMA16(amx_fma16_op(1, 0, 1, 0, 0));
                    AMX_LDX(amx_ldst_op(4, bp + 128u, 1));
                    AMX_FMA16(amx_fma16_op(2, 1, 0, 0, 0));
                    AMX_FMA16(amx_fma16_op(3, 1, 1, 0, 0));
                    AMX_LDX(amx_ldst_op(6, bp + 192u, 1));
                    AMX_FMA16(amx_fma16_op(4, 2, 0, 0, 0));
                    AMX_FMA16(amx_fma16_op(5, 2, 1, 0, 0));
                    AMX_FMA16(amx_fma16_op(6, 3, 0, 0, 0));
                    AMX_FMA16(amx_fma16_op(7, 3, 1, 0, 0));
                }
                for (uint32_t j = 0; j < 32u; ++j) AMX_STZ(amx_ldst_op(2u * j, S_f16 + j * 64u, 1));

                // 2. Online softmax with exact per-cube log2(cnt_c) bias!
                if (bcnt < 64u) memset(Pp + bcnt * 32u, 0, (64u - bcnt) * 32u * sizeof(__fp16));
                for (uint32_t r = 0; r < valid_q; ++r) {
                    const __fp16 *sr = S_f16 + r * 64u;
                    float s_buf[64];
                    float32x4_t vmax_v = vdupq_n_f32(-1e20f);
                    for (uint32_t c = 0; c < bcnt; ++c) {
                        float sv = (float)sr[c] * log2e + c_bias_batch[c];
                        if (sv > 60000.0f) sv = 60000.0f;
                        if (sv < -60000.0f) sv = -60000.0f;
                        s_buf[c] = sv;
                    }
                    for (uint32_t c = bcnt; c < 64u; ++c) s_buf[c] = -1e20f;
                    for (uint32_t c = 0; c < 64u; c += 4u) vmax_v = vmaxq_f32(vmax_v, vld1q_f32(s_buf + c));

                    float m_blk = vmaxvq_f32(vmax_v);
                    float m_old = row_m[r];
                    float m_new = (m_blk > m_old) ? m_blk : m_old;
                    float alpha = (m_old > -1e15f) ? exp2f(m_old - m_new) : 0.0f;
                    if (alpha != 1.0f) {
                        float *orow = O_f32 + r * 128u;
                        float32x4_t va = vdupq_n_f32(alpha);
                        for (uint32_t d = 0; d < 128u; d += 16u) {
                            vst1q_f32(orow + d +  0u, vmulq_f32(vld1q_f32(orow + d +  0u), va));
                            vst1q_f32(orow + d +  4u, vmulq_f32(vld1q_f32(orow + d +  4u), va));
                            vst1q_f32(orow + d +  8u, vmulq_f32(vld1q_f32(orow + d +  8u), va));
                            vst1q_f32(orow + d + 12u, vmulq_f32(vld1q_f32(orow + d + 12u), va));
                        }
                    }
                    float32x4_t vmn = vdupq_n_f32(m_new);
                    float p_buf[64];
                    for (uint32_t c = 0; c < 64u; c += 4u) {
                        float32x4_t pv = neon_exp2_f32(vsubq_f32(vld1q_f32(s_buf + c), vmn));
                        vst1q_f32(p_buf + c, pv);
                    }
                    float l_blk = 0.0f;
                    for (uint32_t c = 0; c < bcnt; ++c) {
                        l_blk += p_buf[c];
                        Pp[c * 32u + r] = (__fp16)p_buf[c];
                    }
                    row_l[r] = row_l[r] * alpha + l_blk;
                    row_m[r] = m_new;
                }
                if (valid_q < 32u) {
                    for (uint32_t c = 0; c < bcnt; ++c)
                        for (uint32_t r = valid_q; r < 32u; ++r)
                            Pp[c * 32u + r] = (__fp16)0.0f;
                }

                // 3. O_f32 += Pp[32 x 64] @ V_pad[64 x 128] via AMX_FMA16
                for (uint32_t dh = 0; dh < 2u; ++dh) {
                    const __fp16 *v0 = V_pad + dh * 64u;
                    AMX_LDY(amx_ldst_op(0, Pp,       1));
                    AMX_LDY(amx_ldst_op(2, Pp + 64u, 1));
                    AMX_LDX(amx_ldst_op(0, v0,           1));
                    AMX_LDX(amx_ldst_op(2, v0 + 128u,    1));
                    AMX_LDX(amx_ldst_op(4, v0 + 256u,    1));
                    AMX_LDX(amx_ldst_op(6, v0 + 384u,    1));
                    AMX_FMA16(amx_fma16_op(0, 0, 0, 1, 0));
                    AMX_FMA16(amx_fma16_op(1, 0, 1, 1, 0));
                    AMX_FMA16(amx_fma16_op(2, 1, 0, 0, 0));
                    AMX_FMA16(amx_fma16_op(3, 1, 1, 0, 0));
                    AMX_FMA16(amx_fma16_op(4, 2, 0, 0, 0));
                    AMX_FMA16(amx_fma16_op(5, 2, 1, 0, 0));
                    AMX_FMA16(amx_fma16_op(6, 3, 0, 0, 0));
                    AMX_FMA16(amx_fma16_op(7, 3, 1, 0, 0));
                    for (uint32_t k = 4u; k < 64u; k += 4u) {
                        const __fp16 *ap = Pp + (size_t)k * 32u;
                        const __fp16 *vp = V_pad + (size_t)k * 128u + dh * 64u;
                        AMX_LDY(amx_ldst_op(0, ap,           1));
                        AMX_LDY(amx_ldst_op(2, ap + 64u,     1));
                        AMX_LDX(amx_ldst_op(0, vp,           1));
                        AMX_LDX(amx_ldst_op(2, vp + 128u,    1));
                        AMX_LDX(amx_ldst_op(4, vp + 256u,    1));
                        AMX_LDX(amx_ldst_op(6, vp + 384u,    1));
                        AMX_FMA16(amx_fma16_op(0, 0, 0, 0, 0));
                        AMX_FMA16(amx_fma16_op(1, 0, 1, 0, 0));
                        AMX_FMA16(amx_fma16_op(2, 1, 0, 0, 0));
                        AMX_FMA16(amx_fma16_op(3, 1, 1, 0, 0));
                        AMX_FMA16(amx_fma16_op(4, 2, 0, 0, 0));
                        AMX_FMA16(amx_fma16_op(5, 2, 1, 0, 0));
                        AMX_FMA16(amx_fma16_op(6, 3, 0, 0, 0));
                        AMX_FMA16(amx_fma16_op(7, 3, 1, 0, 0));
                    }
                    for (uint32_t j = 0; j < 32u; ++j) AMX_STZ(amx_ldst_op(2u * j, dO_f16 + j * 64u, 1));
                    for (uint32_t r = 0; r < valid_q; ++r) {
                        const __fp16 *src = dO_f16 + r * 64u;
                        float        *dst = O_f32  + r * 128u + dh * 64u;
                        for (uint32_t c = 0; c < 64u; c += 8u) {
                            float16x8_t h = vld1q_f16(src + c);
                            vst1q_f32(dst + c,      vaddq_f32(vld1q_f32(dst + c),      vcvt_f32_f16(vget_low_f16(h))));
                            vst1q_f32(dst + c + 4u, vaddq_f32(vld1q_f32(dst + c + 4u), vcvt_f32_f16(vget_high_f16(h))));
                        }
                    }
                }
            }
        }

        // Normalize & write final O[q0..q0+valid_q-1, h*128..h*128+127] (scaled by exact out_scale!)
        for (uint32_t r = 0; r < valid_q; ++r) {
            float inv_l = job->out_scale / fmaxf(row_l[r], 1e-30f);
            float32x4_t vin = vdupq_n_f32(inv_l);
            const float *src = O_f32 + r * 128u;
            __fp16      *dst = job->O_out + (size_t)(q0 + r) * oStride + hOff;
            for (uint32_t d = 0; d < 128u; d += 8u) {
                float16x4_t lo = vcvt_f16_f32(vmulq_f32(vld1q_f32(src + d),      vin));
                float16x4_t hi = vcvt_f16_f32(vmulq_f32(vld1q_f32(src + d + 4u), vin));
                vst1q_f16(dst + d, vcombine_f16(lo, hi));
            }
        }
    }

    AMX_CLR();
    return NULL;
}

typedef struct {
    const __fp16 *K_h;
    const __fp16 *V_h;
    __fp16       *K_pack;
    __fp16       *V_pack;
    uint32_t      seq_len;
    uint32_t      kt_begin, kt_end;
} AmxKPackJob;

static void *amx_kpack_thread(void *arg) {
    AmxKPackJob *j = (AmxKPackJob *)arg;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    const uint32_t S = j->seq_len;
    for (uint32_t kt = j->kt_begin; kt < j->kt_end; ++kt) {
        const uint32_t k0 = kt * 64u;
        const uint32_t vk = (k0 + 64u <= S) ? 64u : (S - k0);
        __fp16 *kdst = j->K_pack + (size_t)kt * 128u * 64u;
        __fp16 *vdst0 = j->V_pack + ((size_t)kt * 2u + 0u) * 64u * 64u;
        __fp16 *vdst1 = j->V_pack + ((size_t)kt * 2u + 1u) * 64u * 64u;

        if (vk == 64u) {
            // Fast NEON 8x8 transpose for K_h[64, 128] -> K_pack[128, 64]
            const __fp16 *ksrc = j->K_h + (size_t)k0 * 128u;
            for (uint32_t cb = 0; cb < 64u; cb += 8u) {
                for (uint32_t db = 0; db < 128u; db += 8u) {
                    neon_transpose_8x8_f16(ksrc + cb * 128u + db, 128u, kdst + db * 64u + cb, 64u);
                }
            }
            // Sequential 128B panel split for V_h[64, 128] -> V_pack[2, 64, 64]
            const __fp16 *vsrc = j->V_h + (size_t)k0 * 128u;
            for (uint32_t c = 0; c < 64u; ++c) {
                memcpy(vdst0 + c * 64u, vsrc + c * 128u,        64u * sizeof(__fp16));
                memcpy(vdst1 + c * 64u, vsrc + c * 128u + 64u,  64u * sizeof(__fp16));
            }
        } else {
            memset(kdst,  0, 128u * 64u * sizeof(__fp16));
            memset(vdst0, 0,  64u * 64u * sizeof(__fp16));
            memset(vdst1, 0,  64u * 64u * sizeof(__fp16));
            for (uint32_t c = 0; c < vk; ++c) {
                const __fp16 *ks = j->K_h + (size_t)(k0 + c) * 128u;
                const __fp16 *vs = j->V_h + (size_t)(k0 + c) * 128u;
                for (uint32_t d = 0; d < 128u; ++d) kdst[d * 64u + c] = ks[d];
                memcpy(vdst0 + c * 64u, vs,        64u * sizeof(__fp16));
                memcpy(vdst1 + c * 64u, vs + 64u,  64u * sizeof(__fp16));
            }
        }
    }
    return NULL;
}

static __fp16 *g_amx_vpack_buf = NULL;
static size_t  g_amx_vpack_cap = 0;

static __fp16 *amx_ensure_vpack(uint32_t ktiles) {
    size_t need = (size_t)ktiles * 128u * 64u * sizeof(__fp16);
    if (need > g_amx_vpack_cap) {
        free(g_amx_vpack_buf);
        g_amx_vpack_buf = (__fp16 *)h3_alloc_aligned(128, need);
        g_amx_vpack_cap = need;
    }
    return g_amx_vpack_buf;
}

static uint32_t g_flash_query_rows = 0u;
void h3_amx_set_query_rows(uint32_t rows) { g_flash_query_rows = rows; }

void h3_amx_flash_attn_ear(const __fp16 *Q_hm, const __fp16 *K_hm, const __fp16 *V_hm,
                           const uint16_t *topk_idx,
                           const __fp16 *K_sum, const __fp16 *V_sum,
                           __fp16 *O_out, __fp16 *K_pack_scratch,
                           uint32_t seq_len, uint32_t num_heads,
                           uint32_t pad_cubes, uint32_t topk_cubes, uint32_t pin_start_tok,
                           uint32_t h_begin, uint32_t h_end,
                           float inv_sqrt_d, float out_scale,
                           const H3AmxPromptGain *pg, int num_threads)
{
    if (h_begin >= h_end || seq_len == 0u) return;
    if (num_threads < 1) num_threads = 1;
    if (num_threads > 8) num_threads = 8;

    const uint32_t qrows  = (g_flash_query_rows > 0u && g_flash_query_rows < seq_len) ? g_flash_query_rows : seq_len;
    const uint32_t qtiles = (qrows + 31u) / 32u;
    const uint32_t ktiles = (seq_len + 63u) / 64u;
    __fp16 *V_pack_scratch = amx_ensure_vpack(ktiles);

    int nt_q = (num_threads > (int)qtiles) ? (int)qtiles : num_threads;
    int nt_k = (num_threads > (int)ktiles) ? (int)ktiles : num_threads;

    const uint32_t pk0 = pg ? pg->prompt_k0 : 0u;
    const uint32_t pk1 = pg ? pg->prompt_k1 : 0u;
    const uint32_t pqe = pg ? pg->prompt_q_end : 0u;
    const float    pbl = pg ? pg->prompt_bias_log2e : 0.0f;

    AmxKPackJob     kjobs[8];
    AmxFlashHeadJob qjobs[8];

    // Process 1 head at a time across all 8 P-core threads -> K_pack + V_pack (~4.8 MB) stay 100% L2-resident!
    for (uint32_t h = h_begin; h < h_end; ++h) {
        const __fp16 *Q_h = Q_hm + (size_t)h * seq_len * 128u;
        const __fp16 *K_h = K_hm + (size_t)h * seq_len * 128u;
        const __fp16 *V_h = V_hm + (size_t)h * seq_len * 128u;
        const __fp16 *Ks_h = K_sum ? (K_sum + (size_t)h * pad_cubes * 128u) : NULL;
        const __fp16 *Vs_h = V_sum ? (V_sum + (size_t)h * pad_cubes * 128u) : NULL;

        // 1. Pack K_h -> K_pack & V_h -> V_pack across 8 persistent pool threads (< 0.1 ms!)
        uint32_t kb = 0;
        for (int t = 0; t < nt_k; ++t) {
            uint32_t cnt = ktiles / (uint32_t)nt_k + ((uint32_t)t < (ktiles % (uint32_t)nt_k) ? 1u : 0u);
            kjobs[t] = (AmxKPackJob){ K_h, V_h, K_pack_scratch, V_pack_scratch, seq_len, kb, kb + cnt };
            kb += cnt;
        }
        amx_pool_run(amx_kpack_thread, kjobs, sizeof(AmxKPackJob), nt_k);

        // 2. Execute exact dense or SVG-EAR sparse+compensated FlashAttention-2 for head h across all 8 threads!
        uint32_t qb = 0;
        for (int t = 0; t < nt_q; ++t) {
            uint32_t cnt = qtiles / (uint32_t)nt_q + ((uint32_t)t < (qtiles % (uint32_t)nt_q) ? 1u : 0u);
            qjobs[t] = (AmxFlashHeadJob){ Q_h, K_pack_scratch, V_pack_scratch, topk_idx, Ks_h, Vs_h, O_out, seq_len, num_heads, h,
                                          pad_cubes, topk_cubes, pin_start_tok, qb, qb + cnt, inv_sqrt_d, out_scale,
                                          pk0, pk1, pqe, pbl };
            qb += cnt;
        }
        amx_pool_run(amx_flash_head_thread, qjobs, sizeof(AmxFlashHeadJob), nt_q);
    }
}

void h3_amx_flash_attn_sparse_pg(const __fp16 *Q_hm, const __fp16 *K_hm, const __fp16 *V_hm,
                                 const uint16_t *topk_idx,
                                 __fp16 *O_out, __fp16 *K_pack_scratch,
                                 uint32_t seq_len, uint32_t num_heads,
                                 uint32_t pad_cubes, uint32_t topk_cubes, uint32_t pin_start_tok,
                                 uint32_t h_begin, uint32_t h_end,
                                 float inv_sqrt_d, float out_scale,
                                 const H3AmxPromptGain *pg, int num_threads)
{
    h3_amx_flash_attn_ear(Q_hm, K_hm, V_hm, topk_idx, NULL, NULL, O_out, K_pack_scratch,
                          seq_len, num_heads, pad_cubes, topk_cubes, pin_start_tok,
                          h_begin, h_end, inv_sqrt_d, out_scale, pg, num_threads);
}

void h3_amx_flash_attn_sparse(const __fp16 *Q_hm, const __fp16 *K_hm, const __fp16 *V_hm,
                              const uint16_t *topk_idx,
                              __fp16 *O_out, __fp16 *K_pack_scratch,
                              uint32_t seq_len, uint32_t num_heads,
                              uint32_t pad_cubes, uint32_t topk_cubes, uint32_t pin_start_tok,
                              uint32_t h_begin, uint32_t h_end,
                              float inv_sqrt_d, float out_scale, int num_threads)
{
    h3_amx_flash_attn_sparse_pg(Q_hm, K_hm, V_hm, topk_idx, O_out, K_pack_scratch,
                                seq_len, num_heads, pad_cubes, topk_cubes, pin_start_tok,
                                h_begin, h_end, inv_sqrt_d, out_scale, NULL, num_threads);
}

void h3_amx_flash_attn_dense(const __fp16 *Q_hm, const __fp16 *K_hm, const __fp16 *V_hm,
                             __fp16 *O_out, __fp16 *K_pack_scratch,
                             uint32_t seq_len, uint32_t num_heads,
                             uint32_t h_begin, uint32_t h_end,
                             float inv_sqrt_d, float out_scale, int num_threads)
{
    h3_amx_flash_attn_sparse(Q_hm, K_hm, V_hm, NULL, O_out, K_pack_scratch,
                             seq_len, num_heads, 0u, 0u, 0u, h_begin, h_end,
                             inv_sqrt_d, out_scale, num_threads);
}

// ============================================================================
// Worker 5: Bare-Metal 8-Thread Dual-AMX Exact Dense FlashAttention-2 (D = 64)
//   Built for MiniMax-H3 36-Layer ViT VisualVAE (32 heads x 64, batched tiles!).
//   Each thread runs independent (tile, head) slices with L2-hot K_pack (~230 KB)!
// ============================================================================
typedef struct {
    const __fp16 *Q_hm;
    const __fp16 *K_hm;
    const __fp16 *V_hm;
    __fp16       *O_out;
    uint32_t      seq_len;
    uint32_t      num_heads;
    uint32_t      task_begin;
    uint32_t      task_end;
    float         inv_sqrt_d;
    int           thread_idx;
} AmxFlashD64Job;

static __fp16 *g_d64_kv_buf[8] = { NULL };
static size_t  g_d64_kv_cap[8] = { 0 };

static void *amx_flash_d64_thread(void *arg) {
    AmxFlashD64Job *job = (AmxFlashD64Job *)arg;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);

    const uint32_t S      = job->seq_len;
    const uint32_t H      = job->num_heads;
    const uint32_t ktiles = (S + 63u) / 64u;
    const uint32_t qtiles = (S + 31u) / 32u;
    const uint32_t oStride = H * 64u;
    const float    inv_sd = job->inv_sqrt_d;
    const float    log2e  = 1.4426950408889634f;

    const int tidx = job->thread_idx & 7;
    const size_t half_elems = (size_t)ktiles * 64u * 64u;
    const size_t need_bytes = 2u * half_elems * sizeof(__fp16);
    if (need_bytes > g_d64_kv_cap[tidx]) {
        free(g_d64_kv_buf[tidx]);
        g_d64_kv_buf[tidx] = (__fp16 *)h3_alloc_aligned(128, need_bytes);
        g_d64_kv_cap[tidx] = need_bytes;
    }
    __fp16 *K_pack    = g_d64_kv_buf[tidx];
    __fp16 *V_pad_all = K_pack + half_elems;

    __attribute__((aligned(128))) __fp16 Q_sc[32 * 64];
    __attribute__((aligned(128))) __fp16 Qp[64 * 32];
    __attribute__((aligned(128))) __fp16 S_f16[32 * 64];
    __attribute__((aligned(128))) __fp16 P_row[32 * 64];
    __attribute__((aligned(128))) __fp16 Pp[64 * 32];
    __attribute__((aligned(128))) __fp16 dO_f16[32 * 64];
    __attribute__((aligned(128))) float  O_f32[32 * 64];
    __attribute__((aligned(64)))  float  row_m[32];
    __attribute__((aligned(64)))  float  row_l[32];

    const float32x4_t v_isd = vdupq_n_f32(inv_sd);
    const float32x4_t v_sc  = vdupq_n_f32(log2e);
    const float32x4_t v_lo  = vdupq_n_f32(-60000.0f);
    const float32x4_t v_hi  = vdupq_n_f32(60000.0f);

    AMX_SET();

    for (uint32_t task = job->task_begin; task < job->task_end; ++task) {
        const uint32_t b_idx = task / H;
        const uint32_t h_idx = task % H;
        const __fp16 *Q_h = job->Q_hm + (size_t)task * S * 64u;
        const __fp16 *K_h = job->K_hm + (size_t)task * S * 64u;
        const __fp16 *V_h = job->V_hm + (size_t)task * S * 64u;
        __fp16 *O_base    = job->O_out + (size_t)b_idx * S * oStride + (size_t)h_idx * 64u;

        // Pack K_h -> K_pack[ktiles, 64, 64] & copy V_h -> zero-padded V_pad_all[ktiles, 64, 64]
        for (uint32_t kt = 0; kt < ktiles; ++kt) {
            const uint32_t k0 = kt * 64u;
            const uint32_t vk = (k0 + 64u <= S) ? 64u : (S - k0);
            __fp16 *kdst = K_pack + (size_t)kt * 64u * 64u;
            __fp16 *vdst = V_pad_all + (size_t)kt * 64u * 64u;
            if (vk == 64u) {
                const __fp16 *ksrc = K_h + (size_t)k0 * 64u;
                for (uint32_t cb = 0; cb < 64u; cb += 8u)
                    for (uint32_t db = 0; db < 64u; db += 8u)
                        neon_transpose_8x8_f16(ksrc + cb * 64u + db, 64u, kdst + db * 64u + cb, 64u);
                memcpy(vdst, V_h + (size_t)k0 * 64u, 64u * 64u * sizeof(__fp16));
            } else {
                memset(kdst, 0, 64u * 64u * sizeof(__fp16));
                memset(vdst, 0, 64u * 64u * sizeof(__fp16));
                for (uint32_t c = 0; c < vk; ++c) {
                    const __fp16 *ks = K_h + (size_t)(k0 + c) * 64u;
                    for (uint32_t d = 0; d < 64u; ++d) kdst[d * 64u + c] = ks[d];
                }
                memcpy(vdst, V_h + (size_t)k0 * 64u, (size_t)vk * 64u * sizeof(__fp16));
            }
        }

        for (uint32_t qt = 0; qt < qtiles; ++qt) {
            const uint32_t q0 = qt * 32u;
            const uint32_t valid_q = (q0 + 32u <= S) ? 32u : (S - q0);

            for (uint32_t r = 0; r < valid_q; ++r) {
                const __fp16 *qr = Q_h + (size_t)(q0 + r) * 64u;
                __fp16       *qd = Q_sc + r * 64u;
                for (uint32_t d = 0; d < 64u; d += 8u) {
                    float16x8_t h = vld1q_f16(qr + d);
                    float16x4_t lo = vcvt_f16_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(h)),  v_isd));
                    float16x4_t hi = vcvt_f16_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(h)), v_isd));
                    vst1q_f16(qd + d, vcombine_f16(lo, hi));
                }
            }
            if (valid_q < 32u) memset(Q_sc + valid_q * 64u, 0, (32u - valid_q) * 64u * sizeof(__fp16));
            for (uint32_t rb = 0; rb < 32u; rb += 8u)
                for (uint32_t db = 0; db < 64u; db += 8u)
                    neon_transpose_8x8_f16(Q_sc + rb * 64u + db, 64u, Qp + db * 32u + rb, 32u);

            memset(O_f32, 0, sizeof(O_f32));
            for (uint32_t r = 0; r < 32u; ++r) { row_m[r] = -1e20f; row_l[r] = 0.0f; }

            __attribute__((aligned(128))) __fp16 S_f16_1[32 * 64];
            __attribute__((aligned(128))) __fp16 P_row_1[32 * 64];
            __attribute__((aligned(128))) __fp16 Pp_1[64 * 32];

            for (uint32_t kt = 0; kt < ktiles; ) {
                const uint32_t k0 = kt * 64u;
                const uint32_t valid_k = (k0 + 64u <= S) ? 64u : (S - k0);
                const int do_pair = (kt + 1u < ktiles && k0 + 128u <= S);
                const uint32_t pair_n = do_pair ? 2u : 1u;

                for (uint32_t pi = 0; pi < pair_n; ++pi) {
                    const __fp16 *Kp = K_pack + (size_t)(kt + pi) * 64u * 64u;
                    __fp16 *S_dst = (pi == 0u) ? S_f16 : S_f16_1;
                    AMX_LDY(amx_ldst_op(0, Qp,        1));
                    AMX_LDY(amx_ldst_op(2, Qp + 64u,  1));
                    AMX_LDX(amx_ldst_op(0, Kp,        1));
                    AMX_LDX(amx_ldst_op(2, Kp + 64u,  1));
                    AMX_LDX(amx_ldst_op(4, Kp + 128u, 1));
                    AMX_LDX(amx_ldst_op(6, Kp + 192u, 1));
                    AMX_FMA16(amx_fma16_op(0, 0, 0, 1, 0));
                    AMX_FMA16(amx_fma16_op(1, 0, 1, 1, 0));
                    AMX_FMA16(amx_fma16_op(2, 1, 0, 0, 0));
                    AMX_FMA16(amx_fma16_op(3, 1, 1, 0, 0));
                    AMX_FMA16(amx_fma16_op(4, 2, 0, 0, 0));
                    AMX_FMA16(amx_fma16_op(5, 2, 1, 0, 0));
                    AMX_FMA16(amx_fma16_op(6, 3, 0, 0, 0));
                    AMX_FMA16(amx_fma16_op(7, 3, 1, 0, 0));
                    for (uint32_t d = 4u; d < 64u; d += 4u) {
                        const __fp16 *ap = Qp + (size_t)d * 32u;
                        const __fp16 *bp = Kp + (size_t)d * 64u;
                        AMX_LDY(amx_ldst_op(0, ap,        1));
                        AMX_LDX(amx_ldst_op(0, bp,        1));
                        AMX_LDX(amx_ldst_op(2, bp + 64u,  1));
                        AMX_LDY(amx_ldst_op(2, ap + 64u,  1));
                        AMX_FMA16(amx_fma16_op(0, 0, 0, 0, 0));
                        AMX_FMA16(amx_fma16_op(1, 0, 1, 0, 0));
                        AMX_LDX(amx_ldst_op(4, bp + 128u, 1));
                        AMX_FMA16(amx_fma16_op(2, 1, 0, 0, 0));
                        AMX_FMA16(amx_fma16_op(3, 1, 1, 0, 0));
                        AMX_LDX(amx_ldst_op(6, bp + 192u, 1));
                        AMX_FMA16(amx_fma16_op(4, 2, 0, 0, 0));
                        AMX_FMA16(amx_fma16_op(5, 2, 1, 0, 0));
                        AMX_FMA16(amx_fma16_op(6, 3, 0, 0, 0));
                        AMX_FMA16(amx_fma16_op(7, 3, 1, 0, 0));
                    }
                    for (uint32_t j = 0; j < 32u; ++j)
                        AMX_STZ(amx_ldst_op(2u * j, S_dst + j * 64u, 1));
                }

                if (do_pair) {
                    int any_contrib = 0;
                    for (uint32_t r = 0; r < valid_q; ++r) {
                        const __fp16 *sr0 = S_f16   + r * 64u;
                        const __fp16 *sr1 = S_f16_1 + r * 64u;
                        __fp16       *pr0 = P_row   + r * 64u;
                        __fp16       *pr1 = P_row_1 + r * 64u;
                        float s_buf[128];
                        float32x4_t vmax_v = vdupq_n_f32(-1e20f);
                        for (uint32_t c = 0; c < 64u; c += 8u) {
                            float16x8_t h0 = vld1q_f16(sr0 + c);
                            float32x4_t a0 = vminq_f32(vmaxq_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(h0)),  v_sc), v_lo), v_hi);
                            float32x4_t a1 = vminq_f32(vmaxq_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(h0)), v_sc), v_lo), v_hi);
                            vst1q_f32(s_buf + c,      a0);
                            vst1q_f32(s_buf + c + 4u, a1);
                            float16x8_t h1 = vld1q_f16(sr1 + c);
                            float32x4_t b0 = vminq_f32(vmaxq_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(h1)),  v_sc), v_lo), v_hi);
                            float32x4_t b1 = vminq_f32(vmaxq_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(h1)), v_sc), v_lo), v_hi);
                            vst1q_f32(s_buf + 64u + c,      b0);
                            vst1q_f32(s_buf + 64u + c + 4u, b1);
                            vmax_v = vmaxq_f32(vmax_v, vmaxq_f32(vmaxq_f32(a0, a1), vmaxq_f32(b0, b1)));
                        }
                        float m_blk = vmaxvq_f32(vmax_v);
                        float m_old = row_m[r];
                        if (m_blk <= m_old - 24.0f) {
                            memset(pr0, 0, 64u * sizeof(__fp16));
                            memset(pr1, 0, 64u * sizeof(__fp16));
                            continue;
                        }
                        any_contrib = 1;
                        float m_new = (m_blk > m_old) ? m_blk : m_old;
                        float alpha = (m_old > -1e15f) ? exp2f(m_old - m_new) : 0.0f;
                        if (alpha != 1.0f && kt > 0u) {
                            float *orow = O_f32 + r * 64u;
                            float32x4_t va = vdupq_n_f32(alpha);
                            for (uint32_t d = 0; d < 64u; d += 16u) {
                                vst1q_f32(orow + d +  0u, vmulq_f32(vld1q_f32(orow + d +  0u), va));
                                vst1q_f32(orow + d +  4u, vmulq_f32(vld1q_f32(orow + d +  4u), va));
                                vst1q_f32(orow + d +  8u, vmulq_f32(vld1q_f32(orow + d +  8u), va));
                                vst1q_f32(orow + d + 12u, vmulq_f32(vld1q_f32(orow + d + 12u), va));
                            }
                        }
                        float32x4_t vmn = vdupq_n_f32(m_new);
                        float32x4_t vsum = vdupq_n_f32(0.0f);
                        for (uint32_t c = 0; c < 64u; c += 8u) {
                            float32x4_t p0 = neon_exp2_f32(vsubq_f32(vld1q_f32(s_buf + c),            vmn));
                            float32x4_t p1 = neon_exp2_f32(vsubq_f32(vld1q_f32(s_buf + c + 4u),       vmn));
                            float32x4_t p2 = neon_exp2_f32(vsubq_f32(vld1q_f32(s_buf + 64u + c),      vmn));
                            float32x4_t p3 = neon_exp2_f32(vsubq_f32(vld1q_f32(s_buf + 64u + c + 4u), vmn));
                            vsum = vaddq_f32(vsum, vaddq_f32(vaddq_f32(p0, p1), vaddq_f32(p2, p3)));
                            vst1q_f16(pr0 + c, vcombine_f16(vcvt_f16_f32(p0), vcvt_f16_f32(p1)));
                            vst1q_f16(pr1 + c, vcombine_f16(vcvt_f16_f32(p2), vcvt_f16_f32(p3)));
                        }
                        row_l[r] = row_l[r] * alpha + vaddvq_f32(vsum);
                        row_m[r] = m_new;
                    }
                    if (!any_contrib) { kt += 2u; continue; }
                    if (valid_q < 32u) {
                        memset(P_row   + valid_q * 64u, 0, (32u - valid_q) * 64u * sizeof(__fp16));
                        memset(P_row_1 + valid_q * 64u, 0, (32u - valid_q) * 64u * sizeof(__fp16));
                    }
                    for (uint32_t rb = 0; rb < 32u; rb += 8u)
                        for (uint32_t cb = 0; cb < 64u; cb += 8u) {
                            neon_transpose_8x8_f16(P_row   + rb * 64u + cb, 64u, Pp   + cb * 32u + rb, 32u);
                            neon_transpose_8x8_f16(P_row_1 + rb * 64u + cb, 64u, Pp_1 + cb * 32u + rb, 32u);
                        }
                    const __fp16 *Vp0 = V_pad_all + (size_t)(kt + 0u) * 64u * 64u;
                    const __fp16 *Vp1 = V_pad_all + (size_t)(kt + 1u) * 64u * 64u;
                    AMX_LDY(amx_ldst_op(0, Pp,        1));
                    AMX_LDY(amx_ldst_op(2, Pp + 64u,  1));
                    AMX_LDX(amx_ldst_op(0, Vp0,       1));
                    AMX_LDX(amx_ldst_op(2, Vp0 + 64u, 1));
                    AMX_LDX(amx_ldst_op(4, Vp0 + 128u,1));
                    AMX_LDX(amx_ldst_op(6, Vp0 + 192u,1));
                    AMX_FMA16(amx_fma16_op(0, 0, 0, 1, 0));
                    AMX_FMA16(amx_fma16_op(1, 0, 1, 1, 0));
                    AMX_FMA16(amx_fma16_op(2, 1, 0, 0, 0));
                    AMX_FMA16(amx_fma16_op(3, 1, 1, 0, 0));
                    AMX_FMA16(amx_fma16_op(4, 2, 0, 0, 0));
                    AMX_FMA16(amx_fma16_op(5, 2, 1, 0, 0));
                    AMX_FMA16(amx_fma16_op(6, 3, 0, 0, 0));
                    AMX_FMA16(amx_fma16_op(7, 3, 1, 0, 0));
                    for (uint32_t k = 4u; k < 64u; k += 4u) {
                        const __fp16 *ap = Pp  + (size_t)k * 32u;
                        const __fp16 *vp = Vp0 + (size_t)k * 64u;
                        AMX_LDY(amx_ldst_op(0, ap,       1));
                        AMX_LDX(amx_ldst_op(0, vp,       1));
                        AMX_LDX(amx_ldst_op(2, vp + 64u, 1));
                        AMX_LDY(amx_ldst_op(2, ap + 64u, 1));
                        AMX_FMA16(amx_fma16_op(0, 0, 0, 0, 0));
                        AMX_FMA16(amx_fma16_op(1, 0, 1, 0, 0));
                        AMX_LDX(amx_ldst_op(4, vp + 128u,1));
                        AMX_FMA16(amx_fma16_op(2, 1, 0, 0, 0));
                        AMX_FMA16(amx_fma16_op(3, 1, 1, 0, 0));
                        AMX_LDX(amx_ldst_op(6, vp + 192u,1));
                        AMX_FMA16(amx_fma16_op(4, 2, 0, 0, 0));
                        AMX_FMA16(amx_fma16_op(5, 2, 1, 0, 0));
                        AMX_FMA16(amx_fma16_op(6, 3, 0, 0, 0));
                        AMX_FMA16(amx_fma16_op(7, 3, 1, 0, 0));
                    }
                    for (uint32_t k = 0u; k < 64u; k += 4u) {
                        const __fp16 *ap = Pp_1 + (size_t)k * 32u;
                        const __fp16 *vp = Vp1  + (size_t)k * 64u;
                        AMX_LDY(amx_ldst_op(0, ap,       1));
                        AMX_LDX(amx_ldst_op(0, vp,       1));
                        AMX_LDX(amx_ldst_op(2, vp + 64u, 1));
                        AMX_LDY(amx_ldst_op(2, ap + 64u, 1));
                        AMX_FMA16(amx_fma16_op(0, 0, 0, 0, 0));
                        AMX_FMA16(amx_fma16_op(1, 0, 1, 0, 0));
                        AMX_LDX(amx_ldst_op(4, vp + 128u,1));
                        AMX_FMA16(amx_fma16_op(2, 1, 0, 0, 0));
                        AMX_FMA16(amx_fma16_op(3, 1, 1, 0, 0));
                        AMX_LDX(amx_ldst_op(6, vp + 192u,1));
                        AMX_FMA16(amx_fma16_op(4, 2, 0, 0, 0));
                        AMX_FMA16(amx_fma16_op(5, 2, 1, 0, 0));
                        AMX_FMA16(amx_fma16_op(6, 3, 0, 0, 0));
                        AMX_FMA16(amx_fma16_op(7, 3, 1, 0, 0));
                    }
                    for (uint32_t j = 0; j < 32u; ++j)
                        AMX_STZ(amx_ldst_op(2u * j, dO_f16 + j * 64u, 1));
                    for (uint32_t r = 0; r < valid_q; ++r) {
                        const __fp16 *src = dO_f16 + r * 64u;
                        float        *dst = O_f32  + r * 64u;
                        for (uint32_t c = 0; c < 64u; c += 8u) {
                            float16x8_t h = vld1q_f16(src + c);
                            vst1q_f32(dst + c,      vaddq_f32(vld1q_f32(dst + c),      vcvt_f32_f16(vget_low_f16(h))));
                            vst1q_f32(dst + c + 4u, vaddq_f32(vld1q_f32(dst + c + 4u), vcvt_f32_f16(vget_high_f16(h))));
                        }
                    }
                    kt += 2u;
                    continue;
                }

                const __fp16 *Vp = V_pad_all + (size_t)kt * 64u * 64u;
                // 2. NEON online softmax -> P_row[32, 64]
                int any_contrib = 0;
                for (uint32_t r = 0; r < valid_q; ++r) {
                    const __fp16 *sr = S_f16 + r * 64u;
                    __fp16       *pr = P_row + r * 64u;
                    float s_buf[64];
                    float32x4_t vmax_v = vdupq_n_f32(-1e20f);
                    if (valid_k == 64u) {
                        for (uint32_t c = 0; c < 64u; c += 8u) {
                            float16x8_t h = vld1q_f16(sr + c);
                            float32x4_t s0 = vminq_f32(vmaxq_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(h)),  v_sc), v_lo), v_hi);
                            float32x4_t s1 = vminq_f32(vmaxq_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(h)), v_sc), v_lo), v_hi);
                            vst1q_f32(s_buf + c,      s0);
                            vst1q_f32(s_buf + c + 4u, s1);
                            vmax_v = vmaxq_f32(vmax_v, vmaxq_f32(s0, s1));
                        }
                    } else {
                        for (uint32_t c = 0; c < valid_k; ++c) {
                            float sv = (float)sr[c] * log2e;
                            if (sv > 60000.0f) sv = 60000.0f;
                            if (sv < -60000.0f) sv = -60000.0f;
                            s_buf[c] = sv;
                        }
                        for (uint32_t c = valid_k; c < 64u; ++c) s_buf[c] = -1e20f;
                        for (uint32_t c = 0; c < 64u; c += 4u) vmax_v = vmaxq_f32(vmax_v, vld1q_f32(s_buf + c));
                    }
                    float m_blk = vmaxvq_f32(vmax_v);
                    float m_old = row_m[r];
                    if (m_blk <= m_old - 24.0f) {
                        memset(pr, 0, 64u * sizeof(__fp16));
                        continue;
                    }
                    any_contrib = 1;
                    float m_new = (m_blk > m_old) ? m_blk : m_old;
                    float alpha = (m_old > -1e15f) ? exp2f(m_old - m_new) : 0.0f;
                    if (alpha != 1.0f && kt > 0u) {
                        float *orow = O_f32 + r * 64u;
                        float32x4_t va = vdupq_n_f32(alpha);
                        for (uint32_t d = 0; d < 64u; d += 16u) {
                            vst1q_f32(orow + d +  0u, vmulq_f32(vld1q_f32(orow + d +  0u), va));
                            vst1q_f32(orow + d +  4u, vmulq_f32(vld1q_f32(orow + d +  4u), va));
                            vst1q_f32(orow + d +  8u, vmulq_f32(vld1q_f32(orow + d +  8u), va));
                            vst1q_f32(orow + d + 12u, vmulq_f32(vld1q_f32(orow + d + 12u), va));
                        }
                    }
                    float32x4_t vmn = vdupq_n_f32(m_new);
                    float32x4_t vsum = vdupq_n_f32(0.0f);
                    if (valid_k == 64u) {
                        for (uint32_t c = 0; c < 64u; c += 8u) {
                            float32x4_t p0 = neon_exp2_f32(vsubq_f32(vld1q_f32(s_buf + c),      vmn));
                            float32x4_t p1 = neon_exp2_f32(vsubq_f32(vld1q_f32(s_buf + c + 4u), vmn));
                            vsum = vaddq_f32(vsum, vaddq_f32(p0, p1));
                            vst1q_f16(pr + c, vcombine_f16(vcvt_f16_f32(p0), vcvt_f16_f32(p1)));
                        }
                        row_l[r] = row_l[r] * alpha + vaddvq_f32(vsum);
                    } else {
                        float l_blk = 0.0f;
                        for (uint32_t c = 0; c < valid_k; ++c) {
                            float pv = exp2f(fmaxf(s_buf[c] - m_new, -126.0f));
                            l_blk += pv;
                            pr[c] = (__fp16)pv;
                        }
                        for (uint32_t c = valid_k; c < 64u; ++c) pr[c] = (__fp16)0.0f;
                        row_l[r] = row_l[r] * alpha + l_blk;
                    }
                    row_m[r] = m_new;
                }
                if (!any_contrib) { kt++; continue; }
                if (valid_q < 32u) memset(P_row + valid_q * 64u, 0, (32u - valid_q) * 64u * sizeof(__fp16));

                for (uint32_t rb = 0; rb < 32u; rb += 8u)
                    for (uint32_t cb = 0; cb < 64u; cb += 8u)
                        neon_transpose_8x8_f16(P_row + rb * 64u + cb, 64u, Pp + cb * 32u + rb, 32u);

                // 3. Single 32x64 AMX_FMA16 pass: O_f32[32, 64] += Pp[32, 64] @ Vp[64, 64]!
                AMX_LDY(amx_ldst_op(0, Pp,        1));
                AMX_LDY(amx_ldst_op(2, Pp + 64u,  1));
                AMX_LDX(amx_ldst_op(0, Vp,        1));
                AMX_LDX(amx_ldst_op(2, Vp + 64u,  1));
                AMX_LDX(amx_ldst_op(4, Vp + 128u, 1));
                AMX_LDX(amx_ldst_op(6, Vp + 192u, 1));
                AMX_FMA16(amx_fma16_op(0, 0, 0, 1, 0));
                AMX_FMA16(amx_fma16_op(1, 0, 1, 1, 0));
                AMX_FMA16(amx_fma16_op(2, 1, 0, 0, 0));
                AMX_FMA16(amx_fma16_op(3, 1, 1, 0, 0));
                AMX_FMA16(amx_fma16_op(4, 2, 0, 0, 0));
                AMX_FMA16(amx_fma16_op(5, 2, 1, 0, 0));
                AMX_FMA16(amx_fma16_op(6, 3, 0, 0, 0));
                AMX_FMA16(amx_fma16_op(7, 3, 1, 0, 0));
                for (uint32_t k = 4u; k < 64u; k += 4u) {
                    const __fp16 *ap = Pp + (size_t)k * 32u;
                    const __fp16 *vp = Vp + (size_t)k * 64u;
                    AMX_LDY(amx_ldst_op(0, ap,        1));
                    AMX_LDX(amx_ldst_op(0, vp,        1));
                    AMX_LDX(amx_ldst_op(2, vp + 64u,  1));
                    AMX_LDY(amx_ldst_op(2, ap + 64u,  1));
                    AMX_FMA16(amx_fma16_op(0, 0, 0, 0, 0));
                    AMX_FMA16(amx_fma16_op(1, 0, 1, 0, 0));
                    AMX_LDX(amx_ldst_op(4, vp + 128u, 1));
                    AMX_FMA16(amx_fma16_op(2, 1, 0, 0, 0));
                    AMX_FMA16(amx_fma16_op(3, 1, 1, 0, 0));
                    AMX_LDX(amx_ldst_op(6, vp + 192u, 1));
                    AMX_FMA16(amx_fma16_op(4, 2, 0, 0, 0));
                    AMX_FMA16(amx_fma16_op(5, 2, 1, 0, 0));
                    AMX_FMA16(amx_fma16_op(6, 3, 0, 0, 0));
                    AMX_FMA16(amx_fma16_op(7, 3, 1, 0, 0));
                }
                for (uint32_t j = 0; j < 32u; ++j)
                    AMX_STZ(amx_ldst_op(2u * j, dO_f16 + j * 64u, 1));

                for (uint32_t r = 0; r < valid_q; ++r) {
                    const __fp16 *src = dO_f16 + r * 64u;
                    float        *dst = O_f32  + r * 64u;
                    for (uint32_t c = 0; c < 64u; c += 8u) {
                        float16x8_t h = vld1q_f16(src + c);
                        vst1q_f32(dst + c,      vaddq_f32(vld1q_f32(dst + c),      vcvt_f32_f16(vget_low_f16(h))));
                        vst1q_f32(dst + c + 4u, vaddq_f32(vld1q_f32(dst + c + 4u), vcvt_f32_f16(vget_high_f16(h))));
                    }
                }
                kt++;
            }

            // Normalize & store O[q0..q0+valid_q-1, h_idx*64..+63]
            for (uint32_t r = 0; r < valid_q; ++r) {
                float inv_l = 1.0f / fmaxf(row_l[r], 1e-30f);
                float32x4_t vin = vdupq_n_f32(inv_l);
                const float *src = O_f32 + r * 64u;
                __fp16      *dst = O_base + (size_t)(q0 + r) * oStride;
                for (uint32_t d = 0; d < 64u; d += 8u) {
                    float16x4_t lo = vcvt_f16_f32(vmulq_f32(vld1q_f32(src + d),      vin));
                    float16x4_t hi = vcvt_f16_f32(vmulq_f32(vld1q_f32(src + d + 4u), vin));
                    vst1q_f16(dst + d, vcombine_f16(lo, hi));
                }
            }
        }
    }

    AMX_CLR();
    return NULL;
}

void h3_amx_flash_attn_d64(const __fp16 *Q_hm, const __fp16 *K_hm, const __fp16 *V_hm,
                           __fp16 *O_out,
                           uint32_t seq_len, uint32_t num_heads,
                           uint32_t task_begin, uint32_t task_end,
                           float inv_sqrt_d, int num_threads)
{
    if (task_begin >= task_end || seq_len == 0u) return;
    if (num_threads < 1) num_threads = 1;
    if (num_threads > 8) num_threads = 8;
    const uint32_t total = task_end - task_begin;
    if ((uint32_t)num_threads > total) num_threads = (int)total;

    AmxFlashD64Job jobs[8];
    uint32_t cur = task_begin;
    for (int t = 0; t < num_threads; ++t) {
        uint32_t cnt = total / (uint32_t)num_threads + ((uint32_t)t < (total % (uint32_t)num_threads) ? 1u : 0u);
        jobs[t] = (AmxFlashD64Job){ Q_hm, K_hm, V_hm, O_out, seq_len, num_heads, cur, cur + cnt, inv_sqrt_d, t };
        cur += cnt;
    }
    amx_pool_run(amx_flash_d64_thread, jobs, sizeof(AmxFlashD64Job), num_threads);
}
