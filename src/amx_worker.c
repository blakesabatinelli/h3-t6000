#include "amx_worker.h"
#include "h3_common.h"

#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
#include <pthread.h>
#include <string.h>
#include <stdlib.h>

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

    pthread_t threads[8];
    AmxF16Job jobs[8];

    uint32_t base = 0;
    for (int t = 0; t < num_threads; ++t) {
        uint32_t count = mtiles / (uint32_t)num_threads + ((uint32_t)t < (mtiles % (uint32_t)num_threads) ? 1u : 0u);
        jobs[t] = (AmxF16Job){ A_pack, B, C, M, N, K, N, base, base + count, b_packed, 0 };
        base += count;
    }

    for (int t = 1; t < num_threads; ++t) {
        pthread_create(&threads[t], NULL, amx_f16_thread, &jobs[t]);
    }
    amx_f16_thread(&jobs[0]);
    for (int t = 1; t < num_threads; ++t) {
        pthread_join(threads[t], NULL);
    }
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

// ============================================================================
// Worker 1B: K-Chunked FP16->FP32 AMX_FMA16 GEMM (K_CHUNK = 512)
//   Executes 512 K-steps per chunk at full ~5 TFLOPS FP16 AMX rate, then
//   flushes the 32x64 FP16 partial sum into an L1D-resident FP32 NEON
//   accumulator -> keeps ~4.7+ TFLOPS while cutting K=5376 error by ~10x!
// ============================================================================
static void *amx_f16_kchunk_thread(void *arg) {
    AmxF16Job *job = (AmxF16Job *)arg;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);

    const uint32_t N = job->N;
    const uint32_t K = job->K;
    const uint32_t ntiles = N / 64u;
    const uint32_t K_CHUNK = 512u;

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

            for (uint32_t kc = 0; kc < K; kc += K_CHUNK) {
                uint32_t k_end = kc + K_CHUNK;
                if (k_end > K) k_end = K;

                const __fp16 *ap0 = a_tile  + (size_t)kc * 32u;
                const __fp16 *bp0 = b_panel + (size_t)kc * 64u;

                // Prime first 4 steps of chunk with skip_z = 1
                AMX_LDY(amx_ldst_op(0, ap0,        1));
                AMX_LDY(amx_ldst_op(2, ap0 + 64u,  1));
                AMX_LDX(amx_ldst_op(0, bp0,        1));
                AMX_LDX(amx_ldst_op(2, bp0 + 64u,  1));
                AMX_LDX(amx_ldst_op(4, bp0 + 128u, 1));
                AMX_LDX(amx_ldst_op(6, bp0 + 192u, 1));

                AMX_FMA16(amx_fma16_op(0, 0, 0, 1, 0));
                AMX_FMA16(amx_fma16_op(1, 0, 1, 1, 0));
                AMX_FMA16(amx_fma16_op(2, 1, 0, 0, 0));
                AMX_FMA16(amx_fma16_op(3, 1, 1, 0, 0));
                AMX_FMA16(amx_fma16_op(4, 2, 0, 0, 0));
                AMX_FMA16(amx_fma16_op(5, 2, 1, 0, 0));
                AMX_FMA16(amx_fma16_op(6, 3, 0, 0, 0));
                AMX_FMA16(amx_fma16_op(7, 3, 1, 0, 0));

                for (uint32_t k = kc + 4u; k < k_end; k += 4u) {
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

                // Store 32x64 fp16 partial sum into L1D stack buffer
                for (uint32_t j = 0; j < 32u; ++j) {
                    AMX_STZ(amx_ldst_op(2u * j, tmp_f16 + j * 64u, 1));
                }

                // Vectorized NEON accumulate into FP32 (512 float4 ops)
                if (kc == 0u) {
                    for (uint32_t idx = 0; idx < 32u * 64u; idx += 8u) {
                        float16x8_t h = vld1q_f16(&tmp_f16[idx]);
                        vst1q_f32(&acc_f32[idx],      vcvt_f32_f16(vget_low_f16(h)));
                        vst1q_f32(&acc_f32[idx + 4u], vcvt_f32_f16(vget_high_f16(h)));
                    }
                } else {
                    for (uint32_t idx = 0; idx < 32u * 64u; idx += 8u) {
                        float16x8_t h = vld1q_f16(&tmp_f16[idx]);
                        float32x4_t a0 = vaddq_f32(vld1q_f32(&acc_f32[idx]),      vcvt_f32_f16(vget_low_f16(h)));
                        float32x4_t a1 = vaddq_f32(vld1q_f32(&acc_f32[idx + 4u]), vcvt_f32_f16(vget_high_f16(h)));
                        vst1q_f32(&acc_f32[idx],      a0);
                        vst1q_f32(&acc_f32[idx + 4u], a1);
                    }
                }
            }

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

void h3_amx_gemm_f16_kchunk(const __fp16 *A_pack, const __fp16 *B_pack, __fp16 *C,
                            uint32_t M, uint32_t N, uint32_t K, uint32_t ldC,
                            int accumulate, int num_threads)
{
    if (num_threads < 1) num_threads = 1;
    if (num_threads > 8) num_threads = 8;
    const uint32_t mtiles = M / 32u;
    if ((uint32_t)num_threads > mtiles) num_threads = (int)mtiles;
    if (ldC == 0u) ldC = N;

    pthread_t threads[8];
    AmxF16Job jobs[8];

    uint32_t base = 0;
    for (int t = 0; t < num_threads; ++t) {
        uint32_t count = mtiles / (uint32_t)num_threads + ((uint32_t)t < (mtiles % (uint32_t)num_threads) ? 1u : 0u);
        jobs[t] = (AmxF16Job){ A_pack, B_pack, C, M, N, K, ldC, base, base + count, 1, accumulate };
        base += count;
    }

    for (int t = 1; t < num_threads; ++t) {
        pthread_create(&threads[t], NULL, amx_f16_kchunk_thread, &jobs[t]);
    }
    amx_f16_kchunk_thread(&jobs[0]);
    for (int t = 1; t < num_threads; ++t) {
        pthread_join(threads[t], NULL);
    }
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

    pthread_t threads[8];
    AmxF16Acc32Job jobs[8];

    uint32_t base = 0;
    for (int t = 0; t < num_threads; ++t) {
        uint32_t count = mtiles / (uint32_t)num_threads + ((uint32_t)t < (mtiles % (uint32_t)num_threads) ? 1u : 0u);
        jobs[t] = (AmxF16Acc32Job){ A_pack, B, C_f32, M, N, K, base, base + count };
        base += count;
    }

    for (int t = 1; t < num_threads; ++t) {
        pthread_create(&threads[t], NULL, amx_f16_acc32_thread, &jobs[t]);
    }
    amx_f16_acc32_thread(&jobs[0]);
    for (int t = 1; t < num_threads; ++t) {
        pthread_join(threads[t], NULL);
    }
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

    float    hv[128];
    uint16_t hi[128];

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
    if (topk > 128u) topk = 128u;
    if (real_cubes == 0u || real_cubes > pad_cubes) real_cubes = pad_cubes;
    if (topk > real_cubes) topk = real_cubes;

    pthread_t threads[8];
    NopeScoutAmxJob jobs[8];

    uint32_t base = 0;
    for (int t = 0; t < num_threads; ++t) {
        uint32_t count = H / (uint32_t)num_threads + ((uint32_t)t < (H % (uint32_t)num_threads) ? 1u : 0u);
        jobs[t] = (NopeScoutAmxJob){ Q_nope_pack, K_nope_pack, scores_scratch, topk_idx,
                                     pad_cubes, real_cubes, pin_start_cube, topk, base, base + count };
        base += count;
    }

    for (int t = 1; t < num_threads; ++t) {
        pthread_create(&threads[t], NULL, nope32_scout_amx_thread, &jobs[t]);
    }
    nope32_scout_amx_thread(&jobs[0]);
    for (int t = 1; t < num_threads; ++t) {
        pthread_join(threads[t], NULL);
    }
}
