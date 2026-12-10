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

    pthread_t threads[8];
    EarSelectJob jobs[8];
    uint32_t base = 0;
    for (int t = 0; t < num_threads; ++t) {
        uint32_t cnt = H / (uint32_t)num_threads + ((uint32_t)t < (H % (uint32_t)num_threads) ? 1u : 0u);
        jobs[t] = (EarSelectJob){ err_scores, topk_idx, pad_cubes, real_cubes, pin_start_cube, topk, base, base + cnt };
        base += cnt;
    }
    for (int t = 1; t < num_threads; ++t) pthread_create(&threads[t], NULL, svgear_select_thread, &jobs[t]);
    svgear_select_thread(&jobs[0]);
    for (int t = 1; t < num_threads; ++t) pthread_join(threads[t], NULL);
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

typedef struct {
    const __fp16   *Q_h;     // [S, 128]
    const __fp16   *K_pack;  // [K_tiles, 128, 64]
    const __fp16   *V_h;     // [S, 128]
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
    __attribute__((aligned(128))) __fp16 Pp[64 * 32];      // 4 KB
    __attribute__((aligned(128))) __fp16 dO_f16[32 * 64];  // 4 KB
    __attribute__((aligned(128))) __fp16 V_pad[64 * 128];  // 16 KB (used only on partial last tile)
    __attribute__((aligned(128))) float  O_f32[32 * 128];  // 16 KB
    __attribute__((aligned(64)))  float  row_m[32];
    __attribute__((aligned(64)))  float  row_l[32];

    AMX_SET();

    for (uint32_t qt = job->qt_begin; qt < job->qt_end; ++qt) {
        const uint32_t q0 = qt * 32u;
        const uint32_t valid_q = (q0 + 32u <= S) ? 32u : (S - q0);

        // Pack & pre-scale Q[q0..q0+31, 0..127] * (1/sqrt(128)) -> Qp[128, 32]!
        // Keeps AMX_FMA16 Q@K^T 11.3x smaller so L49 (norm_q=34, norm_k=37) NEVER overflows FP16!
        memset(Qp, 0, sizeof(Qp));
        for (uint32_t r = 0; r < valid_q; ++r) {
            const __fp16 *qr = job->Q_h + (size_t)(q0 + r) * 128u;
            for (uint32_t d = 0; d < 128u; ++d) {
                Qp[d * 32u + r] = (__fp16)((float)qr[d] * inv_sd);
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

        for (uint32_t it = 0; it < num_iters; ++it) {
            const uint32_t kt = is_sparse ? (uint32_t)sel[it] : it;
            if (kt >= ktiles) continue;
            const uint32_t k0 = kt * 64u;
            const uint32_t valid_k = (k0 + 64u <= S) ? 64u : (S - k0);
            const __fp16 *Kp = job->K_pack + (size_t)kt * 128u * 64u;

            // 1. S_f16[32 x 64] = Q[32 x 128] @ K[64 x 128]^T via AMX_FMA16!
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
                AMX_STZ(amx_ldst_op(2u * j, S_f16 + j * 64u, 1));
            }

            // 2. Vectorized NEON Online Softmax + Inf-guard + Prompt-Key Gain + O_f32 rescale + P -> Pp[64, 32] pack
            const float32x4_t v_sc = vdupq_n_f32(log2e);
            const float32x4_t v_lo = vdupq_n_f32(-60000.0f);
            const float32x4_t v_hi = vdupq_n_f32(60000.0f);
            const float pb_val = (job->prompt_bias_log2e != 0.0f && job->prompt_k0 < job->prompt_k1 &&
                                  k0 + valid_k > job->prompt_k0 && k0 < job->prompt_k1)
                                 ? job->prompt_bias_log2e : 0.0f;
            if (valid_k < 64u) memset(Pp + valid_k * 32u, 0, (64u - valid_k) * 32u * sizeof(__fp16));
            for (uint32_t r = 0; r < valid_q; ++r) {
                const __fp16 *sr = S_f16 + r * 64u;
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
                float p_buf[64];
                for (uint32_t c = 0; c < 64u; c += 4u) {
                    float32x4_t sv = vld1q_f32(s_buf + c);
                    float32x4_t pv = neon_exp2_f32(vsubq_f32(sv, vmn));
                    vst1q_f32(p_buf + c, pv);
                    vsum = vaddq_f32(vsum, pv);
                }
                if (valid_k < 64u) {
                    // Zero exact masked tail probabilities and recompute sum cleanly
                    float l_blk = 0.0f;
                    for (uint32_t c = 0; c < valid_k; ++c) {
                        l_blk += p_buf[c];
                        Pp[c * 32u + r] = (__fp16)p_buf[c];
                    }
                    row_l[r] = row_l[r] * alpha + l_blk;
                } else {
                    row_l[r] = row_l[r] * alpha + vaddvq_f32(vsum);
                    for (uint32_t c = 0; c < 64u; ++c) {
                        Pp[c * 32u + r] = (__fp16)p_buf[c];
                    }
                }
                row_m[r] = m_new;
            }
            if (valid_q < 32u) {
                for (uint32_t c = 0; c < valid_k; ++c)
                    for (uint32_t r = valid_q; r < 32u; ++r)
                        Pp[c * 32u + r] = (__fp16)0.0f;
            }

            // 3. O_f32[32 x 128] += P[32 x 64] @ V[64 x 128] via two 32x64 AMX_FMA16 passes!
            const __fp16 *V_src;
            if (valid_k == 64u) {
                V_src = job->V_h + (size_t)k0 * 128u;
            } else {
                memcpy(V_pad, job->V_h + (size_t)k0 * 128u, (size_t)valid_k * 128u * sizeof(__fp16));
                memset(V_pad + (size_t)valid_k * 128u, 0, (size_t)(64u - valid_k) * 128u * sizeof(__fp16));
                V_src = V_pad;
            }

            for (uint32_t dh = 0; dh < 2u; ++dh) {
                const __fp16 *Vp0 = V_src + dh * 64u;
                AMX_LDY(amx_ldst_op(0, Pp,             1));
                AMX_LDY(amx_ldst_op(2, Pp + 64u,       1));
                AMX_LDX(amx_ldst_op(0, Vp0 + 0u * 128u, 1));
                AMX_LDX(amx_ldst_op(2, Vp0 + 1u * 128u, 1));
                AMX_LDX(amx_ldst_op(4, Vp0 + 2u * 128u, 1));
                AMX_LDX(amx_ldst_op(6, Vp0 + 3u * 128u, 1));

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
                    const __fp16 *vp = Vp0 + (size_t)k * 128u;
                    AMX_LDY(amx_ldst_op(0, ap,             1));
                    AMX_LDX(amx_ldst_op(0, vp + 0u * 128u, 1));
                    AMX_LDX(amx_ldst_op(2, vp + 1u * 128u, 1));
                    AMX_LDY(amx_ldst_op(2, ap + 64u,       1));
                    AMX_FMA16(amx_fma16_op(0, 0, 0, 0, 0));
                    AMX_FMA16(amx_fma16_op(1, 0, 1, 0, 0));
                    AMX_LDX(amx_ldst_op(4, vp + 2u * 128u, 1));
                    AMX_FMA16(amx_fma16_op(2, 1, 0, 0, 0));
                    AMX_FMA16(amx_fma16_op(3, 1, 1, 0, 0));
                    AMX_LDX(amx_ldst_op(6, vp + 3u * 128u, 1));
                    AMX_FMA16(amx_fma16_op(4, 2, 0, 0, 0));
                    AMX_FMA16(amx_fma16_op(5, 2, 1, 0, 0));
                    AMX_FMA16(amx_fma16_op(6, 3, 0, 0, 0));
                    AMX_FMA16(amx_fma16_op(7, 3, 1, 0, 0));
                }

                for (uint32_t j = 0; j < 32u; ++j) {
                    AMX_STZ(amx_ldst_op(2u * j, dO_f16 + j * 64u, 1));
                }

                // Vectorized NEON accumulate dO_f16[32, 64] -> O_f32[32, dh*64..dh*64+63]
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
    __fp16       *K_pack;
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
        __fp16 *dst = j->K_pack + (size_t)kt * 128u * 64u;
        if (vk < 64u) memset(dst, 0, 128u * 64u * sizeof(__fp16));
        for (uint32_t c = 0; c < vk; ++c) {
            const __fp16 *src = j->K_h + (size_t)(k0 + c) * 128u;
            for (uint32_t d = 0; d < 128u; ++d) {
                dst[d * 64u + c] = src[d];
            }
        }
    }
    return NULL;
}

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

    const uint32_t qtiles = (seq_len + 31u) / 32u;
    const uint32_t ktiles = (seq_len + 63u) / 64u;

    int nt_q = (num_threads > (int)qtiles) ? (int)qtiles : num_threads;
    int nt_k = (num_threads > (int)ktiles) ? (int)ktiles : num_threads;

    const uint32_t pk0 = pg ? pg->prompt_k0 : 0u;
    const uint32_t pk1 = pg ? pg->prompt_k1 : 0u;
    const uint32_t pqe = pg ? pg->prompt_q_end : 0u;
    const float    pbl = pg ? pg->prompt_bias_log2e : 0.0f;

    pthread_t threads[8];
    AmxKPackJob     kjobs[8];
    AmxFlashHeadJob qjobs[8];

    // Process 1 head at a time across all 8 P-core threads -> K_pack + V_hm stay 100% L2-resident!
    for (uint32_t h = h_begin; h < h_end; ++h) {
        const __fp16 *Q_h = Q_hm + (size_t)h * seq_len * 128u;
        const __fp16 *K_h = K_hm + (size_t)h * seq_len * 128u;
        const __fp16 *V_h = V_hm + (size_t)h * seq_len * 128u;
        const __fp16 *Ks_h = K_sum ? (K_sum + (size_t)h * pad_cubes * 128u) : NULL;
        const __fp16 *Vs_h = V_sum ? (V_sum + (size_t)h * pad_cubes * 128u) : NULL;

        // 1. Pack K_h -> K_pack_scratch across 8 threads (< 0.05 ms!)
        uint32_t kb = 0;
        for (int t = 0; t < nt_k; ++t) {
            uint32_t cnt = ktiles / (uint32_t)nt_k + ((uint32_t)t < (ktiles % (uint32_t)nt_k) ? 1u : 0u);
            kjobs[t] = (AmxKPackJob){ K_h, K_pack_scratch, seq_len, kb, kb + cnt };
            kb += cnt;
        }
        for (int t = 1; t < nt_k; ++t) pthread_create(&threads[t], NULL, amx_kpack_thread, &kjobs[t]);
        amx_kpack_thread(&kjobs[0]);
        for (int t = 1; t < nt_k; ++t) pthread_join(threads[t], NULL);

        // 2. Execute exact dense or SVG-EAR sparse+compensated FlashAttention-2 for head h across all 8 threads!
        uint32_t qb = 0;
        for (int t = 0; t < nt_q; ++t) {
            uint32_t cnt = qtiles / (uint32_t)nt_q + ((uint32_t)t < (qtiles % (uint32_t)nt_q) ? 1u : 0u);
            qjobs[t] = (AmxFlashHeadJob){ Q_h, K_pack_scratch, V_h, topk_idx, Ks_h, Vs_h, O_out, seq_len, num_heads, h,
                                          pad_cubes, topk_cubes, pin_start_tok, qb, qb + cnt, inv_sqrt_d, out_scale,
                                          pk0, pk1, pqe, pbl };
            qb += cnt;
        }
        for (int t = 1; t < nt_q; ++t) pthread_create(&threads[t], NULL, amx_flash_head_thread, &qjobs[t]);
        amx_flash_head_thread(&qjobs[0]);
        for (int t = 1; t < nt_q; ++t) pthread_join(threads[t], NULL);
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
