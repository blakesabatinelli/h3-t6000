#import "h3_block.h"
#include "h3_common.h"
#include "h3bt_format.h"
#include "amx_worker.h"
#include "ane_worker.h"

#include <Accelerate/Accelerate.h>
#include <IOSurface/IOSurface.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

struct GemmDimsHost {
    uint32_t M, N, K, ldC, accumulate;
};

struct HoloBitPackParamsHost {
    uint32_t rows, K, n_bits;
    float    clip_sigma;
};

struct HoloHbpgParamsHost {
    uint32_t M, N, K_words, add_base, ldC;
};

struct HoloRowCenterHost {
    uint32_t M, K, sub_shift, sub_M;
};

static inline void holo_calc_sub(uint32_t mGpu, uint32_t rank, uint32_t *outShift, uint32_t *outSubM) {
    uint32_t sh = (mGpu >= 2048u) ? 2u : ((mGpu >= 1024u) ? 1u : 0u);
    uint32_t mSub = ((mGpu >> sh) / 64u) * 64u;
    if (mSub < rank + 64u) { sh = 0u; mSub = mGpu; }
    *outShift = sh;
    *outSubM  = mSub;
}

static void holo_ortho_cols_f32(float *A, int rows, int r, float *G) {
    memset(G, 0, (size_t)r * r * sizeof(float));
    cblas_ssyrk(CblasRowMajor, CblasUpper, CblasTrans, r, rows, 1.0f, A, r, 0.0f, G, r);
    double tr = 0.0;
    for (int i = 0; i < r; ++i) tr += (double)G[(size_t)i * r + i];
    float jitter = (float)fmax(1e-6, (tr / (double)r) * 1e-6);
    for (int i = 0; i < r; ++i) G[(size_t)i * r + i] += jitter;
    __LAPACK_int n_l = r, info = 0;
    char uplo = 'L';
    spotrf_(&uplo, &n_l, G, &n_l, &info);
    if (info == 0) {
        cblas_strsm(CblasRowMajor, CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit,
                    rows, r, 1.0f, G, r, A, r);
        return;
    }
    // Bulletproof Modified Gram-Schmidt fallback if rank-deficient / near-singular
    for (int j = 0; j < r; ++j) {
        for (int k = 0; k < j; ++k) {
            double dot = 0.0;
            for (int i = 0; i < rows; ++i) dot += (double)A[(size_t)i * r + k] * (double)A[(size_t)i * r + j];
            float d = (float)dot;
            for (int i = 0; i < rows; ++i) A[(size_t)i * r + j] -= d * A[(size_t)i * r + k];
        }
        double nrm2 = 0.0;
        for (int i = 0; i < rows; ++i) {
            double v = (double)A[(size_t)i * r + j];
            nrm2 += v * v;
        }
        if (nrm2 > 1e-12) {
            float inv = (float)(1.0 / sqrt(nrm2));
            for (int i = 0; i < rows; ++i) A[(size_t)i * r + j] *= inv;
        } else {
            for (int i = 0; i < rows; ++i) A[(size_t)i * r + j] = 0.0f;
        }
    }
}

struct W4GemmDimsHost {
    uint32_t M, N, K, num_k_tiles, kt_offset, total_k_tiles;
};

struct TriDequantDimsHost {
    uint32_t M, N, K, num_k_tiles, kt_offset, total_k_tiles;
    uint32_t ane_ic_chunk, ane_k_chunks, ane_oc, ane_seq;
};

struct DualNormParamsHost {
    uint32_t seq_len, hidden_size, m_gpu_split;
    float    eps;
    uint32_t apply_hadamard;
    float    sub_scale;
};

struct RopePoolParamsHost {
    uint32_t seq_len, num_heads, num_cubes;
    float    qk_norm_eps;
};

struct EarProbeParamsHost {
    uint32_t seq_len, num_heads, pad_cubes, pin_cubes;
    float    inv_sqrt_d;
};

struct FlashAttnParamsHost {
    uint32_t seq_len, num_heads, num_cubes, topk_cubes;
    float    inv_sqrt_d, log_cube_size;
    uint32_t pin_start_tok;
    uint32_t head_offset;
    float    out_scale;
    uint32_t prompt_k0, prompt_k1, prompt_q_end;
    float    prompt_bias_log2e;
    uint32_t q_offset;
};

struct SwiGluChunkParamsHost {
    uint32_t chunk_tokens, ffn_dim, m_gpu_split;
    float    act_scale;
};

struct GatedAddParamsHost {
    uint32_t seq_len, hidden_size;
    float    sub_scale;
};

struct AneBridgeParamsHost {
    uint32_t ic_chunk, k_chunks, oc, seq, ld_mat, accumulate;
};

typedef struct {
    H3AneKernel  *kern;
    id<MTLBuffer> mtlIn[2 * H3_ANE_MAX_PASSES];   // pass p uses pair (2p, 2p+1)
    id<MTLBuffer> mtlOut[2 * H3_ANE_MAX_PASSES];
    uint32_t      ic_chunk, k_chunks, oc, seq;
    uint32_t      passes;      // passes in use for the current block (rows = passes * seq)
    uint32_t      max_passes;  // ping-pong pairs that exist (1 = original behaviour)
} H3AneSlot;

// How many S=4096 ANE passes a slab of `rows` tokens should get.
//   The kernel must stay at S=4096 (S=5120 falls off the M1 SRAM cliff, 6.25 -> 3.33 TFLOPS), so a long
//   clip needs more passes, not a bigger kernel. Pass p pays off once p ANE passes finish before GPU+AMX
//   finish the rows they would have with p-1 passes. Measured on W8 704x384 124f (S=11072): ANE 4096 rows
//   in 37.4 s, GPU+AMX 6976 rows in 38.5 s -> ANE rate / (GPU+AMX rate) = 0.60.
//   -> 1 pass up to S=17728 (the 5 s clip is unchanged), 2 passes from S=17749, 3 from S=28672.
static uint32_t h3_ane_passes_for(uint32_t rows, uint32_t seq, uint32_t max_passes) {
    uint32_t p = 1u;
    while (p < max_passes &&
           (uint64_t)(p + 1u) * seq * 100ull <= 60ull * (uint64_t)(rows > p * seq ? rows - p * seq : 0u)) ++p;
    return p;
}

static BOOL ane_slot_covers(H3AneSlot *slot, uint32_t rows) {
    if (!slot->kern || slot->seq == 0u) return NO;
    for (uint32_t p = 1u; p <= slot->max_passes; ++p) {
        if (rows == p * slot->seq) { slot->passes = p; return YES; }
    }
    return NO;
}

// Persistent single-thread ANE executor (zero per-slab pthread_create/join!)
// Supports BOTH linear slab eval (mode=0) AND multi-head exact dense FlashAttention (mode=1)!
typedef struct {
    pthread_t        thread;
    pthread_mutex_t  mu;
    pthread_cond_t   cv;
    _Atomic uint64_t gen;
    _Atomic uint64_t done_gen;
    _Atomic int      sleeping;
    int              initialized;
    int              mode; // 0 = linear eval_slot, 1 = dense attn heads, 2 = sparse SVG-EAR attn heads
    H3AneKernel     *kern;
    int              slot;
    uint32_t         passes; // mode 0: run slot, slot+2, slot+4 back to back
    // Attention mode arguments
    const __fp16    *Q_hm;
    const __fp16    *K_hm;
    const __fp16    *V_hm;
    const __fp16    *K_sum;
    const __fp16    *V_sum;
    const float     *ear_scores;
    __fp16          *O_out;
    uint32_t         validS, num_heads, pad_cubes, pin_cubes, topk_cubes, h_begin, h_end;
    uint32_t         pk0, pk1, pqe;
    float            prompt_gain;
    double           ms_eval;
    int              rc;
} H3AneRunner;

static H3AneRunner g_ane_runner = {
    .mu = PTHREAD_MUTEX_INITIALIZER,
    .cv = PTHREAD_COND_INITIALIZER,
};

static void *ane_runner_loop(void *arg) {
    (void)arg;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    uint64_t my_gen = 0;
    for (;;) {
        uint64_t cur = atomic_load_explicit(&g_ane_runner.gen, memory_order_acquire);
        if (cur == my_gen) {
            int spun = 0;
            while ((cur = atomic_load_explicit(&g_ane_runner.gen, memory_order_acquire)) == my_gen && spun < 4000) {
                __asm__ volatile("yield");
                spun++;
            }
            if (cur == my_gen) {
                pthread_mutex_lock(&g_ane_runner.mu);
                atomic_fetch_add_explicit(&g_ane_runner.sleeping, 1, memory_order_seq_cst);
                while ((cur = atomic_load_explicit(&g_ane_runner.gen, memory_order_seq_cst)) == my_gen) {
                    pthread_cond_wait(&g_ane_runner.cv, &g_ane_runner.mu);
                }
                atomic_fetch_sub_explicit(&g_ane_runner.sleeping, 1, memory_order_seq_cst);
                pthread_mutex_unlock(&g_ane_runner.mu);
            }
        }
        my_gen = cur;
        double t0 = h3_now_sec();
        if (g_ane_runner.mode == 0) {
            int rcAll = 0;
            for (uint32_t p = 0; p < g_ane_runner.passes && rcAll == 0; ++p)
                rcAll = h3_ane_eval_slot(g_ane_runner.kern, g_ane_runner.slot + 2 * (int)p);
            g_ane_runner.rc = rcAll;
        } else if (g_ane_runner.mode == 1) {
            g_ane_runner.rc = h3_ane_run_attn_heads(g_ane_runner.kern,
                                                    g_ane_runner.Q_hm, g_ane_runner.K_hm, g_ane_runner.V_hm,
                                                    g_ane_runner.O_out,
                                                    g_ane_runner.validS, g_ane_runner.num_heads,
                                                    g_ane_runner.h_begin, g_ane_runner.h_end,
                                                    g_ane_runner.pk0, g_ane_runner.pk1, g_ane_runner.pqe,
                                                    g_ane_runner.prompt_gain);
        } else {
            g_ane_runner.rc = h3_ane_run_attn_ear_heads(g_ane_runner.kern,
                                                        g_ane_runner.Q_hm, g_ane_runner.K_hm, g_ane_runner.V_hm,
                                                        g_ane_runner.K_sum, g_ane_runner.V_sum, g_ane_runner.ear_scores,
                                                        g_ane_runner.O_out,
                                                        g_ane_runner.validS, g_ane_runner.num_heads,
                                                        g_ane_runner.pad_cubes, g_ane_runner.pin_cubes, g_ane_runner.topk_cubes,
                                                        g_ane_runner.h_begin, g_ane_runner.h_end,
                                                        g_ane_runner.pk0, g_ane_runner.pk1, g_ane_runner.pqe,
                                                        g_ane_runner.prompt_gain);
        }
        g_ane_runner.ms_eval = (h3_now_sec() - t0) * 1e3;
        atomic_store_explicit(&g_ane_runner.done_gen, my_gen, memory_order_release);
    }
    return NULL;
}

static void ane_runner_ensure_init(void) {
    if (__builtin_expect(!g_ane_runner.initialized, 0)) {
        pthread_mutex_lock(&g_ane_runner.mu);
        if (!g_ane_runner.initialized) {
            atomic_init(&g_ane_runner.gen, 0);
            atomic_init(&g_ane_runner.done_gen, 0);
            atomic_init(&g_ane_runner.sleeping, 0);
            pthread_create(&g_ane_runner.thread, NULL, ane_runner_loop, NULL);
            g_ane_runner.initialized = 1;
        }
        pthread_mutex_unlock(&g_ane_runner.mu);
    }
}

static void ane_runner_kick(void) {
    atomic_fetch_add_explicit(&g_ane_runner.gen, 1, memory_order_seq_cst);
    if (atomic_load_explicit(&g_ane_runner.sleeping, memory_order_seq_cst) > 0) {
        pthread_mutex_lock(&g_ane_runner.mu);
        pthread_cond_signal(&g_ane_runner.cv);
        pthread_mutex_unlock(&g_ane_runner.mu);
    }
}

static void ane_runner_launch(H3AneKernel *kern, int slot, uint32_t passes) {
    ane_runner_ensure_init();
    g_ane_runner.mode = 0;
    g_ane_runner.kern = kern;
    g_ane_runner.slot = slot & 1;
    g_ane_runner.passes = passes ? passes : 1u;
    ane_runner_kick();
}

static void ane_runner_launch_attn(H3AneKernel *kern,
                                   const __fp16 *Q_hm, const __fp16 *K_hm, const __fp16 *V_hm,
                                   __fp16 *O_out, uint32_t validS, uint32_t num_heads,
                                   uint32_t h_begin, uint32_t h_end,
                                   uint32_t pk0, uint32_t pk1, uint32_t pqe, float prompt_gain)
{
    ane_runner_ensure_init();
    g_ane_runner.mode        = 1;
    g_ane_runner.kern        = kern;
    g_ane_runner.Q_hm        = Q_hm;
    g_ane_runner.K_hm        = K_hm;
    g_ane_runner.V_hm        = V_hm;
    g_ane_runner.O_out       = O_out;
    g_ane_runner.validS      = validS;
    g_ane_runner.num_heads   = num_heads;
    g_ane_runner.h_begin     = h_begin;
    g_ane_runner.h_end       = h_end;
    g_ane_runner.pk0         = pk0;
    g_ane_runner.pk1         = pk1;
    g_ane_runner.pqe         = pqe;
    g_ane_runner.prompt_gain = prompt_gain;
    ane_runner_kick();
}

static void ane_runner_launch_attn_ear(H3AneKernel *kern,
                                       const __fp16 *Q_hm, const __fp16 *K_hm, const __fp16 *V_hm,
                                       const __fp16 *K_sum, const __fp16 *V_sum, const float *ear_scores,
                                       __fp16 *O_out, uint32_t validS, uint32_t num_heads,
                                       uint32_t pad_cubes, uint32_t pin_cubes, uint32_t topk_cubes,
                                       uint32_t h_begin, uint32_t h_end,
                                       uint32_t pk0, uint32_t pk1, uint32_t pqe, float prompt_gain)
{
    ane_runner_ensure_init();
    g_ane_runner.mode        = 2;
    g_ane_runner.kern        = kern;
    g_ane_runner.Q_hm        = Q_hm;
    g_ane_runner.K_hm        = K_hm;
    g_ane_runner.V_hm        = V_hm;
    g_ane_runner.K_sum       = K_sum;
    g_ane_runner.V_sum       = V_sum;
    g_ane_runner.ear_scores  = ear_scores;
    g_ane_runner.O_out       = O_out;
    g_ane_runner.validS      = validS;
    g_ane_runner.num_heads   = num_heads;
    g_ane_runner.pad_cubes   = pad_cubes;
    g_ane_runner.pin_cubes   = pin_cubes;
    g_ane_runner.topk_cubes  = topk_cubes;
    g_ane_runner.h_begin     = h_begin;
    g_ane_runner.h_end       = h_end;
    g_ane_runner.pk0         = pk0;
    g_ane_runner.pk1         = pk1;
    g_ane_runner.pqe         = pqe;
    g_ane_runner.prompt_gain = prompt_gain;
    ane_runner_kick();
}

static int ane_runner_wait(double *out_ms) {
    uint64_t target = atomic_load_explicit(&g_ane_runner.gen, memory_order_relaxed);
    while (atomic_load_explicit(&g_ane_runner.done_gen, memory_order_acquire) < target) {
        __asm__ volatile("yield");
    }
    if (out_ms) *out_ms = g_ane_runner.ms_eval;
    return g_ane_runner.rc;
}

static void check_f16_stage(const char *tag, const __fp16 *ptr, uint32_t rows, uint32_t cols,
                            uint32_t mGpu, uint32_t mAne)
{
    int bad = 0; uint32_t br = 0, bc = 0; float mx = 0.0f, bval = 0.0f;
    for (uint32_t r = 0; r < rows; ++r) {
        const __fp16 *rp = ptr + (size_t)r * cols;
        for (uint32_t c = 0; c < cols; ++c) {
            float v = (float)rp[c];
            if (!isfinite(v)) {
                if (bad == 0) { br = r; bc = c; bval = v; }
                bad++;
            } else {
                float av = fabsf(v);
                if (av > mx) mx = av;
            }
        }
    }
    if (bad > 0) {
        const char *part = (br < mGpu) ? "GPU" : ((br < mGpu + mAne) ? "ANE" : "AMX");
        printf("    [STAGE-BAD] %-16s: bad=%d first=(r=%u c=%u val=%g part=%s mG=%u mN=%u) max_finite=%.1f\n",
               tag, bad, br, bc, bval, part, mGpu, mAne, mx);
        fflush(stdout);
    }
}

static void check_f32_stage(const char *tag, const float *ptr, uint32_t rows, uint32_t cols,
                            uint32_t mGpu, uint32_t mAne)
{
    int bad = 0; uint32_t br = 0, bc = 0; float mx = 0.0f, bval = 0.0f;
    for (uint32_t r = 0; r < rows; ++r) {
        const float *rp = ptr + (size_t)r * cols;
        for (uint32_t c = 0; c < cols; ++c) {
            float v = rp[c];
            if (!isfinite(v)) {
                if (bad == 0) { br = r; bc = c; bval = v; }
                bad++;
            } else {
                float av = fabsf(v);
                if (av > mx) mx = av;
            }
        }
    }
    if (bad > 0) {
        const char *part = (br < mGpu) ? "GPU" : ((br < mGpu + mAne) ? "ANE" : "AMX");
        printf("    [STAGE-BAD] %-16s: bad=%d first=(r=%u c=%u val=%g part=%s mG=%u mN=%u) max_finite=%.1f\n",
               tag, bad, br, bc, bval, part, mGpu, mAne, mx);
        fflush(stdout);
    }
}

static id<MTLComputePipelineState> load_pso(id<MTLDevice> dev, id<MTLLibrary> lib, const char *name) {
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (!fn) { fprintf(stderr, "FATAL [H3BlockEngine]: Metal kernel '%s' missing\n", name); exit(1); }
    NSError *err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) { fprintf(stderr, "FATAL [H3BlockEngine]: PSO '%s': %s\n", name, [[err localizedDescription] UTF8String]); exit(1); }
    return pso;
}

// Wrap ping-pong slots s0 and s0+1 of an ANE kernel as zero-copy Metal buffers.
static BOOL wrap_ane_slot_pair(id<MTLDevice> dev, H3AneSlot *slot, H3AneKernel *k, int s0)
{
    for (int s = s0; s < s0 + 2; ++s) {
        IOSurfaceRef ioIn  = (IOSurfaceRef)h3_ane_input_iosurface_slot(k, s);
        IOSurfaceRef ioOut = (IOSurfaceRef)h3_ane_output_iosurface_slot(k, s);

        IOSurfaceLock(ioIn, 0, NULL);
        void *inBase = IOSurfaceGetBaseAddress(ioIn);
        size_t inSz  = (IOSurfaceGetAllocSize(ioIn) + 16383ULL) & ~16383ULL;
        IOSurfaceUnlock(ioIn, 0, NULL);

        IOSurfaceLock(ioOut, 0, NULL);
        void *outBase = IOSurfaceGetBaseAddress(ioOut);
        size_t outSz  = (IOSurfaceGetAllocSize(ioOut) + 16383ULL) & ~16383ULL;
        IOSurfaceUnlock(ioOut, 0, NULL);

        id<MTLBuffer> mIn  = [dev newBufferWithBytesNoCopy:inBase  length:inSz  options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> mOut = [dev newBufferWithBytesNoCopy:outBase length:outSz options:MTLResourceStorageModeShared deallocator:nil];
        if (!mIn || !mOut) return NO;
        slot->mtlIn[s]  = mIn;
        slot->mtlOut[s] = mOut;
    }
    return YES;
}

static BOOL init_ane_slot(id<MTLDevice> dev, H3AneSlot *slot,
                          uint32_t ic_chunk, uint32_t k_chunks, uint32_t oc, uint32_t seq)
{
    *slot = (H3AneSlot){};
    H3AneKernel *k = h3_ane_compile_dyn_matmul(ic_chunk, k_chunks, oc, seq);
    if (!k) return NO;
    if (!wrap_ane_slot_pair(dev, slot, k, 0)) {
        h3_ane_destroy(k);
        *slot = (H3AneSlot){};
        return NO;
    }

    slot->kern     = k;
    slot->ic_chunk = ic_chunk;
    slot->k_chunks = k_chunks;
    slot->oc       = oc;
    slot->seq      = seq;
    slot->passes     = 1u;
    slot->max_passes = 1u;
    return YES;
}

// Give a slot up to `want` passes. Each new pair is proven with one real eval before it is used, so a
// machine that refuses the extra surfaces simply keeps the original single pass.
static uint32_t extend_ane_slot(id<MTLDevice> dev, H3AneSlot *slot, uint32_t want) {
    while (slot->max_passes < want && slot->max_passes < H3_ANE_MAX_PASSES) {
        const uint32_t pair = slot->max_passes;
        if (h3_ane_add_slot_pair(slot->kern, pair) != 0) break;
        if (!wrap_ane_slot_pair(dev, slot, slot->kern, (int)(2u * pair))) break;
        if (h3_ane_eval_slot(slot->kern, (int)(2u * pair)) != 0 ||
            h3_ane_eval_slot(slot->kern, (int)(2u * pair) + 1) != 0) break;
        slot->max_passes = pair + 1u;
    }
    return slot->max_passes;
}

typedef struct {
    const H3W4Linear *W;
    __unsafe_unretained id<MTLBuffer> outC;
    uint32_t kOff;
    uint32_t nOff;
    uint32_t colOut;
    uint32_t ldC;
    uint32_t accumulate;
    int32_t  holoSlabIdx; // 0..27 inside .h3bt block, or -1 for exact FP16!
} H3SlabDesc;

@implementation H3BlockEngine {
    id<MTLDevice>       _dev;
    id<MTLCommandQueue> _queue;

    id<MTLComputePipelineState> _psoGemm64;
    id<MTLComputePipelineState> _psoDequantDual;
    id<MTLComputePipelineState> _psoDequantW8Dual;
    id<MTLComputePipelineState> _psoDequantTri;
    id<MTLComputePipelineState> _psoDequantW8Tri;
    id<MTLComputePipelineState> _psoDequantAmxAne;
    id<MTLComputePipelineState> _psoDequantW8AmxAne;
    id<MTLComputePipelineState> _psoHoloRowCenter;
    id<MTLComputePipelineState> _psoHoloGemm64;
    id<MTLComputePipelineState> _psoHoloGemmAmxB;
    id<MTLComputePipelineState> _psoHoloPackA;
    id<MTLComputePipelineState> _psoHoloBt1;
    id<MTLComputePipelineState> _psoHoloHbpg4;
    id<MTLComputePipelineState> _psoHoloBt4;
    id<MTLComputePipelineState> _psoQuantAAmxI8;
    id<MTLComputePipelineState> _psoQuantBAmxI8;
    id<MTLComputePipelineState> _psoDualNorm;
    id<MTLComputePipelineState> _psoQkRopeHM;
    id<MTLComputePipelineState> _psoCubePool;
    id<MTLComputePipelineState> _psoEarProbe;
    id<MTLComputePipelineState> _psoAttnDense;
    id<MTLComputePipelineState> _psoAttnSparse;
    id<MTLComputePipelineState> _psoAttnDiagGhostDense;
    id<MTLComputePipelineState> _psoAttnDiagGhostSparse;
    id<MTLComputePipelineState> _psoSwiGluDual;
    id<MTLComputePipelineState> _psoSwiGluBfp;
    id<MTLComputePipelineState> _psoGatedAdd;
    id<MTLComputePipelineState> _psoGatedAddBfp;
    id<MTLComputePipelineState> _psoPackAmx;
    id<MTLComputePipelineState> _psoAnePackX;
    id<MTLComputePipelineState> _psoAnePackXDual;
    id<MTLComputePipelineState> _psoAnePackW;
    id<MTLComputePipelineState> _psoAneUnpackY;

    // Reusable buffers
    id<MTLBuffer> _bufCodebook;
    id<MTLBuffer> _bufZeros;
    id<MTLBuffer> _bufNormRow;     // [mGpu + mAne, 5376] row-major for GPU + ANE!
    id<MTLBuffer> _bufNormAmx;     // [mAmx/32, 5376, 32] AMX-packed
    id<MTLBuffer> _bufQ;           // [maxSeqLen, 7168] (reused as AttnO)
    id<MTLBuffer> _bufK;           // [maxSeqLen, 7168] (reused as AttnAmx)
    id<MTLBuffer> _bufV;           // [maxSeqLen, 7168] (reused as sublayer out)
    id<MTLBuffer> _bufQhm;         // [56, maxSeqLen, 128]
    id<MTLBuffer> _bufKhm;
    id<MTLBuffer> _bufVhm;

    id<MTLBuffer> _bufQNopePack;
    id<MTLBuffer> _bufKNopePack;
    id<MTLBuffer> _bufQSum;
    id<MTLBuffer> _bufKSum;
    id<MTLBuffer> _bufVSum;
    id<MTLBuffer> _bufVStats;
    id<MTLBuffer> _bufScoutScores;
    id<MTLBuffer> _bufEarScores;
    id<MTLBuffer> _bufTopKIdx;

    id<MTLBuffer> _bufSlabGpu[2];
    id<MTLBuffer> _bufSlabAmx[2];

    id<MTLBuffer> _bufGateSlab;
    id<MTLBuffer> _bufUpSlab;
    id<MTLBuffer> _bufActRowSlab;  // [mGpu + mAne, 1792] row-major for GPU + ANE!
    id<MTLBuffer> _bufActAmxSlab;  // [mAmx/32, 1792, 32]
    id<MTLBuffer> _bufRowExp;      // [maxSeqLen] int8_t per-token power-of-two BFP exponent!
    id<MTLBuffer> _bufAmxKPack;    // [ceil(maxSeq/64), 128, 64] fp16 (2.4 MB L2-hot K panel for AMX FlashAttn!)

    // HOLO-BIT SBDR / Balanced-Ternary reusable scratch (~27 MB; X_c/X_res/Y_base reuse _bufQhm/_bufKhm/_bufVhm!)
    BOOL          _holoActive;
    id<MTLBuffer> _bufHoloSgn;      // [168] uint32 Rademacher FWHT-256 sign vector
    id<MTLBuffer> _bufHoloOmega64;  // [5376, 64]  fp16 random sketch matrix
    id<MTLBuffer> _bufHoloOmega128; // [5376, 128] fp16 random sketch matrix
    id<MTLBuffer> _bufHoloOmega192; // [5376, 192] fp16 random sketch matrix
    id<MTLBuffer> _bufHoloXMean;    // [5376]      fp16
    id<MTLBuffer> _bufHoloYdc;      // [1792]      fp16
    id<MTLBuffer> _bufHoloS;        // [maxSeqLen, 192] fp16 (S_sketch -> U_r)
    id<MTLBuffer> _bufHoloST;       // [192, maxSeqLen] fp16 (S^T scaled 1/16)
    id<MTLBuffer> _bufHoloVr;       // [5376, 192] fp16
    id<MTLBuffer> _bufHoloVrT;      // [192, 5376] fp16
    id<MTLBuffer> _bufHoloTr;       // [192, 1792] fp16
    id<MTLBuffer> _bufHoloAbits;    // [2, maxSeqLen, 168] uint32
    id<MTLBuffer> _bufHoloAsc;      // [maxSeqLen, 21]     fp16
    // Pure .S signed AMX_MATINT INT8 scratch for RPBH-32 Hadamard-rotated K=5376 slabs (5.28 TOPS, 0.5x RAM!)
    id<MTLBuffer> _bufAmxAI8;       // [maxSeqLen, 5376] int8
    id<MTLBuffer> _bufAmxAScale;    // [maxSeqLen] fp32
    id<MTLBuffer> _bufSlabAmxI8[2]; // [1792/64, 5376, 64] int8 (9.6 MB each!)
    id<MTLBuffer> _bufSlabBScale[2];// [1792] fp32
    float        *_holoCpuS;        // [maxSeqLen * 192] fp32
    float        *_holoCpuV;        // [5376 * 192]      fp32
    float        *_holoCpuG;        // [192 * 192]       fp32

    // Direct ANE Tri-Silicon compiled dynamic slots (zero recompilation!)
    BOOL         _aneActive;
    uint32_t     _aneSeq;             // FP16 ANE sequence length (to_out, ff_down, and non-holo 5376)
    uint32_t     _aneSeq5376;         // K=5376 ANE sequence length (3456 in deep HOLO-BIT lockstep, 4096 in FP16)
    uint32_t     _aneSeq5376Bt1;      // K=5376 ANE sequence length for ultra-fast BT-1 layers (2560 lockstep -> 20+ TF!)
    uint32_t     _aneMaxPasses;       // ANE passes per slab available for long clips (1 = original behaviour)
    BOOL         _aneLongAttn;        // ANE takes sparse-attention heads on long clips too (H3_ANE_LONG_ATTN=0: off)
    BOOL         _attnBalance;        // use the tuned GPU/AMX head split when the ANE is out (H3_ATTN_BALANCE=0: fixed 28)
    NSMutableArray *_residentBufs;    // every buffer the engine binds, for the residency set
    id           _residencySet;       // MTLResidencySet (macOS 15+), nil when off
    H3AneSlot    _ane5376;            // K=5376, OC=1792 (Q, K, V, gate, up)
    H3AneSlot    _ane5376Bt1;         // K=5376, OC=1792 BT-1 lockstep slot (compiled only when enableHoloBit=YES)
    H3AneSlot    _ane7168;            // K=7168, OC=896  (to_out)
    H3AneSlot    _ane1792;            // K=3584, OC=1792 (ff_down slabs)
    // Optional V-Cycle Multigrid compressed-S lockstep ANE slots (compiled on demand via prepareMultigridAneForSeq)
    uint32_t     _aneSeqMg;           // Compressed-S FP16 ANE seq (e.g. ~40% of S_mg)
    uint32_t     _aneSeqMg5376;       // Compressed-S HOLO-BIT ANE seq (e.g. ~35% of S_mg)
    H3AneSlot    _ane5376Mg;
    H3AneSlot    _ane7168Mg;
    H3AneSlot    _ane1792Mg;
    H3AneKernel *_aneAttn;            // Lazy-compiled Tri-Silicon Exact Dense FlashAttn-2!
    BOOL         _aneAttnTried;
    H3AneKernel *_aneAttnSparse;      // Lazy-compiled Tri-Silicon G=4 Super-Cube SVG-EAR Sparse FlashAttn-2!
    uint32_t     _aneAttnSparseKeff;
    BOOL         _aneAttnSparseFailed;

    H3AneGuard _aneGuard;              // leaves the ANE out while another program keeps it busy

    // Dynamic online load-balancers across GPU / Dual-AMX / ANE (self-adapts under thermal shifts!)
    float    _linGpuFrac;          // Fraction of non-ANE tokens assigned to GPU on FP16 slabs (starts 0.44)
    float    _linGpuFracHolo;      // Fraction of non-ANE tokens assigned to GPU on deep HOLO-BIT HBPG-4/BT-4 (starts 0.62)
    float    _linGpuFracBt1;       // Fraction of non-ANE tokens assigned to GPU on early HOLO-BIT BT-1 (starts 0.72)
    uint32_t _attnGpuHeads;        // Heads assigned to GPU during Co-Exec Dense FlashAttn (starts 17/56)
    uint32_t _attnGpuHeadsSparse;  // Separate GPU head split for Sparse FlashAttn (starts 19/56 Tri or 28/56 Dual)
    uint32_t _attnAneHeads;        // Heads assigned to ANE during Tri-Silicon Dense FlashAttn (starts 14/56)
    uint32_t _attnAneHeadsSparse;  // Heads assigned to ANE during Tri-Silicon SVG-EAR Sparse FlashAttn (starts 18/56)

    uint32_t _maxSeqLen;
    uint32_t _maxCubes;
    size_t   _totalScratchBytes;
}

@synthesize aneActive = _aneActive;
@synthesize holoActive = _holoActive;
@synthesize enableAneAttn = _enableAneAttn;
@synthesize useAmxInt8 = _useAmxInt8;
@synthesize modSlots  = _modSlots;
@synthesize debugCheckStages = _debugCheckStages;
@synthesize promptKeyStart  = _promptKeyStart;
@synthesize promptKeyEnd    = _promptKeyEnd;
@synthesize promptQueryEnd  = _promptQueryEnd;
@synthesize promptLogitGain = _promptLogitGain;

- (instancetype)initWithDevice:(id<MTLDevice>)device
                       library:(id<MTLLibrary>)library
                     maxSeqLen:(uint32_t)maxSeqLen
                     enableAne:(BOOL)enableAne
{
    return [self initWithDevice:device library:library maxSeqLen:maxSeqLen enableAne:enableAne enableHoloBit:NO];
}

- (instancetype)initWithDevice:(id<MTLDevice>)device
                       library:(id<MTLLibrary>)library
                     maxSeqLen:(uint32_t)maxSeqLen
                     enableAne:(BOOL)enableAne
                 enableHoloBit:(BOOL)enableHoloBit
{
    self = [super init];
    if (!self) return nil;

    _dev = device;
    _queue = [device newCommandQueue];
    _maxSeqLen = maxSeqLen;
    _holoActive = enableHoloBit;
    uint32_t rawCubes = (maxSeqLen + 63u) / 64u;
    _maxCubes = ((rawCubes + 63u) / 64u) * 64u;

    _psoGemm64          = load_pso(device, library, "gemm_f16_acc32_64x64_staged");
    _psoDequantDual     = load_pso(device, library, "h3_w4_dequant_slab_dual");
    _psoDequantW8Dual   = load_pso(device, library, "h3_w8_dequant_slab_dual");
    _psoDequantTri      = load_pso(device, library, "h3_w4_dequant_slab_tri");
    _psoDequantW8Tri    = load_pso(device, library, "h3_w8_dequant_slab_tri");
    _psoDequantAmxAne   = load_pso(device, library, "h3_w4_dequant_slab_amx_ane");
    _psoDequantW8AmxAne = load_pso(device, library, "h3_w8_dequant_slab_amx_ane");
    _psoHoloRowCenter   = load_pso(device, library, "holobit_row_mean_center");
    _psoHoloGemm64      = load_pso(device, library, "holobit_fp16_gemm_64x64");
    _psoHoloGemmAmxB    = load_pso(device, library, "holobit_fp16_gemm_from_amx_b");
    _psoHoloPackA       = load_pso(device, library, "holobit_fwht256_pack");
    _psoHoloBt1         = load_pso(device, library, "holobit_bt1_128x64");
    _psoHoloHbpg4       = load_pso(device, library, "holobit_hbpg4_64x64");
    _psoHoloBt4         = load_pso(device, library, "holobit_bt4_64x64");
    _psoQuantAAmxI8     = load_pso(device, library, "h3_quant_a_amx_i8");
    _psoQuantBAmxI8     = load_pso(device, library, "h3_quant_b_amx_i8");
    _psoDualNorm        = load_pso(device, library, "h3_fused_norm_adaln_dual_layout");
    _psoQkRopeHM    = load_pso(device, library, "h3_qk_norm_rope_headmajor");
    _psoCubePool    = load_pso(device, library, "h3_cube_pool_nope32_and_kv");
    _psoEarProbe    = load_pso(device, library, "h3_svgear_error_probe");
    _psoAttnDense           = load_pso(device, library, "h3_flash_attn_dense");
    _psoAttnSparse          = load_pso(device, library, "h3_flash_attn_nope32_sparse");
    _psoAttnDiagGhostDense  = load_pso(device, library, "h3_flash_attn_diag_ghost_dense");
    _psoAttnDiagGhostSparse = load_pso(device, library, "h3_flash_attn_diag_ghost_sparse");
    _psoSwiGluDual    = load_pso(device, library, "h3_swiglu_dual_layout");
    _psoSwiGluBfp     = load_pso(device, library, "h3_swiglu_dual_layout_bfp");
    _psoGatedAdd      = load_pso(device, library, "h3_gated_residual_add");
    _psoGatedAddBfp   = load_pso(device, library, "h3_gated_residual_add_bfp");
    _psoPackAmx       = load_pso(device, library, "h3_pack_rows_for_amx");
    _psoAnePackX    = load_pso(device, library, "h3_ane_pack_x");
    _psoAnePackXDual = load_pso(device, library, "h3_ane_pack_x_dual");
    _psoAnePackW    = load_pso(device, library, "h3_ane_pack_w");
    _psoAneUnpackY  = load_pso(device, library, "h3_ane_unpack_y");

    _residentBufs = [NSMutableArray array];
    NSMutableArray *resident = _residentBufs;
    auto allocShared = ^id<MTLBuffer>(size_t bytes) {
        _totalScratchBytes += bytes;
        id<MTLBuffer> b = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (b) [resident addObject:b];
        return b;
    };

    _bufCodebook = allocShared(16u * sizeof(__fp16));
    __fp16 *cb = (__fp16 *)_bufCodebook.contents;
    for (int i = 0; i < 16; ++i) cb[i] = (__fp16)H3_LLOYD_MAX_4BIT[i];

    _bufZeros    = allocShared((size_t)maxSeqLen * H3_HIDDEN_SIZE * 2u);
    memset(_bufZeros.contents, 0, (size_t)maxSeqLen * H3_HIDDEN_SIZE * 2u);

    _bufNormRow  = allocShared((size_t)maxSeqLen * H3_HIDDEN_SIZE * 2u);
    _bufNormAmx  = allocShared((size_t)maxSeqLen * H3_HIDDEN_SIZE * 2u);
    _bufQ        = allocShared((size_t)maxSeqLen * H3_ATTN_INNER_DIM * 2u);
    _bufK        = allocShared((size_t)maxSeqLen * H3_ATTN_INNER_DIM * 2u);
    _bufV        = allocShared((size_t)maxSeqLen * H3_ATTN_INNER_DIM * 2u);
    _bufQhm      = allocShared((size_t)maxSeqLen * H3_ATTN_INNER_DIM * 2u);
    _bufKhm      = allocShared((size_t)maxSeqLen * H3_ATTN_INNER_DIM * 2u);
    _bufVhm      = allocShared((size_t)maxSeqLen * H3_ATTN_INNER_DIM * 2u);

    _bufQNopePack   = allocShared((size_t)H3_NUM_HEADS * _maxCubes * 128u * 2u);
    _bufKNopePack   = allocShared((size_t)H3_NUM_HEADS * _maxCubes * 128u * 2u);
    _bufQSum        = allocShared((size_t)H3_NUM_HEADS * _maxCubes * 128u * 2u);
    _bufKSum        = allocShared((size_t)H3_NUM_HEADS * _maxCubes * 128u * 2u);
    _bufVSum        = allocShared((size_t)H3_NUM_HEADS * _maxCubes * 128u * 2u);
    _bufVStats      = allocShared((size_t)H3_NUM_HEADS * _maxCubes * 2u * sizeof(float));
    _bufScoutScores = allocShared((size_t)H3_NUM_HEADS * _maxCubes * _maxCubes * 2u);
    _bufEarScores   = allocShared((size_t)H3_NUM_HEADS * _maxCubes * _maxCubes * sizeof(float));
    _bufTopKIdx     = allocShared((size_t)H3_NUM_HEADS * _maxCubes * _maxCubes * 2u);

    const size_t maxSlabBytes = (size_t)H3_ATTN_INNER_DIM * 1792u * 2u; // Covers K=7168, nSlab=1792 (25.7 MB)
    for (int s = 0; s < 2; ++s) {
        _bufSlabGpu[s] = allocShared(maxSlabBytes);
        _bufSlabAmx[s] = allocShared(maxSlabBytes);
    }

    const uint32_t FFN_SLAB = 3584u; // 4 slabs x 3584 -> halves ff_down dispatches & bufH FP32 traffic!
    _bufGateSlab   = allocShared((size_t)maxSeqLen * FFN_SLAB * 2u);
    _bufUpSlab     = allocShared((size_t)maxSeqLen * FFN_SLAB * 2u);
    _bufActRowSlab = allocShared((size_t)maxSeqLen * FFN_SLAB * 2u);
    _bufActAmxSlab = allocShared((size_t)maxSeqLen * FFN_SLAB * 2u);
    _bufRowExp     = allocShared((size_t)maxSeqLen);
    _bufAmxKPack   = allocShared((size_t)rawCubes * 128u * 64u * 2u);

    if (enableHoloBit) {
        const uint32_t maxR = 192u;
        _bufHoloSgn      = allocShared((size_t)H3BT_KW * sizeof(uint32_t));
        _bufHoloOmega64  = allocShared((size_t)H3BT_K * 64u  * 2u);
        _bufHoloOmega128 = allocShared((size_t)H3BT_K * 128u * 2u);
        _bufHoloOmega192 = allocShared((size_t)H3BT_K * 192u * 2u);
        _bufHoloXMean    = allocShared((size_t)H3BT_K * 2u);
        _bufHoloYdc      = allocShared((size_t)H3BT_SLAB_N * 2u);
        _bufHoloS        = allocShared((size_t)maxSeqLen * maxR * 2u);
        _bufHoloST       = allocShared((size_t)maxR * maxSeqLen * 2u);
        _bufHoloVr       = allocShared((size_t)H3BT_K * maxR * 2u);
        _bufHoloVrT      = allocShared((size_t)maxR * H3BT_K * 2u);
        _bufHoloTr       = allocShared((size_t)maxR * H3BT_SLAB_N * 2u);
        _bufHoloAbits    = allocShared((size_t)2u * maxSeqLen * H3BT_KW * sizeof(uint32_t));
        _bufHoloAsc      = allocShared((size_t)maxSeqLen * H3BT_NG * 2u);
        _bufAmxAI8       = allocShared((size_t)maxSeqLen * H3BT_K);
        _bufAmxAScale    = allocShared((size_t)maxSeqLen * sizeof(float));
        for (int s = 0; s < 2; ++s) {
            _bufSlabAmxI8[s]  = allocShared((size_t)H3BT_SLAB_N * H3BT_K);
            _bufSlabBScale[s] = allocShared((size_t)H3BT_SLAB_N * sizeof(float));
        }
        _holoCpuS        = (float *)h3_alloc_aligned(64, (size_t)maxSeqLen * maxR * sizeof(float));
        _holoCpuV        = (float *)h3_alloc_aligned(64, (size_t)H3BT_K * maxR * sizeof(float));
        _holoCpuG        = (float *)h3_alloc_aligned(64, (size_t)maxR * maxR * sizeof(float));

        uint32_t *psgn = (uint32_t *)_bufHoloSgn.contents;
        for (uint32_t i = 0; i < H3BT_KW; ++i) psgn[i] = (i * 2654435761u) ^ 0xA5A55A5Au;

        // Deterministic unit-variance random sketch matrices scaled by 1/sqrt(K) -> 100% FP16 overflow-proof!
        const float invSqrtK = 1.0f / sqrtf((float)H3BT_K);
        auto fillOmega = [&](id<MTLBuffer> buf, uint32_t rCols, uint32_t seed0) {
            __fp16 *dst = (__fp16 *)buf.contents;
            uint32_t st = seed0;
            size_t tot = (size_t)H3BT_K * rCols;
            for (size_t i = 0; i < tot; ++i) {
                st = st * 1664525u + 1013904223u;
                dst[i] = (__fp16)(((st & 0x80000000u) ? -1.0f : 1.0f) * invSqrtK);
            }
        };
        fillOmega(_bufHoloOmega64,  64u,  1337u);
        fillOmega(_bufHoloOmega128, 128u, 1337u);
        fillOmega(_bufHoloOmega192, 192u, 1337u);
    }

    h3_ane_guard_init(&_aneGuard);
    _linGpuFrac           = 0.44f;
    _linGpuFracHolo       = 0.62f;
    _linGpuFracBt1        = 0.72f;
    _attnGpuHeads         = 22u;
    _attnGpuHeadsSparse   = 22u;
    _attnAneHeads         = 13u;
    _attnAneHeadsSparse   = 15u;
    _enableAneAttn        = YES;
    _aneAttn              = NULL;
    _aneAttnTried         = NO;
    _aneAttnSparse        = NULL;
    _aneAttnSparseKeff    = 0u;
    _aneAttnSparseFailed  = NO;
    _modSlots             = H3_MODALITY_NUM;

    // Compile the 3 universal zero-recompile Zero-Transpose ANE Tri-Silicon kernels once at startup!
    //   M1 Pro ANE SRAM cliff is strictly at S=4096 (2x2688 @ S=4096 hits 6.25 TFLOPS, err=3.02e-4;
    //   S=5120 drops 2.3x to 3.33 TFLOPS!).
    //   When HOLO-BIT is active on K=5376, size _ane5376 to 3200 (~10 ms lockstep with HOLO-BIT GPU + AMX)
    //   while keeping exact FP16 to_out / ff_down locked at S=4096 peak!
    _aneActive    = NO;
    _aneMaxPasses = 1u;
    const char *envLA = getenv("H3_ANE_LONG_ATTN");
    _aneLongAttn  = (envLA && atoi(envLA) == 0) ? NO : YES;
    const char *envBal = getenv("H3_ATTN_BALANCE");
    _attnBalance  = (envBal && atoi(envBal) == 0) ? NO : YES;
    if (enableAne && maxSeqLen >= 2560u) {
        uint32_t trySeq = 4096u;
        if (maxSeqLen >= 8800u)       trySeq = 4096u;
        else if (maxSeqLen >= 6400u)  trySeq = 3072u;
        else if (maxSeqLen >= 4800u)  trySeq = 2048u;
        else                          trySeq = 1536u;

        uint32_t trySeq5 = trySeq;
        if (enableHoloBit) {
            if (maxSeqLen >= 8800u)       trySeq5 = 3072u; // Exact 3-way lockstep with HOLO-BIT GPU + .S AMX_MATINT!
            else if (maxSeqLen >= 6400u)  trySeq5 = 2304u;
            else if (maxSeqLen >= 4800u)  trySeq5 = 1792u;
            else                          trySeq5 = 1280u;
        }
        // 2x2688 Zero-Transpose W^T@X hits 6.25 TFLOPS (+22.4% vs 4x1344, 3.3x faster compile!)
        BOOL ok5 = init_ane_slot(device, &_ane5376, 2688u, 2u, 1792u, trySeq5);
        if (!ok5) ok5 = init_ane_slot(device, &_ane5376, 1344u, 4u, 1792u, trySeq5);
        if (!ok5 && trySeq5 > 3072u) {
            trySeq5 = 3072u;
            ok5 = init_ane_slot(device, &_ane5376, 2688u, 2u, 1792u, trySeq5);
        }
        if (!ok5 && trySeq5 > 2048u) {
            trySeq5 = 2048u;
            ok5 = init_ane_slot(device, &_ane5376, 1344u, 4u, 1792u, trySeq5);
        }
        // K=7168 -> 4x1792, OC=896 (stays strictly inside M1 Pro ANE SRAM cliff!)
        BOOL ok7 = ok5 && init_ane_slot(device, &_ane7168, 1792u, 4u, 896u, trySeq);
        if (!ok7 && ok5 && trySeq > 3072u) {
            trySeq = 3072u;
            ok7 = init_ane_slot(device, &_ane7168, 1792u, 4u, 896u, trySeq);
        }
        // K=3584 -> 2x1792, OC=1792 (Zero-Transpose 2-chunk sweet spot, fallback 4x896)
        BOOL ok1 = ok7 && (init_ane_slot(device, &_ane1792, 1792u, 2u, 1792u, trySeq) ||
                           init_ane_slot(device, &_ane1792, 896u, 4u, 1792u, trySeq));
        if (ok1) {
            _aneActive = YES;
            _aneSeq = trySeq;
            _aneSeq5376 = trySeq5;
            _aneSeq5376Bt1 = trySeq5;
            // Long clips: more ANE passes per slab. Exact FP16 path only (HOLO-BIT skips the GPU weight copy
            // that passes 2+ are packed from). H3_ANE_PASSES=1 restores the original single pass.
            const char *envP = getenv("H3_ANE_PASSES");
            uint32_t capP = envP ? (uint32_t)atoi(envP) : (uint32_t)H3_ANE_MAX_PASSES;
            if (capP < 1u) capP = 1u;
            if (capP > H3_ANE_MAX_PASSES) capP = H3_ANE_MAX_PASSES;
            const uint32_t wantP = (enableHoloBit || trySeq5 != trySeq) ? 1u : h3_ane_passes_for(maxSeqLen, trySeq, capP);
            if (wantP > 1u) {
                uint32_t gotP = extend_ane_slot(device, &_ane5376, wantP);
                gotP = MIN(gotP, extend_ane_slot(device, &_ane7168, gotP));
                gotP = MIN(gotP, extend_ane_slot(device, &_ane1792, gotP));
                _aneMaxPasses = gotP;
                printf("ANE passes    : %u x %u rows per slab for S=%u%s\n", gotP, trySeq, maxSeqLen,
                       gotP < wantP ? " (fewer than wanted: extra surfaces refused)" : "");
            }
            // Dedicated lockstep ANE slot for ultra-fast 1-popcount BT-1 layers (breaks the ANE floor -> 18-24 eff TF!)
            if (enableHoloBit) {
                uint32_t tryBt1 = (maxSeqLen >= 8800u) ? 2560u : ((maxSeqLen >= 6400u) ? 1920u : ((maxSeqLen >= 4800u) ? 1408u : 1024u));
                if (tryBt1 < trySeq5 &&
                    (init_ane_slot(device, &_ane5376Bt1, 2688u, 2u, 1792u, tryBt1) ||
                     init_ane_slot(device, &_ane5376Bt1, 1344u, 4u, 1792u, tryBt1))) {
                    _aneSeq5376Bt1 = tryBt1;
                }
            }
        } else {
            if (_ane5376.kern)    h3_ane_destroy(_ane5376.kern);
            if (_ane5376Bt1.kern) h3_ane_destroy(_ane5376Bt1.kern);
            if (_ane7168.kern)    h3_ane_destroy(_ane7168.kern);
            if (_ane1792.kern)    h3_ane_destroy(_ane1792.kern);
            _ane5376    = (H3AneSlot){};
            _ane5376Bt1 = (H3AneSlot){};
            _ane7168    = (H3AneSlot){};
            _ane1792    = (H3AneSlot){};
        }
    }

    return self;
}

- (void)setHoloSgnBits:(const uint32_t *)sgnBits {
    if (_bufHoloSgn && sgnBits) {
        memcpy(_bufHoloSgn.contents, sgnBits, (size_t)H3BT_KW * sizeof(uint32_t));
    }
}

- (void)prepareMultigridAneForSeq:(uint32_t)mgSeqLen {
    if (!_aneActive || mgSeqLen < 2048u || mgSeqLen >= (_maxSeqLen * 80u) / 100u) return;
    // Size compressed-S ANE slots to ~36% (HOLO-BIT K=5376) and ~43% (exact FP16 to_out/ff_down) -> 3-way lockstep!
    uint32_t seqF = (((mgSeqLen * 43u) / 100u) / 64u) * 64u;
    uint32_t seq5 = (((mgSeqLen * (_holoActive ? 35u : 43u)) / 100u) / 64u) * 64u;
    if (seqF < 1024u) seqF = 1024u;
    if (seq5 < 1024u) seq5 = 1024u;
    if (seqF >= _aneSeq) return;
    if (_ane5376Mg.kern) { h3_ane_destroy(_ane5376Mg.kern); _ane5376Mg = (H3AneSlot){}; }
    if (_ane7168Mg.kern) { h3_ane_destroy(_ane7168Mg.kern); _ane7168Mg = (H3AneSlot){}; }
    if (_ane1792Mg.kern) { h3_ane_destroy(_ane1792Mg.kern); _ane1792Mg = (H3AneSlot){}; }
    BOOL ok5 = init_ane_slot(_dev, &_ane5376Mg, 2688u, 2u, 1792u, seq5) ||
               init_ane_slot(_dev, &_ane5376Mg, 1344u, 4u, 1792u, seq5);
    BOOL ok7 = init_ane_slot(_dev, &_ane7168Mg, 1792u, 4u, 896u,  seqF);
    BOOL ok1 = init_ane_slot(_dev, &_ane1792Mg, 1792u, 2u, 1792u, seqF) ||
               init_ane_slot(_dev, &_ane1792Mg, 896u,  4u, 1792u, seqF);
    if (ok5) _aneSeqMg5376 = seq5;
    if (ok7 && ok1) _aneSeqMg = seqF;
    else {
        if (_ane7168Mg.kern) { h3_ane_destroy(_ane7168Mg.kern); _ane7168Mg = (H3AneSlot){}; }
        if (_ane1792Mg.kern) { h3_ane_destroy(_ane1792Mg.kern); _ane1792Mg = (H3AneSlot){}; }
        _aneSeqMg = 0u;
    }
}

- (void)dealloc {
    if (_ane5376.kern)    h3_ane_destroy(_ane5376.kern);
    if (_ane5376Bt1.kern) h3_ane_destroy(_ane5376Bt1.kern);
    if (_ane7168.kern)    h3_ane_destroy(_ane7168.kern);
    if (_ane1792.kern)    h3_ane_destroy(_ane1792.kern);
    if (_ane5376Mg.kern)  h3_ane_destroy(_ane5376Mg.kern);
    if (_ane7168Mg.kern)  h3_ane_destroy(_ane7168Mg.kern);
    if (_ane1792Mg.kern)  h3_ane_destroy(_ane1792Mg.kern);
    if (_aneAttn)         h3_ane_destroy(_aneAttn);
    if (_aneAttnSparse)   h3_ane_destroy(_aneAttnSparse);
    free(_holoCpuS);
    free(_holoCpuV);
    free(_holoCpuG);
}

// Compute dynamically balanced token splits across GPU + Direct ANE + Dual-AMX
- (void)computeSplits:(uint32_t)M
               aneSeq:(uint32_t)aneSeq
              gpuFrac:(float)gpuFrac
               alignM:(uint32_t)alignM
                 mGpu:(uint32_t *)outGpu
                 mAne:(uint32_t *)outAne
                 mAmx:(uint32_t *)outAmx
{
    if (alignM < 64u) alignM = 64u;
    if (_aneActive && aneSeq > 0u && M >= aneSeq + 512u) {
        uint32_t mA = aneSeq;
        uint32_t rem = M - mA;
        uint32_t mG = ((uint32_t)(rem * gpuFrac) / alignM) * alignM;
        if (mG < alignM && rem >= alignM + 64u) mG = alignM;
        if (mG < 64u) mG = 64u;
        if (rem - mG < 64u) mG = ((rem - 64u) / alignM) * alignM;
        if (mG < 64u) mG = 64u;
        *outGpu = mG;
        *outAne = mA;
        *outAmx = M - mG - mA;
    } else if (M >= 128u) {
        uint32_t mG = ((uint32_t)(M * gpuFrac) / alignM) * alignM;
        if (mG < 64u) mG = 64u;
        if (M - mG < 64u) mG = M;
        *outGpu = mG;
        *outAne = 0u;
        *outAmx = M - mG;
    } else {
        *outGpu = M; *outAne = 0u; *outAmx = 0u;
    }
}

// Helper: resolve matching ANE dynamic slot for (kSub, nSlab)
// Keep every buffer the engine binds resident for the life of the queue. Without this Metal re-checks and re-wires the
// buffers of each command buffer; a step has about 2700 of them, and on a 10 s clip they bind about 5 GB.
- (BOOL)makeResident:(NSArray *)extra {
    const char *env = getenv("H3_RESIDENT");
    if (env && atoi(env) == 0) return NO;
    if (@available(macOS 15.0, *)) {
        MTLResidencySetDescriptor *d = [[MTLResidencySetDescriptor alloc] init];
        d.initialCapacity = _residentBufs.count + extra.count + 32u;
        NSError *err = nil;
        id<MTLResidencySet> set = [_queue.device newResidencySetWithDescriptor:d error:&err];
        if (!set) return NO;
        for (id<MTLBuffer> b in _residentBufs) [set addAllocation:b];
        for (id<MTLBuffer> b in extra)         [set addAllocation:b];
        H3AneSlot *slots[] = { &_ane5376, &_ane7168, &_ane1792 };
        for (H3AneSlot *a : slots)
            for (int j = 0; j < 2 * H3_ANE_MAX_PASSES; ++j) {
                if (a->mtlIn[j])  [set addAllocation:a->mtlIn[j]];
                if (a->mtlOut[j]) [set addAllocation:a->mtlOut[j]];
            }
        [set commit];
        [set requestResidency];
        [_queue addResidencySet:set];
        _residencySet = set;
        return YES;
    }
    return NO;
}

- (H3AneSlot *)resolveAneSlot:(uint32_t)mAne kSub:(uint32_t)kSub nSlab:(uint32_t)nSlab {
    if (mAne > 0u && _aneActive) {
        if (kSub == H3_HIDDEN_SIZE) {
            if (nSlab == _ane5376.oc && ane_slot_covers(&_ane5376, mAne))           return &_ane5376;
            if (_ane5376Bt1.kern && nSlab == _ane5376Bt1.oc && mAne == _ane5376Bt1.seq) return &_ane5376Bt1;
            if (_ane5376Mg.kern  && nSlab == _ane5376Mg.oc  && mAne == _ane5376Mg.seq)  return &_ane5376Mg;
        } else if (kSub == H3_ATTN_INNER_DIM) {
            if (nSlab == _ane7168.oc && ane_slot_covers(&_ane7168, mAne))           return &_ane7168;
            if (_ane7168Mg.kern  && nSlab == _ane7168Mg.oc  && mAne == _ane7168Mg.seq)  return &_ane7168Mg;
        } else if (kSub == (_ane1792.ic_chunk * _ane1792.k_chunks)) {
            if (nSlab == _ane1792.oc && ane_slot_covers(&_ane1792, mAne))           return &_ane1792;
            if (_ane1792Mg.kern  && nSlab == _ane1792Mg.oc  && mAne == _ane1792Mg.seq)  return &_ane1792Mg;
        }
    }
    return NULL;
}

// Helper: encode X_ane pack into BOTH ping-pong IOSurface slots (single DRAM read!)
- (void)encodePackAneXDual:(id<MTLComputeCommandEncoder>)enc
                       ane:(H3AneSlot *)ane
                      xRow:(id<MTLBuffer>)bufXRow
                      mGpu:(uint32_t)mGpu
                      kSub:(uint32_t)kSub
{
    if (!ane) return;
    struct AneBridgeParamsHost bp = { ane->ic_chunk, ane->k_chunks, ane->oc, ane->seq, kSub, 0u };
    [enc setComputePipelineState:_psoAnePackXDual];
    [enc setBytes:&bp length:sizeof(bp) atIndex:3];
    for (uint32_t p = 0; p < MAX(ane->passes, 1u); ++p) {
        [enc setBuffer:bufXRow                offset:((size_t)mGpu + (size_t)p * ane->seq) * kSub * 2u atIndex:0];
        [enc setBuffer:ane->mtlIn[2u * p]      offset:0 atIndex:1];
        [enc setBuffer:ane->mtlIn[2u * p + 1u] offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(ane->seq / 32u, kSub / 32u, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    }
}

// Helper: encode fused Tri-Layout (GPU + AMX + ANE IOSurface), AMX+ANE-Only (HOLO-BIT), or Dual-Layout slab dequant!
- (void)encodeDequantSlab:(id<MTLComputeCommandEncoder>)enc
                     slab:(const H3SlabDesc *)sd
                     kSub:(uint32_t)kSub
                    nSlab:(uint32_t)nSlab
                     slot:(int)slot
                      ane:(H3AneSlot *)ane
                  skipGpu:(BOOL)skipGpu
{
    const H3W4Linear *W = sd->W;
    const uint32_t totalKt = W->K / 32u;
    const uint32_t ktOff   = sd->kOff / 32u;
    const uint32_t numKt   = kSub / 32u;
    const BOOL isW8 = (W->quant_type == 2u);
    const size_t wordsPerTile = isW8 ? 256u : 128u;
    const uint32_t nTile0 = sd->nOff / 32u;
    const size_t wOff  = W->w4_off + (size_t)nTile0 * totalKt * wordsPerTile * sizeof(uint32_t);
    const size_t scOff = W->sc_off + (size_t)nTile0 * totalKt * 32u * sizeof(__fp16);

    if (skipGpu) {
        struct TriDequantDimsHost td = {
            0u, nSlab, kSub, numKt, ktOff, totalKt,
            ane ? ane->ic_chunk : 1u,
            ane ? ane->k_chunks : 0u,
            ane ? ane->oc       : 0u,
            ane ? ane->seq      : 0u
        };
        id<MTLBuffer> aneBuf = ane ? ane->mtlIn[slot] : _bufSlabAmx[slot];
        if (isW8) {
            [enc setComputePipelineState:_psoDequantW8AmxAne];
            [enc setBuffer:W->w4             offset:wOff  atIndex:0];
            [enc setBuffer:W->scales         offset:scOff atIndex:1];
            [enc setBuffer:_bufSlabAmx[slot] offset:0     atIndex:2];
            [enc setBuffer:aneBuf            offset:0     atIndex:3];
            [enc setBytes:&td length:sizeof(td) atIndex:4];
        } else {
            [enc setComputePipelineState:_psoDequantAmxAne];
            [enc setBuffer:W->w4             offset:wOff  atIndex:0];
            [enc setBuffer:W->scales         offset:scOff atIndex:1];
            [enc setBuffer:_bufCodebook      offset:0     atIndex:2];
            [enc setBuffer:_bufSlabAmx[slot] offset:0     atIndex:3];
            [enc setBuffer:aneBuf            offset:0     atIndex:4];
            [enc setBytes:&td length:sizeof(td) atIndex:5];
        }
    } else if (ane) {
        struct TriDequantDimsHost td = {
            0u, nSlab, kSub, numKt, ktOff, totalKt,
            ane->ic_chunk, ane->k_chunks, ane->oc, ane->seq
        };
        if (isW8) {
            [enc setComputePipelineState:_psoDequantW8Tri];
            [enc setBuffer:W->w4             offset:wOff  atIndex:0];
            [enc setBuffer:W->scales         offset:scOff atIndex:1];
            [enc setBuffer:_bufSlabGpu[slot] offset:0     atIndex:2];
            [enc setBuffer:_bufSlabAmx[slot] offset:0     atIndex:3];
            [enc setBuffer:ane->mtlIn[slot]  offset:0     atIndex:4];
            [enc setBytes:&td length:sizeof(td) atIndex:5];
        } else {
            [enc setComputePipelineState:_psoDequantTri];
            [enc setBuffer:W->w4             offset:wOff  atIndex:0];
            [enc setBuffer:W->scales         offset:scOff atIndex:1];
            [enc setBuffer:_bufCodebook      offset:0     atIndex:2];
            [enc setBuffer:_bufSlabGpu[slot] offset:0     atIndex:3];
            [enc setBuffer:_bufSlabAmx[slot] offset:0     atIndex:4];
            [enc setBuffer:ane->mtlIn[slot]  offset:0     atIndex:5];
            [enc setBytes:&td length:sizeof(td) atIndex:6];
        }
    } else {
        struct W4GemmDimsHost d = { 0u, nSlab, kSub, numKt, ktOff, totalKt };
        if (isW8) {
            [enc setComputePipelineState:_psoDequantW8Dual];
            [enc setBuffer:W->w4             offset:wOff  atIndex:0];
            [enc setBuffer:W->scales         offset:scOff atIndex:1];
            [enc setBuffer:_bufSlabGpu[slot] offset:0     atIndex:2];
            [enc setBuffer:_bufSlabAmx[slot] offset:0     atIndex:3];
            [enc setBytes:&d length:sizeof(d) atIndex:4];
        } else {
            [enc setComputePipelineState:_psoDequantDual];
            [enc setBuffer:W->w4             offset:wOff  atIndex:0];
            [enc setBuffer:W->scales         offset:scOff atIndex:1];
            [enc setBuffer:_bufCodebook      offset:0     atIndex:2];
            [enc setBuffer:_bufSlabGpu[slot] offset:0     atIndex:3];
            [enc setBuffer:_bufSlabAmx[slot] offset:0     atIndex:4];
            [enc setBytes:&d length:sizeof(d) atIndex:5];
        }
    }
    [enc dispatchThreadgroups:MTLSizeMake(nSlab / 32u, numKt, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    if (ane && !skipGpu && ane->passes > 1u) {
        // Passes 2+ need the same weights beside their own rows: copy from the row-major GPU slab just written.
        struct AneBridgeParamsHost wp = { ane->ic_chunk, ane->k_chunks, ane->oc, ane->seq, nSlab, 0u };
        [enc setComputePipelineState:_psoAnePackW];
        [enc setBuffer:_bufSlabGpu[slot] offset:0 atIndex:0];
        [enc setBytes:&wp length:sizeof(wp) atIndex:2];
        for (uint32_t p = 1; p < ane->passes; ++p) {
            [enc setBuffer:ane->mtlIn[2u * p + (uint32_t)slot] offset:0 atIndex:1];
            [enc dispatchThreads:MTLSizeMake(ane->oc / 4u, kSub, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        }
    }
    if (skipGpu && _holoActive && _useAmxInt8 && kSub == H3BT_K && nSlab == H3BT_SLAB_N) {
        uint32_t qDims[2] = { nSlab, kSub };
        [enc setComputePipelineState:_psoQuantBAmxI8];
        [enc setBuffer:_bufSlabAmx[slot]    offset:0 atIndex:0];
        [enc setBuffer:_bufSlabAmxI8[slot]  offset:0 atIndex:1];
        [enc setBuffer:_bufSlabBScale[slot] offset:0 atIndex:2];
        [enc setBytes:qDims length:sizeof(qDims) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(nSlab / 64u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
}

// Helper: encode SBDR Stage 1 (row-mean center + 4x strided random sketch S = X_sub @ Omega) inside Norm CB!
//   Reuses _bufQhm for X_c[mGpu, 5376] and _bufKhm for X_sub[mSub, 5376] (both free before QkRope & after Attn!).
- (void)encodeSbdrStage1:(id<MTLComputeCommandEncoder>)enc
                    xRow:(id<MTLBuffer>)bufXRow
                    mGpu:(uint32_t)mGpu
                    rank:(uint32_t)rank
{
    uint32_t subShift = 0u, mSub = mGpu;
    holo_calc_sub(mGpu, rank, &subShift, &mSub);

    struct HoloRowCenterHost rcp = { mGpu, H3BT_K, subShift, mSub };
    [enc setComputePipelineState:_psoHoloRowCenter];
    [enc setBuffer:bufXRow       offset:0 atIndex:0];
    [enc setBuffer:_bufHoloXMean offset:0 atIndex:1];
    [enc setBuffer:_bufQhm       offset:0 atIndex:2]; // X_c[mGpu, 5376]
    [enc setBuffer:_bufKhm       offset:0 atIndex:3]; // X_sub[mSub, 5376]
    [enc setBytes:&rcp length:sizeof(rcp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(H3BT_K / 64u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

    id<MTLBuffer> omegaBuf = (rank >= 192u) ? _bufHoloOmega192 : ((rank >= 128u) ? _bufHoloOmega128 : _bufHoloOmega64);
    struct GemmDimsHost gd = { mSub, rank, H3BT_K, rank, 0u };
    [enc setComputePipelineState:_psoHoloGemm64];
    [enc setBuffer:_bufKhm       offset:0 atIndex:0]; // X_sub[mSub, 5376] (4x smaller -> 4x faster sketch!)
    [enc setBuffer:omegaBuf      offset:0 atIndex:1]; // Omega[5376, r]
    [enc setBuffer:_bufHoloYdc   offset:0 atIndex:2]; // unused when acc=0
    [enc setBuffer:_bufHoloS     offset:0 atIndex:3]; // S_sketch[mSub, r]
    [enc setBytes:&gd length:sizeof(gd) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(rank / 64u, mSub / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

// Helper: finish online 1-pass RSVD (4x strided subspace V_r + exact full-M projection U_r, X_res)
//   + FWHT-256 bit-plane pack of X_res ONCE per Norm stage (~0.3 ms/slab amortized!).
- (void)finishSbdrPrepare:(uint32_t)mGpu rank:(uint32_t)rank mode:(uint32_t)mode {
    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    uint32_t subShift = 0u, mSub = mGpu;
    holo_calc_sub(mGpu, rank, &subShift, &mSub);

    // 1. CPU: orthonormalize S_sketch[mSub, r] -> transpose & scale (1/16) -> _bufHoloST[r, mSub]
    const __fp16 *sSrc = (const __fp16 *)_bufHoloS.contents;
    float *cpuS = _holoCpuS;
    dispatch_apply(8, dq, ^(size_t c) {
        size_t tot = (size_t)mSub * rank;
        size_t i0 = (tot * c) / 8u, i1 = (tot * (c + 1u)) / 8u;
        for (size_t i = i0; i < i1; ++i) cpuS[i] = (float)sSrc[i];
    });
    holo_ortho_cols_f32(cpuS, (int)mSub, (int)rank, _holoCpuG);
    __fp16 *stDst = (__fp16 *)_bufHoloST.contents;
    dispatch_apply(rank, dq, ^(size_t j) {
        __fp16 *row = stDst + j * mSub;
        for (uint32_t m = 0; m < mSub; ++m) row[m] = (__fp16)(cpuS[(size_t)m * rank + j] * 0.0625f);
    });

    // 2. GPU: V_r^T[r, 5376] = S^T[r, mSub] @ X_sub[mSub, 5376] (4x faster!)
    {
        struct GemmDimsHost gd = { rank, H3BT_K, mSub, H3BT_K, 0u };
        id<MTLCommandBuffer> cb = [_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:_psoHoloGemm64];
        [enc setBuffer:_bufHoloST  offset:0 atIndex:0];
        [enc setBuffer:_bufKhm     offset:0 atIndex:1]; // X_sub[mSub, 5376]
        [enc setBuffer:_bufHoloYdc offset:0 atIndex:2];
        [enc setBuffer:_bufHoloVrT offset:0 atIndex:3];
        [enc setBytes:&gd length:sizeof(gd) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(H3BT_K / 64u, rank / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
    }

    // 3. CPU: orthonormalize V_r[5376, r] -> write FP16 _bufHoloVr[5376, r] and _bufHoloVrT[r, 5376]
    const __fp16 *vrtSrc = (const __fp16 *)_bufHoloVrT.contents;
    float *cpuV = _holoCpuV;
    dispatch_apply(rank, dq, ^(size_t j) {
        const __fp16 *row = vrtSrc + j * H3BT_K;
        for (uint32_t k = 0; k < H3BT_K; ++k) cpuV[(size_t)k * rank + j] = (float)row[k];
    });
    holo_ortho_cols_f32(cpuV, (int)H3BT_K, (int)rank, _holoCpuG);
    __fp16 *vrDst  = (__fp16 *)_bufHoloVr.contents;
    __fp16 *vrtDst = (__fp16 *)_bufHoloVrT.contents;
    dispatch_apply(8, dq, ^(size_t c) {
        uint32_t k0 = (uint32_t)((H3BT_K * c) / 8u), k1 = (uint32_t)((H3BT_K * (c + 1u)) / 8u);
        for (uint32_t k = k0; k < k1; ++k) {
            const float *src = cpuV + (size_t)k * rank;
            __fp16 *dst = vrDst + (size_t)k * rank;
            for (uint32_t j = 0; j < rank; ++j) {
                __fp16 h = (__fp16)src[j];
                dst[j] = h;
                vrtDst[(size_t)j * H3BT_K + k] = h;
            }
        }
    });

    // 4. GPU: U_r = X_c @ V_r -> X_res(_bufKhm) = X_c - U_r @ V_r^T -> FWHT-256 bit-plane pack(X_res)!
    {
        id<MTLCommandBuffer> cb = [_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        struct GemmDimsHost gdU = { mGpu, rank, H3BT_K, rank, 0u };
        [enc setComputePipelineState:_psoHoloGemm64];
        [enc setBuffer:_bufQhm     offset:0 atIndex:0]; // X_c
        [enc setBuffer:_bufHoloVr  offset:0 atIndex:1]; // V_r
        [enc setBuffer:_bufHoloYdc offset:0 atIndex:2];
        [enc setBuffer:_bufHoloS   offset:0 atIndex:3]; // U_r[mGpu, r]
        [enc setBytes:&gdU length:sizeof(gdU) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(rank / 64u, mGpu / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        struct GemmDimsHost gdSub = { mGpu, H3BT_K, rank, H3BT_K, 3u };
        [enc setComputePipelineState:_psoHoloGemm64];
        [enc setBuffer:_bufHoloS   offset:0 atIndex:0]; // U_r
        [enc setBuffer:_bufHoloVrT offset:0 atIndex:1]; // V_r^T
        [enc setBuffer:_bufQhm     offset:0 atIndex:2]; // X_c
        [enc setBuffer:_bufKhm     offset:0 atIndex:3]; // X_res[mGpu, 5376] (reuses _bufKhm!)
        [enc setBytes:&gdSub length:sizeof(gdSub) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(H3BT_K / 64u, mGpu / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        const uint32_t nbA  = (mode == H3BT_MODE_BT1) ? 1u : 2u;
        const float clipA   = (mode == H3BT_MODE_BT1) ? 1.00f : 1.80f;
        struct HoloBitPackParamsHost bp = { mGpu, H3BT_K, nbA, clipA };
        [enc setComputePipelineState:_psoHoloPackA];
        [enc setBuffer:_bufKhm       offset:0 atIndex:0]; // X_res
        [enc setBuffer:_bufHoloSgn   offset:0 atIndex:1];
        [enc setBuffer:_bufHoloAbits offset:0 atIndex:2];
        [enc setBuffer:_bufHoloAsc   offset:0 atIndex:3];
        [enc setBytes:&bp length:sizeof(bp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(H3BT_NG, mGpu, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
    }
}

// Helper: encode ANE output unpack from ping-pong slot into row-major C
- (void)encodeUnpackAneY:(id<MTLComputeCommandEncoder>)enc
                     ane:(H3AneSlot *)ane
                    slot:(int)slot
                    slab:(const H3SlabDesc *)sd
                    mGpu:(uint32_t)mGpu
{
    if (!ane) return;
    struct AneBridgeParamsHost yp = { ane->ic_chunk, ane->k_chunks, ane->oc, ane->seq, sd->ldC, sd->accumulate };
    [enc setComputePipelineState:_psoAneUnpackY];
    [enc setBytes:&yp length:sizeof(yp) atIndex:2];
    for (uint32_t p = 0; p < MAX(ane->passes, 1u); ++p) {
        [enc setBuffer:ane->mtlOut[2u * p + (uint32_t)slot] offset:0 atIndex:0];
        [enc setBuffer:sd->outC offset:(((size_t)mGpu + (size_t)p * ane->seq) * sd->ldC + sd->colOut) * 2u atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(ane->oc / 32u, ane->seq / 32u, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    }
}

// ============================================================================
// True Double-Buffered Async Tri-Silicon Continuous Slab-Batch Executor!
//   - Fuses GPU GEMM(cur) + ANE UnpackY(prev, slot^1) + Tri-Dequant(next, slot^1)
//     into ONE Metal command buffer per slab while AMX + ANE run slab `cur`!
//   - Zero per-slab pthread spawns (persistent 8-thread AMX pool + persistent ANE thread)!
//   - Returns whether the FINAL slab's ANE output still awaits unpack (if deferLastUnpack:YES)
//     and sets *outLastSlot to the ping-pong slot holding that output!
// ============================================================================
- (BOOL)runTriSlabBatch:(const H3SlabDesc *)slabs
                  count:(uint32_t)numSlabs
                   xRow:(id<MTLBuffer>)bufXRow
                   xAmx:(const __fp16 *)xAmxPtr
                      M:(uint32_t)M
                   mGpu:(uint32_t)mGpu
                   mAne:(uint32_t)mAne
                   kSub:(uint32_t)kSub
                  nSlab:(uint32_t)nSlab
               packAneX:(BOOL)packAneX
          alreadyPrimed:(BOOL)alreadyPrimed
        deferLastUnpack:(BOOL)deferLastUnpack
                   holo:(const H3HoloBlockWeights *)holo
               holoRank:(uint32_t)holoRank
            outLastSlot:(int *)outLastSlot
              outGpuMs:(double *)outGpuMs
              outAmxMs:(double *)outAmxMs
                   prof:(H3BlockProfile *)prof
{
    const uint32_t mAmx = M - mGpu - mAne;
    H3AneSlot *ane = [self resolveAneSlot:mAne kSub:kSub nSlab:nSlab];
    const uint32_t effGpu = ane ? mGpu : (mGpu + mAne);
    const BOOL batchHoloOk = (_holoActive && holo && holo->buf != nil &&
                              holo->mode != H3BT_MODE_NONE && holoRank >= 64u &&
                              kSub == H3BT_K && nSlab == H3BT_SLAB_N && effGpu >= 512u);
    const H3BTSlabLayout holoSL = batchHoloOk ? h3bt_compute_slab_layout(holo->mode) : (H3BTSlabLayout){};

    // Prime slab 0 into slot 0 unless caller already fused it into the preceding Norm/Bridge CB!
    if (!alreadyPrimed) {
        const BOOL s0Holo = (batchHoloOk && slabs[0].holoSlabIdx >= 0);
        id<MTLCommandBuffer> primeCb = [_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [primeCb computeCommandEncoder];
        if (packAneX && ane) {
            [self encodePackAneXDual:enc ane:ane xRow:bufXRow mGpu:mGpu kSub:kSub];
        }
        [self encodeDequantSlab:enc slab:&slabs[0] kSub:kSub nSlab:nSlab slot:0 ane:ane skipGpu:s0Holo];
        [enc endEncoding];
        [primeCb commit];
        [primeCb waitUntilCompleted];
    }

    BOOL prevAneValid = NO;
    int  lastSlot = 0;

    for (uint32_t s = 0; s < numSlabs; ++s) {
        const int slot = (int)(s & 1u);
        const int prevSlot = slot ^ 1;
        const H3SlabDesc *cur = &slabs[s];
        const BOOL hasNext = (s + 1u < numSlabs);
        const BOOL slabHolo = (batchHoloOk && cur->holoSlabIdx >= 0);
        const BOOL nextHolo = (hasNext && batchHoloOk && slabs[s + 1u].holoSlabIdx >= 0);
        lastSlot = slot;

        // 1. Single fused GPU CommandBuffer: GEMM/HOLO-BIT(cur, slot) + UnpackY(prev, prevSlot) + Dequant(next, prevSlot)!
        //    All three touch strictly disjoint buffers from AMX(slot) & ANE(slot) -> 0 race conditions, 0 bubbles!
        const BOOL doGpuWork = (effGpu > 0u) || (prevAneValid && ane != NULL) || hasNext;
        id<MTLCommandBuffer> gpuCb = nil;
        if (doGpuWork) {
            gpuCb = [_queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [gpuCb computeCommandEncoder];

            if (effGpu > 0u) {
                if (slabHolo) {
                    // HOLO-BIT SBDR (GPU XOR+POPCOUNT Bit-Plane Engine + exact FP16 DC+Low-Rank sketch!)
                    const size_t slabBase = (size_t)cur->holoSlabIdx * holoSL.slab_bytes;

                    // 1a. Fused T_r[r, 1792] = V_r^T @ W_amx + y_dc[1792] = x_mean @ W_amx (1 read of _bufSlabAmx!)
                    struct GemmDimsHost gdTr = { holoRank, H3BT_SLAB_N, H3BT_K, H3BT_SLAB_N, 1u };
                    [enc setComputePipelineState:_psoHoloGemmAmxB];
                    [enc setBuffer:_bufHoloVrT       offset:0 atIndex:0];
                    [enc setBuffer:_bufSlabAmx[slot] offset:0 atIndex:1];
                    [enc setBuffer:_bufHoloXMean     offset:0 atIndex:2];
                    [enc setBuffer:_bufHoloYdc       offset:0 atIndex:3];
                    [enc setBuffer:_bufHoloTr        offset:0 atIndex:4];
                    [enc setBytes:&gdTr length:sizeof(gdTr) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(H3BT_SLAB_N / 64u, holoRank / 64u, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    // 1b. Write Y_base = y_dc + U_r @ T_r DIRECTLY into cur->outC (deletes 13.8 MB _bufVhm -> snaps inside 24 MB SLC!)
                    struct GemmDimsHost gdYb = { effGpu, H3BT_SLAB_N, holoRank, cur->ldC, 2u };
                    [enc setComputePipelineState:_psoHoloGemm64];
                    [enc setBuffer:_bufHoloS   offset:0                        atIndex:0];
                    [enc setBuffer:_bufHoloTr  offset:0                        atIndex:1];
                    [enc setBuffer:_bufHoloYdc offset:0                        atIndex:2];
                    [enc setBuffer:cur->outC   offset:(size_t)cur->colOut * 2u atIndex:3];
                    [enc setBytes:&gdYb length:sizeof(gdYb) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(H3BT_SLAB_N / 64u, effGpu / 64u, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    // 1c. Bit-plane XOR+POPCOUNT residual accumulated IN-PLACE into cur->outC (add_base=2)!
                    struct HoloHbpgParamsHost hp = { effGpu, H3BT_SLAB_N, H3BT_KW, 2u, cur->ldC };
                    if (holo->mode == H3BT_MODE_HBPG4) {
                        [enc setComputePipelineState:_psoHoloHbpg4];
                        [enc setBuffer:_bufHoloAbits offset:0                              atIndex:0];
                        [enc setBuffer:_bufHoloAsc   offset:0                              atIndex:1];
                        [enc setBuffer:holo->buf     offset:slabBase + holoSL.off_bits0    atIndex:2];
                        [enc setBuffer:holo->buf     offset:slabBase + holoSL.off_sc       atIndex:3];
                        [enc setBuffer:_bufVhm       offset:0                              atIndex:4];
                        [enc setBuffer:cur->outC     offset:(size_t)cur->colOut * 2u       atIndex:5];
                        [enc setBytes:&hp length:sizeof(hp) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(H3BT_SLAB_N / 64u, effGpu / 64u, 1)
                            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                    } else if (holo->mode == H3BT_MODE_BT1) {
                        [enc setComputePipelineState:_psoHoloBt1];
                        [enc setBuffer:_bufHoloAbits offset:0                              atIndex:0];
                        [enc setBuffer:_bufHoloAsc   offset:0                              atIndex:1];
                        [enc setBuffer:holo->buf     offset:slabBase + holoSL.off_bits0    atIndex:2];
                        [enc setBuffer:holo->buf     offset:slabBase + holoSL.off_bits1    atIndex:3];
                        [enc setBuffer:holo->buf     offset:slabBase + holoSL.off_sc       atIndex:4];
                        [enc setBuffer:holo->buf     offset:slabBase + holoSL.off_cnt      atIndex:5];
                        [enc setBuffer:_bufVhm       offset:0                              atIndex:6];
                        [enc setBuffer:cur->outC     offset:(size_t)cur->colOut * 2u       atIndex:7];
                        [enc setBytes:&hp length:sizeof(hp) atIndex:8];
                        [enc dispatchThreadgroups:MTLSizeMake(H3BT_SLAB_N / 64u, (effGpu + 127u) / 128u, 1)
                            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                    } else {
                        [enc setComputePipelineState:_psoHoloBt4];
                        [enc setBuffer:_bufHoloAbits offset:0                              atIndex:0];
                        [enc setBuffer:_bufHoloAsc   offset:0                              atIndex:1];
                        [enc setBuffer:holo->buf     offset:slabBase + holoSL.off_bits0    atIndex:2];
                        [enc setBuffer:holo->buf     offset:slabBase + holoSL.off_bits1    atIndex:3];
                        [enc setBuffer:holo->buf     offset:slabBase + holoSL.off_sc       atIndex:4];
                        [enc setBuffer:holo->buf     offset:slabBase + holoSL.off_cnt      atIndex:5];
                        [enc setBuffer:_bufVhm       offset:0                              atIndex:6];
                        [enc setBuffer:cur->outC     offset:(size_t)cur->colOut * 2u       atIndex:7];
                        [enc setBytes:&hp length:sizeof(hp) atIndex:8];
                        [enc dispatchThreadgroups:MTLSizeMake(H3BT_SLAB_N / 64u, effGpu / 64u, 1)
                            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                    }
                } else {
                    struct GemmDimsHost gd = { effGpu, nSlab, kSub, cur->ldC, cur->accumulate };
                    [enc setComputePipelineState:_psoGemm64];
                    [enc setBuffer:bufXRow           offset:0                      atIndex:0];
                    [enc setBuffer:_bufSlabGpu[slot] offset:0                      atIndex:1];
                    [enc setBuffer:cur->outC         offset:(size_t)cur->colOut*2u atIndex:2];
                    [enc setBytes:&gd length:sizeof(gd) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(nSlab / 64u, effGpu / 64u, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            }

            if (prevAneValid && ane) {
                [self encodeUnpackAneY:enc ane:ane slot:prevSlot slab:&slabs[s - 1u] mGpu:mGpu];
            }

            if (hasNext) {
                [self encodeDequantSlab:enc slab:&slabs[s + 1u] kSub:kSub nSlab:nSlab slot:prevSlot ane:ane skipGpu:nextHolo];
            }

            [enc endEncoding];
            [gpuCb commit];
        }

        // 2. Fire Direct ANE on persistent thread for slot `slot`!
        if (ane) {
            ane_runner_launch(ane->kern, slot, ane->passes);
        }

        // 3. Simultaneously fire Dual-AMX:
        //    - Video AMX tiles -> .S signed AMX_MATINT INT8 (sh=3, kc=512 -> 5.28 TOPS @ 0.5x RAM!)
        //    - Trailing Audio+Text+Keyframe AMX tiles (last 640 rows) -> .S exact FP16 AMX_FMA16
        //      so massive Qwen3 text/audio outliers stay 100% exact FP16 (audio cos=0.997+)!
        if (mAmx > 0u) {
            double ta0 = h3_now_sec();
            __fp16 *cBasePtr = (__fp16 *)cur->outC.contents;
            __fp16 *cAmxBase = cBasePtr + (size_t)(mGpu + mAne) * cur->ldC + cur->colOut;
            if (slabHolo && _useAmxInt8 && mAmx >= 896u) {
                const uint32_t tailExact = 640u; // covers 414 audio + 103 text + padding (20 tiles of 32)
                const uint32_t mI8 = ((mAmx - tailExact) / 32u) * 32u;
                const uint32_t mFp = mAmx - mI8;
                h3_amx_gemm_i8_matint((const int8_t *)_bufAmxAI8.contents,
                                      (const float  *)_bufAmxAScale.contents,
                                      (const int8_t *)_bufSlabAmxI8[slot].contents,
                                      (const float  *)_bufSlabBScale[slot].contents,
                                      cAmxBase,
                                      mI8, nSlab, kSub, cur->ldC, 512u, 3u, (int)cur->accumulate, 8);
                h3_amx_gemm_f16_kchunk(xAmxPtr + (size_t)(mI8 / 32u) * kSub * 32u,
                                       (const __fp16 *)_bufSlabAmx[slot].contents,
                                       cAmxBase + (size_t)mI8 * cur->ldC,
                                       mFp, nSlab, kSub, cur->ldC, (int)cur->accumulate, 8);
            } else {
                h3_amx_gemm_f16_kchunk(xAmxPtr,
                                       (const __fp16 *)_bufSlabAmx[slot].contents,
                                       cAmxBase,
                                       mAmx, nSlab, kSub, cur->ldC, (int)cur->accumulate, 8);
            }
            double amx_dt = (h3_now_sec() - ta0) * 1e3;
            if (prof)     prof->ms_lin_amx += amx_dt;
            if (outAmxMs) *outAmxMs        += amx_dt;
        }

        // 4. Wait for ANE and GPU
        BOOL curAneOk = NO;
        if (ane) {
            double ms_ane = 0.0;
            int rc = ane_runner_wait(&ms_ane);
            if (prof) prof->ms_lin_ane += ms_ane;
            if (rc == 0) {
                curAneOk = YES;
            } else {
                fprintf(stderr, "[WARN] Direct ANE eval(slot=%d) returned rc=%d; recomputing %u rows on GPU!\n", slot, rc, mAne);
                if (gpuCb) {
                    [gpuCb waitUntilCompleted];
                    double g_dt = (gpuCb.GPUEndTime - gpuCb.GPUStartTime) * 1e3;
                    if (prof)     prof->ms_lin_gpu += g_dt;
                    if (outGpuMs) *outGpuMs        += g_dt;
                    gpuCb = nil;
                }
                id<MTLCommandBuffer> fb = [_queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [fb computeCommandEncoder];
                if (slabHolo) {
                    // _bufSlabGpu was skipped for HOLO-BIT; run exact FP16 fallback directly from _bufSlabAmx[slot]!
                    struct GemmDimsHost gd = { mAne, nSlab, kSub, cur->ldC, cur->accumulate ? 2u : 0u };
                    [enc setComputePipelineState:_psoHoloGemmAmxB];
                    [enc setBuffer:bufXRow           offset:(size_t)mGpu * kSub * 2u                    atIndex:0];
                    [enc setBuffer:_bufSlabAmx[slot] offset:0                                           atIndex:1];
                    [enc setBuffer:_bufHoloXMean     offset:0                                           atIndex:2];
                    [enc setBuffer:_bufHoloYdc       offset:0                                           atIndex:3];
                    [enc setBuffer:cur->outC         offset:((size_t)mGpu * cur->ldC + cur->colOut)*2u  atIndex:4];
                    [enc setBytes:&gd length:sizeof(gd) atIndex:5];
                } else {
                    struct GemmDimsHost gd = { mAne, nSlab, kSub, cur->ldC, cur->accumulate };
                    [enc setComputePipelineState:_psoGemm64];
                    [enc setBuffer:bufXRow           offset:(size_t)mGpu * kSub * 2u                    atIndex:0];
                    [enc setBuffer:_bufSlabGpu[slot] offset:0                                           atIndex:1];
                    [enc setBuffer:cur->outC         offset:((size_t)mGpu * cur->ldC + cur->colOut)*2u  atIndex:2];
                    [enc setBytes:&gd length:sizeof(gd) atIndex:3];
                }
                [enc dispatchThreadgroups:MTLSizeMake(nSlab / 64u, mAne / 64u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding]; [fb commit]; [fb waitUntilCompleted];
            }
        }
        if (gpuCb) {
            [gpuCb waitUntilCompleted];
            double g_dt = (gpuCb.GPUEndTime - gpuCb.GPUStartTime) * 1e3;
            if (prof)     prof->ms_lin_gpu += g_dt;
            if (outGpuMs) *outGpuMs        += g_dt;
        }
        prevAneValid = curAneOk;
    }

    if (outLastSlot) *outLastSlot = lastSlot;

    // Final ANE unpack: either defer so caller fuses it into next Norm/SwiGLU/GatedAdd CB, or flush now!
    if (prevAneValid && ane) {
        if (deferLastUnpack) {
            return YES;
        }
        id<MTLCommandBuffer> ucb = [_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [ucb computeCommandEncoder];
        [self encodeUnpackAneY:enc ane:ane slot:lastSlot slab:&slabs[numSlabs - 1u] mGpu:mGpu];
        [enc endEncoding];
        [ucb commit];
        [ucb waitUntilCompleted];
    }
    return NO;
}

- (H3BlockProfile)runBlock:(const H3BlockWeights *)w
              hiddenStates:(id<MTLBuffer>)bufH
              adalnModBuf:(id<MTLBuffer>)bufMod6x3
                 adalnIdx:(id<MTLBuffer>)bufAdalnIdx
                   ropeCos:(id<MTLBuffer>)bufCos
                   ropeSin:(id<MTLBuffer>)bufSin
                    seqLen:(uint32_t)seqLen
               validSeqLen:(uint32_t)validSeqLen
              pinStartCube:(uint32_t)pinStartCube
                sparseTopK:(uint32_t)sparseTopK
              useSummaryKV:(BOOL)useSummaryKV
             applyHadamard:(BOOL)applyHadamard
{
    H3BlockProfile prof = {};
    prof.peak_scratch_bytes = _totalScratchBytes;
    const double t_start = h3_now_sec();
    const BOOL frozenUse = (_frozenMode == 2 && _frozenKV != nil && _frozenFrom > 0u && validSeqLen > seqLen);
    const uint32_t attnSeq = frozenUse ? validSeqLen : ((validSeqLen > 0u && validSeqLen <= seqLen) ? validSeqLen : seqLen);
    const uint32_t liveRows = frozenUse ? MIN(seqLen, attnSeq) : attnSeq;   // rows that are computed; keys always span attnSeq

    // Pick best ANE sequence slot so ANE NEVER steals >52% of a compressed sequence!
    uint32_t pickAneFp16 = _aneSeq;
    if (_aneSeqMg > 0u && seqLen < (_maxSeqLen * 80u) / 100u) {
        pickAneFp16 = _aneSeqMg;
    } else if (pickAneFp16 > (seqLen * 55u) / 100u) {
        pickAneFp16 = 0u; // Dual-Silicon GPU+AMX is faster than an oversized ANE slot!
    } else if (_aneMaxPasses > 1u) {
        pickAneFp16 = _aneSeq * h3_ane_passes_for(seqLen, _aneSeq, _aneMaxPasses); // long clips: 2-3 passes
    }
    const BOOL aneHeld = (_aneActive && h3_ane_guard_skip(&_aneGuard));
    if (aneHeld) pickAneFp16 = 0u;

    uint32_t mGpu = 0, mAne = 0, mAmx = 0;
    [self computeSplits:seqLen aneSeq:pickAneFp16 gpuFrac:_linGpuFrac alignM:64u mGpu:&mGpu mAne:&mAne mAmx:&mAmx];
    const uint32_t mRowEnd = mGpu + mAne; // GPU + ANE both read row-major!

    // HOLO-BIT K=5376 stages (QKV + Gate/Up = 70% of linear FLOPs) get their own lockstep ANE/GPU/AMX split!
    const BOOL wantHolo = (_holoActive && w->holo.buf != nil && w->holo.mode != H3BT_MODE_NONE);
    uint32_t mGpu5376 = mGpu, mAne5376 = mAne, mAmx5376 = mAmx;
    if (wantHolo) {
        const uint32_t align5 = (w->holo.mode == H3BT_MODE_BT1) ? 128u : 64u;
        const float frac5     = (w->holo.mode == H3BT_MODE_BT1) ? _linGpuFracBt1 : _linGpuFracHolo;
        uint32_t aneSeq5      = (w->holo.mode == H3BT_MODE_BT1) ? _aneSeq5376Bt1 : _aneSeq5376;
        if (_aneSeqMg5376 > 0u && seqLen < (_maxSeqLen * 80u) / 100u) {
            aneSeq5 = _aneSeqMg5376;
        } else if (aneSeq5 > (seqLen * 48u) / 100u) {
            if (_ane5376Bt1.kern && _aneSeq5376Bt1 <= (seqLen * 48u) / 100u && seqLen >= _aneSeq5376Bt1 + 512u)
                aneSeq5 = _aneSeq5376Bt1;
            else
                aneSeq5 = 0u;
        }
        if (aneHeld) aneSeq5 = 0u;
        [self computeSplits:seqLen aneSeq:aneSeq5 gpuFrac:frac5 alignM:align5
                       mGpu:&mGpu5376 mAne:&mAne5376 mAmx:&mAmx5376];
    } else if (_aneActive && _aneSeq5376 != _aneSeq) {
        uint32_t s5 = (_aneSeqMg5376 > 0u && seqLen < (_maxSeqLen * 80u) / 100u) ? _aneSeqMg5376 : _aneSeq5376;
        if (aneHeld || s5 > (seqLen * 55u) / 100u) s5 = 0u;
        [self computeSplits:seqLen aneSeq:s5 gpuFrac:_linGpuFrac alignM:64u
                       mGpu:&mGpu5376 mAne:&mAne5376 mAmx:&mAmx5376];
    }
    const BOOL useHolo = (wantHolo && mGpu5376 >= 512u);
    uint32_t holoRank = 0u;
    if (useHolo) {
        holoRank = (w->holo.rank >= 64u) ? ((w->holo.rank / 64u) * 64u) : 128u;
        if (holoRank > 192u) holoRank = 192u;
        if (holoRank >= mGpu5376) holoRank = 64u;
    }
    const uint32_t mRowEnd5376 = mGpu5376 + mAne5376;
    prof.lin_m_gpu = mGpu5376; prof.lin_m_ane = mAne5376; prof.lin_m_amx = mAmx5376;

    double ms_gpu_holo = 0.0, ms_amx_holo = 0.0;
    double ms_gpu_fp16 = 0.0, ms_amx_fp16 = 0.0;

    const uint32_t slots = (_modSlots >= 3u) ? _modSlots : H3_MODALITY_NUM;
    const size_t modStrideBytes = (size_t)slots * H3_HIDDEN_SIZE * sizeof(__fp16);
    const size_t offShift1 = 0u * modStrideBytes;
    const size_t offScale1 = 1u * modStrideBytes;
    const size_t offGate1  = 2u * modStrideBytes;
    const size_t offShift2 = 3u * modStrideBytes;
    const size_t offScale2 = 4u * modStrideBytes;
    const size_t offGate2  = 5u * modStrideBytes;

    const uint32_t outNSlab = (_aneActive && _ane7168.oc > 0u) ? _ane7168.oc : 1792u;
    const uint32_t outNumSlabs = H3_HIDDEN_SIZE / outNSlab;
    H3AneSlot *ane5376 = [self resolveAneSlot:mAne5376 kSub:H3_HIDDEN_SIZE nSlab:1792u];
    H3AneSlot *ane7168 = [self resolveAneSlot:mAne     kSub:H3_ATTN_INNER_DIM nSlab:outNSlab];
    H3AneSlot *ane3584 = [self resolveAneSlot:mAne     kSub:3584u nSlab:1792u];

    // Pre-build 12 continuous QKV slab descriptors (4 Q + 4 K + 4 V!)
    H3SlabDesc qkvSlabs[12];
    for (uint32_t s = 0; s < 4u; ++s) {
        qkvSlabs[0u + s] = (H3SlabDesc){ &w->to_q, _bufQ, 0u, s * 1792u, s * 1792u, H3_ATTN_INNER_DIM, 0u, (int32_t)(H3BT_SLAB_TO_Q + s) };
        qkvSlabs[4u + s] = (H3SlabDesc){ &w->to_k, _bufK, 0u, s * 1792u, s * 1792u, H3_ATTN_INNER_DIM, 0u, (int32_t)(H3BT_SLAB_TO_K + s) };
        qkvSlabs[8u + s] = (H3SlabDesc){ &w->to_v, _bufV, 0u, s * 1792u, s * 1792u, H3_ATTN_INNER_DIM, 0u, (int32_t)(H3BT_SLAB_TO_V + s) };
    }

    // Step 1: Fused RMSNorm1 + AdaLN1 + Hadamard + ANE Dual-X Pack + Slab 0 Dequant (+ SBDR Stage 1!) in ONE CB!
    double t0 = h3_now_sec();
    {
        struct DualNormParamsHost np = { seqLen, H3_HIDDEN_SIZE, mRowEnd5376, H3_NORM_EPS, applyHadamard ? 1u : 0u, 1.0f };
        id<MTLCommandBuffer> cb = [_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:_psoDualNorm];
        [enc setBuffer:bufH         offset:0         atIndex:0];
        [enc setBuffer:_bufZeros    offset:0         atIndex:1];
        [enc setBuffer:w->norm1_w   offset:w->norm1_off atIndex:2];
        [enc setBuffer:bufMod6x3    offset:offGate1  atIndex:3];
        [enc setBuffer:bufMod6x3    offset:offScale1 atIndex:4];
        [enc setBuffer:bufMod6x3    offset:offShift1 atIndex:5];
        [enc setBuffer:bufAdalnIdx  offset:0         atIndex:6];
        [enc setBuffer:w->rpbh_signs offset:w->signs_off atIndex:7];
        [enc setBuffer:bufH         offset:0         atIndex:8];
        [enc setBuffer:_bufNormRow  offset:0         atIndex:9];
        [enc setBuffer:_bufNormAmx  offset:0         atIndex:10];
        [enc setBytes:&np length:sizeof(np) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(seqLen, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [self encodePackAneXDual:enc ane:ane5376 xRow:_bufNormRow mGpu:mGpu5376 kSub:H3_HIDDEN_SIZE];
        [self encodeDequantSlab:enc slab:&qkvSlabs[0] kSub:H3_HIDDEN_SIZE nSlab:1792u slot:0 ane:ane5376 skipGpu:useHolo];
        if (useHolo) {
            if (_useAmxInt8 && mAmx5376 > 0u) {
                uint32_t qDims[2] = { mAmx5376, H3BT_K };
                [enc setComputePipelineState:_psoQuantAAmxI8];
                [enc setBuffer:_bufNormAmx   offset:0 atIndex:0];
                [enc setBuffer:_bufAmxAI8    offset:0 atIndex:1];
                [enc setBuffer:_bufAmxAScale offset:0 atIndex:2];
                [enc setBytes:qDims length:sizeof(qDims) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(mAmx5376 / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            [self encodeSbdrStage1:enc xRow:_bufNormRow mGpu:mGpu5376 rank:holoRank];
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    if (useHolo) {
        [self finishSbdrPrepare:mGpu5376 rank:holoRank mode:w->holo.mode];
    }
    prof.ms_norm1 = (h3_now_sec() - t0) * 1e3;

    // Step 2: Continuous 12-Slab Tri-Silicon Q, K, V Projection Stream!
    t0 = h3_now_sec();
    const __fp16 *normAmxPtr = (const __fp16 *)_bufNormAmx.contents;
    int qkvLastSlot = 0;
    BOOL qkvPendingUnpack = [self runTriSlabBatch:qkvSlabs count:12u xRow:_bufNormRow xAmx:normAmxPtr
                                                M:seqLen mGpu:mGpu5376 mAne:mAne5376 kSub:H3_HIDDEN_SIZE nSlab:1792u
                                         packAneX:NO alreadyPrimed:YES deferLastUnpack:!_debugCheckStages
                                             holo:useHolo ? &w->holo : NULL holoRank:holoRank
                                      outLastSlot:&qkvLastSlot
                                        outGpuMs:useHolo ? &ms_gpu_holo : &ms_gpu_fp16
                                        outAmxMs:useHolo ? &ms_amx_holo : &ms_amx_fp16
                                             prof:&prof];
    prof.ms_qkv = (h3_now_sec() - t0) * 1e3;
    if (_debugCheckStages) {
        check_f16_stage("to_q", (const __fp16 *)_bufQ.contents, attnSeq, H3_ATTN_INNER_DIM, mGpu5376, mAne5376);
        check_f16_stage("to_k", (const __fp16 *)_bufK.contents, attnSeq, H3_ATTN_INNER_DIM, mGpu5376, mAne5376);
        check_f16_stage("to_v", (const __fp16 *)_bufV.contents, attnSeq, H3_ATTN_INNER_DIM, mGpu5376, mAne5376);
    }

    // Step 3: Deferred Final V Unpack + QK-RMSNorm + 96d MM-RoPE + Head-Major Transpose + Cube Pool
    t0 = h3_now_sec();
    uint32_t rawCubes = (attnSeq + 63u) / 64u;
    uint32_t padCubes = ((rawCubes + 63u) / 64u) * 64u;
    {
        struct RopePoolParamsHost rp = { attnSeq, H3_NUM_HEADS, padCubes, H3_NORM_EPS };
        id<MTLCommandBuffer> cb = [_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        if (qkvPendingUnpack) {
            [self encodeUnpackAneY:enc ane:ane5376 slot:qkvLastSlot slab:&qkvSlabs[11] mGpu:mGpu5376];
        }

        [enc setComputePipelineState:_psoQkRopeHM];
        [enc setBuffer:_bufQ      offset:0 atIndex:0];
        [enc setBuffer:_bufK      offset:0 atIndex:1];
        [enc setBuffer:_bufV      offset:0 atIndex:2];
        [enc setBuffer:w->norm_q  offset:w->norm_q_off atIndex:3];
        [enc setBuffer:w->norm_k  offset:w->norm_k_off atIndex:4];
        [enc setBuffer:bufCos     offset:0 atIndex:5];
        [enc setBuffer:bufSin     offset:0 atIndex:6];
        [enc setBuffer:_bufQhm    offset:0 atIndex:7];
        [enc setBuffer:_bufKhm    offset:0 atIndex:8];
        [enc setBuffer:_bufVhm    offset:0 atIndex:9];
        [enc setBytes:&rp length:sizeof(rp) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(H3_NUM_HEADS, liveRows, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        if (_frozenMode != 0 && _frozenKV != nil && _frozenFrom > 0u && _frozenFrom < attnSeq && (_frozenMode == 1 || frozenUse)) {
            [enc endEncoding];
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            const size_t nF = attnSeq - _frozenFrom, rowB = 256u, part = (size_t)H3_NUM_HEADS * nF * rowB;
            for (uint32_t h = 0; h < H3_NUM_HEADS; ++h) {
                const size_t hm = ((size_t)h * attnSeq + _frozenFrom) * rowB, fz = (size_t)h * nF * rowB;
                if (_frozenMode == 1) {
                    [bl copyFromBuffer:_bufKhm sourceOffset:hm toBuffer:_frozenKV destinationOffset:fz        size:nF * rowB];
                    [bl copyFromBuffer:_bufVhm sourceOffset:hm toBuffer:_frozenKV destinationOffset:part + fz size:nF * rowB];
                } else {
                    [bl copyFromBuffer:_frozenKV sourceOffset:fz        toBuffer:_bufKhm destinationOffset:hm size:nF * rowB];
                    [bl copyFromBuffer:_frozenKV sourceOffset:part + fz toBuffer:_bufVhm destinationOffset:hm size:nF * rowB];
                }
            }
            [bl endEncoding];
            enc = [cb computeCommandEncoder];
        }

        if (sparseTopK > 0u) {
            [enc setComputePipelineState:_psoCubePool];
            [enc setBuffer:_bufQhm       offset:0 atIndex:0];
            [enc setBuffer:_bufKhm       offset:0 atIndex:1];
            [enc setBuffer:_bufVhm       offset:0 atIndex:2];
            [enc setBuffer:_bufQNopePack offset:0 atIndex:3];
            [enc setBuffer:_bufKNopePack offset:0 atIndex:4];
            [enc setBuffer:_bufKSum      offset:0 atIndex:5];
            [enc setBuffer:_bufVSum      offset:0 atIndex:6];
            [enc setBuffer:_bufQSum      offset:0 atIndex:7];
            [enc setBuffer:_bufVStats    offset:0 atIndex:8];
            [enc setBytes:&rp length:sizeof(rp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(H3_NUM_HEADS, padCubes, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            if (useSummaryKV) {
                uint32_t pin0 = (pinStartCube > 0u && pinStartCube <= rawCubes) ? pinStartCube : rawCubes;
                struct EarProbeParamsHost ep = { attnSeq, H3_NUM_HEADS, padCubes, pin0, 1.0f / sqrtf((float)H3_HEAD_DIM) };
                [enc setComputePipelineState:_psoEarProbe];
                [enc setBuffer:_bufQSum      offset:0 atIndex:0];
                [enc setBuffer:_bufKhm       offset:0 atIndex:1];
                [enc setBuffer:_bufVStats    offset:0 atIndex:2];
                [enc setBuffer:_bufEarScores offset:0 atIndex:3];
                [enc setBytes:&ep length:sizeof(ep) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(H3_NUM_HEADS, (pin0 + 15u) / 16u, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    prof.ms_rope_pool = (h3_now_sec() - t0) * 1e3;

    // Step 4: Block Routing — SVG-EAR Error-Aware Routing (useSummaryKV=YES) or NoPE-32 Score Scout
    t0 = h3_now_sec();
    if (sparseTopK > 0u) {
        if (sparseTopK > rawCubes) sparseTopK = rawCubes;
        uint32_t pin0 = (pinStartCube > 0u && pinStartCube <= rawCubes) ? pinStartCube : rawCubes;
        if (useSummaryKV) {
            h3_svgear_select_topk_cpu((const float *)_bufEarScores.contents,
                                      (uint16_t *)_bufTopKIdx.contents,
                                      H3_NUM_HEADS, padCubes, rawCubes, pin0, sparseTopK, 8);
        } else {
            h3_nope32_scout_amx((const __fp16 *)_bufQNopePack.contents,
                                (const __fp16 *)_bufKNopePack.contents,
                                (__fp16 *)_bufScoutScores.contents,
                                (uint16_t *)_bufTopKIdx.contents,
                                H3_NUM_HEADS, padCubes, rawCubes, pin0, sparseTopK, 8);
        }
    }
    prof.ms_nope_scout = (h3_now_sec() - t0) * 1e3;

    // Step 5: Head-Major Zero-Copy FlashAttention-2 (Tri-Silicon GPU + Dual-AMX + Direct ANE in BOTH Dense & SVG-EAR Sparse!)
    if (sparseTopK == 0u && _aneActive && _enableAneAttn && !_aneAttnTried && attnSeq >= 4096u && _maxSeqLen <= 12288u) {
        _aneAttnTried = YES;
        uint32_t sPad = ((_maxSeqLen + 31u) / 32u) * 32u;
        // BQ=128 keeps score tensor near M1 ANE's SRAM sweet spot (~35.9 ms/head vs 39.7 ms at BQ=2368)!
        uint32_t bq = (sPad >= 4096u) ? 128u : 512u;
        _aneAttn = h3_ane_compile_dyn_attn_ex(H3_HEAD_DIM, sPad, bq, 1u, 0,
                                              1.0f / sqrtf((float)H3_HEAD_DIM), 1.0f / 64.0f);
    }
    t0 = h3_now_sec();
    {
        uint32_t pinStartTok = (pinStartCube > 0u && pinStartCube < rawCubes) ? (pinStartCube * 64u) : 0u;
        h3_amx_set_query_rows(frozenUse ? liveRows : 0u);
        const float invSqrtD = 1.0f / sqrtf((float)H3_HEAD_DIM);
        // Exact power-of-two downscale 2^-6 (1/64) keeps K=7168 to_out 100% overflow-free in FP16
        // on deep real MiniMax-H3 blocks (up to 4.19M!), unscaled cleanly by *64 into FP32 bufH!
        const float attnOutScale = 1.0f / 64.0f;
        const float promptBiasLog2e = _promptLogitGain * 1.4426950408889634f;
        const H3AmxPromptGain pg = { _promptKeyStart, _promptKeyEnd, _promptQueryEnd, promptBiasLog2e };
        const H3AmxPromptGain *pgPtr = (promptBiasLog2e != 0.0f && _promptKeyStart < _promptKeyEnd) ? &pg : NULL;

        if (sparseTopK == 0u) {
            // Only invoke full-S compiled _aneAttn when attnSeq is near _maxSeqLen (avoid padded ANE waste on compressed sequences!)
            const BOOL useAneAttn = (!aneHeld && _aneAttn != NULL && _enableAneAttn && attnSeq >= 4096u &&
                                     attnSeq >= (_maxSeqLen * 3u) / 4u && attnSeq <= _maxSeqLen);

            // Co-Execute Exact Dense FlashAttention-2 across GPU + Direct ANE + Dual-AMX!
            uint32_t hAne = useAneAttn ? _attnAneHeads : 0u;
            uint32_t hGpu = (attnSeq >= 1024u) ? _attnGpuHeads : ((attnSeq >= 128u) ? 28u : H3_NUM_HEADS);
            if (hGpu + hAne > H3_NUM_HEADS) hGpu = H3_NUM_HEADS - hAne;
            uint32_t hAmx = H3_NUM_HEADS - hGpu - hAne;
            prof.attn_gpu_heads = hGpu;
            prof.attn_ane_heads = hAne;

            struct FlashAttnParamsHost fp = {
                attnSeq, H3_NUM_HEADS, padCubes, 0u, invSqrtD, 0.0f, pinStartTok, 0u, attnOutScale,
                _promptKeyStart, _promptKeyEnd, _promptQueryEnd, promptBiasLog2e, 0u
            };
            id<MTLCommandBuffer> gpuCb = nil;
            if (hGpu > 0u) {
                gpuCb = [_queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [gpuCb computeCommandEncoder];
                if (attnSeq >= 256u) {
                    // Diag-Ghost Dense (4-SG Split-D BQ=32, 0 Os TG SRAM, Lazy Diagonal-MMA Rescale -> 1.5x-1.8x faster!)
                    [enc setComputePipelineState:_psoAttnDiagGhostDense];
                    [enc setBuffer:_bufQhm offset:0 atIndex:0];
                    [enc setBuffer:_bufKhm offset:0 atIndex:1];
                    [enc setBuffer:_bufVhm offset:0 atIndex:2];
                    [enc setBuffer:_bufQ   offset:0 atIndex:3];
                    [enc setBytes:&fp length:sizeof(fp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(hGpu, (liveRows + 31u) / 32u, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:_psoAttnDense];
                    [enc setBuffer:_bufQhm offset:0 atIndex:0];
                    [enc setBuffer:_bufKhm offset:0 atIndex:1];
                    [enc setBuffer:_bufVhm offset:0 atIndex:2];
                    [enc setBuffer:_bufQ   offset:0 atIndex:3];
                    [enc setBytes:&fp length:sizeof(fp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(hGpu, (liveRows + 15u) / 16u, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
                [enc endEncoding];
                [gpuCb commit];
            }

            if (hAne > 0u) {
                ane_runner_launch_attn(_aneAttn,
                                       (const __fp16 *)_bufQhm.contents,
                                       (const __fp16 *)_bufKhm.contents,
                                       (const __fp16 *)_bufVhm.contents,
                                       (__fp16 *)_bufQ.contents,
                                       attnSeq, H3_NUM_HEADS,
                                       hGpu, hGpu + hAne,
                                       _promptKeyStart, _promptKeyEnd, _promptQueryEnd, _promptLogitGain);
            }

            if (hAmx > 0u) {
                double ta0 = h3_now_sec();
                h3_amx_flash_attn_sparse_pg((const __fp16 *)_bufQhm.contents,
                                            (const __fp16 *)_bufKhm.contents,
                                            (const __fp16 *)_bufVhm.contents,
                                            NULL,
                                            (__fp16 *)_bufQ.contents,
                                            (__fp16 *)_bufAmxKPack.contents,
                                            attnSeq, H3_NUM_HEADS, 0u, 0u, 0u, hGpu + hAne, H3_NUM_HEADS,
                                            invSqrtD, attnOutScale, pgPtr, 8);
                prof.ms_attn_amx = (h3_now_sec() - ta0) * 1e3;
            }

            double ms_attn_ane = 0.0;
            if (hAne > 0u) {
                int rc = ane_runner_wait(&ms_attn_ane);
                if (rc != 0) {
                    fprintf(stderr, "[WARN] Direct ANE dense attn failed (rc=%d); falling back to AMX for %u heads\n", rc, hAne);
                    h3_amx_flash_attn_sparse_pg((const __fp16 *)_bufQhm.contents,
                                                (const __fp16 *)_bufKhm.contents,
                                                (const __fp16 *)_bufVhm.contents,
                                                NULL,
                                                (__fp16 *)_bufQ.contents,
                                                (__fp16 *)_bufAmxKPack.contents,
                                                attnSeq, H3_NUM_HEADS, 0u, 0u, 0u, hGpu, hGpu + hAne,
                                                invSqrtD, attnOutScale, pgPtr, 8);
                    ms_attn_ane = 0.0;
                }
            }
            prof.ms_attn_ane = ms_attn_ane;

            if (gpuCb) {
                [gpuCb waitUntilCompleted];
                prof.ms_attn_gpu = (gpuCb.GPUEndTime - gpuCb.GPUStartTime) * 1e3;
            }

            // Online auto-tuning of 3-way (GPU + ANE + AMX) or 2-way (GPU + AMX) head split!
            if (attnSeq >= 1024u && hGpu > 0u && hAmx > 0u && prof.ms_attn_gpu > 1.0 && prof.ms_attn_amx > 1.0) {
                if (hAne > 0u && ms_attn_ane > 1.0) {
                    double rG = (double)hGpu / prof.ms_attn_gpu;
                    double rA = (double)hAmx / prof.ms_attn_amx;
                    double rN = (double)hAne / ms_attn_ane;
                    double rT = rG + rA + rN;
                    int tG = (int)lrint(0.5 * (double)hGpu + 0.5 * ((double)H3_NUM_HEADS * rG / rT));
                    int tN = (int)lrint(0.5 * (double)hAne + 0.5 * ((double)H3_NUM_HEADS * rN / rT));
                    if (tG < 10) tG = 10;
                    if (tG > 36) tG = 36;
                    if (tN < 4)  tN = 4;
                    if (tN > 24) tN = 24;
                    if (tG + tN > (int)H3_NUM_HEADS - 10) tN = (int)H3_NUM_HEADS - 10 - tG;
                    _attnGpuHeads = (uint32_t)tG;
                    _attnAneHeads = (uint32_t)tN;
                } else {
                    double gpuPerHead = prof.ms_attn_gpu / (double)hGpu;
                    double amxPerHead = prof.ms_attn_amx / (double)hAmx;
                    double idealGpu   = (double)H3_NUM_HEADS * amxPerHead / (gpuPerHead + amxPerHead);
                    int target = (int)lrint(0.5 * (double)hGpu + 0.5 * idealGpu);
                    if (target < 12) target = 12;
                    if (target > 48) target = 48;
                    _attnGpuHeads = (uint32_t)target;
                }
            }
        } else {
            // Co-Execute Tri-Silicon Audio/Keyframe-Exact SVG-EAR Sparse FlashAttn-2 across GPU + Direct ANE + Dual-AMX!
            // On ANE: G=12 temporal super-slab (BQ=768 sub-tiled in SRAM!) with +19 extra key cubes (K=37->56):
            //   - 2.5x LESS DRAM gather traffic than G=4 (22 MB vs 55 MB/head -> minimal bus contention!)
            //   - 1.54 TFLOPS (11.4 ms/head!), strictly tighter real-weight Block-24 error (0.151 vs 0.163)!
            const uint32_t pin0 = (pinStartCube > 0u && pinStartCube <= rawCubes) ? pinStartCube : rawCubes;
            uint32_t aneTopK = sparseTopK + 19u;
            if (aneTopK > rawCubes) aneTopK = rawCubes;
            if (_aneLongAttn && pin0 < 6144u) {
                // Past ~7 s the +19 spare cubes push K_eff over the 6144 SRAM limit and ANE drops out entirely.
                // Trade spare cubes for staying in, never below the cube count the caller asked for.
                const uint32_t capK = (6144u - pin0) / 64u;
                if (aneTopK > capK && capK >= sparseTopK) aneTopK = capK;
            }
            uint32_t needKeff = ((aneTopK * 64u + pin0 + 31u) / 32u) * 32u;

            BOOL canAneSparse = (useSummaryKV && _aneActive && _enableAneAttn && !_aneAttnSparseFailed &&
                                 attnSeq >= 4096u && pin0 >= 36u && aneTopK < rawCubes && needKeff <= 6144u);
            if (canAneSparse && (_aneAttnSparse == NULL || needKeff > _aneAttnSparseKeff)) {
                if (_aneAttnSparse) { h3_ane_destroy(_aneAttnSparse); _aneAttnSparse = NULL; }
                _aneAttnSparse = h3_ane_compile_dyn_sparse_attn(H3_HEAD_DIM, 768u, needKeff, 3u, 0, invSqrtD, attnOutScale);
                if (_aneAttnSparse) {
                    _aneAttnSparseKeff = needKeff;
                } else {
                    _aneAttnSparseFailed = YES;
                }
            }
            const BOOL useAneSparse = (!aneHeld && canAneSparse && _aneAttnSparse != NULL && needKeff <= _aneAttnSparseKeff);

            uint32_t hAne = useAneSparse ? _attnAneHeadsSparse : 0u;
            // Without the ANE the tuner below still measures GPU and AMX every block; use its answer (it was computed
            // but a fixed 28 was used, which left the GPU idle about 20% of every sparse block on long clips).
            uint32_t hGpu = (attnSeq >= 1024u) ? ((useAneSparse || _attnBalance) ? _attnGpuHeadsSparse : 28u)
                                               : ((attnSeq >= 128u) ? 28u : H3_NUM_HEADS);
            if (hGpu + hAne > H3_NUM_HEADS) hGpu = H3_NUM_HEADS - hAne;
            uint32_t hAmx = H3_NUM_HEADS - hGpu - hAne;
            prof.attn_gpu_heads = hGpu;
            prof.attn_ane_heads = hAne;

            struct FlashAttnParamsHost fp = {
                attnSeq, H3_NUM_HEADS, padCubes, sparseTopK, invSqrtD,
                useSummaryKV ? logf(64.0f) : 0.0f, pinStartTok, 0u, attnOutScale,
                _promptKeyStart, _promptKeyEnd, _promptQueryEnd, promptBiasLog2e, 0u
            };
            id<MTLCommandBuffer> gpuCb = nil;
            const BOOL doGpuPinnedTail = (hAne > 0u && pinStartTok > 0u && pinStartTok < liveRows);
            if (hGpu > 0u || doGpuPinnedTail) {
                gpuCb = [_queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [gpuCb computeCommandEncoder];
                if (hGpu > 0u) {
                    if (attnSeq >= 256u) {
                        // Diag-Ghost SVG-EAR Sparse (4-SG Split-D BQ=32, 0 Os TG SRAM, 4x K/V reuse!)
                        [enc setComputePipelineState:_psoAttnDiagGhostSparse];
                        [enc setBuffer:_bufQhm     offset:0 atIndex:0];
                        [enc setBuffer:_bufKhm     offset:0 atIndex:1];
                        [enc setBuffer:_bufVhm     offset:0 atIndex:2];
                        [enc setBuffer:_bufTopKIdx offset:0 atIndex:3];
                        [enc setBuffer:_bufKSum    offset:0 atIndex:4];
                        [enc setBuffer:_bufVSum    offset:0 atIndex:5];
                        [enc setBuffer:_bufQ       offset:0 atIndex:6];
                        [enc setBytes:&fp length:sizeof(fp) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(hGpu, (liveRows + 31u) / 32u, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        [enc setComputePipelineState:_psoAttnSparse];
                        [enc setBuffer:_bufQhm     offset:0 atIndex:0];
                        [enc setBuffer:_bufKhm     offset:0 atIndex:1];
                        [enc setBuffer:_bufVhm     offset:0 atIndex:2];
                        [enc setBuffer:_bufTopKIdx offset:0 atIndex:3];
                        [enc setBuffer:_bufKSum    offset:0 atIndex:4];
                        [enc setBuffer:_bufVSum    offset:0 atIndex:5];
                        [enc setBuffer:_bufQ       offset:0 atIndex:6];
                        [enc setBytes:&fp length:sizeof(fp) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(hGpu, (liveRows + 15u) / 16u, 1)
                            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    }
                }
                if (doGpuPinnedTail) {
                    // Run 100% exact dense attention on the tiny pinned audio/text/keyframe rows (>= pinStartTok)
                    // for ANE heads [hGpu .. hGpu + hAne) — completely disjoint from ANE's video rows [0 .. pinStartTok)!
                    struct FlashAttnParamsHost fpTail = {
                        attnSeq, H3_NUM_HEADS, padCubes, 0u, invSqrtD, 0.0f, pinStartTok, hGpu, attnOutScale,
                        _promptKeyStart, _promptKeyEnd, _promptQueryEnd, 0.0f, pinStartTok
                    };
                    [enc setComputePipelineState:_psoAttnDense];
                    [enc setBuffer:_bufQhm offset:0 atIndex:0];
                    [enc setBuffer:_bufKhm offset:0 atIndex:1];
                    [enc setBuffer:_bufVhm offset:0 atIndex:2];
                    [enc setBuffer:_bufQ   offset:0 atIndex:3];
                    [enc setBytes:&fpTail length:sizeof(fpTail) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(hAne, (liveRows - pinStartTok + 15u) / 16u, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
                [enc endEncoding];
                [gpuCb commit];
            }

            if (hAne > 0u) {
                ane_runner_launch_attn_ear(_aneAttnSparse,
                                           (const __fp16 *)_bufQhm.contents,
                                           (const __fp16 *)_bufKhm.contents,
                                           (const __fp16 *)_bufVhm.contents,
                                           (const __fp16 *)_bufKSum.contents,
                                           (const __fp16 *)_bufVSum.contents,
                                           (const float  *)_bufEarScores.contents,
                                           (__fp16 *)_bufQ.contents,
                                           attnSeq, H3_NUM_HEADS, padCubes, pin0, aneTopK,
                                           hGpu, hGpu + hAne,
                                           _promptKeyStart, _promptKeyEnd, _promptQueryEnd, _promptLogitGain);
            }

            if (hAmx > 0u) {
                double ta0 = h3_now_sec();
                h3_amx_flash_attn_ear((const __fp16 *)_bufQhm.contents,
                                      (const __fp16 *)_bufKhm.contents,
                                      (const __fp16 *)_bufVhm.contents,
                                      (const uint16_t *)_bufTopKIdx.contents,
                                      useSummaryKV ? (const __fp16 *)_bufKSum.contents : NULL,
                                      useSummaryKV ? (const __fp16 *)_bufVSum.contents : NULL,
                                      (__fp16 *)_bufQ.contents,
                                      (__fp16 *)_bufAmxKPack.contents,
                                      attnSeq, H3_NUM_HEADS, padCubes, sparseTopK, pinStartTok,
                                      hGpu + hAne, H3_NUM_HEADS, invSqrtD, attnOutScale, pgPtr, 8);
                prof.ms_attn_amx = (h3_now_sec() - ta0) * 1e3;
            }

            double ms_attn_ane = 0.0;
            if (hAne > 0u) {
                int rc = ane_runner_wait(&ms_attn_ane);
                if (rc != 0) {
                    fprintf(stderr, "[WARN] Direct ANE sparse attn failed (rc=%d); falling back to AMX for %u heads\n", rc, hAne);
                    h3_amx_flash_attn_ear((const __fp16 *)_bufQhm.contents,
                                          (const __fp16 *)_bufKhm.contents,
                                          (const __fp16 *)_bufVhm.contents,
                                          (const uint16_t *)_bufTopKIdx.contents,
                                          (const __fp16 *)_bufKSum.contents,
                                          (const __fp16 *)_bufVSum.contents,
                                          (__fp16 *)_bufQ.contents,
                                          (__fp16 *)_bufAmxKPack.contents,
                                          attnSeq, H3_NUM_HEADS, padCubes, sparseTopK, pinStartTok,
                                          hGpu, hGpu + hAne, invSqrtD, attnOutScale, pgPtr, 8);
                    ms_attn_ane = 0.0;
                }
            }
            prof.ms_attn_ane = ms_attn_ane;

            if (gpuCb) {
                [gpuCb waitUntilCompleted];
                prof.ms_attn_gpu = (gpuCb.GPUEndTime - gpuCb.GPUStartTime) * 1e3;
            }

            // Online auto-tuning of 3-way (GPU + ANE + AMX) or 2-way (GPU + AMX) sparse head split!
            if (attnSeq >= 1024u && hGpu > 0u && hAmx > 0u && prof.ms_attn_gpu > 1.0 && prof.ms_attn_amx > 1.0) {
                if (hAne > 0u && ms_attn_ane > 1.0) {
                    double rG = (double)hGpu / prof.ms_attn_gpu;
                    double rA = (double)hAmx / prof.ms_attn_amx;
                    double rN = (double)hAne / ms_attn_ane;
                    double rT = rG + rA + rN;
                    int tG = (int)lrint(0.5 * (double)hGpu + 0.5 * ((double)H3_NUM_HEADS * rG / rT));
                    int tN = (int)lrint(0.5 * (double)hAne + 0.5 * ((double)H3_NUM_HEADS * rN / rT));
                    if (tG < 8)  tG = 8;
                    if (tG > 36) tG = 36;
                    if (tN < 4)  tN = 4;
                    if (tN > 28) tN = 28;
                    if (tG + tN > (int)H3_NUM_HEADS - 8) tN = (int)H3_NUM_HEADS - 8 - tG;
                    _attnGpuHeadsSparse = (uint32_t)tG;
                    _attnAneHeadsSparse = (uint32_t)tN;
                } else {
                    double gpuPerHead = prof.ms_attn_gpu / (double)hGpu;
                    double amxPerHead = prof.ms_attn_amx / (double)hAmx;
                    double idealGpu   = (double)H3_NUM_HEADS * amxPerHead / (gpuPerHead + amxPerHead);
                    int target = (int)lrint(0.5 * (double)hGpu + 0.5 * idealGpu);
                    if (target < 12) target = 12;
                    if (target > 48) target = 48;
                    _attnGpuHeadsSparse = (uint32_t)target;
                }
            }
        }
    }
    h3_amx_set_query_rows(0u);
    prof.ms_attn = (h3_now_sec() - t0) * 1e3;
    if (_debugCheckStages) {
        check_f16_stage("attn_out", (const __fp16 *)_bufQ.contents, attnSeq, H3_ATTN_INNER_DIM, mGpu, mAne);
    }

    // Step 6: Fused AMX-Pack + ANE7168 Dual-X Pack + Slab-0 Prime -> Continuous to_out (exact FP16)!
    t0 = h3_now_sec();
    H3SlabDesc outSlabs[6];
    for (uint32_t s = 0; s < outNumSlabs; ++s) {
        outSlabs[s] = (H3SlabDesc){ &w->to_out, _bufV, 0u, s * outNSlab, s * outNSlab, H3_HIDDEN_SIZE, 0u, -1 };
    }
    {
        id<MTLCommandBuffer> pcb = [_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [pcb computeCommandEncoder];
        if (mAmx > 0u) {
            uint32_t packDims[2] = { mAmx, H3_ATTN_INNER_DIM };
            [enc setComputePipelineState:_psoPackAmx];
            [enc setBuffer:_bufQ offset:(size_t)mRowEnd * H3_ATTN_INNER_DIM * 2u atIndex:0];
            [enc setBuffer:_bufK offset:0 atIndex:1];
            [enc setBytes:packDims length:sizeof(packDims) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(H3_ATTN_INNER_DIM / 4u, mAmx, 1)
           threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        }
        [self encodePackAneXDual:enc ane:ane7168 xRow:_bufQ mGpu:mGpu kSub:H3_ATTN_INNER_DIM];
        [self encodeDequantSlab:enc slab:&outSlabs[0] kSub:H3_ATTN_INNER_DIM nSlab:outNSlab slot:0 ane:ane7168 skipGpu:NO];
        [enc endEncoding];
        [pcb commit];
        [pcb waitUntilCompleted];
    }
    int outLastSlot = 0;
    BOOL outPendingUnpack = [self runTriSlabBatch:outSlabs count:outNumSlabs xRow:_bufQ xAmx:(const __fp16 *)_bufK.contents
                                                M:seqLen mGpu:mGpu mAne:mAne kSub:H3_ATTN_INNER_DIM nSlab:outNSlab
                                         packAneX:NO alreadyPrimed:YES deferLastUnpack:!_debugCheckStages
                                             holo:NULL holoRank:0u
                                      outLastSlot:&outLastSlot
                                        outGpuMs:&ms_gpu_fp16
                                        outAmxMs:&ms_amx_fp16
                                             prof:&prof];
    prof.ms_out_proj = (h3_now_sec() - t0) * 1e3;
    if (_debugCheckStages) {
        check_f16_stage("to_out", (const __fp16 *)_bufV.contents, attnSeq, H3_HIDDEN_SIZE, mGpu, mAne);
    }

    // Step 7: Deferred Final to_out Unpack + Gated-Residual1 (*64) + RMSNorm2 + AdaLN2 + Hadamard
    //         + ANE5376 Dual-X Pack + FFN Gate Slab-0 Prime (+ SBDR Stage 1 for ALL 16 Gate/Up slabs!) IN ONE CB!
    const uint32_t FFN_SLAB = 3584u;
    const uint32_t numFfnSlabs = H3_FFN_DIM / FFN_SLAB; // 4 x 3584!
    H3SlabDesc firstGateSlab = { &w->ff_gate, _bufGateSlab, 0u, 0u, 0u, FFN_SLAB, 0u, (int32_t)H3BT_SLAB_FF_GATE };

    t0 = h3_now_sec();
    {
        struct DualNormParamsHost np = { seqLen, H3_HIDDEN_SIZE, mRowEnd5376, H3_NORM_EPS, applyHadamard ? 1u : 0u, 64.0f };
        id<MTLCommandBuffer> cb = [_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (outPendingUnpack) {
            [self encodeUnpackAneY:enc ane:ane7168 slot:outLastSlot slab:&outSlabs[outNumSlabs - 1u] mGpu:mGpu];
        }
        [enc setComputePipelineState:_psoDualNorm];
        [enc setBuffer:bufH         offset:0         atIndex:0];
        [enc setBuffer:_bufV        offset:0         atIndex:1];
        [enc setBuffer:w->norm2_w   offset:w->norm2_off atIndex:2];
        [enc setBuffer:bufMod6x3    offset:offGate1  atIndex:3];
        [enc setBuffer:bufMod6x3    offset:offScale2 atIndex:4];
        [enc setBuffer:bufMod6x3    offset:offShift2 atIndex:5];
        [enc setBuffer:bufAdalnIdx  offset:0         atIndex:6];
        [enc setBuffer:w->rpbh_signs offset:w->signs_off atIndex:7];
        [enc setBuffer:bufH         offset:0         atIndex:8];
        [enc setBuffer:_bufNormRow  offset:0         atIndex:9];
        [enc setBuffer:_bufNormAmx  offset:0         atIndex:10];
        [enc setBytes:&np length:sizeof(np) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(seqLen, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [self encodePackAneXDual:enc ane:ane5376 xRow:_bufNormRow mGpu:mGpu5376 kSub:H3_HIDDEN_SIZE];
        [self encodeDequantSlab:enc slab:&firstGateSlab kSub:H3_HIDDEN_SIZE nSlab:1792u slot:0 ane:ane5376 skipGpu:useHolo];
        if (useHolo) {
            if (_useAmxInt8 && mAmx5376 > 0u) {
                uint32_t qDims[2] = { mAmx5376, H3BT_K };
                [enc setComputePipelineState:_psoQuantAAmxI8];
                [enc setBuffer:_bufNormAmx   offset:0 atIndex:0];
                [enc setBuffer:_bufAmxAI8    offset:0 atIndex:1];
                [enc setBuffer:_bufAmxAScale offset:0 atIndex:2];
                [enc setBytes:qDims length:sizeof(qDims) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(mAmx5376 / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            [self encodeSbdrStage1:enc xRow:_bufNormRow mGpu:mGpu5376 rank:holoRank];
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    if (useHolo) {
        [self finishSbdrPrepare:mGpu5376 rank:holoRank mode:w->holo.mode];
    }
    prof.ms_norm2 = (h3_now_sec() - t0) * 1e3;
    if (_debugCheckStages) {
        check_f32_stage("res1_bufH", (const float *)bufH.contents, attnSeq, H3_HIDDEN_SIZE, mGpu5376, mAne5376);
        check_f16_stage("norm2_row", (const __fp16 *)_bufNormRow.contents, mRowEnd5376 < attnSeq ? mRowEnd5376 : attnSeq, H3_HIDDEN_SIZE, mGpu5376, mAne5376);
    }

    // Step 8: Fully-Pipelined 4x3584 Column-Slab SwiGLU Reduction on Tri-Silicon!
    t0 = h3_now_sec();
    {
        for (uint32_t s = 0; s < numFfnSlabs; ++s) {
            const uint32_t colFfn = s * FFN_SLAB;

            // 4 continuous 1792-wide slabs: gate[0..1791], gate[1792..3583], up[0..1791], up[1792..3583]
            H3SlabDesc guSlabs[4] = {
                { &w->ff_gate, _bufGateSlab, 0u, colFfn + 0u,     0u,     FFN_SLAB, 0u, (int32_t)(H3BT_SLAB_FF_GATE + s * 2u + 0u) },
                { &w->ff_gate, _bufGateSlab, 0u, colFfn + 1792u,  1792u,  FFN_SLAB, 0u, (int32_t)(H3BT_SLAB_FF_GATE + s * 2u + 1u) },
                { &w->ff_up,   _bufUpSlab,   0u, colFfn + 0u,     0u,     FFN_SLAB, 0u, (int32_t)(H3BT_SLAB_FF_UP   + s * 2u + 0u) },
                { &w->ff_up,   _bufUpSlab,   0u, colFfn + 1792u,  1792u,  FFN_SLAB, 0u, (int32_t)(H3BT_SLAB_FF_UP   + s * 2u + 1u) },
            };
            H3SlabDesc downSlabs[3] = {
                { &w->ff_down, _bufV, colFfn, 0u * 1792u, 0u * 1792u, H3_HIDDEN_SIZE, 0u, -1 },
                { &w->ff_down, _bufV, colFfn, 1u * 1792u, 1u * 1792u, H3_HIDDEN_SIZE, 0u, -1 },
                { &w->ff_down, _bufV, colFfn, 2u * 1792u, 2u * 1792u, H3_HIDDEN_SIZE, 0u, -1 },
            };

            // 1. Continuous 4-slab (ff_gate_s, ff_up_s): already primed from Norm2 or prev GatedAdd!
            int guLastSlot = 0;
            BOOL guPendingUnpack = [self runTriSlabBatch:guSlabs count:4u xRow:_bufNormRow xAmx:normAmxPtr
                                                       M:seqLen mGpu:mGpu5376 mAne:mAne5376 kSub:H3_HIDDEN_SIZE nSlab:1792u
                                                packAneX:NO alreadyPrimed:YES deferLastUnpack:!_debugCheckStages
                                                    holo:useHolo ? &w->holo : NULL holoRank:holoRank
                                             outLastSlot:&guLastSlot
                                               outGpuMs:useHolo ? &ms_gpu_holo : &ms_gpu_fp16
                                               outAmxMs:useHolo ? &ms_amx_holo : &ms_amx_fp16
                                                    prof:&prof];

            if (_debugCheckStages) {
                char tag[32];
                snprintf(tag, sizeof(tag), "ff_gate_s%u", s);
                check_f16_stage(tag, (const __fp16 *)_bufGateSlab.contents, attnSeq, FFN_SLAB, mGpu5376, mAne5376);
                snprintf(tag, sizeof(tag), "ff_up_s%u", s);
                check_f16_stage(tag, (const __fp16 *)_bufUpSlab.contents, attnSeq, FFN_SLAB, mGpu5376, mAne5376);
            }

            // 2. Single Fused Bridge CB: Unpack(up_s[1]) -> BFP SwiGLU(3584) -> PackXDual(ane3584) -> Prime(down_s[0])!
            {
                struct SwiGluChunkParamsHost sp = { seqLen, FFN_SLAB, mRowEnd, 1.0f };
                id<MTLCommandBuffer> cb = [_queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                if (guPendingUnpack) {
                    [self encodeUnpackAneY:enc ane:ane5376 slot:guLastSlot slab:&guSlabs[3] mGpu:mGpu5376];
                }
                [enc setComputePipelineState:_psoSwiGluBfp];
                [enc setBuffer:_bufGateSlab   offset:0 atIndex:0];
                [enc setBuffer:_bufUpSlab     offset:0 atIndex:1];
                [enc setBuffer:_bufActRowSlab offset:0 atIndex:2];
                [enc setBuffer:_bufActAmxSlab offset:0 atIndex:3];
                [enc setBuffer:_bufRowExp     offset:0 atIndex:4];
                [enc setBytes:&sp length:sizeof(sp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(seqLen, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [self encodePackAneXDual:enc ane:ane3584 xRow:_bufActRowSlab mGpu:mGpu kSub:FFN_SLAB];
                [self encodeDequantSlab:enc slab:&downSlabs[0] kSub:FFN_SLAB nSlab:1792u slot:0 ane:ane3584 skipGpu:NO];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }

            // 3. Continuous 3-slab ff_down_s (K=3584, N=5376 -> 3x1792, exact FP16, already primed!)
            int downLastSlot = 0;
            BOOL downPendingUnpack = [self runTriSlabBatch:downSlabs count:3u xRow:_bufActRowSlab
                                                      xAmx:(const __fp16 *)_bufActAmxSlab.contents
                                                         M:seqLen mGpu:mGpu mAne:mAne kSub:FFN_SLAB nSlab:1792u
                                                  packAneX:NO alreadyPrimed:YES deferLastUnpack:!_debugCheckStages
                                                      holo:NULL holoRank:0u
                                               outLastSlot:&downLastSlot
                                                 outGpuMs:&ms_gpu_fp16
                                                 outAmxMs:&ms_amx_fp16
                                                      prof:&prof];

            if (_debugCheckStages) {
                char tag[32];
                snprintf(tag, sizeof(tag), "ff_down_s%u", s);
                check_f16_stage(tag, (const __fp16 *)_bufV.contents, attnSeq, H3_HIDDEN_SIZE, mGpu, mAne);
            }

            // 4. Single Fused Epilogue CB: Unpack(down_s[2]) -> FP32 Gated Residual Add (2^{+e_i}) -> Prime(gate_{s+1})!
            {
                struct GatedAddParamsHost gp = { seqLen, H3_HIDDEN_SIZE, 1.0f };
                id<MTLCommandBuffer> cb = [_queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                if (downPendingUnpack) {
                    [self encodeUnpackAneY:enc ane:ane3584 slot:downLastSlot slab:&downSlabs[2] mGpu:mGpu];
                }
                [enc setComputePipelineState:_psoGatedAddBfp];
                [enc setBuffer:bufH        offset:0        atIndex:0];
                [enc setBuffer:_bufV       offset:0        atIndex:1];
                [enc setBuffer:bufMod6x3   offset:offGate2 atIndex:2];
                [enc setBuffer:bufAdalnIdx offset:0        atIndex:3];
                [enc setBuffer:_bufRowExp  offset:0        atIndex:4];
                [enc setBytes:&gp length:sizeof(gp) atIndex:5];
                [enc dispatchThreads:MTLSizeMake(H3_HIDDEN_SIZE / 4u, seqLen, 1)
               threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

                if (s + 1u < numFfnSlabs) {
                    H3SlabDesc nextGate = { &w->ff_gate, _bufGateSlab, 0u, (s + 1u) * FFN_SLAB, 0u, FFN_SLAB, 0u, (int32_t)(H3BT_SLAB_FF_GATE + (s + 1u) * 2u) };
                    [self encodeDequantSlab:enc slab:&nextGate kSub:H3_HIDDEN_SIZE nSlab:1792u slot:0 ane:ane5376 skipGpu:useHolo];
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
        }
    }
    prof.ms_ffn_swiglu = (h3_now_sec() - t0) * 1e3;
    prof.ms_total      = (h3_now_sec() - t_start) * 1e3;

    if (mAne > 0u) h3_ane_guard_report(&_aneGuard, prof.ms_lin_ane, MAX(prof.ms_lin_gpu, prof.ms_lin_amx));

    // Online dynamic auto-balancing of GPU vs Dual-AMX linear token split (separate for FP16 vs HOLO-BIT!)
    if (seqLen >= 2048u && mGpu >= 64u && mAmx >= 64u && ms_gpu_fp16 > 3.0 && ms_amx_fp16 > 3.0) {
        double gpuPerTok = ms_gpu_fp16 / (double)mGpu;
        double amxPerTok = ms_amx_fp16 / (double)mAmx;
        double idealFrac = amxPerTok / (gpuPerTok + amxPerTok);
        float nextFrac = 0.65f * _linGpuFrac + 0.35f * (float)idealFrac;
        if (nextFrac < 0.28f) nextFrac = 0.28f;
        if (nextFrac > 0.68f) nextFrac = 0.68f;
        _linGpuFrac = nextFrac;
    }
    if (useHolo && seqLen >= 2048u && mGpu5376 >= 128u && mAmx5376 >= 64u && ms_gpu_holo > 3.0 && ms_amx_holo > 3.0) {
        double gpuPerTok = ms_gpu_holo / (double)mGpu5376;
        double amxPerTok = ms_amx_holo / (double)mAmx5376;
        double idealFrac = amxPerTok / (gpuPerTok + amxPerTok);
        if (w->holo.mode == H3BT_MODE_BT1) {
            float nf = 0.60f * _linGpuFracBt1 + 0.40f * (float)idealFrac;
            if (nf < 0.45f) nf = 0.45f;
            if (nf > 0.85f) nf = 0.85f;
            _linGpuFracBt1 = nf;
        } else {
            float nf = 0.60f * _linGpuFracHolo + 0.40f * (float)idealFrac;
            if (nf < 0.35f) nf = 0.35f;
            if (nf > 0.78f) nf = 0.78f;
            _linGpuFracHolo = nf;
        }
    }

    return prof;
}


- (uint32_t)aneHeldBlocks { return _aneGuard.held; }

@end
