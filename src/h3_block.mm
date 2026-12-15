#import "h3_block.h"
#include "h3_common.h"
#include "amx_worker.h"
#include "ane_worker.h"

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
    id<MTLBuffer> mtlIn[2];
    id<MTLBuffer> mtlOut[2];
    uint32_t      ic_chunk, k_chunks, oc, seq;
} H3AneSlot;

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
            g_ane_runner.rc = h3_ane_eval_slot(g_ane_runner.kern, g_ane_runner.slot);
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

static void ane_runner_launch(H3AneKernel *kern, int slot) {
    ane_runner_ensure_init();
    g_ane_runner.mode = 0;
    g_ane_runner.kern = kern;
    g_ane_runner.slot = slot & 1;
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

static BOOL init_ane_slot(id<MTLDevice> dev, H3AneSlot *slot,
                          uint32_t ic_chunk, uint32_t k_chunks, uint32_t oc, uint32_t seq)
{
    *slot = (H3AneSlot){};
    H3AneKernel *k = h3_ane_compile_dyn_matmul(ic_chunk, k_chunks, oc, seq);
    if (!k) return NO;

    for (int s = 0; s < 2; ++s) {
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
        if (!mIn || !mOut) {
            h3_ane_destroy(k);
            return NO;
        }
        slot->mtlIn[s]  = mIn;
        slot->mtlOut[s] = mOut;
    }

    slot->kern     = k;
    slot->ic_chunk = ic_chunk;
    slot->k_chunks = k_chunks;
    slot->oc       = oc;
    slot->seq      = seq;
    return YES;
}

typedef struct {
    const H3W4Linear *W;
    __unsafe_unretained id<MTLBuffer> outC;
    uint32_t kOff;
    uint32_t nOff;
    uint32_t colOut;
    uint32_t ldC;
    uint32_t accumulate;
} H3SlabDesc;

@implementation H3BlockEngine {
    id<MTLDevice>       _dev;
    id<MTLCommandQueue> _queue;

    id<MTLComputePipelineState> _psoGemm64;
    id<MTLComputePipelineState> _psoDequantDual;
    id<MTLComputePipelineState> _psoDequantW8Dual;
    id<MTLComputePipelineState> _psoDequantTri;
    id<MTLComputePipelineState> _psoDequantW8Tri;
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

    // Direct ANE Tri-Silicon compiled dynamic slots (zero recompilation!)
    BOOL         _aneActive;
    uint32_t     _aneSeq;             // 3072 or 2048
    H3AneSlot    _ane5376;            // K=5376, OC=1792 (Q, K, V, gate, up)
    H3AneSlot    _ane7168;            // K=7168, OC=896  (to_out)
    H3AneSlot    _ane1792;            // K=3584, OC=1792 (ff_down slabs)
    H3AneKernel *_aneAttn;            // Lazy-compiled Tri-Silicon Exact Dense FlashAttn-2!
    BOOL         _aneAttnTried;
    H3AneKernel *_aneAttnSparse;      // Lazy-compiled Tri-Silicon G=4 Super-Cube SVG-EAR Sparse FlashAttn-2!
    uint32_t     _aneAttnSparseKeff;
    BOOL         _aneAttnSparseFailed;

    // Dynamic online load-balancers across GPU / Dual-AMX / ANE (self-adapts under thermal shifts!)
    float    _linGpuFrac;          // Fraction of non-ANE tokens assigned to GPU (starts 0.44)
    uint32_t _attnGpuHeads;        // Heads assigned to GPU during Co-Exec Dense FlashAttn (starts 17/56)
    uint32_t _attnGpuHeadsSparse;  // Separate GPU head split for Sparse FlashAttn (starts 19/56 Tri or 28/56 Dual)
    uint32_t _attnAneHeads;        // Heads assigned to ANE during Tri-Silicon Dense FlashAttn (starts 14/56)
    uint32_t _attnAneHeadsSparse;  // Heads assigned to ANE during Tri-Silicon SVG-EAR Sparse FlashAttn (starts 18/56)

    uint32_t _maxSeqLen;
    uint32_t _maxCubes;
    size_t   _totalScratchBytes;
}

@synthesize aneActive = _aneActive;
@synthesize enableAneAttn = _enableAneAttn;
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
    self = [super init];
    if (!self) return nil;

    _dev = device;
    _queue = [device newCommandQueue];
    _maxSeqLen = maxSeqLen;
    uint32_t rawCubes = (maxSeqLen + 63u) / 64u;
    _maxCubes = ((rawCubes + 63u) / 64u) * 64u;

    _psoGemm64        = load_pso(device, library, "gemm_f16_acc32_64x64_staged");
    _psoDequantDual   = load_pso(device, library, "h3_w4_dequant_slab_dual");
    _psoDequantW8Dual = load_pso(device, library, "h3_w8_dequant_slab_dual");
    _psoDequantTri    = load_pso(device, library, "h3_w4_dequant_slab_tri");
    _psoDequantW8Tri  = load_pso(device, library, "h3_w8_dequant_slab_tri");
    _psoDualNorm      = load_pso(device, library, "h3_fused_norm_adaln_dual_layout");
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

    auto allocShared = ^id<MTLBuffer>(size_t bytes) {
        _totalScratchBytes += bytes;
        return [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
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

    _linGpuFrac           = 0.44f;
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
    _aneActive = NO;
    if (enableAne && maxSeqLen >= 2560u) {
        uint32_t trySeq = 4096u;
        if (maxSeqLen >= 8800u)       trySeq = 4096u;
        else if (maxSeqLen >= 6400u)  trySeq = 3072u;
        else if (maxSeqLen >= 4800u)  trySeq = 2048u;
        else                          trySeq = 1536u;
        // 2x2688 Zero-Transpose W^T@X hits 6.25 TFLOPS (+22.4% vs 4x1344, 3.3x faster compile!)
        BOOL ok5 = init_ane_slot(device, &_ane5376, 2688u, 2u, 1792u, trySeq);
        if (!ok5) ok5 = init_ane_slot(device, &_ane5376, 1344u, 4u, 1792u, trySeq);
        if (!ok5 && trySeq > 3840u) {
            trySeq = 3840u;
            ok5 = init_ane_slot(device, &_ane5376, 2688u, 2u, 1792u, trySeq);
        }
        if (!ok5 && trySeq > 3072u) {
            trySeq = 3072u;
            ok5 = init_ane_slot(device, &_ane5376, 1344u, 4u, 1792u, trySeq);
        }
        if (!ok5 && trySeq > 2048u) {
            trySeq = 2048u;
            ok5 = init_ane_slot(device, &_ane5376, 1344u, 4u, 1792u, trySeq);
        }
        // K=7168 -> 4x1792, OC=896 (stays strictly inside M1 Pro ANE SRAM cliff!)
        BOOL ok7 = ok5 && init_ane_slot(device, &_ane7168, 1792u, 4u, 896u, trySeq);
        // K=3584 -> 2x1792, OC=1792 (Zero-Transpose 2-chunk sweet spot, fallback 4x896)
        BOOL ok1 = ok7 && (init_ane_slot(device, &_ane1792, 1792u, 2u, 1792u, trySeq) ||
                           init_ane_slot(device, &_ane1792, 896u, 4u, 1792u, trySeq));
        if (ok1) {
            _aneActive = YES;
            _aneSeq = trySeq;
        } else {
            if (_ane5376.kern) h3_ane_destroy(_ane5376.kern);
            if (_ane7168.kern) h3_ane_destroy(_ane7168.kern);
            if (_ane1792.kern) h3_ane_destroy(_ane1792.kern);
            _ane5376 = (H3AneSlot){};
            _ane7168 = (H3AneSlot){};
            _ane1792 = (H3AneSlot){};
        }
    }

    return self;
}

- (void)dealloc {
    if (_ane5376.kern) h3_ane_destroy(_ane5376.kern);
    if (_ane7168.kern) h3_ane_destroy(_ane7168.kern);
    if (_ane1792.kern) h3_ane_destroy(_ane1792.kern);
    if (_aneAttn)       h3_ane_destroy(_aneAttn);
    if (_aneAttnSparse) h3_ane_destroy(_aneAttnSparse);
}

// Compute dynamically balanced token splits across GPU + Direct ANE + Dual-AMX
- (void)computeSplits:(uint32_t)M mGpu:(uint32_t *)outGpu mAne:(uint32_t *)outAne mAmx:(uint32_t *)outAmx {
    if (_aneActive && M >= _aneSeq + 512u) {
        // Tri-Silicon! Give ANE exact _aneSeq tokens, split remainder dynamically via _linGpuFrac
        uint32_t mA = _aneSeq;
        uint32_t rem = M - mA;
        uint32_t mG = ((uint32_t)(rem * _linGpuFrac) / 64u) * 64u;
        if (mG < 64u) mG = 64u;
        if (rem - mG < 64u) mG = rem - 64u;
        *outGpu = mG;
        *outAne = mA;
        *outAmx = M - mG - mA;
    } else if (M >= 128u) {
        // Dual-Silicon fallback (GPU + Dual-AMX)
        uint32_t mG = ((uint32_t)(M * _linGpuFrac) / 64u) * 64u;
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
- (H3AneSlot *)resolveAneSlot:(uint32_t)mAne kSub:(uint32_t)kSub nSlab:(uint32_t)nSlab {
    if (mAne > 0u && _aneActive && mAne == _aneSeq) {
        if (kSub == H3_HIDDEN_SIZE && nSlab == _ane5376.oc)        return &_ane5376;
        else if (kSub == H3_ATTN_INNER_DIM && nSlab == _ane7168.oc) return &_ane7168;
        else if (kSub == (_ane1792.ic_chunk * _ane1792.k_chunks) && nSlab == _ane1792.oc) return &_ane1792;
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
    [enc setBuffer:bufXRow       offset:(size_t)mGpu * kSub * 2u atIndex:0];
    [enc setBuffer:ane->mtlIn[0] offset:0                        atIndex:1];
    [enc setBuffer:ane->mtlIn[1] offset:0                        atIndex:2];
    [enc setBytes:&bp length:sizeof(bp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(ane->seq / 32u, kSub / 32u, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
}

// Helper: encode fused Tri-Layout (GPU + AMX + ANE IOSurface) or Dual-Layout slab dequant!
- (void)encodeDequantSlab:(id<MTLComputeCommandEncoder>)enc
                     slab:(const H3SlabDesc *)sd
                     kSub:(uint32_t)kSub
                    nSlab:(uint32_t)nSlab
                     slot:(int)slot
                      ane:(H3AneSlot *)ane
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

    if (ane) {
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
    [enc setBuffer:ane->mtlOut[slot] offset:0 atIndex:0];
    [enc setBuffer:sd->outC          offset:((size_t)mGpu * sd->ldC + sd->colOut) * 2u atIndex:1];
    [enc setBytes:&yp length:sizeof(yp) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(ane->oc / 32u, ane->seq / 32u, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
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
            outLastSlot:(int *)outLastSlot
                   prof:(H3BlockProfile *)prof
{
    const uint32_t mAmx = M - mGpu - mAne;
    H3AneSlot *ane = [self resolveAneSlot:mAne kSub:kSub nSlab:nSlab];
    const uint32_t effGpu = ane ? mGpu : (mGpu + mAne);

    // Prime slab 0 into slot 0 unless caller already fused it into the preceding Norm/Bridge CB!
    if (!alreadyPrimed) {
        id<MTLCommandBuffer> primeCb = [_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [primeCb computeCommandEncoder];
        if (packAneX && ane) {
            [self encodePackAneXDual:enc ane:ane xRow:bufXRow mGpu:mGpu kSub:kSub];
        }
        [self encodeDequantSlab:enc slab:&slabs[0] kSub:kSub nSlab:nSlab slot:0 ane:ane];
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
        lastSlot = slot;

        // 1. Single fused GPU CommandBuffer: GEMM(cur, slot) + UnpackY(prev, prevSlot) + Tri-Dequant(next, prevSlot)!
        //    All three touch strictly disjoint buffers from AMX(slot) & ANE(slot) -> 0 race conditions, 0 bubbles!
        const BOOL doGpuWork = (effGpu > 0u) || (prevAneValid && ane != NULL) || hasNext;
        id<MTLCommandBuffer> gpuCb = nil;
        if (doGpuWork) {
            gpuCb = [_queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [gpuCb computeCommandEncoder];

            if (effGpu > 0u) {
                struct GemmDimsHost gd = { effGpu, nSlab, kSub, cur->ldC, cur->accumulate };
                [enc setComputePipelineState:_psoGemm64];
                [enc setBuffer:bufXRow           offset:0                      atIndex:0];
                [enc setBuffer:_bufSlabGpu[slot] offset:0                      atIndex:1];
                [enc setBuffer:cur->outC         offset:(size_t)cur->colOut*2u atIndex:2];
                [enc setBytes:&gd length:sizeof(gd) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(nSlab / 64u, effGpu / 64u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }

            if (prevAneValid && ane) {
                [self encodeUnpackAneY:enc ane:ane slot:prevSlot slab:&slabs[s - 1u] mGpu:mGpu];
            }

            if (hasNext) {
                [self encodeDequantSlab:enc slab:&slabs[s + 1u] kSub:kSub nSlab:nSlab slot:prevSlot ane:ane];
            }

            [enc endEncoding];
            [gpuCb commit];
        }

        // 2. Fire Direct ANE on persistent thread for slot `slot`!
        if (ane) {
            ane_runner_launch(ane->kern, slot);
        }

        // 3. Simultaneously fire Dual-AMX K-Chunked FP16->FP32 via persistent 8-worker pool!
        if (mAmx > 0u) {
            double ta0 = h3_now_sec();
            __fp16 *cBasePtr = (__fp16 *)cur->outC.contents;
            h3_amx_gemm_f16_kchunk(xAmxPtr,
                                   (const __fp16 *)_bufSlabAmx[slot].contents,
                                   cBasePtr + (size_t)(mGpu + mAne) * cur->ldC + cur->colOut,
                                   mAmx, nSlab, kSub, cur->ldC, (int)cur->accumulate, 8);
            if (prof) prof->ms_lin_amx += (h3_now_sec() - ta0) * 1e3;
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
                    if (prof) prof->ms_lin_gpu += (gpuCb.GPUEndTime - gpuCb.GPUStartTime) * 1e3;
                    gpuCb = nil;
                }
                struct GemmDimsHost gd = { mAne, nSlab, kSub, cur->ldC, cur->accumulate };
                id<MTLCommandBuffer> fb = [_queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [fb computeCommandEncoder];
                [enc setComputePipelineState:_psoGemm64];
                [enc setBuffer:bufXRow           offset:(size_t)mGpu * kSub * 2u atIndex:0];
                [enc setBuffer:_bufSlabGpu[slot] offset:0                        atIndex:1];
                [enc setBuffer:cur->outC         offset:((size_t)mGpu * cur->ldC + cur->colOut) * 2u atIndex:2];
                [enc setBytes:&gd length:sizeof(gd) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(nSlab / 64u, mAne / 64u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding]; [fb commit]; [fb waitUntilCompleted];
            }
        }
        if (gpuCb) {
            [gpuCb waitUntilCompleted];
            if (prof) prof->ms_lin_gpu += (gpuCb.GPUEndTime - gpuCb.GPUStartTime) * 1e3;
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
    const uint32_t attnSeq = (validSeqLen > 0u && validSeqLen <= seqLen) ? validSeqLen : seqLen;

    uint32_t mGpu = 0, mAne = 0, mAmx = 0;
    [self computeSplits:seqLen mGpu:&mGpu mAne:&mAne mAmx:&mAmx];
    const uint32_t mRowEnd = mGpu + mAne; // GPU + ANE both read row-major!
    prof.lin_m_gpu = mGpu; prof.lin_m_ane = mAne; prof.lin_m_amx = mAmx;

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
    H3AneSlot *ane5376 = [self resolveAneSlot:mAne kSub:H3_HIDDEN_SIZE nSlab:1792u];
    H3AneSlot *ane7168 = [self resolveAneSlot:mAne kSub:H3_ATTN_INNER_DIM nSlab:outNSlab];
    H3AneSlot *ane3584 = [self resolveAneSlot:mAne kSub:3584u nSlab:1792u];

    // Pre-build 12 continuous QKV slab descriptors (4 Q + 4 K + 4 V!)
    H3SlabDesc qkvSlabs[12];
    for (uint32_t s = 0; s < 4u; ++s) {
        qkvSlabs[0u + s] = (H3SlabDesc){ &w->to_q, _bufQ, 0u, s * 1792u, s * 1792u, H3_ATTN_INNER_DIM, 0u };
        qkvSlabs[4u + s] = (H3SlabDesc){ &w->to_k, _bufK, 0u, s * 1792u, s * 1792u, H3_ATTN_INNER_DIM, 0u };
        qkvSlabs[8u + s] = (H3SlabDesc){ &w->to_v, _bufV, 0u, s * 1792u, s * 1792u, H3_ATTN_INNER_DIM, 0u };
    }

    // Step 1: Fused RMSNorm1 + AdaLN1 + Hadamard + ANE Dual-X Pack + Slab 0 Tri-Dequant in ONE CB!
    double t0 = h3_now_sec();
    {
        struct DualNormParamsHost np = { seqLen, H3_HIDDEN_SIZE, mRowEnd, H3_NORM_EPS, applyHadamard ? 1u : 0u, 1.0f };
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

        [self encodePackAneXDual:enc ane:ane5376 xRow:_bufNormRow mGpu:mGpu kSub:H3_HIDDEN_SIZE];
        [self encodeDequantSlab:enc slab:&qkvSlabs[0] kSub:H3_HIDDEN_SIZE nSlab:1792u slot:0 ane:ane5376];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    prof.ms_norm1 = (h3_now_sec() - t0) * 1e3;

    // Step 2: Continuous 12-Slab Tri-Silicon Q, K, V Projection Stream!
    t0 = h3_now_sec();
    const __fp16 *normAmxPtr = (const __fp16 *)_bufNormAmx.contents;
    int qkvLastSlot = 0;
    BOOL qkvPendingUnpack = [self runTriSlabBatch:qkvSlabs count:12u xRow:_bufNormRow xAmx:normAmxPtr
                                                M:seqLen mGpu:mGpu mAne:mAne kSub:H3_HIDDEN_SIZE nSlab:1792u
                                         packAneX:NO alreadyPrimed:YES deferLastUnpack:!_debugCheckStages
                                      outLastSlot:&qkvLastSlot prof:&prof];
    prof.ms_qkv = (h3_now_sec() - t0) * 1e3;
    if (_debugCheckStages) {
        check_f16_stage("to_q", (const __fp16 *)_bufQ.contents, attnSeq, H3_ATTN_INNER_DIM, mGpu, mAne);
        check_f16_stage("to_k", (const __fp16 *)_bufK.contents, attnSeq, H3_ATTN_INNER_DIM, mGpu, mAne);
        check_f16_stage("to_v", (const __fp16 *)_bufV.contents, attnSeq, H3_ATTN_INNER_DIM, mGpu, mAne);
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
            [self encodeUnpackAneY:enc ane:ane5376 slot:qkvLastSlot slab:&qkvSlabs[11] mGpu:mGpu];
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
        [enc dispatchThreadgroups:MTLSizeMake(H3_NUM_HEADS, attnSeq, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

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
        const float invSqrtD = 1.0f / sqrtf((float)H3_HEAD_DIM);
        // Exact power-of-two downscale 2^-6 (1/64) keeps K=7168 to_out 100% overflow-free in FP16
        // on deep real MiniMax-H3 blocks (up to 4.19M!), unscaled cleanly by *64 into FP32 bufH!
        const float attnOutScale = 1.0f / 64.0f;
        const float promptBiasLog2e = _promptLogitGain * 1.4426950408889634f;
        const H3AmxPromptGain pg = { _promptKeyStart, _promptKeyEnd, _promptQueryEnd, promptBiasLog2e };
        const H3AmxPromptGain *pgPtr = (promptBiasLog2e != 0.0f && _promptKeyStart < _promptKeyEnd) ? &pg : NULL;

        if (sparseTopK == 0u) {
            const BOOL useAneAttn = (_aneAttn != NULL && _enableAneAttn && attnSeq >= 4096u && attnSeq <= _maxSeqLen);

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
                    [enc dispatchThreadgroups:MTLSizeMake(hGpu, (attnSeq + 31u) / 32u, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:_psoAttnDense];
                    [enc setBuffer:_bufQhm offset:0 atIndex:0];
                    [enc setBuffer:_bufKhm offset:0 atIndex:1];
                    [enc setBuffer:_bufVhm offset:0 atIndex:2];
                    [enc setBuffer:_bufQ   offset:0 atIndex:3];
                    [enc setBytes:&fp length:sizeof(fp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(hGpu, (attnSeq + 15u) / 16u, 1)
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
            const BOOL useAneSparse = (canAneSparse && _aneAttnSparse != NULL && needKeff <= _aneAttnSparseKeff);

            uint32_t hAne = useAneSparse ? _attnAneHeadsSparse : 0u;
            uint32_t hGpu = (attnSeq >= 1024u) ? (useAneSparse ? _attnGpuHeadsSparse : 28u) : ((attnSeq >= 128u) ? 28u : H3_NUM_HEADS);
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
            const BOOL doGpuPinnedTail = (hAne > 0u && pinStartTok > 0u && pinStartTok < attnSeq);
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
                        [enc dispatchThreadgroups:MTLSizeMake(hGpu, (attnSeq + 31u) / 32u, 1)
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
                        [enc dispatchThreadgroups:MTLSizeMake(hGpu, (attnSeq + 15u) / 16u, 1)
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
                    [enc dispatchThreadgroups:MTLSizeMake(hAne, (attnSeq - pinStartTok + 15u) / 16u, 1)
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
    prof.ms_attn = (h3_now_sec() - t0) * 1e3;
    if (_debugCheckStages) {
        check_f16_stage("attn_out", (const __fp16 *)_bufQ.contents, attnSeq, H3_ATTN_INNER_DIM, mGpu, mAne);
    }

    // Step 6: Fused AMX-Pack + ANE7168 Dual-X Pack + Slab-0 Prime -> Continuous to_out!
    t0 = h3_now_sec();
    H3SlabDesc outSlabs[6];
    for (uint32_t s = 0; s < outNumSlabs; ++s) {
        outSlabs[s] = (H3SlabDesc){ &w->to_out, _bufV, 0u, s * outNSlab, s * outNSlab, H3_HIDDEN_SIZE, 0u };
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
        [self encodeDequantSlab:enc slab:&outSlabs[0] kSub:H3_ATTN_INNER_DIM nSlab:outNSlab slot:0 ane:ane7168];
        [enc endEncoding];
        [pcb commit];
        [pcb waitUntilCompleted];
    }
    int outLastSlot = 0;
    BOOL outPendingUnpack = [self runTriSlabBatch:outSlabs count:outNumSlabs xRow:_bufQ xAmx:(const __fp16 *)_bufK.contents
                                                M:seqLen mGpu:mGpu mAne:mAne kSub:H3_ATTN_INNER_DIM nSlab:outNSlab
                                         packAneX:NO alreadyPrimed:YES deferLastUnpack:!_debugCheckStages
                                      outLastSlot:&outLastSlot prof:&prof];
    prof.ms_out_proj = (h3_now_sec() - t0) * 1e3;
    if (_debugCheckStages) {
        check_f16_stage("to_out", (const __fp16 *)_bufV.contents, attnSeq, H3_HIDDEN_SIZE, mGpu, mAne);
    }

    // Step 7: Deferred Final to_out Unpack + Gated-Residual1 (*64) + RMSNorm2 + AdaLN2 + Hadamard
    //         + ANE5376 Dual-X Pack + FFN Gate Slab-0 Prime ALL IN ONE COMMAND BUFFER!
    const uint32_t FFN_SLAB = 3584u;
    const uint32_t numFfnSlabs = H3_FFN_DIM / FFN_SLAB; // 4 x 3584!
    H3SlabDesc firstGateSlab = { &w->ff_gate, _bufGateSlab, 0u, 0u, 0u, FFN_SLAB, 0u };

    t0 = h3_now_sec();
    {
        struct DualNormParamsHost np = { seqLen, H3_HIDDEN_SIZE, mRowEnd, H3_NORM_EPS, applyHadamard ? 1u : 0u, 64.0f };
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

        [self encodePackAneXDual:enc ane:ane5376 xRow:_bufNormRow mGpu:mGpu kSub:H3_HIDDEN_SIZE];
        [self encodeDequantSlab:enc slab:&firstGateSlab kSub:H3_HIDDEN_SIZE nSlab:1792u slot:0 ane:ane5376];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    prof.ms_norm2 = (h3_now_sec() - t0) * 1e3;
    if (_debugCheckStages) {
        check_f32_stage("res1_bufH", (const float *)bufH.contents, attnSeq, H3_HIDDEN_SIZE, mGpu, mAne);
        check_f16_stage("norm2_row", (const __fp16 *)_bufNormRow.contents, mRowEnd < attnSeq ? mRowEnd : attnSeq, H3_HIDDEN_SIZE, mGpu, mAne);
    }

    // Step 8: Fully-Pipelined 4x3584 Column-Slab SwiGLU Reduction on Tri-Silicon!
    t0 = h3_now_sec();
    {
        for (uint32_t s = 0; s < numFfnSlabs; ++s) {
            const uint32_t colFfn = s * FFN_SLAB;

            // 4 continuous 1792-wide slabs: gate[0..1791], gate[1792..3583], up[0..1791], up[1792..3583]
            H3SlabDesc guSlabs[4] = {
                { &w->ff_gate, _bufGateSlab, 0u, colFfn + 0u,     0u,     FFN_SLAB, 0u },
                { &w->ff_gate, _bufGateSlab, 0u, colFfn + 1792u,  1792u,  FFN_SLAB, 0u },
                { &w->ff_up,   _bufUpSlab,   0u, colFfn + 0u,     0u,     FFN_SLAB, 0u },
                { &w->ff_up,   _bufUpSlab,   0u, colFfn + 1792u,  1792u,  FFN_SLAB, 0u },
            };
            H3SlabDesc downSlabs[3] = {
                { &w->ff_down, _bufV, colFfn, 0u * 1792u, 0u * 1792u, H3_HIDDEN_SIZE, 0u },
                { &w->ff_down, _bufV, colFfn, 1u * 1792u, 1u * 1792u, H3_HIDDEN_SIZE, 0u },
                { &w->ff_down, _bufV, colFfn, 2u * 1792u, 2u * 1792u, H3_HIDDEN_SIZE, 0u },
            };

            // 1. Continuous 4-slab (ff_gate_s, ff_up_s): already primed from Norm2 or prev GatedAdd!
            int guLastSlot = 0;
            BOOL guPendingUnpack = [self runTriSlabBatch:guSlabs count:4u xRow:_bufNormRow xAmx:normAmxPtr
                                                       M:seqLen mGpu:mGpu mAne:mAne kSub:H3_HIDDEN_SIZE nSlab:1792u
                                                packAneX:NO alreadyPrimed:YES deferLastUnpack:!_debugCheckStages
                                             outLastSlot:&guLastSlot prof:&prof];

            if (_debugCheckStages) {
                char tag[32];
                snprintf(tag, sizeof(tag), "ff_gate_s%u", s);
                check_f16_stage(tag, (const __fp16 *)_bufGateSlab.contents, attnSeq, FFN_SLAB, mGpu, mAne);
                snprintf(tag, sizeof(tag), "ff_up_s%u", s);
                check_f16_stage(tag, (const __fp16 *)_bufUpSlab.contents, attnSeq, FFN_SLAB, mGpu, mAne);
            }

            // 2. Single Fused Bridge CB: Unpack(up_s[1]) -> BFP SwiGLU(3584) -> PackXDual(ane3584) -> Prime(down_s[0])!
            {
                struct SwiGluChunkParamsHost sp = { seqLen, FFN_SLAB, mRowEnd, 1.0f };
                id<MTLCommandBuffer> cb = [_queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                if (guPendingUnpack) {
                    [self encodeUnpackAneY:enc ane:ane5376 slot:guLastSlot slab:&guSlabs[3] mGpu:mGpu];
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
                [self encodeDequantSlab:enc slab:&downSlabs[0] kSub:FFN_SLAB nSlab:1792u slot:0 ane:ane3584];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }

            // 3. Continuous 3-slab ff_down_s (K=3584, N=5376 -> 3x1792, already primed!)
            int downLastSlot = 0;
            BOOL downPendingUnpack = [self runTriSlabBatch:downSlabs count:3u xRow:_bufActRowSlab
                                                      xAmx:(const __fp16 *)_bufActAmxSlab.contents
                                                         M:seqLen mGpu:mGpu mAne:mAne kSub:FFN_SLAB nSlab:1792u
                                                  packAneX:NO alreadyPrimed:YES deferLastUnpack:!_debugCheckStages
                                               outLastSlot:&downLastSlot prof:&prof];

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
                    H3SlabDesc nextGate = { &w->ff_gate, _bufGateSlab, 0u, (s + 1u) * FFN_SLAB, 0u, FFN_SLAB, 0u };
                    [self encodeDequantSlab:enc slab:&nextGate kSub:H3_HIDDEN_SIZE nSlab:1792u slot:0 ane:ane5376];
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
        }
    }
    prof.ms_ffn_swiglu = (h3_now_sec() - t0) * 1e3;
    prof.ms_total      = (h3_now_sec() - t_start) * 1e3;

    // Online dynamic auto-balancing of GPU vs Dual-AMX linear token split!
    if (seqLen >= 2048u && mGpu >= 64u && mAmx >= 64u && prof.ms_lin_gpu > 5.0 && prof.ms_lin_amx > 5.0) {
        double gpuPerTok = prof.ms_lin_gpu / (double)mGpu;
        double amxPerTok = prof.ms_lin_amx / (double)mAmx;
        double idealFrac = amxPerTok / (gpuPerTok + amxPerTok);
        float nextFrac = 0.65f * _linGpuFrac + 0.35f * (float)idealFrac;
        if (nextFrac < 0.28f) nextFrac = 0.28f;
        if (nextFrac > 0.68f) nextFrac = 0.68f;
        _linGpuFrac = nextFrac;
    }

    return prof;
}

@end
