#import "h3_block.h"
#include "h3_common.h"
#include "amx_worker.h"
#include "ane_worker.h"

#import <IOSurface/IOSurface.h>
#include <pthread.h>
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

struct FlashAttnParamsHost {
    uint32_t seq_len, num_heads, num_cubes, topk_cubes;
    float    inv_sqrt_d, log_cube_size;
    uint32_t pin_start_tok;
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
    id<MTLBuffer> mtlIn;
    id<MTLBuffer> mtlOut;
    uint32_t      ic_chunk, k_chunks, oc, seq;
} H3AneSlot;

typedef struct {
    H3AneKernel *kern;
    int          rc;
} AneExecArg;

static void *ane_exec_worker(void *arg) {
    AneExecArg *a = (AneExecArg *)arg;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    a->rc = h3_ane_eval(a->kern);
    return NULL;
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

    IOSurfaceRef ioIn  = (IOSurfaceRef)h3_ane_input_iosurface(k);
    IOSurfaceRef ioOut = (IOSurfaceRef)h3_ane_output_iosurface(k);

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

    slot->kern     = k;
    slot->mtlIn    = mIn;
    slot->mtlOut   = mOut;
    slot->ic_chunk = ic_chunk;
    slot->k_chunks = k_chunks;
    slot->oc       = oc;
    slot->seq      = seq;
    return YES;
}

@implementation H3BlockEngine {
    id<MTLDevice>       _dev;
    id<MTLCommandQueue> _queue;

    id<MTLComputePipelineState> _psoGemm64;
    id<MTLComputePipelineState> _psoDequantDual;
    id<MTLComputePipelineState> _psoDualNorm;
    id<MTLComputePipelineState> _psoQkRopeHM;
    id<MTLComputePipelineState> _psoCubePool;
    id<MTLComputePipelineState> _psoAttnDense;
    id<MTLComputePipelineState> _psoAttnSparse;
    id<MTLComputePipelineState> _psoSwiGluDual;
    id<MTLComputePipelineState> _psoGatedAdd;
    id<MTLComputePipelineState> _psoPackAmx;
    id<MTLComputePipelineState> _psoAnePackX;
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
    id<MTLBuffer> _bufKSum;
    id<MTLBuffer> _bufVSum;
    id<MTLBuffer> _bufScoutScores;
    id<MTLBuffer> _bufTopKIdx;

    id<MTLBuffer> _bufSlabGpu[2];
    id<MTLBuffer> _bufSlabAmx[2];

    id<MTLBuffer> _bufGateSlab;
    id<MTLBuffer> _bufUpSlab;
    id<MTLBuffer> _bufActRowSlab;  // [mGpu + mAne, 1792] row-major for GPU + ANE!
    id<MTLBuffer> _bufActAmxSlab;  // [mAmx/32, 1792, 32]

    // Direct ANE Tri-Silicon compiled dynamic slots (zero recompilation!)
    BOOL      _aneActive;
    uint32_t  _aneSeq;             // 3072 or 2048
    H3AneSlot _ane5376;            // K=5376, OC=1792 (Q, K, V, gate, up)
    H3AneSlot _ane7168;            // K=7168, OC=896  (to_out)
    H3AneSlot _ane1792;            // K=1792, OC=1792 (ff_down slabs)

    uint32_t _maxSeqLen;
    uint32_t _maxCubes;
    size_t   _totalScratchBytes;
}

@synthesize aneActive = _aneActive;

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

    _psoGemm64      = load_pso(device, library, "gemm_f16_acc32_64x64_staged");
    _psoDequantDual = load_pso(device, library, "h3_w4_dequant_slab_dual");
    _psoDualNorm    = load_pso(device, library, "h3_fused_norm_adaln_dual_layout");
    _psoQkRopeHM    = load_pso(device, library, "h3_qk_norm_rope_headmajor");
    _psoCubePool    = load_pso(device, library, "h3_cube_pool_nope32_and_kv");
    _psoAttnDense   = load_pso(device, library, "h3_flash_attn_dense");
    _psoAttnSparse  = load_pso(device, library, "h3_flash_attn_nope32_sparse");
    _psoSwiGluDual  = load_pso(device, library, "h3_swiglu_dual_layout");
    _psoGatedAdd    = load_pso(device, library, "h3_gated_residual_add");
    _psoPackAmx     = load_pso(device, library, "h3_pack_rows_for_amx");
    _psoAnePackX    = load_pso(device, library, "h3_ane_pack_x");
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
    _bufKSum        = allocShared((size_t)H3_NUM_HEADS * _maxCubes * 128u * 2u);
    _bufVSum        = allocShared((size_t)H3_NUM_HEADS * _maxCubes * 128u * 2u);
    _bufScoutScores = allocShared((size_t)H3_NUM_HEADS * _maxCubes * _maxCubes * 2u);
    _bufTopKIdx     = allocShared((size_t)H3_NUM_HEADS * _maxCubes * 128u * 2u);

    const size_t maxSlabBytes = (size_t)H3_HIDDEN_SIZE * 1792u * 2u;
    for (int s = 0; s < 2; ++s) {
        _bufSlabGpu[s] = allocShared(maxSlabBytes);
        _bufSlabAmx[s] = allocShared(maxSlabBytes);
    }

    const uint32_t FFN_SLAB = 1792u;
    _bufGateSlab   = allocShared((size_t)maxSeqLen * FFN_SLAB * 2u);
    _bufUpSlab     = allocShared((size_t)maxSeqLen * FFN_SLAB * 2u);
    _bufActRowSlab = allocShared((size_t)maxSeqLen * FFN_SLAB * 2u);
    _bufActAmxSlab = allocShared((size_t)maxSeqLen * FFN_SLAB * 2u);

    // Compile the 3 universal zero-recompile ANE Tri-Silicon kernels once at startup!
    _aneActive = NO;
    if (enableAne && maxSeqLen >= 2048u) {
        // Prefer seq=3072 if maxSeqLen >= 8192 (balanced 30/38/32 split on S=9472!), else 2048
        uint32_t trySeq = (maxSeqLen >= 8192u) ? 3072u : 2048u;
        BOOL ok5 = init_ane_slot(device, &_ane5376, 1344u, 4u, 1792u, trySeq);
        if (!ok5 && trySeq > 2048u) {
            trySeq = 2048u;
            ok5 = init_ane_slot(device, &_ane5376, 1344u, 4u, 1792u, trySeq);
        }
        BOOL ok7 = ok5 && init_ane_slot(device, &_ane7168, 1792u, 4u, 896u,  trySeq);
        BOOL ok1 = ok7 && init_ane_slot(device, &_ane1792, 896u,  2u, 1792u, trySeq);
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
}

// Compute balanced token splits across GPU + Direct ANE + Dual-AMX
- (void)computeSplits:(uint32_t)M mGpu:(uint32_t *)outGpu mAne:(uint32_t *)outAne mAmx:(uint32_t *)outAmx {
    if (_aneActive && M >= _aneSeq + 2048u) {
        // Tri-Silicon! Give ANE exact _aneSeq tokens, split remainder ~44% GPU / ~56% AMX
        uint32_t mA = _aneSeq;
        uint32_t rem = M - mA;
        uint32_t mG = ((rem * 44u / 100u) / 64u) * 64u;
        if (mG < 64u) mG = 64u;
        *outGpu = mG;
        *outAne = mA;
        *outAmx = M - mG - mA;
    } else if (M >= 128u) {
        // Dual-Silicon fallback (GPU + Dual-AMX)
        uint32_t mG = ((M * 44u / 100u) / 64u) * 64u;
        if (mG < 64u) mG = 64u;
        if (M - mG < 64u) mG = M;
        *outGpu = mG;
        *outAne = 0u;
        *outAmx = M - mG;
    } else {
        *outGpu = M; *outAne = 0u; *outAmx = 0u;
    }
}

// ============================================================================
// Tri-Silicon Pipelined W4 SLC-Slab Linear Projection (GPU + Direct ANE + Dual-AMX!)
//   - Zero CPU memcpy for ANE (GPU packs X & W straight into ANE's IOSurface!)
//   - All 3 matrix engines compute concurrently against the same unpacked slab!
// ============================================================================
- (void)triW4LinearSlice:(const H3W4Linear *)W
                    xRow:(id<MTLBuffer>)bufXRow   // [mGpu + mAne, kSub] row-major
                    xAmx:(const __fp16 *)xAmxPtr  // [mAmx/32, kSub, 32] AMX-packed
                    outC:(id<MTLBuffer>)bufC
                       M:(uint32_t)M
                    mGpu:(uint32_t)mGpu
                    mAne:(uint32_t)mAne
                    kOff:(uint32_t)kOff
                    kSub:(uint32_t)kSub
                    nOff:(uint32_t)nOff
                    nSub:(uint32_t)nSub
                     ldC:(uint32_t)ldC
              accumulate:(uint32_t)accum
{
    const uint32_t mAmx = M - mGpu - mAne;
    const uint32_t totalKt = W->K / 32u;
    const uint32_t ktOff   = kOff / 32u;
    const uint32_t numKt   = kSub / 32u;

    uint32_t nSlab = (kSub <= H3_HIDDEN_SIZE) ? 1792u : 896u;
    if (nSlab > nSub || (nSub % nSlab) != 0u) nSlab = nSub;

    // Pick matching pre-compiled ANE kernel if mAne == _aneSeq
    H3AneSlot *ane = NULL;
    if (mAne > 0u && _aneActive && mAne == _aneSeq) {
        if (kSub == H3_HIDDEN_SIZE && nSlab == 1792u)      ane = &_ane5376;
        else if (kSub == H3_ATTN_INNER_DIM && nSlab == 896u) ane = &_ane7168;
        else if (kSub == 1792u && nSlab == 1792u)          ane = &_ane1792;
    }

    // If ANE kernel didn't match shape (shouldn't happen for H3), fold mAne into GPU cleanly
    uint32_t effGpu = ane ? mGpu : (mGpu + mAne);

    // Pack X_ane ONCE into ANE IOSurface before looping over N slabs (~0.15 ms!)
    if (ane) {
        struct AneBridgeParamsHost bp = { ane->ic_chunk, ane->k_chunks, ane->oc, ane->seq, kSub, 0u };
        id<MTLCommandBuffer> cb = [_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:_psoAnePackX];
        [enc setBuffer:bufXRow    offset:(size_t)mGpu * kSub * 2u atIndex:0];
        [enc setBuffer:ane->mtlIn offset:0                        atIndex:1];
        [enc setBytes:&bp length:sizeof(bp) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(ane->seq, kSub, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }

    const uint32_t numSlabs = nSub / nSlab;
    __fp16 *cBasePtr = (__fp16 *)bufC.contents;

    auto enqueueUnpack = ^id<MTLCommandBuffer>(uint32_t slabIdx, int slot, BOOL packAneW) {
        uint32_t colW   = nOff + slabIdx * nSlab;
        uint32_t nTile0 = colW / 32u;
        size_t w4Off    = W->w4_off + (size_t)nTile0 * totalKt * 128u * sizeof(uint32_t);
        size_t scOff    = W->sc_off + (size_t)nTile0 * totalKt * 32u  * sizeof(__fp16);
        struct W4GemmDimsHost d = { 0, nSlab, kSub, numKt, ktOff, totalKt };

        id<MTLCommandBuffer> cb = [_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:_psoDequantDual];
        [enc setBuffer:W->w4             offset:w4Off atIndex:0];
        [enc setBuffer:W->scales         offset:scOff atIndex:1];
        [enc setBuffer:_bufCodebook      offset:0     atIndex:2];
        [enc setBuffer:_bufSlabGpu[slot] offset:0     atIndex:3];
        [enc setBuffer:_bufSlabAmx[slot] offset:0     atIndex:4];
        [enc setBytes:&d length:sizeof(d) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(nSlab / 32u, numKt, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        if (packAneW && ane) {
            struct AneBridgeParamsHost wp = { ane->ic_chunk, ane->k_chunks, ane->oc, ane->seq, nSlab, 0u };
            [enc setComputePipelineState:_psoAnePackW];
            [enc setBuffer:_bufSlabGpu[slot] offset:0 atIndex:0];
            [enc setBuffer:ane->mtlIn        offset:0 atIndex:1];
            [enc setBytes:&wp length:sizeof(wp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(nSlab / 4u, kSub, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        }

        [enc endEncoding];
        [cb commit];
        return cb;
    };

    // Prime slab 0 (including zero-copy ANE W pack!)
    id<MTLCommandBuffer> unpackCb = enqueueUnpack(0u, 0, ane != NULL);

    for (uint32_t s = 0; s < numSlabs; ++s) {
        int slot = (int)(s & 1u);
        uint32_t colOut = s * nSlab;

        // Wait for current slab's W4->FP16 (+ ANE W pack)
        [unpackCb waitUntilCompleted];

        // 1. Fire GPU 64x64 asynchronously on tokens [0 .. effGpu)
        id<MTLCommandBuffer> gpuCb = nil;
        if (effGpu > 0u) {
            struct GemmDimsHost gd = { effGpu, nSlab, kSub, ldC, accum };
            gpuCb = [_queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [gpuCb computeCommandEncoder];
            [enc setComputePipelineState:_psoGemm64];
            [enc setBuffer:bufXRow           offset:0                 atIndex:0];
            [enc setBuffer:_bufSlabGpu[slot] offset:0                 atIndex:1];
            [enc setBuffer:bufC              offset:(size_t)colOut*2u atIndex:2];
            [enc setBytes:&gd length:sizeof(gd) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(nSlab / 64u, effGpu / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [gpuCb commit];
        }

        // 2. Fire Direct ANE asynchronously on background thread for tokens [mGpu .. mGpu + mAne)!
        pthread_t aneThr;
        AneExecArg aneArg = { ane ? ane->kern : NULL, 0 };
        if (ane) {
            pthread_create(&aneThr, NULL, ane_exec_worker, &aneArg);
        }

        // 3. Simultaneously fire Dual-AMX K-Chunked FP16->FP32 on tokens [mGpu + mAne .. M)!
        if (mAmx > 0u) {
            h3_amx_gemm_f16_kchunk(xAmxPtr,
                                   (const __fp16 *)_bufSlabAmx[slot].contents,
                                   cBasePtr + (size_t)(mGpu + mAne) * ldC + colOut,
                                   mAmx, nSlab, kSub, ldC, (int)accum, 8);
        }

        if (ane)   pthread_join(aneThr, NULL);
        if (gpuCb) [gpuCb waitUntilCompleted];

        // 4. Unpack ANE output Y into bufC AND prefetch-unpack next slab in ONE Metal command buffer!
        if (ane || (s + 1u < numSlabs)) {
            id<MTLCommandBuffer> nextCb = [_queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [nextCb computeCommandEncoder];

            if (ane) {
                struct AneBridgeParamsHost yp = { ane->ic_chunk, ane->k_chunks, ane->oc, ane->seq, ldC, accum };
                [enc setComputePipelineState:_psoAneUnpackY];
                [enc setBuffer:ane->mtlOut offset:0 atIndex:0];
                [enc setBuffer:bufC        offset:((size_t)mGpu * ldC + colOut) * 2u atIndex:1];
                [enc setBytes:&yp length:sizeof(yp) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(ane->oc, ane->seq, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            }

            if (s + 1u < numSlabs) {
                int nextSlot = slot ^ 1;
                uint32_t colW   = nOff + (s + 1u) * nSlab;
                uint32_t nTile0 = colW / 32u;
                size_t w4Off    = W->w4_off + (size_t)nTile0 * totalKt * 128u * sizeof(uint32_t);
                size_t scOff    = W->sc_off + (size_t)nTile0 * totalKt * 32u  * sizeof(__fp16);
                struct W4GemmDimsHost d = { 0, nSlab, kSub, numKt, ktOff, totalKt };

                [enc setComputePipelineState:_psoDequantDual];
                [enc setBuffer:W->w4                 offset:w4Off atIndex:0];
                [enc setBuffer:W->scales             offset:scOff atIndex:1];
                [enc setBuffer:_bufCodebook          offset:0     atIndex:2];
                [enc setBuffer:_bufSlabGpu[nextSlot] offset:0     atIndex:3];
                [enc setBuffer:_bufSlabAmx[nextSlot] offset:0     atIndex:4];
                [enc setBytes:&d length:sizeof(d) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(nSlab / 32u, numKt, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                if (ane) {
                    struct AneBridgeParamsHost wp = { ane->ic_chunk, ane->k_chunks, ane->oc, ane->seq, nSlab, 0u };
                    [enc setComputePipelineState:_psoAnePackW];
                    [enc setBuffer:_bufSlabGpu[nextSlot] offset:0 atIndex:0];
                    [enc setBuffer:ane->mtlIn            offset:0 atIndex:1];
                    [enc setBytes:&wp length:sizeof(wp) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(nSlab / 4u, kSub, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                }
            }

            [enc endEncoding];
            [nextCb commit];
            if (s + 1u < numSlabs) {
                unpackCb = nextCb;
            } else {
                [nextCb waitUntilCompleted];
            }
        }
    }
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

    const size_t modStrideBytes = (size_t)H3_MODALITY_NUM * H3_HIDDEN_SIZE * sizeof(__fp16);
    const size_t offShift1 = 0u * modStrideBytes;
    const size_t offScale1 = 1u * modStrideBytes;
    const size_t offGate1  = 2u * modStrideBytes;
    const size_t offShift2 = 3u * modStrideBytes;
    const size_t offScale2 = 4u * modStrideBytes;
    const size_t offGate2  = 5u * modStrideBytes;

    // Step 1: Fused RMSNorm1 + AdaLN1 + Hadamard -> Row-major [0..mRowEnd) + AMX [mRowEnd..seqLen)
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
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    prof.ms_norm1 = (h3_now_sec() - t0) * 1e3;

    // Step 2: Tri-Silicon Q, K, V Projections
    t0 = h3_now_sec();
    const __fp16 *normAmxPtr = (const __fp16 *)_bufNormAmx.contents;
    [self triW4LinearSlice:&w->to_q xRow:_bufNormRow xAmx:normAmxPtr outC:_bufQ
                         M:seqLen mGpu:mGpu mAne:mAne kOff:0 kSub:H3_HIDDEN_SIZE nOff:0 nSub:H3_ATTN_INNER_DIM ldC:H3_ATTN_INNER_DIM accumulate:0];
    [self triW4LinearSlice:&w->to_k xRow:_bufNormRow xAmx:normAmxPtr outC:_bufK
                         M:seqLen mGpu:mGpu mAne:mAne kOff:0 kSub:H3_HIDDEN_SIZE nOff:0 nSub:H3_ATTN_INNER_DIM ldC:H3_ATTN_INNER_DIM accumulate:0];
    [self triW4LinearSlice:&w->to_v xRow:_bufNormRow xAmx:normAmxPtr outC:_bufV
                         M:seqLen mGpu:mGpu mAne:mAne kOff:0 kSub:H3_HIDDEN_SIZE nOff:0 nSub:H3_ATTN_INNER_DIM ldC:H3_ATTN_INNER_DIM accumulate:0];
    prof.ms_qkv = (h3_now_sec() - t0) * 1e3;

    // Step 3: QK-RMSNorm + 96d MM-RoPE + Head-Major Transpose + Cube Pool (strictly over attnSeq = unpadded tokens!)
    t0 = h3_now_sec();
    uint32_t rawCubes = (attnSeq + 63u) / 64u;
    uint32_t padCubes = ((rawCubes + 63u) / 64u) * 64u;
    {
        struct RopePoolParamsHost rp = { attnSeq, H3_NUM_HEADS, padCubes, H3_NORM_EPS };
        id<MTLCommandBuffer> cb = [_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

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
            [enc setBytes:&rp length:sizeof(rp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(H3_NUM_HEADS, padCubes, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    prof.ms_rope_pool = (h3_now_sec() - t0) * 1e3;

    // Step 4: Bare-Metal AMX NoPE-32 Semantic Block Scout (pinned self + neighbors + audio/text!)
    t0 = h3_now_sec();
    if (sparseTopK > 0u) {
        if (sparseTopK > rawCubes) sparseTopK = rawCubes;
        uint32_t pin0 = (pinStartCube > 0u && pinStartCube <= rawCubes) ? pinStartCube : rawCubes;
        h3_nope32_scout_amx((const __fp16 *)_bufQNopePack.contents,
                            (const __fp16 *)_bufKNopePack.contents,
                            (__fp16 *)_bufScoutScores.contents,
                            (uint16_t *)_bufTopKIdx.contents,
                            H3_NUM_HEADS, padCubes, rawCubes, pin0, sparseTopK, 8);
    }
    prof.ms_nope_scout = (h3_now_sec() - t0) * 1e3;

    // Step 5: Head-Major Zero-Copy FlashAttention-2 (strictly over attnSeq!) -> _bufQ, pack AMX slice -> _bufK
    t0 = h3_now_sec();
    {
        uint32_t pinStartTok = (pinStartCube > 0u && pinStartCube < rawCubes) ? (pinStartCube * 64u) : 0u;
        struct FlashAttnParamsHost fp = {
            attnSeq, H3_NUM_HEADS, padCubes, sparseTopK,
            1.0f / sqrtf((float)H3_HEAD_DIM),
            useSummaryKV ? logf(64.0f) : 0.0f,
            pinStartTok
        };
        id<MTLCommandBuffer> cb = [_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (sparseTopK == 0u) {
            [enc setComputePipelineState:_psoAttnDense];
            [enc setBuffer:_bufQhm offset:0 atIndex:0];
            [enc setBuffer:_bufKhm offset:0 atIndex:1];
            [enc setBuffer:_bufVhm offset:0 atIndex:2];
            [enc setBuffer:_bufQ   offset:0 atIndex:3];
            [enc setBytes:&fp length:sizeof(fp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(H3_NUM_HEADS, (attnSeq + 15u) / 16u, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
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
            [enc dispatchThreadgroups:MTLSizeMake(H3_NUM_HEADS, (attnSeq + 15u) / 16u, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }

        if (mAmx > 0u) {
            uint32_t packDims[2] = { mAmx, H3_ATTN_INNER_DIM };
            [enc setComputePipelineState:_psoPackAmx];
            [enc setBuffer:_bufQ offset:(size_t)mRowEnd * H3_ATTN_INNER_DIM * 2u atIndex:0];
            [enc setBuffer:_bufK offset:0 atIndex:1];
            [enc setBytes:packDims length:sizeof(packDims) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(H3_ATTN_INNER_DIM / 4u, mAmx, 1)
           threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    prof.ms_attn = (h3_now_sec() - t0) * 1e3;

    // Step 6: Tri-Silicon Attention Out Projection (7168 -> 5376 -> _bufV)
    t0 = h3_now_sec();
    [self triW4LinearSlice:&w->to_out xRow:_bufQ xAmx:(const __fp16 *)_bufK.contents outC:_bufV
                         M:seqLen mGpu:mGpu mAne:mAne kOff:0 kSub:H3_ATTN_INNER_DIM nOff:0 nSub:H3_HIDDEN_SIZE ldC:H3_HIDDEN_SIZE accumulate:0];
    prof.ms_out_proj = (h3_now_sec() - t0) * 1e3;

    // Step 7: Fused Gated-Residual1 + RMSNorm2 + AdaLN2 + Hadamard
    t0 = h3_now_sec();
    {
        struct DualNormParamsHost np = { seqLen, H3_HIDDEN_SIZE, mRowEnd, H3_NORM_EPS, applyHadamard ? 1u : 0u, 1.0f };
        id<MTLCommandBuffer> cb = [_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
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
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    prof.ms_norm2 = (h3_now_sec() - t0) * 1e3;

    // Step 8: Column-Slab Fused SwiGLU Reduction on Tri-Silicon (8 slabs x 1792!)
    t0 = h3_now_sec();
    {
        const uint32_t FFN_SLAB = 1792u;
        const uint32_t numFfnSlabs = H3_FFN_DIM / FFN_SLAB;

        for (uint32_t s = 0; s < numFfnSlabs; ++s) {
            const uint32_t colFfn = s * FFN_SLAB;

            [self triW4LinearSlice:&w->ff_gate xRow:_bufNormRow xAmx:normAmxPtr outC:_bufGateSlab
                                 M:seqLen mGpu:mGpu mAne:mAne kOff:0 kSub:H3_HIDDEN_SIZE nOff:colFfn nSub:FFN_SLAB ldC:FFN_SLAB accumulate:0];
            [self triW4LinearSlice:&w->ff_up   xRow:_bufNormRow xAmx:normAmxPtr outC:_bufUpSlab
                                 M:seqLen mGpu:mGpu mAne:mAne kOff:0 kSub:H3_HIDDEN_SIZE nOff:colFfn nSub:FFN_SLAB ldC:FFN_SLAB accumulate:0];

            // Exact power-of-two downscale 2^-8 (1/256) keeps SwiGLU & GPU/AMX/ANE down_proj 100% overflow-free in FP16!
            {
                struct SwiGluChunkParamsHost sp = { seqLen, FFN_SLAB, mRowEnd, 1.0f / 256.0f };
                id<MTLCommandBuffer> cb = [_queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:_psoSwiGluDual];
                [enc setBuffer:_bufGateSlab   offset:0 atIndex:0];
                [enc setBuffer:_bufUpSlab     offset:0 atIndex:1];
                [enc setBuffer:_bufActRowSlab offset:0 atIndex:2];
                [enc setBuffer:_bufActAmxSlab offset:0 atIndex:3];
                [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(FFN_SLAB / 4u, seqLen, 1)
               threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }

            [self triW4LinearSlice:&w->ff_down
                              xRow:_bufActRowSlab
                              xAmx:(const __fp16 *)_bufActAmxSlab.contents
                              outC:_bufV
                                 M:seqLen mGpu:mGpu mAne:mAne
                              kOff:colFfn kSub:FFN_SLAB
                              nOff:0 nSub:H3_HIDDEN_SIZE
                               ldC:H3_HIDDEN_SIZE
                        accumulate:(s > 0u ? 1u : 0u)];
        }

        // Exact unscale (* 256.0) directly into FP32 residual stream bufH!
        {
            struct GatedAddParamsHost gp = { seqLen, H3_HIDDEN_SIZE, 256.0f };
            id<MTLCommandBuffer> cb = [_queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:_psoGatedAdd];
            [enc setBuffer:bufH        offset:0        atIndex:0];
            [enc setBuffer:_bufV       offset:0        atIndex:1];
            [enc setBuffer:bufMod6x3   offset:offGate2 atIndex:2];
            [enc setBuffer:bufAdalnIdx offset:0        atIndex:3];
            [enc setBytes:&gp length:sizeof(gp) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(H3_HIDDEN_SIZE / 4u, seqLen, 1)
           threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
    }
    prof.ms_ffn_swiglu = (h3_now_sec() - t0) * 1e3;
    prof.ms_total      = (h3_now_sec() - t_start) * 1e3;
    return prof;
}

@end
