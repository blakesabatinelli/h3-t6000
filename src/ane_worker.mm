#import "ane_worker.h"
#include "h3_common.h"

#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <objc/runtime.h>
#import <objc/message.h>
#include <dlfcn.h>
#include <arm_neon.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct H3AneKernel {
    id           model;       // _ANEInMemoryModel
    id           request[2 * H3_ANE_MAX_PASSES];  // Ping-pong _ANERequest slots (0 and 1; pair p = 2p, 2p+1)
    IOSurfaceRef ioIn[2 * H3_ANE_MAX_PASSES];
    IOSurfaceRef ioOut[2 * H3_ANE_MAX_PASSES];
    NSString    *tmpDir;
    uint32_t     ic_chunk;
    uint32_t     k_chunks;
    uint32_t     oc;
    uint32_t     seq;
    size_t       in_bytes;
    size_t       out_bytes;
    // Sparse attention metadata + reusable L1-friendly [D, real_cubes, 64] scratch
    uint32_t     sparse_bq;
    uint32_t     sparse_keff;
    uint32_t     sparse_batch;
    __fp16      *sparse_scratch;
    size_t       sparse_scratch_bytes;
};

static Class g_ANEDesc  = nil;
static Class g_ANEInMem = nil;
static Class g_ANEReq   = nil;
static Class g_ANEIO    = nil;
static int   g_ane_init = 0;

static void ane_ensure_loaded(void) {
    if (g_ane_init) return;
    dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW);
    g_ANEDesc  = NSClassFromString(@"_ANEInMemoryModelDescriptor");
    g_ANEInMem = NSClassFromString(@"_ANEInMemoryModel");
    g_ANEReq   = NSClassFromString(@"_ANERequest");
    g_ANEIO    = NSClassFromString(@"_ANEIOSurfaceObject");
    g_ane_init = 1;
}

static IOSurfaceRef create_1d_surface(size_t bytes) {
    // 64-byte aligned minimum for ANE DMA
    size_t aligned = (bytes + 63u) & ~63ULL;
    return IOSurfaceCreate((__bridge CFDictionaryRef)@{
        (id)kIOSurfaceWidth:           @(aligned),
        (id)kIOSurfaceHeight:          @1,
        (id)kIOSurfaceBytesPerElement: @1,
        (id)kIOSurfaceBytesPerRow:     @(aligned),
        (id)kIOSurfaceAllocSize:       @(aligned),
        (id)kIOSurfacePixelFormat:     @0
    });
}

// Generate weight-free ZERO-TRANSPOSE MIL program for dynamic K-chunked matmul:
//   Input:  [1, ic_chunk, 1, k_chunks * (seq + oc)] fp16 (act=[ic, seq], W=[ic, oc])
//   Output: [1, oc, 1, seq] fp16 = sum_{c=0..k_chunks-1} W_c^T @ X_c
//   Using native hardware `matmul(transpose_x=true, transpose_y=false, x=W, y=X)`
//   eliminates ALL 5 explicit transpose ops (+22.4% ANE TFLOPS: 5.11 -> 6.25 TF,
//   3.3x faster compile, 2.5x tighter parity err=3.02e-4) with identical IOSurface layout!
static NSString *build_dyn_matmul_mil(uint32_t ic, uint32_t k_chunks, uint32_t oc, uint32_t seq) {
    const uint32_t chunk_sp = seq + oc;
    const uint32_t total_sp = k_chunks * chunk_sp;

    NSMutableString *m = [NSMutableString stringWithCapacity:4096];
    [m appendString:
        @"program(1.3)\n"
        @"[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, "
        @"{\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, "
        @"{\"coremltools-version\", \"9.0\"}})]\n{\n"];
    [m appendFormat:@"    func main<ios18>(tensor<fp16, [1, %u, 1, %u]> x) {\n", ic, total_sp];
    [m appendString:@"        bool bF = const()[name=string(\"bF\"), val=bool(false)];\n"];
    [m appendString:@"        bool bT = const()[name=string(\"bT\"), val=bool(true)];\n"];
    [m appendFormat:@"        tensor<int32, [4]> sa = const()[name=string(\"sa\"), val=tensor<int32, [4]>([1,%u,1,%u])];\n", ic, seq];
    [m appendFormat:@"        tensor<int32, [4]> sw = const()[name=string(\"sw\"), val=tensor<int32, [4]>([1,%u,1,%u])];\n", ic, oc];
    [m appendFormat:@"        tensor<int32, [4]> ra = const()[name=string(\"ra\"), val=tensor<int32, [4]>([1,1,%u,%u])];\n", ic, seq];
    [m appendFormat:@"        tensor<int32, [4]> rw = const()[name=string(\"rw\"), val=tensor<int32, [4]>([1,1,%u,%u])];\n", ic, oc];
    [m appendFormat:@"        tensor<int32, [4]> ro = const()[name=string(\"ro\"), val=tensor<int32, [4]>([1,%u,1,%u])];\n", oc, seq];

    for (uint32_t c = 0; c < k_chunks; ++c) {
        uint32_t a_off = c * chunk_sp;
        uint32_t w_off = a_off + seq;
        [m appendFormat:@"        tensor<int32, [4]> ba_%u = const()[name=string(\"ba_%u\"), val=tensor<int32, [4]>([0,0,0,%u])];\n", c, c, a_off];
        [m appendFormat:@"        tensor<fp16, [1,%u,1,%u]> act_%u = slice_by_size(x=x,begin=ba_%u,size=sa)[name=string(\"act_%u\")];\n", ic, seq, c, c, c];
        [m appendFormat:@"        tensor<int32, [4]> bw_%u = const()[name=string(\"bw_%u\"), val=tensor<int32, [4]>([0,0,0,%u])];\n", c, c, w_off];
        [m appendFormat:@"        tensor<fp16, [1,%u,1,%u]> wt_%u = slice_by_size(x=x,begin=bw_%u,size=sw)[name=string(\"wt_%u\")];\n", ic, oc, c, c, c];
        [m appendFormat:@"        tensor<fp16, [1,1,%u,%u]> a2_%u = reshape(shape=ra,x=act_%u)[name=string(\"a2_%u\")];\n", ic, seq, c, c, c];
        [m appendFormat:@"        tensor<fp16, [1,1,%u,%u]> W_%u = reshape(shape=rw,x=wt_%u)[name=string(\"W_%u\")];\n", ic, oc, c, c, c];
        [m appendFormat:@"        tensor<fp16, [1,1,%u,%u]> yh_%u = matmul(transpose_x=bT,transpose_y=bF,x=W_%u,y=a2_%u)[name=string(\"yh_%u\")];\n", oc, seq, c, c, c, c];
        if (c == 1u) {
            [m appendFormat:@"        tensor<fp16, [1,1,%u,%u]> acc_1 = add(x=yh_0,y=yh_1)[name=string(\"add_1\")];\n", oc, seq];
        } else if (c > 1u) {
            [m appendFormat:@"        tensor<fp16, [1,1,%u,%u]> acc_%u = add(x=acc_%u,y=yh_%u)[name=string(\"add_%u\")];\n",
             oc, seq, c, c - 1u, c, c];
        }
    }

    if (k_chunks == 1u) {
        [m appendFormat:@"        tensor<fp16, [1,%u,1,%u]> out = reshape(shape=ro,x=yh_0)[name=string(\"out\")];\n", oc, seq];
    } else {
        uint32_t last = k_chunks - 1u;
        [m appendFormat:@"        tensor<fp16, [1,%u,1,%u]> out = reshape(shape=ro,x=acc_%u)[name=string(\"out\")];\n", oc, seq, last];
    }
    [m appendString:@"    } -> (out);\n}\n"];
    return m;
}

H3AneKernel *h3_ane_compile_dyn_matmul(uint32_t ic_chunk, uint32_t k_chunks,
                                       uint32_t oc, uint32_t seq)
{
    ane_ensure_loaded();
    if (!g_ANEDesc || !g_ANEInMem || !g_ANEReq || !g_ANEIO) {
        fprintf(stderr, "[ane_worker] Private ANE classes unavailable\n");
        return NULL;
    }

    NSString *milStr = build_dyn_matmul_mil(ic_chunk, k_chunks, oc, seq);
    NSData *milData = [milStr dataUsingEncoding:NSUTF8StringEncoding];

    NSError *err = nil;
    id desc = ((id (*)(Class, SEL, id, id, id))objc_msgSend)(
        g_ANEDesc, @selector(modelWithMILText:weights:optionsPlist:),
        milData, @{}, nil);
    if (!desc) {
        fprintf(stderr, "[ane_worker] modelWithMILText returned nil\n");
        return NULL;
    }

    id mdl = ((id (*)(Class, SEL, id))objc_msgSend)(
        g_ANEInMem, @selector(inMemoryModelWithDescriptor:), desc);
    if (!mdl) {
        fprintf(stderr, "[ane_worker] inMemoryModelWithDescriptor returned nil\n");
        return NULL;
    }

    // Pre-populate temp directory required by ANECompiler
    id hx = ((id (*)(id, SEL))objc_msgSend)(mdl, @selector(hexStringIdentifier));
    NSString *td = [NSTemporaryDirectory() stringByAppendingPathComponent:hx];
    NSFileManager *fm = [NSFileManager defaultManager];
    [fm createDirectoryAtPath:[td stringByAppendingPathComponent:@"weights"]
        withIntermediateDirectories:YES attributes:nil error:nil];
    [milData writeToFile:[td stringByAppendingPathComponent:@"model.mil"] atomically:YES];

    BOOL ok = ((BOOL (*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
        mdl, @selector(compileWithQoS:options:error:), 21u, @{}, &err);
    if (!ok) {
        fprintf(stderr, "[ane_worker] compile failed (%ux%u x %u, oc=%u): %s\n",
                ic_chunk, k_chunks, seq, oc, err ? [[err localizedDescription] UTF8String] : "unknown");
        [fm removeItemAtPath:td error:nil];
        return NULL;
    }

    ok = ((BOOL (*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
        mdl, @selector(loadWithQoS:options:error:), 21u, @{}, &err);
    if (!ok) {
        fprintf(stderr, "[ane_worker] load failed: %s\n", err ? [[err localizedDescription] UTF8String] : "unknown");
        [fm removeItemAtPath:td error:nil];
        return NULL;
    }

    H3AneKernel *k = (H3AneKernel *)calloc(1, sizeof(H3AneKernel));
    k->model     = mdl;
    k->tmpDir    = td;
    k->ic_chunk  = ic_chunk;
    k->k_chunks  = k_chunks;
    k->oc        = oc;
    k->seq       = seq;
    k->in_bytes  = (size_t)ic_chunk * (size_t)(k_chunks * (seq + oc)) * sizeof(__fp16);
    k->out_bytes = (size_t)oc * (size_t)seq * sizeof(__fp16);
    for (int s = 0; s < 2; ++s) {
        k->ioIn[s]  = create_1d_surface(k->in_bytes);
        k->ioOut[s] = create_1d_surface(k->out_bytes);
        id wIn  = ((id (*)(Class, SEL, IOSurfaceRef))objc_msgSend)(g_ANEIO, @selector(objectWithIOSurface:), k->ioIn[s]);
        id wOut = ((id (*)(Class, SEL, IOSurfaceRef))objc_msgSend)(g_ANEIO, @selector(objectWithIOSurface:), k->ioOut[s]);
        k->request[s] = ((id (*)(Class, SEL, id, id, id, id, id, id, id))objc_msgSend)(
            g_ANEReq,
            @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
            @[wIn], @[@0], @[wOut], @[@0], nil, nil, @0);
    }

    return k;
}

void h3_ane_load_x_only(H3AneKernel *k, const __fp16 *X, uint32_t ldX) {
    IOSurfaceLock(k->ioIn[0], 0, NULL);
    __fp16 *dst = (__fp16 *)IOSurfaceGetBaseAddress(k->ioIn[0]);
    const uint32_t ic = k->ic_chunk, kc = k->k_chunks, oc = k->oc, seq = k->seq;
    const uint32_t chunk_sp = seq + oc;
    const uint32_t total_sp = kc * chunk_sp;

    // Input layout: [ic, total_sp] where chunk c occupies spatial [c*chunk_sp .. c*chunk_sp + seq - 1]
    for (uint32_t c = 0; c < kc; ++c) {
        const uint32_t k0 = c * ic;
        const uint32_t sp0 = c * chunk_sp;
        for (uint32_t ch = 0; ch < ic; ++ch) {
            __fp16 *row = dst + (size_t)ch * total_sp + sp0;
            for (uint32_t s = 0; s < seq; ++s) {
                row[s] = X[(size_t)s * ldX + (k0 + ch)];
            }
        }
    }
    IOSurfaceUnlock(k->ioIn[0], 0, NULL);
}

void h3_ane_load_w_only(H3AneKernel *k, const __fp16 *W, uint32_t ldW) {
    IOSurfaceLock(k->ioIn[0], 0, NULL);
    __fp16 *dst = (__fp16 *)IOSurfaceGetBaseAddress(k->ioIn[0]);
    const uint32_t ic = k->ic_chunk, kc = k->k_chunks, oc = k->oc, seq = k->seq;
    const uint32_t chunk_sp = seq + oc;
    const uint32_t total_sp = kc * chunk_sp;

    for (uint32_t c = 0; c < kc; ++c) {
        const uint32_t k0 = c * ic;
        const uint32_t sp0 = c * chunk_sp + seq;
        for (uint32_t ch = 0; ch < ic; ++ch) {
            memcpy(dst + (size_t)ch * total_sp + sp0,
                   W + (size_t)(k0 + ch) * ldW,
                   (size_t)oc * sizeof(__fp16));
        }
    }
    IOSurfaceUnlock(k->ioIn[0], 0, NULL);
}

void h3_ane_load_inputs(H3AneKernel *k, const __fp16 *X, uint32_t ldX,
                        const __fp16 *W, uint32_t ldW)
{
    h3_ane_load_x_only(k, X, ldX);
    h3_ane_load_w_only(k, W, ldW);
}

// Slots 0/1 behave exactly as before; 2..5 are valid only once their pair has been added.
static inline int ane_slot_index(const H3AneKernel *k, int slot) {
    return (slot >= 2 && slot < 2 * H3_ANE_MAX_PASSES && k->ioIn[slot]) ? slot : (slot & 1);
}

int h3_ane_add_slot_pair(H3AneKernel *k, uint32_t pair) {
    if (!k || pair == 0u || pair >= H3_ANE_MAX_PASSES || !k->in_bytes || !k->out_bytes) return -1;
    if (k->ioIn[2u * pair]) return 0; // already there
    IOSurfaceRef nIn[2] = { NULL, NULL }, nOut[2] = { NULL, NULL };
    id nReq[2] = { nil, nil };
    int ok = 1;
    for (int j = 0; j < 2 && ok; ++j) {
        nIn[j]  = create_1d_surface(k->in_bytes);
        nOut[j] = create_1d_surface(k->out_bytes);
        if (!nIn[j] || !nOut[j]) { ok = 0; break; }
        id wIn  = ((id (*)(Class, SEL, IOSurfaceRef))objc_msgSend)(g_ANEIO, @selector(objectWithIOSurface:), nIn[j]);
        id wOut = ((id (*)(Class, SEL, IOSurfaceRef))objc_msgSend)(g_ANEIO, @selector(objectWithIOSurface:), nOut[j]);
        if (!wIn || !wOut) { ok = 0; break; }
        nReq[j] = ((id (*)(Class, SEL, id, id, id, id, id, id, id))objc_msgSend)(
            g_ANEReq,
            @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
            @[wIn], @[@0], @[wOut], @[@0], nil, nil, @0);
        if (!nReq[j]) ok = 0;
    }
    if (!ok) {
        for (int j = 0; j < 2; ++j) {
            if (nIn[j])  CFRelease(nIn[j]);
            if (nOut[j]) CFRelease(nOut[j]);
        }
        return -1;
    }
    for (int j = 0; j < 2; ++j) {
        k->ioIn[2u * pair + j]    = nIn[j];
        k->ioOut[2u * pair + j]   = nOut[j];
        k->request[2u * pair + j] = nReq[j];
    }
    return 0;
}

int h3_ane_eval_slot(H3AneKernel *k, int slot) {
    slot = ane_slot_index(k, slot);
    NSError *err = nil;
    BOOL ok = ((BOOL (*)(id, SEL, unsigned int, id, id, NSError **))objc_msgSend)(
        k->model, @selector(evaluateWithQoS:options:request:error:),
        21u, @{}, k->request[slot], &err);
    if (!ok) {
        fprintf(stderr, "[ane_worker] eval(slot=%d) failed: %s\n", slot, err ? [[err localizedDescription] UTF8String] : "unknown");
        return -1;
    }
    return 0;
}

int h3_ane_eval(H3AneKernel *k) {
    return h3_ane_eval_slot(k, 0);
}

// Persistent lightweight ANE async eval helper thread for ping-pong double-buffering:
// Blocks in IOKit/XPC waiting on ANE hardware (~0% CPU) while the caller thread overlaps
// NEON gather/pack(next, slot^1) and unpack(prev, slot^1) with zero ANE bubble!
typedef struct {
    pthread_t        thread;
    pthread_mutex_t  mu;
    pthread_cond_t   cv;
    _Atomic uint64_t gen;
    _Atomic uint64_t done_gen;
    _Atomic int      sleeping;
    int              initialized;
    H3AneKernel     *kern;
    int              slot;
    int              rc;
} H3AneAsyncEval;

static H3AneAsyncEval g_ane_async_eval = {
    .mu = PTHREAD_MUTEX_INITIALIZER,
    .cv = PTHREAD_COND_INITIALIZER,
};

static void *ane_async_eval_loop(void *arg) {
    (void)arg;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    uint64_t my_gen = 0;
    for (;;) {
        uint64_t cur = atomic_load_explicit(&g_ane_async_eval.gen, memory_order_acquire);
        if (cur == my_gen) {
            int spun = 0;
            while ((cur = atomic_load_explicit(&g_ane_async_eval.gen, memory_order_acquire)) == my_gen && spun < 2000) {
                __asm__ volatile("yield");
                spun++;
            }
            if (cur == my_gen) {
                pthread_mutex_lock(&g_ane_async_eval.mu);
                atomic_fetch_add_explicit(&g_ane_async_eval.sleeping, 1, memory_order_seq_cst);
                while ((cur = atomic_load_explicit(&g_ane_async_eval.gen, memory_order_seq_cst)) == my_gen) {
                    pthread_cond_wait(&g_ane_async_eval.cv, &g_ane_async_eval.mu);
                }
                atomic_fetch_sub_explicit(&g_ane_async_eval.sleeping, 1, memory_order_seq_cst);
                pthread_mutex_unlock(&g_ane_async_eval.mu);
            }
        }
        my_gen = cur;
        g_ane_async_eval.rc = h3_ane_eval_slot(g_ane_async_eval.kern, g_ane_async_eval.slot);
        atomic_store_explicit(&g_ane_async_eval.done_gen, my_gen, memory_order_release);
    }
    return NULL;
}

static void ane_async_eval_launch(H3AneKernel *k, int slot) {
    if (__builtin_expect(!g_ane_async_eval.initialized, 0)) {
        pthread_mutex_lock(&g_ane_async_eval.mu);
        if (!g_ane_async_eval.initialized) {
            atomic_init(&g_ane_async_eval.gen, 0);
            atomic_init(&g_ane_async_eval.done_gen, 0);
            atomic_init(&g_ane_async_eval.sleeping, 0);
            pthread_create(&g_ane_async_eval.thread, NULL, ane_async_eval_loop, NULL);
            g_ane_async_eval.initialized = 1;
        }
        pthread_mutex_unlock(&g_ane_async_eval.mu);
    }
    g_ane_async_eval.kern = k;
    g_ane_async_eval.slot = slot & 1;
    atomic_fetch_add_explicit(&g_ane_async_eval.gen, 1, memory_order_seq_cst);
    if (atomic_load_explicit(&g_ane_async_eval.sleeping, memory_order_seq_cst) > 0) {
        pthread_mutex_lock(&g_ane_async_eval.mu);
        pthread_cond_signal(&g_ane_async_eval.cv);
        pthread_mutex_unlock(&g_ane_async_eval.mu);
    }
}

static int ane_async_eval_wait(void) {
    uint64_t target = atomic_load_explicit(&g_ane_async_eval.gen, memory_order_relaxed);
    while (atomic_load_explicit(&g_ane_async_eval.done_gen, memory_order_acquire) < target) {
        __asm__ volatile("yield");
    }
    return g_ane_async_eval.rc;
}

void h3_ane_read_output(H3AneKernel *k, __fp16 *Y, uint32_t ldY, int accumulate) {
    IOSurfaceLock(k->ioOut[0], kIOSurfaceLockReadOnly, NULL);
    const __fp16 *src = (const __fp16 *)IOSurfaceGetBaseAddress(k->ioOut[0]);
    const uint32_t oc = k->oc, seq = k->seq;
    // Output layout is [oc, seq] -> transpose into row-major Y[seq, ldY]
    if (accumulate) {
        for (uint32_t o = 0; o < oc; ++o) {
            const __fp16 *srow = src + (size_t)o * seq;
            for (uint32_t s = 0; s < seq; ++s) {
                Y[(size_t)s * ldY + o] = (__fp16)((float)Y[(size_t)s * ldY + o] + (float)srow[s]);
            }
        }
    } else {
        for (uint32_t o = 0; o < oc; ++o) {
            const __fp16 *srow = src + (size_t)o * seq;
            for (uint32_t s = 0; s < seq; ++s) {
                Y[(size_t)s * ldY + o] = srow[s];
            }
        }
    }
    IOSurfaceUnlock(k->ioOut[0], kIOSurfaceLockReadOnly, NULL);
}

void *h3_ane_input_iosurface_slot(H3AneKernel *k, int slot)  { return (void *)k->ioIn[ane_slot_index(k, slot)]; }
void *h3_ane_output_iosurface_slot(H3AneKernel *k, int slot) { return (void *)k->ioOut[ane_slot_index(k, slot)]; }
void *h3_ane_input_iosurface(H3AneKernel *k)  { return (void *)k->ioIn[0]; }
void *h3_ane_output_iosurface(H3AneKernel *k) { return (void *)k->ioOut[0]; }

// Generate weight-free MIL program for 1-head exact dense attention on ANE:
//   Uses a 2-coord linear-algebra augmentation (D_qk = D + 2, zero broadcast ops!) to fold BOTH
//   exact padding masking (k >= validS -> -100.4 logit) AND video-only prompt logit gain directly
//   into the Q @ K^T hardware systolic matmul at 0.00 ms extra cost!
//   Input:  [1, D+2, 1, 3 * S] fp16:
//     ch 0..D-1, spatial [0..S-1]    = Q^T [D, S]
//     ch D,      spatial [0..S-1]    = 1.0 if video query (q < prompt_q_end) else 0.0
//     ch D+1,    spatial [0..S-1]    = 16.0 (padding mask gate)
//     ch 0..D-1, spatial [S..2S-1]   = K^T [D, S]
//     ch D,      spatial [S..2S-1]   = prompt_gain * sqrt(D) on prompt keys else 0.0
//     ch D+1,    spatial [S..2S-1]   = -71.0 on padded keys (k >= validS) else 0.0
//     ch 0..D-1, spatial [2S..3S-1]  = V^T [D, S]
//   Output: [1, D, 1, S] fp16 = (softmax((Q_aug*inv_sd) @ K_aug^T) @ V * out_scale)^T
static NSString *build_dyn_attn_mil_ex(uint32_t D, uint32_t S, uint32_t bq,
                                       uint32_t kv_chunks, int sm_axis1,
                                       float inv_sqrt_d, float out_scale)
{
    const uint32_t Dqk = ((D + 2u + 15u) / 16u) * 16u; // 16-channel aligned for M1 ANE systolic array!
    const uint32_t n_chunks = (S + bq - 1u) / bq;
    NSMutableString *m = [NSMutableString stringWithCapacity:16384];
    [m appendString:
        @"program(1.3)\n"
        @"[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, "
        @"{\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, "
        @"{\"coremltools-version\", \"9.0\"}})]\n{\n"];
    [m appendFormat:@"    func main<ios18>(tensor<fp16, [1, %u, 1, %u]> x) {\n", Dqk, 3u * S];
    [m appendString:@"        bool bF = const()[name=string(\"bF\"), val=bool(false)];\n"];
    [m appendString:@"        int32 ax_sm = const()[name=string(\"ax_sm\"), val=int32(-1)];\n"];
    [m appendString:@"        int32 ax_sm1 = const()[name=string(\"ax_sm1\"), val=int32(1)];\n"];
    [m appendString:@"        int32 ax_cat = const()[name=string(\"ax_cat\"), val=int32(2)];\n"];
    [m appendFormat:@"        fp16 sc_q = const()[name=string(\"sc_q\"), val=fp16(%.8f)];\n", inv_sqrt_d];
    [m appendString:@"        fp16 sc_p = const()[name=string(\"sc_p\"), val=fp16(16.0)];\n"];
    [m appendString:@"        fp16 sc_v = const()[name=string(\"sc_v\"), val=fp16(0.0625)];\n"]; // V / 16 -> overflow-proof!
    [m appendFormat:@"        fp16 sc_o = const()[name=string(\"sc_o\"), val=fp16(%.8f)];\n", out_scale];
    [m appendString:@"        tensor<int32, [4]> pm = const()[name=string(\"pm\"), val=tensor<int32, [4]>([0,1,3,2])];\n"];
    [m appendString:@"        tensor<int32, [4]> pm_c1 = const()[name=string(\"pm_c1\"), val=tensor<int32, [4]>([0,3,1,2])];\n"];
    [m appendString:@"        tensor<int32, [4]> pm_c2 = const()[name=string(\"pm_c2\"), val=tensor<int32, [4]>([0,2,3,1])];\n"];
    [m appendFormat:@"        tensor<int32, [4]> bk = const()[name=string(\"bk\"), val=tensor<int32, [4]>([0,0,0,%u])];\n", S];
    [m appendFormat:@"        tensor<int32, [4]> bv = const()[name=string(\"bv\"), val=tensor<int32, [4]>([0,0,0,%u])];\n", 2u * S];
    [m appendFormat:@"        tensor<int32, [4]> sk = const()[name=string(\"sk\"), val=tensor<int32, [4]>([1,%u,1,%u])];\n", Dqk, S];
    [m appendFormat:@"        tensor<int32, [4]> rk = const()[name=string(\"rk\"), val=tensor<int32, [4]>([1,1,%u,%u])];\n", Dqk, S];
    [m appendFormat:@"        tensor<int32, [4]> sv = const()[name=string(\"sv\"), val=tensor<int32, [4]>([1,%u,1,%u])];\n", D, S];
    [m appendFormat:@"        tensor<int32, [4]> rv = const()[name=string(\"rv\"), val=tensor<int32, [4]>([1,1,%u,%u])];\n", D, S];
    [m appendFormat:@"        tensor<int32, [4]> ro = const()[name=string(\"ro\"), val=tensor<int32, [4]>([1,%u,1,%u])];\n", D, S];

    [m appendFormat:@"        tensor<fp16, [1,%u,1,%u]> ks = slice_by_size(x=x,begin=bk,size=sk)[name=string(\"ks\")];\n", Dqk, S];
    [m appendFormat:@"        tensor<fp16, [1,1,%u,%u]> KT = reshape(shape=rk,x=ks)[name=string(\"KT\")];\n", Dqk, S];
    [m appendFormat:@"        tensor<fp16, [1,%u,1,%u]> vs = slice_by_size(x=x,begin=bv,size=sv)[name=string(\"vs\")];\n", D, S];
    [m appendFormat:@"        tensor<fp16, [1,1,%u,%u]> VT = reshape(shape=rv,x=vs)[name=string(\"VT\")];\n", D, S];
    [m appendFormat:@"        tensor<fp16, [1,1,%u,%u]> V0 = transpose(perm=pm,x=VT)[name=string(\"V0\")];\n", S, D];
    [m appendFormat:@"        tensor<fp16, [1,1,%u,%u]> V  = mul(x=V0,y=sc_v)[name=string(\"V\")];\n", S, D];

    uint32_t kvc_sz = (kv_chunks > 1u) ? (S / kv_chunks) : S;
    if (kv_chunks > 1u && (S % kv_chunks) == 0u) {
        [m appendFormat:@"        tensor<int32, [4]> svk = const()[name=string(\"svk\"), val=tensor<int32, [4]>([1,1,%u,%u])];\n", kvc_sz, D];
        for (uint32_t k = 0; k < kv_chunks; ++k) {
            [m appendFormat:@"        tensor<int32, [4]> bvk_%u = const()[name=string(\"bvk_%u\"), val=tensor<int32, [4]>([0,0,%u,0])];\n", k, k, k * kvc_sz];
            [m appendFormat:@"        tensor<fp16, [1,1,%u,%u]> Vk_%u = slice_by_size(x=V,begin=bvk_%u,size=svk)[name=string(\"Vk_%u\")];\n", kvc_sz, D, k, k, k];
        }
    } else {
        kv_chunks = 1u;
    }

    NSMutableArray<NSString *> *outNames = [NSMutableArray arrayWithCapacity:n_chunks];
    for (uint32_t c = 0; c < n_chunks; ++c) {
        uint32_t q0 = c * bq;
        uint32_t qc = (q0 + bq <= S) ? bq : (S - q0);
        [m appendFormat:@"        tensor<int32, [4]> bq_%u = const()[name=string(\"bq_%u\"), val=tensor<int32, [4]>([0,0,0,%u])];\n", c, c, q0];
        [m appendFormat:@"        tensor<int32, [4]> sq_%u = const()[name=string(\"sq_%u\"), val=tensor<int32, [4]>([1,%u,1,%u])];\n", c, c, Dqk, qc];
        [m appendFormat:@"        tensor<int32, [4]> rq_%u = const()[name=string(\"rq_%u\"), val=tensor<int32, [4]>([1,1,%u,%u])];\n", c, c, Dqk, qc];
        [m appendFormat:@"        tensor<fp16, [1,%u,1,%u]> qs_%u = slice_by_size(x=x,begin=bq_%u,size=sq_%u)[name=string(\"qs_%u\")];\n", Dqk, qc, c, c, c, c];
        [m appendFormat:@"        tensor<fp16, [1,1,%u,%u]> q2_%u = reshape(shape=rq_%u,x=qs_%u)[name=string(\"q2_%u\")];\n", Dqk, qc, c, c, c, c];
        [m appendFormat:@"        tensor<fp16, [1,1,%u,%u]> q3_%u = transpose(perm=pm,x=q2_%u)[name=string(\"q3_%u\")];\n", qc, Dqk, c, c, c];
        [m appendFormat:@"        tensor<fp16, [1,1,%u,%u]> q4_%u = mul(x=q3_%u,y=sc_q)[name=string(\"q4_%u\")];\n", qc, Dqk, c, c, c];
        [m appendFormat:@"        tensor<fp16, [1,1,%u,%u]> sc_%u = matmul(transpose_x=bF,transpose_y=bF,x=q4_%u,y=KT)[name=string(\"sc_%u\")];\n", qc, S, c, c, c];

        if (sm_axis1) {
            [m appendFormat:@"        tensor<fp16, [1,%u,1,%u]> sct_%u = transpose(perm=pm_c1,x=sc_%u)[name=string(\"sct_%u\")];\n", S, qc, c, c, c];
            [m appendFormat:@"        tensor<fp16, [1,%u,1,%u]> prt_%u = softmax(axis=ax_sm1,x=sct_%u)[name=string(\"prt_%u\")];\n", S, qc, c, c, c];
            [m appendFormat:@"        tensor<fp16, [1,1,%u,%u]> pr_%u = transpose(perm=pm_c2,x=prt_%u)[name=string(\"pr_%u\")];\n", qc, S, c, c, c];
        } else {
            [m appendFormat:@"        tensor<fp16, [1,1,%u,%u]> pr_%u = softmax(axis=ax_sm,x=sc_%u)[name=string(\"pr_%u\")];\n", qc, S, c, c, c];
        }
        [m appendFormat:@"        tensor<fp16, [1,1,%u,%u]> prs_%u = mul(x=pr_%u,y=sc_p)[name=string(\"prs_%u\")];\n", qc, S, c, c, c];

        if (kv_chunks == 1u) {
            [m appendFormat:@"        tensor<fp16, [1,1,%u,%u]> ov_%u = matmul(transpose_x=bF,transpose_y=bF,x=prs_%u,y=V)[name=string(\"ov_%u\")];\n", qc, D, c, c, c];
        } else {
            [m appendFormat:@"        tensor<int32, [4]> spk_%u = const()[name=string(\"spk_%u\"), val=tensor<int32, [4]>([1,1,%u,%u])];\n", c, c, qc, kvc_sz];
            for (uint32_t k = 0; k < kv_chunks; ++k) {
                [m appendFormat:@"        tensor<int32, [4]> bpk_%u_%u = const()[name=string(\"bpk_%u_%u\"), val=tensor<int32, [4]>([0,0,0,%u])];\n", c, k, c, k, k * kvc_sz];
                [m appendFormat:@"        tensor<fp16, [1,1,%u,%u]> pk_%u_%u = slice_by_size(x=prs_%u,begin=bpk_%u_%u,size=spk_%u)[name=string(\"pk_%u_%u\")];\n", qc, kvc_sz, c, k, c, c, k, c, c, k];
                [m appendFormat:@"        tensor<fp16, [1,1,%u,%u]> ok_%u_%u = matmul(transpose_x=bF,transpose_y=bF,x=pk_%u_%u,y=Vk_%u)[name=string(\"ok_%u_%u\")];\n", qc, D, c, k, c, k, k, c, k];
                if (k == 1u) {
                    [m appendFormat:@"        tensor<fp16, [1,1,%u,%u]> oa_%u_1 = add(x=ok_%u_0,y=ok_%u_1)[name=string(\"oa_%u_1\")];\n", qc, D, c, c, c, c];
                } else if (k > 1u) {
                    [m appendFormat:@"        tensor<fp16, [1,1,%u,%u]> oa_%u_%u = add(x=oa_%u_%u,y=ok_%u_%u)[name=string(\"oa_%u_%u\")];\n", qc, D, c, k, c, k - 1u, c, k, c, k];
                }
            }
            [m appendFormat:@"        tensor<fp16, [1,1,%u,%u]> ov_%u = identity(x=oa_%u_%u)[name=string(\"ov_%u\")];\n", qc, D, c, c, kv_chunks - 1u, c];
        }
        [outNames addObject:[NSString stringWithFormat:@"ov_%u", c]];
    }

    if (n_chunks == 1u) {
        [m appendFormat:@"        tensor<fp16, [1,1,%u,%u]> os = mul(x=ov_0,y=sc_o)[name=string(\"os\")];\n", S, D];
    } else {
        NSString *catList = [outNames componentsJoinedByString:@","];
        [m appendFormat:@"        tensor<fp16, [1,1,%u,%u]> oc = concat(axis=ax_cat,interleave=bF,values=(%@))[name=string(\"oc\")];\n", S, D, catList];
        [m appendFormat:@"        tensor<fp16, [1,1,%u,%u]> os = mul(x=oc,y=sc_o)[name=string(\"os\")];\n", S, D];
    }
    [m appendFormat:@"        tensor<fp16, [1,1,%u,%u]> ot = transpose(perm=pm,x=os)[name=string(\"ot\")];\n", D, S];
    [m appendFormat:@"        tensor<fp16, [1,%u,1,%u]> out = reshape(shape=ro,x=ot)[name=string(\"out\")];\n", D, S];
    [m appendString:@"    } -> (out);\n}\n"];
    return m;
}

H3AneKernel *h3_ane_compile_dyn_attn_ex(uint32_t head_dim, uint32_t seq_pad, uint32_t bq,
                                        uint32_t kv_chunks, int sm_axis1,
                                        float inv_sqrt_d, float out_scale)
{
    ane_ensure_loaded();
    if (!g_ANEDesc || !g_ANEInMem || !g_ANEReq || !g_ANEIO) return NULL;

    NSString *milStr = build_dyn_attn_mil_ex(head_dim, seq_pad, bq, kv_chunks, sm_axis1, inv_sqrt_d, out_scale);
    NSData *milData = [milStr dataUsingEncoding:NSUTF8StringEncoding];

    NSError *err = nil;
    id desc = ((id (*)(Class, SEL, id, id, id))objc_msgSend)(
        g_ANEDesc, @selector(modelWithMILText:weights:optionsPlist:), milData, @{}, nil);
    if (!desc) return NULL;

    id mdl = ((id (*)(Class, SEL, id))objc_msgSend)(
        g_ANEInMem, @selector(inMemoryModelWithDescriptor:), desc);
    if (!mdl) return NULL;

    id hx = ((id (*)(id, SEL))objc_msgSend)(mdl, @selector(hexStringIdentifier));
    NSString *td = [NSTemporaryDirectory() stringByAppendingPathComponent:hx];
    NSFileManager *fm = [NSFileManager defaultManager];
    [fm createDirectoryAtPath:[td stringByAppendingPathComponent:@"weights"]
        withIntermediateDirectories:YES attributes:nil error:nil];
    [milData writeToFile:[td stringByAppendingPathComponent:@"model.mil"] atomically:YES];

    BOOL ok = ((BOOL (*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
        mdl, @selector(compileWithQoS:options:error:), 21u, @{}, &err);
    if (!ok) {
        fprintf(stderr, "[ane_worker] attn compile failed (D=%u S=%u bq=%u kvc=%u sm1=%d): %s\n",
                head_dim, seq_pad, bq, kv_chunks, sm_axis1, err ? [[err localizedDescription] UTF8String] : "unknown");
        [fm removeItemAtPath:td error:nil];
        return NULL;
    }
    ok = ((BOOL (*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
        mdl, @selector(loadWithQoS:options:error:), 21u, @{}, &err);
    if (!ok) {
        fprintf(stderr, "[ane_worker] attn load failed: %s\n", err ? [[err localizedDescription] UTF8String] : "unknown");
        [fm removeItemAtPath:td error:nil];
        return NULL;
    }

    H3AneKernel *k = (H3AneKernel *)calloc(1, sizeof(H3AneKernel));
    k->model     = mdl;
    k->tmpDir    = td;
    k->ic_chunk  = head_dim;
    k->k_chunks  = 1u;
    k->oc        = head_dim;
    k->seq       = seq_pad;
    const uint32_t Dqk = ((head_dim + 2u + 15u) / 16u) * 16u;
    k->in_bytes  = (size_t)Dqk * (size_t)(3u * seq_pad) * sizeof(__fp16);
    k->out_bytes = (size_t)head_dim * (size_t)seq_pad * sizeof(__fp16);
    for (int s = 0; s < 2; ++s) {
        k->ioIn[s]  = create_1d_surface(k->in_bytes);
        k->ioOut[s] = create_1d_surface(k->out_bytes);
        id wIn  = ((id (*)(Class, SEL, IOSurfaceRef))objc_msgSend)(g_ANEIO, @selector(objectWithIOSurface:), k->ioIn[s]);
        id wOut = ((id (*)(Class, SEL, IOSurfaceRef))objc_msgSend)(g_ANEIO, @selector(objectWithIOSurface:), k->ioOut[s]);
        k->request[s] = ((id (*)(Class, SEL, id, id, id, id, id, id, id))objc_msgSend)(
            g_ANEReq,
            @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
            @[wIn], @[@0], @[wOut], @[@0], nil, nil, @0);
    }
    return k;
}

H3AneKernel *h3_ane_compile_dyn_attn(uint32_t head_dim, uint32_t seq_pad, uint32_t bq,
                                     float inv_sqrt_d, float out_scale)
{
    return h3_ane_compile_dyn_attn_ex(head_dim, seq_pad, bq, 1u, 0, inv_sqrt_d, out_scale);
}

static inline void ane_neon_transpose_8x8_f16(const __fp16 *src, size_t src_stride,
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

static void ane_pack_matrix_t(const __fp16 *src, __fp16 *dst, uint32_t validS, uint32_t S_pad, uint32_t D, size_t dst_row_stride) {
    const uint32_t s8 = (validS / 8u) * 8u;
    for (uint32_t s = 0; s < s8; s += 8u) {
        for (uint32_t d = 0; d < D; d += 8u) {
            ane_neon_transpose_8x8_f16(src + (size_t)s * D + d, D,
                                       dst + (size_t)d * dst_row_stride + s, dst_row_stride);
        }
    }
    for (uint32_t s = s8; s < validS; ++s) {
        const __fp16 *sr = src + (size_t)s * D;
        for (uint32_t d = 0; d < D; ++d) dst[(size_t)d * dst_row_stride + s] = sr[d];
    }
    if (validS < S_pad) {
        const uint32_t rem = S_pad - validS;
        for (uint32_t d = 0; d < D; ++d) {
            memset(dst + (size_t)d * dst_row_stride + validS, 0, rem * sizeof(__fp16));
        }
    }
}

int h3_ane_run_attn_heads(H3AneKernel *k,
                          const __fp16 *Q_hm, const __fp16 *K_hm, const __fp16 *V_hm,
                          __fp16 *O_out,
                          uint32_t validS, uint32_t num_heads,
                          uint32_t h_begin, uint32_t h_end,
                          uint32_t prompt_k0, uint32_t prompt_k1, uint32_t prompt_q_end,
                          float prompt_gain)
{
    if (!k || h_begin >= h_end || validS == 0u || validS > k->seq) return -1;
    const uint32_t D = k->ic_chunk;
    const uint32_t S = k->seq;
    const size_t tot_sp = (size_t)3u * S;
    const size_t o_stride = (size_t)num_heads * D;

    // Populate augmented Q/K channels (D = prompt-gain, D+1 = padding mask, D+2..Dqk-1 = 0) on BOTH ping-pong slots!
    const uint32_t Dqk = ((D + 2u + 15u) / 16u) * 16u;
    const int use_pg = (prompt_gain != 0.0f && prompt_k0 < prompt_k1);
    const float pg_k_val = prompt_gain * sqrtf((float)D);
    const float mask_k_val = -6.25f * sqrtf((float)D); // 16.0 * (-6.25*sqrt(D)) / sqrt(D) = -100.0 logit!
    const uint32_t n_slots = (h_end - h_begin > 1u) ? 2u : 1u;
    for (uint32_t sl = 0; sl < n_slots; ++sl) {
        IOSurfaceLock(k->ioIn[sl], 0, NULL);
        __fp16 *in0 = (__fp16 *)IOSurfaceGetBaseAddress(k->ioIn[sl]);
        __fp16 *chPg   = in0 + (size_t)D * tot_sp;
        __fp16 *chMask = in0 + (size_t)(D + 1u) * tot_sp;
        if (Dqk > D + 2u) {
            memset(in0 + (size_t)(D + 2u) * tot_sp, 0, (size_t)(Dqk - D - 2u) * tot_sp * sizeof(__fp16));
        }
        for (uint32_t s = 0; s < S; ++s) {
            chPg[s]            = (__fp16)((use_pg && s < prompt_q_end) ? 1.0f : 0.0f);
            chPg[S + s]        = (__fp16)((use_pg && s >= prompt_k0 && s < prompt_k1) ? pg_k_val : 0.0f);
            chPg[2u * S + s]   = (__fp16)0.0f;
            chMask[s]          = (__fp16)16.0f;
            chMask[S + s]      = (__fp16)((s < validS) ? 0.0f : mask_k_val);
            chMask[2u * S + s] = (__fp16)0.0f;
        }
        IOSurfaceUnlock(k->ioIn[sl], 0, NULL);
    }

    auto pack_head = [&](uint32_t h, int sl) {
        const __fp16 *Qh = Q_hm + (size_t)h * validS * D;
        const __fp16 *Kh = K_hm + (size_t)h * validS * D;
        const __fp16 *Vh = V_hm + (size_t)h * validS * D;
        IOSurfaceLock(k->ioIn[sl], 0, NULL);
        __fp16 *inp = (__fp16 *)IOSurfaceGetBaseAddress(k->ioIn[sl]);
        ane_pack_matrix_t(Qh, inp,          validS, S, D, tot_sp);
        ane_pack_matrix_t(Kh, inp + S,      validS, S, D, tot_sp);
        ane_pack_matrix_t(Vh, inp + 2u * S, validS, S, D, tot_sp);
        IOSurfaceUnlock(k->ioIn[sl], 0, NULL);
    };

    auto unpack_head = [&](uint32_t h, int sl) {
        IOSurfaceLock(k->ioOut[sl], kIOSurfaceLockReadOnly, NULL);
        const __fp16 *op = (const __fp16 *)IOSurfaceGetBaseAddress(k->ioOut[sl]);
        const uint32_t s8 = (validS / 8u) * 8u;
        for (uint32_t s = 0; s < s8; s += 8u) {
            for (uint32_t d = 0; d < D; d += 8u) {
                ane_neon_transpose_8x8_f16(op + (size_t)d * S + s, S,
                                           O_out + (size_t)s * o_stride + (size_t)h * D + d, o_stride);
            }
        }
        for (uint32_t s = s8; s < validS; ++s) {
            __fp16 *dst = O_out + (size_t)s * o_stride + (size_t)h * D;
            for (uint32_t d = 0; d < D; ++d) dst[d] = op[(size_t)d * S + s];
        }
        IOSurfaceUnlock(k->ioOut[sl], kIOSurfaceLockReadOnly, NULL);
    };

    // Ping-pong overlap: while ANE evaluates head h in slot `sl`, CPU unpacks h-1 and packs h+1 in `sl^1`!
    pack_head(h_begin, 0);
    int cur_slot = 0;
    ane_async_eval_launch(k, cur_slot);

    int has_done = 0;
    int done_slot = 0;
    uint32_t done_h = 0u;

    for (uint32_t h = h_begin; h < h_end; ++h) {
        int next_slot = cur_slot ^ 1;
        if (has_done) {
            unpack_head(done_h, done_slot);
            has_done = 0;
        }
        if (h + 1u < h_end) {
            pack_head(h + 1u, next_slot);
        }
        int rc = ane_async_eval_wait();
        if (rc != 0) return rc;

        done_slot = cur_slot;
        done_h    = h;
        has_done  = 1;

        if (h + 1u < h_end) {
            cur_slot = next_slot;
            ane_async_eval_launch(k, cur_slot);
        }
    }
    if (has_done) {
        unpack_head(done_h, done_slot);
    }
    return 0;
}

// Generate weight-free MIL program for batched gathered SVG-EAR sparse attention on ANE:
//   Input:  [1, Dqk, 1, batch_sc * (bq + 2 * k_eff)] fp16
//   Output: [1, D,   1, batch_sc * bq] fp16
//   Each super-cube b in [0..batch_sc-1] computes:
//     O_b = ((16 * softmax((Q_b_aug * inv_sd) @ K_b_aug^T)) @ (V_b / 16)) * out_scale
//   2-coord augmentation (ch D = bias*sqrt(D), ch D+1 = mask gate) folds prompt_gain,
//   centroid ln(cnt_c) bias, unselected (1-M) mask, and padding mask at ZERO extra MIL ops!
static NSString *build_dyn_sparse_attn_mil(uint32_t D, uint32_t bq,
                                           uint32_t k_eff, uint32_t batch_sc,
                                           int use_4d_batch,
                                           float inv_sqrt_d, float out_scale)
{
    const uint32_t Dqk = ((D + 2u + 15u) / 16u) * 16u;
    const uint32_t sp_sc = bq + 2u * k_eff;
    const uint32_t tot_sp = batch_sc * sp_sc;

    NSMutableString *m = [NSMutableString stringWithCapacity:16384];
    [m appendString:
        @"program(1.3)\n"
        @"[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, "
        @"{\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, "
        @"{\"coremltools-version\", \"9.0\"}})]\n{\n"];
    [m appendFormat:@"    func main<ios18>(tensor<fp16, [1, %u, 1, %u]> x) {\n", Dqk, tot_sp];
    [m appendString:@"        bool bF = const()[name=string(\"bF\"), val=bool(false)];\n"];
    [m appendString:@"        int32 ax_sm = const()[name=string(\"ax_sm\"), val=int32(-1)];\n"];
    [m appendString:@"        int32 ax_cat = const()[name=string(\"ax_cat\"), val=int32(2)];\n"];
    [m appendFormat:@"        fp16 sc_q = const()[name=string(\"sc_q\"), val=fp16(%.8f)];\n", inv_sqrt_d];
    [m appendString:@"        fp16 sc_p = const()[name=string(\"sc_p\"), val=fp16(16.0)];\n"];
    [m appendString:@"        fp16 sc_v = const()[name=string(\"sc_v\"), val=fp16(0.0625)];\n"];
    [m appendFormat:@"        fp16 sc_o = const()[name=string(\"sc_o\"), val=fp16(%.8f)];\n", out_scale];
    [m appendString:@"        tensor<int32, [4]> pm = const()[name=string(\"pm\"), val=tensor<int32, [4]>([0,1,3,2])];\n"];
    [m appendFormat:@"        tensor<int32, [4]> ro = const()[name=string(\"ro\"), val=tensor<int32, [4]>([1,%u,1,%u])];\n", D, batch_sc * bq];

    if (use_4d_batch) {
        // Single 4D batched matmul across batch_sc super-cubes!
        [m appendFormat:@"        tensor<int32, [4]> rx4 = const()[name=string(\"rx4\"), val=tensor<int32, [4]>([1,%u,%u,%u])];\n", Dqk, batch_sc, sp_sc];
        [m appendString:@"        tensor<int32, [4]> bq0 = const()[name=string(\"bq0\"), val=tensor<int32, [4]>([0,0,0,0])];\n"];
        [m appendFormat:@"        tensor<int32, [4]> bk0 = const()[name=string(\"bk0\"), val=tensor<int32, [4]>([0,0,0,%u])];\n", bq];
        [m appendFormat:@"        tensor<int32, [4]> bv0 = const()[name=string(\"bv0\"), val=tensor<int32, [4]>([0,0,0,%u])];\n", bq + k_eff];
        [m appendFormat:@"        tensor<int32, [4]> sq4 = const()[name=string(\"sq4\"), val=tensor<int32, [4]>([1,%u,%u,%u])];\n", Dqk, batch_sc, bq];
        [m appendFormat:@"        tensor<int32, [4]> sk4 = const()[name=string(\"sk4\"), val=tensor<int32, [4]>([1,%u,%u,%u])];\n", Dqk, batch_sc, k_eff];
        [m appendFormat:@"        tensor<int32, [4]> sv4 = const()[name=string(\"sv4\"), val=tensor<int32, [4]>([1,%u,%u,%u])];\n", D, batch_sc, k_eff];
        [m appendString:@"        tensor<int32, [4]> pqv = const()[name=string(\"pqv\"), val=tensor<int32, [4]>([0,2,3,1])];\n"];
        [m appendString:@"        tensor<int32, [4]> pk  = const()[name=string(\"pk\"),  val=tensor<int32, [4]>([0,2,1,3])];\n"];
        [m appendString:@"        tensor<int32, [4]> po  = const()[name=string(\"po\"),  val=tensor<int32, [4]>([0,3,1,2])];\n"];

        [m appendFormat:@"        tensor<fp16, [1,%u,%u,%u]> x4 = reshape(shape=rx4,x=x)[name=string(\"x4\")];\n", Dqk, batch_sc, sp_sc];
        [m appendFormat:@"        tensor<fp16, [1,%u,%u,%u]> qs = slice_by_size(x=x4,begin=bq0,size=sq4)[name=string(\"qs\")];\n", Dqk, batch_sc, bq];
        [m appendFormat:@"        tensor<fp16, [1,%u,%u,%u]> ks = slice_by_size(x=x4,begin=bk0,size=sk4)[name=string(\"ks\")];\n", Dqk, batch_sc, k_eff];
        [m appendFormat:@"        tensor<fp16, [1,%u,%u,%u]> vs = slice_by_size(x=x4,begin=bv0,size=sv4)[name=string(\"vs\")];\n", D, batch_sc, k_eff];
        [m appendFormat:@"        tensor<fp16, [1,%u,%u,%u]> q0 = transpose(perm=pqv,x=qs)[name=string(\"q0\")];\n", batch_sc, bq, Dqk];
        [m appendFormat:@"        tensor<fp16, [1,%u,%u,%u]> q1 = mul(x=q0,y=sc_q)[name=string(\"q1\")];\n", batch_sc, bq, Dqk];
        [m appendFormat:@"        tensor<fp16, [1,%u,%u,%u]> KT = transpose(perm=pk,x=ks)[name=string(\"KT\")];\n", batch_sc, Dqk, k_eff];
        [m appendFormat:@"        tensor<fp16, [1,%u,%u,%u]> V0 = transpose(perm=pqv,x=vs)[name=string(\"V0\")];\n", batch_sc, k_eff, D];
        [m appendFormat:@"        tensor<fp16, [1,%u,%u,%u]> V  = mul(x=V0,y=sc_v)[name=string(\"V\")];\n", batch_sc, k_eff, D];
        [m appendFormat:@"        tensor<fp16, [1,%u,%u,%u]> sc = matmul(transpose_x=bF,transpose_y=bF,x=q1,y=KT)[name=string(\"sc\")];\n", batch_sc, bq, k_eff];
        [m appendFormat:@"        tensor<fp16, [1,%u,%u,%u]> pr = softmax(axis=ax_sm,x=sc)[name=string(\"pr\")];\n", batch_sc, bq, k_eff];
        [m appendFormat:@"        tensor<fp16, [1,%u,%u,%u]> ps = mul(x=pr,y=sc_p)[name=string(\"ps\")];\n", batch_sc, bq, k_eff];
        [m appendFormat:@"        tensor<fp16, [1,%u,%u,%u]> ov = matmul(transpose_x=bF,transpose_y=bF,x=ps,y=V)[name=string(\"ov\")];\n", batch_sc, bq, D];
        [m appendFormat:@"        tensor<fp16, [1,%u,%u,%u]> os = mul(x=ov,y=sc_o)[name=string(\"os\")];\n", batch_sc, bq, D];
        [m appendFormat:@"        tensor<fp16, [1,%u,%u,%u]> ot = transpose(perm=po,x=os)[name=string(\"ot\")];\n", D, batch_sc, bq];
        [m appendFormat:@"        tensor<fp16, [1,%u,1,%u]> out = reshape(shape=ro,x=ot)[name=string(\"out\")];\n", D, batch_sc * bq];
    } else {
        // Unrolled SRAM-locked super-cubes, with optional sub-tiling of bq into `sub_bq` chunks
        // so K and V are loaded ONCE per super-cube while [sub_bq, k_eff] stays <= ~1.5 MB SRAM!
        uint32_t sub_bq = bq;
        while (sub_bq > 128u && (size_t)sub_bq * (size_t)k_eff * 2u > 1600000u) {
            sub_bq /= 2u;
        }
        const uint32_t n_qsub = (bq + sub_bq - 1u) / sub_bq;

        [m appendFormat:@"        tensor<int32, [4]> sk = const()[name=string(\"sk\"), val=tensor<int32, [4]>([1,%u,1,%u])];\n", Dqk, k_eff];
        [m appendFormat:@"        tensor<int32, [4]> rk = const()[name=string(\"rk\"), val=tensor<int32, [4]>([1,1,%u,%u])];\n", Dqk, k_eff];
        [m appendFormat:@"        tensor<int32, [4]> sv = const()[name=string(\"sv\"), val=tensor<int32, [4]>([1,%u,1,%u])];\n", D, k_eff];
        [m appendFormat:@"        tensor<int32, [4]> rv = const()[name=string(\"rv\"), val=tensor<int32, [4]>([1,1,%u,%u])];\n", D, k_eff];

        NSMutableArray<NSString *> *outNames = [NSMutableArray arrayWithCapacity:batch_sc * n_qsub];
        for (uint32_t b = 0; b < batch_sc; ++b) {
            uint32_t base = b * sp_sc;
            [m appendFormat:@"        tensor<int32, [4]> bk_%u = const()[name=string(\"bk_%u\"), val=tensor<int32, [4]>([0,0,0,%u])];\n", b, b, base + bq];
            [m appendFormat:@"        tensor<int32, [4]> bv_%u = const()[name=string(\"bv_%u\"), val=tensor<int32, [4]>([0,0,0,%u])];\n", b, b, base + bq + k_eff];
            [m appendFormat:@"        tensor<fp16, [1,%u,1,%u]> ks_%u = slice_by_size(x=x,begin=bk_%u,size=sk)[name=string(\"ks_%u\")];\n", Dqk, k_eff, b, b, b];
            [m appendFormat:@"        tensor<fp16, [1,1,%u,%u]> KT_%u = reshape(shape=rk,x=ks_%u)[name=string(\"KT_%u\")];\n", Dqk, k_eff, b, b, b];
            [m appendFormat:@"        tensor<fp16, [1,%u,1,%u]> vs_%u = slice_by_size(x=x,begin=bv_%u,size=sv)[name=string(\"vs_%u\")];\n", D, k_eff, b, b, b];
            [m appendFormat:@"        tensor<fp16, [1,1,%u,%u]> VT_%u = reshape(shape=rv,x=vs_%u)[name=string(\"VT_%u\")];\n", D, k_eff, b, b, b];
            [m appendFormat:@"        tensor<fp16, [1,1,%u,%u]> V0_%u = transpose(perm=pm,x=VT_%u)[name=string(\"V0_%u\")];\n", k_eff, D, b, b, b];
            [m appendFormat:@"        tensor<fp16, [1,1,%u,%u]> V_%u  = mul(x=V0_%u,y=sc_v)[name=string(\"V_%u\")];\n", k_eff, D, b, b, b];

            for (uint32_t qs_i = 0; qs_i < n_qsub; ++qs_i) {
                uint32_t qoff = qs_i * sub_bq;
                uint32_t qc   = (qoff + sub_bq <= bq) ? sub_bq : (bq - qoff);
                [m appendFormat:@"        tensor<int32, [4]> bq_%u_%u = const()[name=string(\"bq_%u_%u\"), val=tensor<int32, [4]>([0,0,0,%u])];\n", b, qs_i, b, qs_i, base + qoff];
                [m appendFormat:@"        tensor<int32, [4]> sq_%u_%u = const()[name=string(\"sq_%u_%u\"), val=tensor<int32, [4]>([1,%u,1,%u])];\n", b, qs_i, b, qs_i, Dqk, qc];
                [m appendFormat:@"        tensor<int32, [4]> rq_%u_%u = const()[name=string(\"rq_%u_%u\"), val=tensor<int32, [4]>([1,1,%u,%u])];\n", b, qs_i, b, qs_i, Dqk, qc];
                [m appendFormat:@"        tensor<fp16, [1,%u,1,%u]> qs_%u_%u = slice_by_size(x=x,begin=bq_%u_%u,size=sq_%u_%u)[name=string(\"qs_%u_%u\")];\n", Dqk, qc, b, qs_i, b, qs_i, b, qs_i, b, qs_i];
                [m appendFormat:@"        tensor<fp16, [1,1,%u,%u]> q2_%u_%u = reshape(shape=rq_%u_%u,x=qs_%u_%u)[name=string(\"q2_%u_%u\")];\n", Dqk, qc, b, qs_i, b, qs_i, b, qs_i, b, qs_i];
                [m appendFormat:@"        tensor<fp16, [1,1,%u,%u]> q3_%u_%u = transpose(perm=pm,x=q2_%u_%u)[name=string(\"q3_%u_%u\")];\n", qc, Dqk, b, qs_i, b, qs_i, b, qs_i];
                [m appendFormat:@"        tensor<fp16, [1,1,%u,%u]> q4_%u_%u = mul(x=q3_%u_%u,y=sc_q)[name=string(\"q4_%u_%u\")];\n", qc, Dqk, b, qs_i, b, qs_i, b, qs_i];
                [m appendFormat:@"        tensor<fp16, [1,1,%u,%u]> sc_%u_%u = matmul(transpose_x=bF,transpose_y=bF,x=q4_%u_%u,y=KT_%u)[name=string(\"sc_%u_%u\")];\n", qc, k_eff, b, qs_i, b, qs_i, b, b, qs_i];
                [m appendFormat:@"        tensor<fp16, [1,1,%u,%u]> pr_%u_%u = softmax(axis=ax_sm,x=sc_%u_%u)[name=string(\"pr_%u_%u\")];\n", qc, k_eff, b, qs_i, b, qs_i, b, qs_i];
                [m appendFormat:@"        tensor<fp16, [1,1,%u,%u]> ps_%u_%u = mul(x=pr_%u_%u,y=sc_p)[name=string(\"ps_%u_%u\")];\n", qc, k_eff, b, qs_i, b, qs_i, b, qs_i];
                [m appendFormat:@"        tensor<fp16, [1,1,%u,%u]> ov_%u_%u = matmul(transpose_x=bF,transpose_y=bF,x=ps_%u_%u,y=V_%u)[name=string(\"ov_%u_%u\")];\n", qc, D, b, qs_i, b, qs_i, b, b, qs_i];
                [outNames addObject:[NSString stringWithFormat:@"ov_%u_%u", b, qs_i]];
            }
        }
        if (outNames.count == 1u) {
            [m appendFormat:@"        tensor<fp16, [1,1,%u,%u]> os = mul(x=%@,y=sc_o)[name=string(\"os\")];\n", bq, D, outNames[0]];
        } else {
            NSString *catList = [outNames componentsJoinedByString:@","];
            [m appendFormat:@"        tensor<fp16, [1,1,%u,%u]> oc = concat(axis=ax_cat,interleave=bF,values=(%@))[name=string(\"oc\")];\n", batch_sc * bq, D, catList];
            [m appendFormat:@"        tensor<fp16, [1,1,%u,%u]> os = mul(x=oc,y=sc_o)[name=string(\"os\")];\n", batch_sc * bq, D];
        }
        [m appendFormat:@"        tensor<fp16, [1,1,%u,%u]> ot = transpose(perm=pm,x=os)[name=string(\"ot\")];\n", D, batch_sc * bq];
        [m appendFormat:@"        tensor<fp16, [1,%u,1,%u]> out = reshape(shape=ro,x=ot)[name=string(\"out\")];\n", D, batch_sc * bq];
    }
    [m appendString:@"    } -> (out);\n}\n"];
    return m;
}

H3AneKernel *h3_ane_compile_dyn_sparse_attn(uint32_t head_dim, uint32_t bq,
                                            uint32_t k_eff, uint32_t batch_sc,
                                            int use_4d_batch,
                                            float inv_sqrt_d, float out_scale)
{
    ane_ensure_loaded();
    if (!g_ANEDesc || !g_ANEInMem || !g_ANEReq || !g_ANEIO) return NULL;
    if (bq == 0u || (bq & 63u) != 0u || k_eff == 0u || (k_eff & 31u) != 0u || batch_sc == 0u) return NULL;

    NSString *milStr = build_dyn_sparse_attn_mil(head_dim, bq, k_eff, batch_sc, use_4d_batch, inv_sqrt_d, out_scale);
    NSData *milData = [milStr dataUsingEncoding:NSUTF8StringEncoding];

    NSError *err = nil;
    id desc = ((id (*)(Class, SEL, id, id, id))objc_msgSend)(
        g_ANEDesc, @selector(modelWithMILText:weights:optionsPlist:), milData, @{}, nil);
    if (!desc) return NULL;

    id mdl = ((id (*)(Class, SEL, id))objc_msgSend)(
        g_ANEInMem, @selector(inMemoryModelWithDescriptor:), desc);
    if (!mdl) return NULL;

    id hx = ((id (*)(id, SEL))objc_msgSend)(mdl, @selector(hexStringIdentifier));
    NSString *td = [NSTemporaryDirectory() stringByAppendingPathComponent:hx];
    NSFileManager *fm = [NSFileManager defaultManager];
    [fm createDirectoryAtPath:[td stringByAppendingPathComponent:@"weights"]
        withIntermediateDirectories:YES attributes:nil error:nil];
    [milData writeToFile:[td stringByAppendingPathComponent:@"model.mil"] atomically:YES];

    BOOL ok = ((BOOL (*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
        mdl, @selector(compileWithQoS:options:error:), 21u, @{}, &err);
    if (!ok) {
        fprintf(stderr, "[ane_worker] sparse attn compile failed (D=%u bq=%u keff=%u b=%u 4d=%d): %s\n",
                head_dim, bq, k_eff, batch_sc, use_4d_batch, err ? [[err localizedDescription] UTF8String] : "unknown");
        [fm removeItemAtPath:td error:nil];
        return NULL;
    }
    ok = ((BOOL (*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
        mdl, @selector(loadWithQoS:options:error:), 21u, @{}, &err);
    if (!ok) {
        fprintf(stderr, "[ane_worker] sparse attn load failed: %s\n", err ? [[err localizedDescription] UTF8String] : "unknown");
        [fm removeItemAtPath:td error:nil];
        return NULL;
    }

    H3AneKernel *k = (H3AneKernel *)calloc(1, sizeof(H3AneKernel));
    k->model        = mdl;
    k->tmpDir       = td;
    k->ic_chunk     = head_dim;
    k->k_chunks     = batch_sc;
    k->oc           = head_dim;
    k->seq          = k_eff;
    k->sparse_bq    = bq;
    k->sparse_keff  = k_eff;
    k->sparse_batch = batch_sc;
    const uint32_t Dqk = ((head_dim + 2u + 15u) / 16u) * 16u;
    const size_t tot_sp = (size_t)batch_sc * (size_t)(bq + 2u * k_eff);
    k->in_bytes  = (size_t)Dqk * tot_sp * sizeof(__fp16);
    k->out_bytes = (size_t)head_dim * (size_t)(batch_sc * bq) * sizeof(__fp16);
    for (int s = 0; s < 2; ++s) {
        k->ioIn[s]  = create_1d_surface(k->in_bytes);
        k->ioOut[s] = create_1d_surface(k->out_bytes);
        id wIn  = ((id (*)(Class, SEL, IOSurfaceRef))objc_msgSend)(g_ANEIO, @selector(objectWithIOSurface:), k->ioIn[s]);
        id wOut = ((id (*)(Class, SEL, IOSurfaceRef))objc_msgSend)(g_ANEIO, @selector(objectWithIOSurface:), k->ioOut[s]);
        k->request[s] = ((id (*)(Class, SEL, id, id, id, id, id, id, id))objc_msgSend)(
            g_ANEReq,
            @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
            @[wIn], @[@0], @[wOut], @[@0], nil, nil, @0);
    }
    return k;
}

int h3_ane_run_attn_ear_heads(H3AneKernel *k,
                              const __fp16 *Q_hm, const __fp16 *K_hm, const __fp16 *V_hm,
                              const __fp16 *K_sum, const __fp16 *V_sum,
                              const float *ear_scores,
                              __fp16 *O_out,
                              uint32_t validS, uint32_t num_heads,
                              uint32_t pad_cubes, uint32_t pin_cubes,
                              uint32_t topk_cubes,
                              uint32_t h_begin, uint32_t h_end,
                              uint32_t prompt_k0, uint32_t prompt_k1, uint32_t prompt_q_end,
                              float prompt_gain)
{
    if (!k || !k->sparse_bq || h_begin >= h_end || validS == 0u) return -1;
    const uint32_t D        = k->ic_chunk;
    const uint32_t Dqk      = ((D + 2u + 15u) / 16u) * 16u;
    const uint32_t bq       = k->sparse_bq;
    const uint32_t k_eff    = k->sparse_keff;
    const uint32_t batch_sc = k->sparse_batch;
    const uint32_t G        = bq / 64u; // 64-token cubes per super-cube!
    const uint32_t real_cubes = (validS + 63u) / 64u;
    const uint32_t comp_cubes = (pin_cubes <= real_cubes) ? pin_cubes : real_cubes;
    const uint32_t n_pinned   = (real_cubes > comp_cubes) ? (real_cubes - comp_cubes) : 0u;
    const uint32_t vid_toks   = comp_cubes * 64u;
    const uint32_t n_sc       = (comp_cubes + G - 1u) / G;
    const size_t   sp_sc      = (size_t)bq + 2u * (size_t)k_eff;
    const size_t   tot_sp     = (size_t)batch_sc * sp_sc;
    const size_t   o_stride   = (size_t)num_heads * D;

    if (comp_cubes == 0u || comp_cubes > 1024u || batch_sc > 32u) return -1;
    uint32_t max_sel = (k_eff > comp_cubes) ? ((k_eff - comp_cubes) / 64u) : 0u;
    uint32_t n_sel = topk_cubes;
    if (n_sel > max_sel) n_sel = max_sel;
    if (n_sel > real_cubes) n_sel = real_cubes;
    if (n_sel <= n_pinned || n_sel > 256u) return -1;
    const uint32_t k_vid = n_sel - n_pinned;

    // Ensure L1-friendly transposed scratch: QT[D, comp_cubes*64], KT[D, real_cubes*64],
    // VT[D, real_cubes*64], KS_T[D, comp_cubes], VS_T[D, comp_cubes]
    const size_t q_sp  = (size_t)comp_cubes * 64u;
    const size_t kv_sp = (size_t)real_cubes * 64u;
    const size_t need_elems = (size_t)D * (q_sp + 2u * kv_sp + 2u * comp_cubes);
    const size_t need_bytes = need_elems * sizeof(__fp16);
    if (need_bytes > k->sparse_scratch_bytes) {
        free(k->sparse_scratch);
        k->sparse_scratch = (__fp16 *)h3_alloc_aligned(64, need_bytes);
        k->sparse_scratch_bytes = need_bytes;
    }
    __fp16 *QT   = k->sparse_scratch;
    __fp16 *KT   = QT + (size_t)D * q_sp;
    __fp16 *VT   = KT + (size_t)D * kv_sp;
    __fp16 *KS_T = VT + (size_t)D * kv_sp;
    __fp16 *VS_T = KS_T + (size_t)D * comp_cubes;

    const int   use_pg     = (prompt_gain != 0.0f && prompt_k0 < prompt_k1 && prompt_q_end >= vid_toks);
    const float sqrt_d     = sqrtf((float)D);
    const __fp16 pg_k_f16  = (__fp16)(prompt_gain * sqrt_d);
    const __fp16 mask_f16  = (__fp16)(-6.25f * sqrt_d); // 16.0 * (-6.25*sqrt(D)) / sqrt(D) = -100.0
    const __fp16 one_f16   = (__fp16)1.0f;
    const __fp16 sixt_f16  = (__fp16)16.0f;
    const __fp16 zero_f16  = (__fp16)0.0f;

    __fp16 cent_bias_f16[1024];
    for (uint32_t c = 0; c < comp_cubes; ++c) {
        uint32_t cnt = (c * 64u + 64u <= validS) ? 64u : (validS - c * 64u);
        cent_bias_f16[c] = (__fp16)(logf((float)(cnt > 0u ? cnt : 1u)) * sqrt_d);
    }

    // Zero unused channels D+2..Dqk-1 once on BOTH ping-pong slots!
    if (Dqk > D + 2u) {
        for (int sl = 0; sl < 2; ++sl) {
            IOSurfaceLock(k->ioIn[sl], 0, NULL);
            __fp16 *in0 = (__fp16 *)IOSurfaceGetBaseAddress(k->ioIn[sl]);
            memset(in0 + (size_t)(D + 2u) * tot_sp, 0, (size_t)(Dqk - D - 2u) * tot_sp * sizeof(__fp16));
            IOSurfaceUnlock(k->ioIn[sl], 0, NULL);
        }
    }

    typedef struct {
        uint32_t h;
        uint32_t nb;
        uint32_t qc0[32];
        uint32_t qcnt[32];
    } AneSparseSlotMeta;

    AneSparseSlotMeta meta[2];
    uint16_t sel_batch[32][256];
    uint32_t mask_batch[32][32];
    float    agg[1024];
    uint16_t ord[1024];
    const uint32_t exact_toks = n_sel * 64u;
    const uint32_t used_keys  = exact_toks + comp_cubes;
    const size_t   o_sp       = (size_t)batch_sc * bq;

    uint32_t prepped_h = UINT32_MAX;
    auto prep_head = [&](uint32_t h) {
        if (h == prepped_h) return;
        const __fp16 *Qh  = Q_hm  + (size_t)h * validS * D;
        const __fp16 *Kh  = K_hm  + (size_t)h * validS * D;
        const __fp16 *Vh  = V_hm  + (size_t)h * validS * D;
        const __fp16 *Ksh = K_sum + (size_t)h * pad_cubes * D;
        const __fp16 *Vsh = V_sum + (size_t)h * pad_cubes * D;
        ane_pack_matrix_t(Qh,  QT,   vid_toks, (uint32_t)q_sp,  D, q_sp);
        ane_pack_matrix_t(Kh,  KT,   validS,   (uint32_t)kv_sp, D, kv_sp);
        ane_pack_matrix_t(Vh,  VT,   validS,   (uint32_t)kv_sp, D, kv_sp);
        ane_pack_matrix_t(Ksh, KS_T, comp_cubes, comp_cubes,    D, comp_cubes);
        ane_pack_matrix_t(Vsh, VS_T, comp_cubes, comp_cubes,    D, comp_cubes);
        prepped_h = h;
    };

    auto gather_batch = [&](uint32_t h, uint32_t sc0, int sl) {
        prep_head(h);
        const float *eh = ear_scores + (size_t)h * pad_cubes * pad_cubes;
        const uint32_t nb = (sc0 + batch_sc <= n_sc) ? batch_sc : (n_sc - sc0);
        AneSparseSlotMeta *mt = &meta[sl];
        mt->h  = h;
        mt->nb = nb;

        for (uint32_t b = 0; b < batch_sc; ++b) {
            uint32_t sc = (b < nb) ? (sc0 + b) : (n_sc - 1u);
            uint32_t q0_c = sc * G;
            uint32_t q1_c = (q0_c + G <= comp_cubes) ? (q0_c + G) : comp_cubes;
            mt->qc0[b]  = q0_c;
            mt->qcnt[b] = q1_c - q0_c;
            memset(mask_batch[b], 0, sizeof(mask_batch[b]));

            float max_e = -1e30f;
            for (uint32_t c = q0_c; c < q1_c; ++c) {
                const float *er = eh + (size_t)c * pad_cubes;
                for (uint32_t kc = 0; kc < comp_cubes; ++kc) {
                    if (er[kc] > max_e) max_e = er[kc];
                }
            }
            for (uint32_t kc = 0; kc < comp_cubes; ++kc) agg[kc] = 0.0f;
            for (uint32_t c = q0_c; c < q1_c; ++c) {
                const float *er = eh + (size_t)c * pad_cubes;
                for (uint32_t kc = 0; kc < comp_cubes; ++kc) {
                    float diff = er[kc] - max_e;
                    if (diff > -36.0f) agg[kc] += exp2f(diff);
                }
            }
            for (uint32_t c = q0_c; c < q1_c; ++c) agg[c] = 1e30f;

            for (uint32_t kc = 0; kc < comp_cubes; ++kc) ord[kc] = (uint16_t)kc;
            for (uint32_t i = 0; i < k_vid && i < comp_cubes; ++i) {
                uint32_t best = i;
                float bv = agg[ord[i]];
                for (uint32_t j = i + 1u; j < comp_cubes; ++j) {
                    float v = agg[ord[j]];
                    if (v > bv) { bv = v; best = j; }
                }
                uint16_t tmp = ord[i]; ord[i] = ord[best]; ord[best] = tmp;
            }
            uint32_t wi = 0;
            for (uint32_t i = 0; i < k_vid && i < comp_cubes; ++i) {
                uint16_t kc = ord[i];
                sel_batch[b][wi++] = kc;
                mask_batch[b][kc >> 5u] |= (1u << (kc & 31u));
            }
            for (uint32_t kc = comp_cubes; kc < real_cubes; ++kc) {
                sel_batch[b][wi++] = (uint16_t)kc;
            }
        }

        IOSurfaceLock(k->ioIn[sl], 0, NULL);
        __fp16 *inp = (__fp16 *)IOSurfaceGetBaseAddress(k->ioIn[sl]);
        for (uint32_t d = 0; d < D; ++d) {
            __fp16 *drow = inp + (size_t)d * tot_sp;
            const __fp16 *qt_d  = QT   + (size_t)d * q_sp;
            const __fp16 *kt_d  = KT   + (size_t)d * kv_sp;
            const __fp16 *vt_d  = VT   + (size_t)d * kv_sp;
            const __fp16 *kst_d = KS_T + (size_t)d * comp_cubes;
            const __fp16 *vst_d = VS_T + (size_t)d * comp_cubes;

            for (uint32_t b = 0; b < batch_sc; ++b) {
                __fp16 *dq = drow + (size_t)b * sp_sc;
                __fp16 *dk = dq + bq;
                __fp16 *dv = dk + k_eff;

                uint32_t qtok0 = mt->qc0[b] * 64u;
                uint32_t qtokn = mt->qcnt[b] * 64u;
                memcpy(dq, qt_d + qtok0, (size_t)qtokn * sizeof(__fp16));
                if (qtokn < bq) memset(dq + qtokn, 0, (size_t)(bq - qtokn) * sizeof(__fp16));

                const uint16_t *sb = sel_batch[b];
                for (uint32_t ti = 0; ti < n_sel; ++ti) {
                    size_t off = (size_t)sb[ti] * 64u;
                    memcpy(dk + (size_t)ti * 64u, kt_d + off, 64u * sizeof(__fp16));
                    memcpy(dv + (size_t)ti * 64u, vt_d + off, 64u * sizeof(__fp16));
                }
                memcpy(dk + exact_toks, kst_d, (size_t)comp_cubes * sizeof(__fp16));
                memcpy(dv + exact_toks, vst_d, (size_t)comp_cubes * sizeof(__fp16));
                if (used_keys < k_eff) {
                    memset(dk + used_keys, 0, (size_t)(k_eff - used_keys) * sizeof(__fp16));
                    memset(dv + used_keys, 0, (size_t)(k_eff - used_keys) * sizeof(__fp16));
                }
            }
        }

        __fp16 *chBias = inp + (size_t)D * tot_sp;
        __fp16 *chMask = inp + (size_t)(D + 1u) * tot_sp;
        for (uint32_t b = 0; b < batch_sc; ++b) {
            __fp16 *bq_b = chBias + (size_t)b * sp_sc;
            __fp16 *bk_b = bq_b + bq;
            __fp16 *bv_b = bk_b + k_eff;
            __fp16 *mq_b = chMask + (size_t)b * sp_sc;
            __fp16 *mk_b = mq_b + bq;
            __fp16 *mv_b = mk_b + k_eff;

            for (uint32_t q = 0; q < bq; ++q) {
                bq_b[q] = one_f16;
                mq_b[q] = sixt_f16;
            }
            const uint16_t *sb = sel_batch[b];
            for (uint32_t ti = 0; ti < n_sel; ++ti) {
                uint32_t k0 = (uint32_t)sb[ti] * 64u;
                __fp16 *bkp = bk_b + (size_t)ti * 64u;
                __fp16 *mkp = mk_b + (size_t)ti * 64u;
                for (uint32_t j = 0; j < 64u; ++j) {
                    uint32_t ka = k0 + j;
                    if (ka < validS) {
                        bkp[j] = (use_pg && ka >= prompt_k0 && ka < prompt_k1) ? pg_k_f16 : zero_f16;
                        mkp[j] = zero_f16;
                    } else {
                        bkp[j] = zero_f16;
                        mkp[j] = mask_f16;
                    }
                }
            }
            for (uint32_t c = 0; c < comp_cubes; ++c) {
                int is_sel = (int)((mask_batch[b][c >> 5u] >> (c & 31u)) & 1u);
                bk_b[exact_toks + c] = is_sel ? zero_f16 : cent_bias_f16[c];
                mk_b[exact_toks + c] = is_sel ? mask_f16 : zero_f16;
            }
            for (uint32_t pad = used_keys; pad < k_eff; ++pad) {
                bk_b[pad] = zero_f16;
                mk_b[pad] = mask_f16;
            }
            memset(bv_b, 0, (size_t)k_eff * sizeof(__fp16));
            memset(mv_b, 0, (size_t)k_eff * sizeof(__fp16));
        }
        IOSurfaceUnlock(k->ioIn[sl], 0, NULL);
    };

    auto unpack_batch = [&](int sl) {
        const AneSparseSlotMeta *mt = &meta[sl];
        IOSurfaceLock(k->ioOut[sl], kIOSurfaceLockReadOnly, NULL);
        const __fp16 *op = (const __fp16 *)IOSurfaceGetBaseAddress(k->ioOut[sl]);
        for (uint32_t b = 0; b < mt->nb; ++b) {
            uint32_t qtok0 = mt->qc0[b] * 64u;
            uint32_t qtokn = mt->qcnt[b] * 64u;
            if (qtok0 + qtokn > validS) qtokn = (validS > qtok0) ? (validS - qtok0) : 0u;
            const uint32_t s8 = (qtokn / 8u) * 8u;
            const size_t b_off = (size_t)b * bq;
            for (uint32_t s = 0; s < s8; s += 8u) {
                for (uint32_t d = 0; d < D; d += 8u) {
                    ane_neon_transpose_8x8_f16(op + (size_t)d * o_sp + b_off + s, o_sp,
                                               O_out + (size_t)(qtok0 + s) * o_stride + (size_t)mt->h * D + d, o_stride);
                }
            }
            for (uint32_t s = s8; s < qtokn; ++s) {
                __fp16 *dst = O_out + (size_t)(qtok0 + s) * o_stride + (size_t)mt->h * D;
                for (uint32_t d = 0; d < D; ++d) dst[d] = op[(size_t)d * o_sp + b_off + s];
            }
        }
        IOSurfaceUnlock(k->ioOut[sl], kIOSurfaceLockReadOnly, NULL);
    };

    // Flatten (h, sc0) jobs into one seamless ping-pong stream across ALL heads!
    const uint32_t batches_per_h = (n_sc + batch_sc - 1u) / batch_sc;
    const uint32_t total_jobs    = (h_end - h_begin) * batches_per_h;
    if (total_jobs == 0u) return 0;

    gather_batch(h_begin, 0u, 0);
    int cur_slot = 0;
    ane_async_eval_launch(k, cur_slot);

    int has_done = 0;
    int done_slot = 0;

    for (uint32_t job = 0; job < total_jobs; ++job) {
        int next_slot = cur_slot ^ 1;
        if (has_done) {
            unpack_batch(done_slot);
            has_done = 0;
        }
        if (job + 1u < total_jobs) {
            uint32_t nj   = job + 1u;
            uint32_t nh   = h_begin + nj / batches_per_h;
            uint32_t nsc0 = (nj % batches_per_h) * batch_sc;
            gather_batch(nh, nsc0, next_slot);
        }
        int rc = ane_async_eval_wait();
        if (rc != 0) return rc;

        done_slot = cur_slot;
        has_done  = 1;

        if (job + 1u < total_jobs) {
            cur_slot = next_slot;
            ane_async_eval_launch(k, cur_slot);
        }
    }
    if (has_done) {
        unpack_batch(done_slot);
    }
    return 0;
}

void h3_ane_destroy(H3AneKernel *k) {
    if (!k) return;
    NSError *err = nil;
    ((BOOL (*)(id, SEL, unsigned int, NSError **))objc_msgSend)(
        k->model, @selector(unloadWithQoS:error:), 21u, &err);
    for (int s = 0; s < 2 * H3_ANE_MAX_PASSES; ++s) {
        if (k->ioIn[s])  CFRelease(k->ioIn[s]);
        if (k->ioOut[s]) CFRelease(k->ioOut[s]);
        k->request[s] = nil;
    }
    if (k->tmpDir) [[NSFileManager defaultManager] removeItemAtPath:k->tmpDir error:nil];
    free(k->sparse_scratch);
    k->model  = nil;
    k->tmpDir = nil;
    free(k);
}
