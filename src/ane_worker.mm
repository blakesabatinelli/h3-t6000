#import "ane_worker.h"
#include "h3_common.h"

#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <objc/runtime.h>
#import <objc/message.h>
#include <dlfcn.h>
#include <arm_neon.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct H3AneKernel {
    id           model;       // _ANEInMemoryModel
    id           request[2];  // Ping-pong _ANERequest slots (0 and 1)
    IOSurfaceRef ioIn[2];
    IOSurfaceRef ioOut[2];
    NSString    *tmpDir;
    uint32_t     ic_chunk;
    uint32_t     k_chunks;
    uint32_t     oc;
    uint32_t     seq;
    size_t       in_bytes;
    size_t       out_bytes;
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

// Generate weight-free MIL program for dynamic K-chunked matmul:
//   Input:  [1, ic_chunk, 1, k_chunks * (seq + oc)] fp16
//   Output: [1, oc, 1, seq] fp16 = sum_{c=0..k_chunks-1} X_c @ W_c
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
    [m appendString:@"        tensor<int32, [4]> pm = const()[name=string(\"pm\"), val=tensor<int32, [4]>([0,1,3,2])];\n"];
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
        [m appendFormat:@"        tensor<fp16, [1,1,%u,%u]> a3_%u = transpose(perm=pm,x=a2_%u)[name=string(\"a3_%u\")];\n", seq, ic, c, c, c];
        [m appendFormat:@"        tensor<fp16, [1,1,%u,%u]> W_%u = reshape(shape=rw,x=wt_%u)[name=string(\"W_%u\")];\n", ic, oc, c, c, c];
        [m appendFormat:@"        tensor<fp16, [1,1,%u,%u]> yh_%u = matmul(transpose_x=bF,transpose_y=bF,x=a3_%u,y=W_%u)[name=string(\"yh_%u\")];\n", seq, oc, c, c, c, c];
        if (c == 1u) {
            [m appendFormat:@"        tensor<fp16, [1,1,%u,%u]> acc_1 = add(x=yh_0,y=yh_1)[name=string(\"add_1\")];\n", seq, oc];
        } else if (c > 1u) {
            [m appendFormat:@"        tensor<fp16, [1,1,%u,%u]> acc_%u = add(x=acc_%u,y=yh_%u)[name=string(\"add_%u\")];\n",
             seq, oc, c, c - 1u, c, c];
        }
    }

    if (k_chunks == 1u) {
        [m appendFormat:@"        tensor<fp16, [1,1,%u,%u]> yt = transpose(perm=pm,x=yh_0)[name=string(\"yt\")];\n", oc, seq];
    } else {
        uint32_t last = k_chunks - 1u;
        [m appendFormat:@"        tensor<fp16, [1,1,%u,%u]> yt = transpose(perm=pm,x=acc_%u)[name=string(\"yt\")];\n", oc, seq, last];
    }
    [m appendFormat:@"        tensor<fp16, [1,%u,1,%u]> out = reshape(shape=ro,x=yt)[name=string(\"out\")];\n", oc, seq];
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

int h3_ane_eval_slot(H3AneKernel *k, int slot) {
    NSError *err = nil;
    BOOL ok = ((BOOL (*)(id, SEL, unsigned int, id, id, NSError **))objc_msgSend)(
        k->model, @selector(evaluateWithQoS:options:request:error:),
        21u, @{}, k->request[slot & 1], &err);
    if (!ok) {
        fprintf(stderr, "[ane_worker] eval(slot=%d) failed: %s\n", slot & 1, err ? [[err localizedDescription] UTF8String] : "unknown");
        return -1;
    }
    return 0;
}

int h3_ane_eval(H3AneKernel *k) {
    return h3_ane_eval_slot(k, 0);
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

void *h3_ane_input_iosurface_slot(H3AneKernel *k, int slot)  { return (void *)k->ioIn[slot & 1]; }
void *h3_ane_output_iosurface_slot(H3AneKernel *k, int slot) { return (void *)k->ioOut[slot & 1]; }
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

    // Populate augmented Q/K channels (D = prompt-gain, D+1 = padding mask, D+2..Dqk-1 = 0) once!
    const uint32_t Dqk = ((D + 2u + 15u) / 16u) * 16u;
    IOSurfaceLock(k->ioIn[0], 0, NULL);
    __fp16 *in0 = (__fp16 *)IOSurfaceGetBaseAddress(k->ioIn[0]);
    __fp16 *chPg   = in0 + (size_t)D * tot_sp;
    __fp16 *chMask = in0 + (size_t)(D + 1u) * tot_sp;
    if (Dqk > D + 2u) {
        memset(in0 + (size_t)(D + 2u) * tot_sp, 0, (size_t)(Dqk - D - 2u) * tot_sp * sizeof(__fp16));
    }
    const int use_pg = (prompt_gain != 0.0f && prompt_k0 < prompt_k1);
    const float pg_k_val = prompt_gain * sqrtf((float)D);
    const float mask_k_val = -6.25f * sqrtf((float)D); // 16.0 * (-6.25*sqrt(D)) / sqrt(D) = -100.0 logit!
    for (uint32_t s = 0; s < S; ++s) {
        chPg[s]           = (__fp16)((use_pg && s < prompt_q_end) ? 1.0f : 0.0f);
        chPg[S + s]       = (__fp16)((use_pg && s >= prompt_k0 && s < prompt_k1) ? pg_k_val : 0.0f);
        chPg[2u * S + s]  = (__fp16)0.0f;
        chMask[s]         = (__fp16)16.0f;
        chMask[S + s]     = (__fp16)((s < validS) ? 0.0f : mask_k_val);
        chMask[2u * S + s]= (__fp16)0.0f;
    }
    IOSurfaceUnlock(k->ioIn[0], 0, NULL);

    for (uint32_t h = h_begin; h < h_end; ++h) {
        const __fp16 *Qh = Q_hm + (size_t)h * validS * D;
        const __fp16 *Kh = K_hm + (size_t)h * validS * D;
        const __fp16 *Vh = V_hm + (size_t)h * validS * D;

        IOSurfaceLock(k->ioIn[0], 0, NULL);
        __fp16 *inp = (__fp16 *)IOSurfaceGetBaseAddress(k->ioIn[0]);
        ane_pack_matrix_t(Qh, inp,            validS, S, D, tot_sp);
        ane_pack_matrix_t(Kh, inp + S,        validS, S, D, tot_sp);
        ane_pack_matrix_t(Vh, inp + 2u * S,   validS, S, D, tot_sp);
        IOSurfaceUnlock(k->ioIn[0], 0, NULL);

        int rc = h3_ane_eval_slot(k, 0);
        if (rc != 0) return rc;

        // Unpack O^T [D, S] -> O_out[validS, num_heads * D] at head offset h * D via NEON 8x8 transpose!
        IOSurfaceLock(k->ioOut[0], kIOSurfaceLockReadOnly, NULL);
        const __fp16 *op = (const __fp16 *)IOSurfaceGetBaseAddress(k->ioOut[0]);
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
        IOSurfaceUnlock(k->ioOut[0], kIOSurfaceLockReadOnly, NULL);
    }
    return 0;
}

void h3_ane_destroy(H3AneKernel *k) {
    if (!k) return;
    NSError *err = nil;
    ((BOOL (*)(id, SEL, unsigned int, NSError **))objc_msgSend)(
        k->model, @selector(unloadWithQoS:error:), 21u, &err);
    for (int s = 0; s < 2; ++s) {
        if (k->ioIn[s])  CFRelease(k->ioIn[s]);
        if (k->ioOut[s]) CFRelease(k->ioOut[s]);
        k->request[s] = nil;
    }
    if (k->tmpDir) [[NSFileManager defaultManager] removeItemAtPath:k->tmpDir error:nil];
    k->model  = nil;
    k->tmpDir = nil;
    free(k);
}
