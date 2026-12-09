#import "ane_worker.h"
#include "h3_common.h"

#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <objc/runtime.h>
#import <objc/message.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct H3AneKernel {
    id           model;    // _ANEInMemoryModel
    id           request;  // _ANERequest
    IOSurfaceRef ioIn;
    IOSurfaceRef ioOut;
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
    k->ioIn      = create_1d_surface(k->in_bytes);
    k->ioOut     = create_1d_surface(k->out_bytes);

    id wIn  = ((id (*)(Class, SEL, IOSurfaceRef))objc_msgSend)(g_ANEIO, @selector(objectWithIOSurface:), k->ioIn);
    id wOut = ((id (*)(Class, SEL, IOSurfaceRef))objc_msgSend)(g_ANEIO, @selector(objectWithIOSurface:), k->ioOut);
    k->request = ((id (*)(Class, SEL, id, id, id, id, id, id, id))objc_msgSend)(
        g_ANEReq,
        @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
        @[wIn], @[@0], @[wOut], @[@0], nil, nil, @0);

    return k;
}

void h3_ane_load_x_only(H3AneKernel *k, const __fp16 *X, uint32_t ldX) {
    IOSurfaceLock(k->ioIn, 0, NULL);
    __fp16 *dst = (__fp16 *)IOSurfaceGetBaseAddress(k->ioIn);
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
    IOSurfaceUnlock(k->ioIn, 0, NULL);
}

void h3_ane_load_w_only(H3AneKernel *k, const __fp16 *W, uint32_t ldW) {
    IOSurfaceLock(k->ioIn, 0, NULL);
    __fp16 *dst = (__fp16 *)IOSurfaceGetBaseAddress(k->ioIn);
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
    IOSurfaceUnlock(k->ioIn, 0, NULL);
}

void h3_ane_load_inputs(H3AneKernel *k, const __fp16 *X, uint32_t ldX,
                        const __fp16 *W, uint32_t ldW)
{
    h3_ane_load_x_only(k, X, ldX);
    h3_ane_load_w_only(k, W, ldW);
}

int h3_ane_eval(H3AneKernel *k) {
    NSError *err = nil;
    BOOL ok = ((BOOL (*)(id, SEL, unsigned int, id, id, NSError **))objc_msgSend)(
        k->model, @selector(evaluateWithQoS:options:request:error:),
        21u, @{}, k->request, &err);
    if (!ok) {
        fprintf(stderr, "[ane_worker] eval failed: %s\n", err ? [[err localizedDescription] UTF8String] : "unknown");
        return -1;
    }
    return 0;
}

void h3_ane_read_output(H3AneKernel *k, __fp16 *Y, uint32_t ldY, int accumulate) {
    IOSurfaceLock(k->ioOut, kIOSurfaceLockReadOnly, NULL);
    const __fp16 *src = (const __fp16 *)IOSurfaceGetBaseAddress(k->ioOut);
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
    IOSurfaceUnlock(k->ioOut, kIOSurfaceLockReadOnly, NULL);
}

void *h3_ane_input_iosurface(H3AneKernel *k)  { return (void *)k->ioIn; }
void *h3_ane_output_iosurface(H3AneKernel *k) { return (void *)k->ioOut; }

void h3_ane_destroy(H3AneKernel *k) {
    if (!k) return;
    NSError *err = nil;
    ((BOOL (*)(id, SEL, unsigned int, NSError **))objc_msgSend)(
        k->model, @selector(unloadWithQoS:error:), 21u, &err);
    if (k->ioIn)  CFRelease(k->ioIn);
    if (k->ioOut) CFRelease(k->ioOut);
    if (k->tmpDir) [[NSFileManager defaultManager] removeItemAtPath:k->tmpDir error:nil];
    k->model   = nil;
    k->request = nil;
    k->tmpDir  = nil;
    free(k);
}
