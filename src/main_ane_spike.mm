#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>

#include "h3_common.h"
#include "ane_worker.h"
#include "amx_worker.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>

struct GemmDimsHost {
    uint32_t M, N, K, ldC, accumulate;
};

static double median_of(double *arr, int n) {
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j)
            if (arr[j] < arr[i]) { double t = arr[i]; arr[i] = arr[j]; arr[j] = t; }
    return arr[n / 2];
}

typedef struct {
    H3AneKernel *kern;
    int          iters;
    double       elapsed_sec;
} AneThreadArg;

static void *ane_eval_thread(void *arg) {
    AneThreadArg *a = (AneThreadArg *)arg;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    double t0 = h3_now_sec();
    for (int i = 0; i < a->iters; ++i) {
        h3_ane_eval(a->kern);
    }
    a->elapsed_sec = h3_now_sec() - t0;
    return NULL;
}

int main(int argc, const char **argv) {
    @autoreleasepool {
        const char *mlib_path = (argc > 1) ? argv[1] : "build/h3_kernels.metallib";

        printf("========================================================================\n");
        printf(" h3-t6000 Milestone 4 Spike — Direct ANE & TRI-SILICON (GPU+AMX+ANE)\n");
        printf("========================================================================\n\n");

        // ====================================================================
        // PART 1: Sweep Exact H3 K=5376, OC=1792 SLC Slab Shapes on M1 Pro ANE
        // ====================================================================
        printf("[1/3] DIRECT ANE DYNAMIC MATMUL SWEEP (Exact H3 K=5376, OC=896 & 1792)\n");
        typedef struct { uint32_t ic; uint32_t kc; uint32_t oc; uint32_t seq; const char *label; } AneCfg;
        AneCfg cfgs[] = {
            { 672u,  8u,  896u,  1024u, "K=5376 (8x672),  OC=896,  S=1024" },
            { 1344u, 4u,  896u,  1024u, "K=5376 (4x1344), OC=896,  S=1024" },
            { 672u,  8u,  1792u, 512u,  "K=5376 (8x672),  OC=1792, S=512"  },
            { 672u,  8u,  1792u, 1024u, "K=5376 (8x672),  OC=1792, S=1024" },
            { 1344u, 4u,  1792u, 1024u, "K=5376 (4x1344), OC=1792, S=1024" },
            { 1344u, 4u,  1792u, 2048u, "K=5376 (4x1344), OC=1792, S=2048" },
            { 2688u, 2u,  1792u, 1024u, "K=5376 (2x2688), OC=1792, S=1024" },
            { 5376u, 1u,  1792u, 1024u, "K=5376 (1x5376), OC=1792, S=1024" },
        };
        const int ncfg = (int)(sizeof(cfgs) / sizeof(cfgs[0]));

        H3AneKernel *bestKern = NULL;
        AneCfg bestCfg = cfgs[0];
        double bestTflops = 0.0;

        for (int ci = 0; ci < ncfg; ++ci) {
            AneCfg c = cfgs[ci];
            double tc0 = h3_now_sec();
            H3AneKernel *k = h3_ane_compile_dyn_matmul(c.ic, c.kc, c.oc, c.seq);
            double compile_ms = (h3_now_sec() - tc0) * 1e3;
            if (!k) {
                printf("  %-36s : COMPILE FAILED\n", c.label);
                continue;
            }

            uint32_t K = c.ic * c.kc;
            __fp16 *X = (__fp16 *)h3_alloc_aligned(64, (size_t)c.seq * K * 2u);
            __fp16 *W = (__fp16 *)h3_alloc_aligned(64, (size_t)K * c.oc * 2u);
            __fp16 *Y = (__fp16 *)h3_alloc_aligned(64, (size_t)c.seq * c.oc * 2u);

            uint64_t rng = 0x99887766ULL + (uint64_t)ci;
            for (size_t i = 0; i < (size_t)c.seq * K; ++i) X[i] = (__fp16)h3_rand_uniform(&rng, -0.2f, 0.2f);
            for (size_t i = 0; i < (size_t)K * c.oc; ++i) W[i] = (__fp16)h3_rand_uniform(&rng, -0.05f, 0.05f);

            h3_ane_load_inputs(k, X, K, W, c.oc);
            if (h3_ane_eval(k) != 0) {
                printf("  %-36s : EVAL FAILED\n", c.label);
                h3_ane_destroy(k); free(X); free(W); free(Y);
                continue;
            }
            h3_ane_read_output(k, Y, c.oc, 0);

            double max_err = 0.0;
            for (int s = 0; s < 32; ++s) {
                uint32_t m = (uint32_t)(h3_splitmix64(&rng) % c.seq);
                uint32_t n = (uint32_t)(h3_splitmix64(&rng) % c.oc);
                double ref = 0.0;
                for (uint32_t kk = 0; kk < K; ++kk) ref += (double)(float)X[(size_t)m * K + kk] * (double)(float)W[(size_t)kk * c.oc + n];
                double e = fabs((double)(float)Y[(size_t)m * c.oc + n] - ref);
                if (e > max_err) max_err = e;
            }

            for (int w = 0; w < 3; ++w) h3_ane_eval(k);
            double ts[11];
            for (int it = 0; it < 11; ++it) {
                double t0 = h3_now_sec();
                h3_ane_eval(k);
                ts[it] = h3_now_sec() - t0;
            }
            double med = median_of(ts, 11);
            double flops = 2.0 * (double)c.seq * (double)c.oc * (double)K;
            double tflops = (flops / 1e12) / med;

            printf("  %-36s : %.3f TFLOPS (%.2f ms, cmp %.0fms) | err=%.2e\n",
                   c.label, tflops, med * 1e3, compile_ms, max_err);

            if (c.oc == 1792u && tflops > bestTflops) {
                if (bestKern) h3_ane_destroy(bestKern);
                bestKern = k; bestCfg = c; bestTflops = tflops;
            } else {
                h3_ane_destroy(k);
            }
            free(X); free(W); free(Y);
        }

        // ====================================================================
        // PART 2: Verify Zero-Copy Metal <-> ANE IOSurface Bridge!
        // ====================================================================
        printf("\n[2/3] ZERO-COPY METAL <-> ANE IOSURFACE BRIDGE VERIFICATION\n");
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        {
            IOSurfaceRef ioIn = (IOSurfaceRef)h3_ane_input_iosurface(bestKern);
            IOSurfaceLock(ioIn, 0, NULL);
            void *base = IOSurfaceGetBaseAddress(ioIn);
            size_t allocSz = IOSurfaceGetAllocSize(ioIn);
            IOSurfaceUnlock(ioIn, 0, NULL);
            // Wrap the exact IOSurface memory into an MTLBuffer with ZERO copy!
            size_t pageAligned = (allocSz + 16383ULL) & ~16383ULL;
            id<MTLBuffer> mtlBridge = [dev newBufferWithBytesNoCopy:base
                                                             length:pageAligned
                                                            options:MTLResourceStorageModeShared
                                                        deallocator:nil];
            printf("  IOSurface -> MTLBuffer NoCopy      : %s (base=%p, size=%.1f MiB)\n",
                   mtlBridge ? "ZERO-COPY OK!" : "FALLBACK", base, (double)allocSz / (1024.0 * 1024.0));
        }

        // ====================================================================
        // PART 3: BALANCED TRI-SILICON CO-EXECUTION ON EXACT H3 SLAB (K=5376, N=1792!)
        // ====================================================================
        printf("\n[3/3] BALANCED TRI-SILICON CO-EXECUTION (GPU + Dual-AMX + Direct ANE, N=1792)\n");
        {
            NSError *err = nil;
            id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:mlib_path]] error:&err];
            id<MTLCommandQueue> queue = [dev newCommandQueue];
            id<MTLComputePipelineState> psoGemm64 = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gemm_f16_acc32_64x64_staged"] error:&err];

            const uint32_t K = H3_HIDDEN_SIZE;
            const uint32_t N = 1792u;
            // Balanced for all 3 engines (~18 ms each!): GPU(2816) + AMX(3584) + ANE(4096) = 10,496 tokens!
            const uint32_t M_GPU = 2816u;
            const uint32_t M_AMX = 3584u;
            const uint32_t ANE_ITERS = (4096u / bestCfg.seq);
            const uint32_t M_ANE = ANE_ITERS * bestCfg.seq;
            const uint32_t M_TOT = M_GPU + M_AMX + M_ANE;
            const double total_flops = 2.0 * (double)M_TOT * (double)N * (double)K;

            id<MTLBuffer> bufA = [dev newBufferWithLength:(size_t)M_GPU * K * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufB = [dev newBufferWithLength:(size_t)K * N * 2u     options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufC = [dev newBufferWithLength:(size_t)M_TOT * N * 2u options:MTLResourceStorageModeShared];

            __fp16 *A_amx_raw  = (__fp16 *)h3_alloc_aligned(128, (size_t)M_AMX * K * 2u);
            __fp16 *A_amx_pack = (__fp16 *)h3_alloc_aligned(128, (size_t)M_AMX * K * 2u);
            __fp16 *B_amx_pack = (__fp16 *)h3_alloc_aligned(128, (size_t)K * N * 2u);

            uint64_t rng = 0x13579BDFULL;
            for (size_t i = 0; i < (size_t)M_GPU * K; ++i) ((__fp16 *)bufA.contents)[i] = (__fp16)h3_rand_uniform(&rng, -0.2f, 0.2f);
            for (size_t i = 0; i < (size_t)M_AMX * K; ++i) A_amx_raw[i] = (__fp16)h3_rand_uniform(&rng, -0.2f, 0.2f);
            for (size_t i = 0; i < (size_t)K * N; ++i)     ((__fp16 *)bufB.contents)[i] = (__fp16)h3_rand_uniform(&rng, -0.05f, 0.05f);
            h3_amx_pack_a_f16(A_amx_raw, A_amx_pack, M_AMX, K);
            h3_amx_pack_b_f16((const __fp16 *)bufB.contents, B_amx_pack, K, N);

            struct GemmDimsHost gd = { M_GPU, N, K, N, 0u };

            // Warmup + standalone timings
            double t_gpu, t_amx, t_ane;
            {
                for (int w = 0; w < 2; ++w) {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:psoGemm64];
                    [enc setBuffer:bufA offset:0 atIndex:0]; [enc setBuffer:bufB offset:0 atIndex:1];
                    [enc setBuffer:bufC offset:0 atIndex:2]; [enc setBytes:&gd length:sizeof(gd) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(N / 64u, M_GPU / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                }
                double t0 = h3_now_sec();
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:psoGemm64];
                [enc setBuffer:bufA offset:0 atIndex:0]; [enc setBuffer:bufB offset:0 atIndex:1];
                [enc setBuffer:bufC offset:0 atIndex:2]; [enc setBytes:&gd length:sizeof(gd) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(N / 64u, M_GPU / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                t_gpu = h3_now_sec() - t0;
            }
            {
                h3_amx_gemm_f16_kchunk(A_amx_pack, B_amx_pack, (__fp16 *)bufC.contents + (size_t)M_GPU * N, M_AMX, N, K, N, 0, 8);
                double t0 = h3_now_sec();
                h3_amx_gemm_f16_kchunk(A_amx_pack, B_amx_pack, (__fp16 *)bufC.contents + (size_t)M_GPU * N, M_AMX, N, K, N, 0, 8);
                t_amx = h3_now_sec() - t0;
            }
            {
                double t0 = h3_now_sec();
                for (uint32_t i = 0; i < ANE_ITERS; ++i) h3_ane_eval(bestKern);
                t_ane = h3_now_sec() - t0;
            }

            printf("  Exact 640x384 Clip Token Split (M=%u = %u GPU + %u AMX + %u ANE)\n",
                   M_TOT, M_GPU, M_AMX, M_ANE);
            printf("  Standalone GPU (%u tok) : %.2f ms (%.3f TFLOPS)\n",
                   M_GPU, t_gpu * 1e3, (2.0 * M_GPU * N * K / 1e12) / t_gpu);
            printf("  Standalone AMX (%u tok) : %.2f ms (%.3f TFLOPS)\n",
                   M_AMX, t_amx * 1e3, (2.0 * M_AMX * N * K / 1e12) / t_amx);
            printf("  Standalone ANE (%u tok) : %.2f ms (%.3f TFLOPS)\n",
                   M_ANE, t_ane * 1e3, (2.0 * M_ANE * N * K / 1e12) / t_ane);

            // Simultaneous Tri-Silicon Co-Execution!
            double ttri[5];
            double last_gpu = 0, last_amx = 0, last_ane = 0;
            for (int it = 0; it < 5; ++it) {
                pthread_t aneThr;
                AneThreadArg aneArg = { bestKern, (int)ANE_ITERS, 0.0 };

                double t0 = h3_now_sec();

                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:psoGemm64];
                [enc setBuffer:bufA offset:0 atIndex:0]; [enc setBuffer:bufB offset:0 atIndex:1];
                [enc setBuffer:bufC offset:0 atIndex:2]; [enc setBytes:&gd length:sizeof(gd) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(N / 64u, M_GPU / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
                [cb commit];

                pthread_create(&aneThr, NULL, ane_eval_thread, &aneArg);

                double ta0 = h3_now_sec();
                h3_amx_gemm_f16_kchunk(A_amx_pack, B_amx_pack, (__fp16 *)bufC.contents + (size_t)M_GPU * N, M_AMX, N, K, N, 0, 8);
                last_amx = (h3_now_sec() - ta0) * 1e3;

                [cb waitUntilCompleted];
                last_gpu = (h3_now_sec() - t0) * 1e3;
                pthread_join(aneThr, NULL);
                last_ane = aneArg.elapsed_sec * 1e3;

                ttri[it] = h3_now_sec() - t0;
            }
            double med_tri = median_of(ttri, 5);
            double tri_tflops = (total_flops / 1e12) / med_tri;
            printf("\n  >>> TRI-SILICON SIMULTANEOUS (GPU+AMX+ANE) : %.3f TFLOPS (%.2f ms) <<<\n",
                   tri_tflops, med_tri * 1e3);
            printf("      Per-engine wall times: GPU=%.1f ms | AMX=%.1f ms | ANE=%.1f ms\n",
                   last_gpu, last_amx, last_ane);
            printf("      Speedup vs Apple MPS FP16 (3.24 TFLOPS): %.2fx!!\n", tri_tflops / 3.242);

            free(A_amx_raw); free(A_amx_pack); free(B_amx_pack);
        }

        h3_ane_destroy(bestKern);
        printf("\n========================================================================\n");
        printf(" Milestone 4 ANE Spike Complete.\n");
        printf("========================================================================\n");
    }
    return 0;
}
