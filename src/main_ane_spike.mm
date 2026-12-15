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

        // ====================================================================
        // PART 4: DIRECT ANE EXACT DENSE FLASHATTENTION-2 SPIKE (DiT + VAE!)
        //   Tests exact padding mask (validS < S_pad) + prompt logit gain + realistic peaked Q/K/V!
        // ====================================================================
        printf("\n[4/4] DIRECT ANE EXACT DENSE FLASHATTENTION-2 SPIKE (Mask + PromptGain + Peaked QKV)\n");
        {
            typedef struct { uint32_t D; uint32_t S; uint32_t validS; uint32_t bq; uint32_t kvc; const char *label; } AttnCfg;
            AttnCfg acfgs[] = {
                { 128u, 9472u, 9412u, 1184u, 1u, "DiT S=9412/9472 BQ=1184 kvc=1" },
                { 128u, 9472u, 9412u, 2368u, 1u, "DiT S=9412/9472 BQ=2368 kvc=1" },
                { 64u,  1824u, 1797u, 1824u, 1u, "VAE S=1797/1824 BQ=1824 kvc=1" },
                { 64u,  1824u, 1797u, 608u,  1u, "VAE S=1797/1824 BQ=608  kvc=1" },
                // Small query blocks: score tensor (BQ x S x 2 B) at or under the ~2 MB ANE working set
                { 64u,  1824u, 1797u, 512u,  1u, "VAE S=1797/1824 BQ=512  kvc=1" },
                { 64u,  1824u, 1797u, 96u,   1u, "VAE S=1797/1824 BQ=96   kvc=1" },
                { 128u, 9472u, 9412u, 256u,  1u, "DiT S=9412/9472 BQ=256  kvc=1" },
                { 128u, 9472u, 9412u, 128u,  1u, "DiT S=9412/9472 BQ=128  kvc=1" },
                { 128u, 9472u, 9412u, 96u,   1u, "DiT S=9412/9472 BQ=96   kvc=1" },
                { 128u, 9472u, 9412u, 64u,   1u, "DiT S=9412/9472 BQ=64   kvc=1" },
            };
            const int nac = (int)(sizeof(acfgs) / sizeof(acfgs[0]));
            for (int ci = 0; ci < nac; ++ci) {
                AttnCfg c = acfgs[ci];
                float inv_sd = 1.0f / sqrtf((float)c.D);
                float out_sc = (c.D == 128u) ? (1.0f / 64.0f) : 1.0f;
                float p_gain = (c.D == 128u) ? 0.25f : 0.0f;
                uint32_t pk0 = (c.D == 128u) ? 9288u : 0u;
                uint32_t pk1 = (c.D == 128u) ? 9400u : 0u;
                uint32_t pqe = (c.D == 128u) ? 8880u : 0u;

                double tc0 = h3_now_sec();
                H3AneKernel *ak = h3_ane_compile_dyn_attn_ex(c.D, c.S, c.bq, c.kvc, 0, inv_sd, out_sc);
                double cmp_ms = (h3_now_sec() - tc0) * 1e3;
                if (!ak) {
                    printf("  %-32s : COMPILE FAILED\n", c.label);
                    continue;
                }
                const uint32_t H = 2u;
                __fp16 *Q = (__fp16 *)h3_alloc_aligned(64, (size_t)H * c.validS * c.D * 2u);
                __fp16 *K = (__fp16 *)h3_alloc_aligned(64, (size_t)H * c.validS * c.D * 2u);
                __fp16 *V = (__fp16 *)h3_alloc_aligned(64, (size_t)H * c.validS * c.D * 2u);
                __fp16 *O = (__fp16 *)h3_alloc_aligned(64, (size_t)c.validS * H * c.D * 2u);

                // Realistic peaked cluster Q/K/V (simulating real DiT/VAE attention distributions!)
                uint64_t rng = 0xAA112233ULL + (uint64_t)ci;
                for (uint32_t h = 0; h < H; ++h) {
                    for (uint32_t s = 0; s < c.validS; ++s) {
                        uint32_t grp = s / 64u;
                        uint64_t grng = 0x10000ULL * (h + 1u) + grp * 7919ULL;
                        for (uint32_t d = 0; d < c.D; ++d) {
                            float base = h3_rand_uniform(&grng, -1.2f, 1.2f);
                            Q[((size_t)h * c.validS + s) * c.D + d] = (__fp16)(base + h3_rand_uniform(&rng, -0.3f, 0.3f));
                            K[((size_t)h * c.validS + s) * c.D + d] = (__fp16)(base + h3_rand_uniform(&rng, -0.3f, 0.3f));
                            V[((size_t)h * c.validS + s) * c.D + d] = (__fp16)(h3_rand_uniform(&rng, -4.0f, 4.0f));
                        }
                    }
                }

                int rc = h3_ane_run_attn_heads(ak, Q, K, V, O, c.validS, H, 0u, H, pk0, pk1, pqe, p_gain);
                if (rc != 0) {
                    printf("  %-32s : EVAL FAILED\n", c.label);
                    free(Q); free(K); free(V); free(O); h3_ane_destroy(ak);
                    continue;
                }

                // Verify exact FP64 reference across video + audio/text query rows!
                double sq_e = 0.0, sq_r = 0.0;
                double *sc_tmp = (double *)malloc(c.validS * sizeof(double));
                uint32_t test_qs[8] = { 0u, 17u, 1200u, c.validS / 2u, c.validS - 300u, c.validS - 50u, c.validS - 2u, c.validS - 1u };
                for (int ti = 0; ti < 8; ++ti) {
                    uint32_t q = test_qs[ti];
                    uint32_t h = (uint32_t)(ti & 1);
                    const __fp16 *qh = Q + ((size_t)h * c.validS + q) * c.D;
                    double smax = -1e30, ssum = 0.0;
                    for (uint32_t k = 0; k < c.validS; ++k) {
                        const __fp16 *kh = K + ((size_t)h * c.validS + k) * c.D;
                        double dot = 0.0;
                        for (uint32_t d = 0; d < c.D; ++d) dot += (double)(float)qh[d] * (double)(float)kh[d];
                        double sc = dot * (double)inv_sd;
                        if (p_gain != 0.0f && q < pqe && k >= pk0 && k < pk1) sc += (double)p_gain;
                        sc_tmp[k] = sc;
                        if (sc > smax) smax = sc;
                    }
                    for (uint32_t k = 0; k < c.validS; ++k) { sc_tmp[k] = exp(sc_tmp[k] - smax); ssum += sc_tmp[k]; }
                    for (uint32_t d = 0; d < c.D; ++d) {
                        double acc = 0.0;
                        for (uint32_t k = 0; k < c.validS; ++k)
                            acc += (sc_tmp[k] / ssum) * (double)(float)V[((size_t)h * c.validS + k) * c.D + d];
                        double ref = acc * (double)out_sc;
                        double got = (double)(float)O[((size_t)q * H + h) * c.D + d];
                        sq_e += (got - ref) * (got - ref);
                        sq_r += ref * ref;
                    }
                }
                free(sc_tmp);

                // Benchmark pack+eval+unpack vs pure eval!
                double ts[5], te[5];
                for (int it = 0; it < 5; ++it) {
                    double t0 = h3_now_sec();
                    h3_ane_run_attn_heads(ak, Q, K, V, O, c.validS, H, 0u, H, pk0, pk1, pqe, p_gain);
                    ts[it] = (h3_now_sec() - t0) / (double)H;
                    double e0 = h3_now_sec();
                    h3_ane_eval_slot(ak, 0);
                    te[it] = h3_now_sec() - e0;
                }
                double med = median_of(ts, 5);
                double mede = median_of(te, 5);
                double flops = 4.0 * (double)c.validS * (double)c.validS * (double)c.D;
                printf("  %-32s : %6.2f ms/head (eval=%5.2f ms, %5.2f TFLOPS, cmp %4.0fms) | rel_l2=%.2e\n",
                       c.label, med * 1e3, mede * 1e3, (flops / 1e12) / med, cmp_ms, sqrt(sq_e / (sq_r + 1e-18)));
                free(Q); free(K); free(V); free(O);
                h3_ane_destroy(ak);
            }
        }

        // ====================================================================
        // PART 5: DIRECT ANE GATHERED SVG-EAR SPARSE ATTENTION SPIKE!
        //   Wakes up Direct ANE on all 46 sparse DiT blocks (G=4 super-cube + centroid compensation)!
        // ====================================================================
        printf("\n[5/5] DIRECT ANE GATHERED SVG-EAR SPARSE ATTENTION SPIKE (S=9408, Centroids + PromptGain)\n");
        {
            const uint32_t D = 128u, validS = 9400u, H = 2u;
            const uint32_t real_cubes = (validS + 63u) / 64u; // 147
            const uint32_t pad_cubes  = ((real_cubes + 63u) / 64u) * 64u; // 192
            const uint32_t pin_cubes  = 8880u / 64u; // 138 video cubes
            const uint32_t pk0 = 9294u, pk1 = 9395u, pqe = 8880u;
            const float inv_sd = 1.0f / sqrtf((float)D);
            const float out_sc = 1.0f / 64.0f;
            const float p_gain = 0.25f;

            __fp16 *Q    = (__fp16 *)h3_alloc_aligned(64, (size_t)H * validS * D * 2u);
            __fp16 *K    = (__fp16 *)h3_alloc_aligned(64, (size_t)H * validS * D * 2u);
            __fp16 *V    = (__fp16 *)h3_alloc_aligned(64, (size_t)H * validS * D * 2u);
            __fp16 *Ksum = (__fp16 *)h3_alloc_aligned(64, (size_t)H * pad_cubes * D * 2u);
            __fp16 *Vsum = (__fp16 *)h3_alloc_aligned(64, (size_t)H * pad_cubes * D * 2u);
            float  *ear  = (float  *)h3_alloc_aligned(64, (size_t)H * pad_cubes * pad_cubes * sizeof(float));
            __fp16 *O    = (__fp16 *)h3_alloc_aligned(64, (size_t)validS * H * D * 2u);
            memset(Ksum, 0, (size_t)H * pad_cubes * D * 2u);
            memset(Vsum, 0, (size_t)H * pad_cubes * D * 2u);

            uint64_t rng = 0x55AA1234ULL;
            for (uint32_t h = 0; h < H; ++h) {
                for (uint32_t s = 0; s < validS; ++s) {
                    uint32_t grp = s / 64u;
                    uint64_t grng = 0x20000ULL * (h + 1u) + grp * 7919ULL;
                    for (uint32_t d = 0; d < D; ++d) {
                        float base = h3_rand_uniform(&grng, -1.0f, 1.0f);
                        Q[((size_t)h * validS + s) * D + d] = (__fp16)(base + h3_rand_uniform(&rng, -0.35f, 0.35f));
                        K[((size_t)h * validS + s) * D + d] = (__fp16)(base + h3_rand_uniform(&rng, -0.35f, 0.35f));
                        V[((size_t)h * validS + s) * D + d] = (__fp16)(h3_rand_uniform(&rng, -4.0f, 4.0f));
                    }
                }
                for (uint32_t c = 0; c < pin_cubes; ++c) {
                    for (uint32_t d = 0; d < D; ++d) {
                        float ks = 0.0f, vs = 0.0f;
                        for (uint32_t j = 0; j < 64u; ++j) {
                            ks += (float)K[((size_t)h * validS + c * 64u + j) * D + d];
                            vs += (float)V[((size_t)h * validS + c * 64u + j) * D + d];
                        }
                        Ksum[((size_t)h * pad_cubes + c) * D + d] = (__fp16)(ks / 64.0f);
                        Vsum[((size_t)h * pad_cubes + c) * D + d] = (__fp16)(vs / 64.0f);
                    }
                }
                for (uint32_t qc = 0; qc < pin_cubes; ++qc) {
                    for (uint32_t kc = 0; kc < pin_cubes; ++kc) {
                        float dist = fabsf((float)qc - (float)kc);
                        ear[((size_t)h * pad_cubes + qc) * pad_cubes + kc] = 10.0f - 0.15f * dist + h3_rand_uniform(&rng, -1.0f, 1.0f);
                    }
                }
            }

            typedef struct { uint32_t bq; uint32_t keff; uint32_t topk; uint32_t bsc; int use4d; const char *label; } SpCfg;
            SpCfg scfgs[] = {
                { 256u,  3232u, 48u, 4u, 0, "G=4  K=48 keff=3232 B=4 (55MB)" },
                { 768u,  3744u, 56u, 2u, 0, "G=12 K=56 keff=3744 B=2 (22MB)" },
                { 768u,  3744u, 56u, 3u, 0, "G=12 K=56 keff=3744 B=3 (22MB)" },
                { 768u,  3744u, 56u, 4u, 0, "G=12 K=56 keff=3744 B=4 (22MB)" },
                { 1152u, 4000u, 60u, 2u, 0, "G=18 K=60 keff=4000 B=2 (16MB)" },
                { 1536u, 4512u, 68u, 2u, 0, "G=24 K=68 keff=4512 B=2 (13MB)" },
                { 1536u, 4512u, 68u, 3u, 0, "G=24 K=68 keff=4512 B=3 (13MB)" },
                { 2240u, 5024u, 76u, 2u, 0, "G=35 K=76 keff=5024 B=2 (10MB)" },
                { 2240u, 5024u, 76u, 4u, 0, "G=35 K=76 keff=5024 B=4 (10MB)" },
            };
            const int nsc = (int)(sizeof(scfgs) / sizeof(scfgs[0]));
            for (int ci = 0; ci < nsc; ++ci) {
                SpCfg c = scfgs[ci];
                double tc0 = h3_now_sec();
                H3AneKernel *sk = h3_ane_compile_dyn_sparse_attn(D, c.bq, c.keff, c.bsc, c.use4d, inv_sd, out_sc);
                double cmp_ms = (h3_now_sec() - tc0) * 1e3;
                if (!sk) {
                    printf("  %-32s : COMPILE FAILED\n", c.label);
                    continue;
                }
                int rc = h3_ane_run_attn_ear_heads(sk, Q, K, V, Ksum, Vsum, ear, O,
                                                   validS, H, pad_cubes, pin_cubes, c.topk,
                                                   0u, H, pk0, pk1, pqe, p_gain);
                if (rc != 0) {
                    printf("  %-32s : EVAL FAILED\n", c.label);
                    h3_ane_destroy(sk);
                    continue;
                }

                // Verify exact FP64 SVG-EAR parity on 4 video query rows across both heads!
                double sq_e = 0.0, sq_r = 0.0;
                const uint32_t G = c.bq / 64u;
                const uint32_t n_pinned = real_cubes - pin_cubes;
                const uint32_t k_vid = c.topk - n_pinned;
                uint32_t test_qs[4] = { 0u, 77u, 4096u, pin_cubes * 64u - 5u };
                for (int ti = 0; ti < 4; ++ti) {
                    uint32_t q = test_qs[ti];
                    uint32_t h = (uint32_t)(ti & 1);
                    uint32_t sc_idx = (q / 64u) / G;
                    uint32_t q0_c = sc_idx * G;
                    uint32_t q1_c = (q0_c + G <= pin_cubes) ? (q0_c + G) : pin_cubes;
                    const float *eh = ear + (size_t)h * pad_cubes * pad_cubes;
                    float max_e = -1e30f;
                    for (uint32_t cc = q0_c; cc < q1_c; ++cc)
                        for (uint32_t kc = 0; kc < pin_cubes; ++kc)
                            if (eh[(size_t)cc * pad_cubes + kc] > max_e) max_e = eh[(size_t)cc * pad_cubes + kc];
                    float agg[256] = {};
                    for (uint32_t cc = q0_c; cc < q1_c; ++cc)
                        for (uint32_t kc = 0; kc < pin_cubes; ++kc) {
                            float diff = eh[(size_t)cc * pad_cubes + kc] - max_e;
                            if (diff > -36.0f) agg[kc] += exp2f(diff);
                        }
                    for (uint32_t cc = q0_c; cc < q1_c; ++cc) agg[cc] = 1e30f;
                    uint16_t ord[256];
                    for (uint32_t kc = 0; kc < pin_cubes; ++kc) ord[kc] = (uint16_t)kc;
                    for (uint32_t i = 0; i < k_vid; ++i) {
                        uint32_t best = i;
                        for (uint32_t j = i + 1u; j < pin_cubes; ++j)
                            if (agg[ord[j]] > agg[ord[best]]) best = j;
                        uint16_t tmp = ord[i]; ord[i] = ord[best]; ord[best] = tmp;
                    }
                    uint8_t sel_m[256] = {};
                    for (uint32_t i = 0; i < k_vid; ++i) sel_m[ord[i]] = 1;

                    // Compute exact FP64 softmax over selected exact tokens + unselected centroids
                    const __fp16 *qh = Q + ((size_t)h * validS + q) * D;
                    double *scs  = (double *)malloc(8192u * sizeof(double));
                    double *vs_d = (double *)malloc(8192u * 128u * sizeof(double));
                    uint32_t nk = 0;
                    double smax = -1e30;
                    for (uint32_t kc = 0; kc < real_cubes; ++kc) {
                        if (kc < pin_cubes && !sel_m[kc]) continue;
                        for (uint32_t j = 0; j < 64u; ++j) {
                            uint32_t ka = kc * 64u + j;
                            if (ka >= validS) break;
                            const __fp16 *kh = K + ((size_t)h * validS + ka) * D;
                            const __fp16 *vh = V + ((size_t)h * validS + ka) * D;
                            double dot = 0.0;
                            for (uint32_t d = 0; d < D; ++d) { dot += (double)(float)qh[d] * (double)(float)kh[d]; vs_d[(size_t)nk * 128u + d] = (double)(float)vh[d]; }
                            double s = dot * (double)inv_sd;
                            if (ka >= pk0 && ka < pk1) s += (double)p_gain;
                            scs[nk] = s; if (s > smax) smax = s;
                            nk++;
                        }
                    }
                    for (uint32_t kc = 0; kc < pin_cubes; ++kc) {
                        if (sel_m[kc]) continue;
                        const __fp16 *kh = Ksum + ((size_t)h * pad_cubes + kc) * D;
                        const __fp16 *vh = Vsum + ((size_t)h * pad_cubes + kc) * D;
                        double dot = 0.0;
                        for (uint32_t d = 0; d < D; ++d) { dot += (double)(float)qh[d] * (double)(float)kh[d]; vs_d[(size_t)nk * 128u + d] = (double)(float)vh[d]; }
                        double s = dot * (double)inv_sd + log(64.0);
                        scs[nk] = s; if (s > smax) smax = s;
                        nk++;
                    }
                    double ssum = 0.0;
                    for (uint32_t i = 0; i < nk; ++i) { scs[i] = exp(scs[i] - smax); ssum += scs[i]; }
                    for (uint32_t d = 0; d < D; ++d) {
                        double acc = 0.0;
                        for (uint32_t i = 0; i < nk; ++i) acc += (scs[i] / ssum) * vs_d[(size_t)i * 128u + d];
                        double ref = acc * (double)out_sc;
                        double got = (double)(float)O[((size_t)q * H + h) * D + d];
                        sq_e += (got - ref) * (got - ref);
                        sq_r += ref * ref;
                    }
                    free(scs); free(vs_d);
                }

                // Benchmark full head time (transpose + route + gather + ANE eval + unpack) vs pure ANE eval!
                const uint32_t n_sc_tot = (pin_cubes + G - 1u) / G;
                const uint32_t n_calls  = (n_sc_tot + c.bsc - 1u) / c.bsc;
                double ts[5], te[5];
                for (int it = 0; it < 5; ++it) {
                    double t0 = h3_now_sec();
                    h3_ane_run_attn_ear_heads(sk, Q, K, V, Ksum, Vsum, ear, O,
                                              validS, H, pad_cubes, pin_cubes, c.topk,
                                              0u, H, pk0, pk1, pqe, p_gain);
                    ts[it] = (h3_now_sec() - t0) / (double)H;
                    double e0 = h3_now_sec();
                    for (uint32_t call = 0; call < n_calls; ++call) h3_ane_eval_slot(sk, 0);
                    te[it] = h3_now_sec() - e0;
                }
                double med = median_of(ts, 5);
                double mede = median_of(te, 5);
                double flops = 4.0 * (double)(n_calls * c.bsc) * (double)c.bq * (double)c.keff * (double)D;
                printf("  %-32s : %6.2f ms/head (eval=%5.2f ms, gather=%.2f ms, %5.2f TFLOPS, cmp %4.0fms) | rel_l2=%.2e\n",
                       c.label, med * 1e3, mede * 1e3, (med - mede) * 1e3, (flops / 1e12) / med, cmp_ms, sqrt(sq_e / (sq_r + 1e-18)));
                h3_ane_destroy(sk);
            }
            free(Q); free(K); free(V); free(Ksum); free(Vsum); free(ear); free(O);
        }

        printf("\n========================================================================\n");
        printf(" Milestone 4 ANE Spike Complete.\n");
        printf("========================================================================\n");
    }
    return 0;
}
