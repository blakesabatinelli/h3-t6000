#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <Foundation/Foundation.h>

#include "h3_common.h"
#include "amx_worker.h"
#include "io_ring.h"
#include "ane_probe.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

struct GemmDimsHost {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t ldC;
    uint32_t accumulate;
};

struct W4GemmDimsHost {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t num_k_tiles;
    uint32_t kt_offset;
    uint32_t total_k_tiles;
};

struct NormHadamardParamsHost {
    uint32_t seq_len;
    uint32_t hidden_size;
    float    eps;
};

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, const char *name) {
    NSString *fnName = [NSString stringWithUTF8String:name];
    id<MTLFunction> fn = [lib newFunctionWithName:fnName];
    if (!fn) {
        fprintf(stderr, "FATAL: Metal function '%s' not found in metallib\n", name);
        exit(1);
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "FATAL: PSO '%s' failed: %s\n", name, [[err localizedDescription] UTF8String]);
        exit(1);
    }
    return pso;
}

static void fill_w4_weights(uint32_t *B_w4, __fp16 *B_scales, uint32_t K, uint32_t N, uint64_t seed) {
    const uint32_t num_nt = N / 32u;
    const uint32_t num_kt = K / 32u;
    uint64_t rng = seed;
    for (uint32_t nt = 0; nt < num_nt; ++nt) {
        for (uint32_t kt = 0; kt < num_kt; ++kt) {
            uint32_t tile_idx = nt * num_kt + kt;
            __fp16   *sp = B_scales + (size_t)tile_idx * 32u;
            uint32_t *wp = B_w4     + (size_t)tile_idx * 128u;
            for (uint32_t lane = 0; lane < 32u; ++lane) {
                sp[lane] = (__fp16)h3_rand_uniform(&rng, 0.01f, 0.04f);
                for (uint32_t w = 0; w < 4u; ++w) {
                    uint64_t r = h3_splitmix64(&rng);
                    wp[w * 32u + lane] = (uint32_t)(r & 0xFFFFFFFFu);
                }
            }
        }
    }
}

static double ref_w4_gemm_elem(const __fp16 *A, const uint32_t *B_w4, const __fp16 *B_scales,
                               const __fp16 *cb, uint32_t K, uint32_t m, uint32_t n)
{
    const uint32_t num_kt = K / 32u;
    const uint32_t nt = n / 32u;
    const uint32_t lane = n % 32u;
    const __fp16 *a_row = A + (size_t)m * K;
    double sum = 0.0;
    for (uint32_t kt = 0; kt < num_kt; ++kt) {
        uint32_t tile_idx = nt * num_kt + kt;
        double scale = (double)(float)B_scales[(size_t)tile_idx * 32u + lane];
        const uint32_t *wp = B_w4 + (size_t)tile_idx * 128u + lane;
        for (uint32_t w = 0; w < 4u; ++w) {
            uint32_t word = wp[w * 32u];
            for (uint32_t b = 0; b < 8u; ++b) {
                uint32_t c = (word >> (b * 4u)) & 0xFu;
                double bw = (double)(float)((__fp16)((float)cb[c] * (float)scale));
                double av = (double)(float)a_row[kt * 32u + w * 8u + b];
                sum += av * bw;
            }
        }
    }
    return sum;
}

static double median_of(double *arr, int n) {
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j)
            if (arr[j] < arr[i]) { double t = arr[i]; arr[i] = arr[j]; arr[j] = t; }
    return arr[n / 2];
}

int main(int argc, const char **argv) {
    @autoreleasepool {
        const char *mlib_path = (argc > 1) ? argv[1] : "build/h3_kernels.metallib";

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "FATAL: No Metal device found\n"); return 1; }

        NSError *err = nil;
        NSURL *mlibUrl = [NSURL fileURLWithPath:[NSString stringWithUTF8String:mlib_path]];
        id<MTLLibrary> lib = [dev newLibraryWithURL:mlibUrl error:&err];
        if (!lib) {
            fprintf(stderr, "FATAL: Could not load metallib '%s': %s\n", mlib_path, [[err localizedDescription] UTF8String]);
            return 1;
        }

        id<MTLCommandQueue> queue = [dev newCommandQueue];

        printf("========================================================================\n");
        printf(" h3-t6000 Milestone 1 — Silicon Gate & Micro-Kernel Verification Suite\n");
        printf("========================================================================\n");
        printf("Device        : %s (Apple7=%d, Unified=%d)\n",
               [dev.name UTF8String],
               [dev supportsFamily:MTLGPUFamilyApple7],
               dev.hasUnifiedMemory);
        printf("Working Set   : %.2f GiB recommended | %.2f GiB maxBuffer | %lu KB TG\n",
               (double)dev.recommendedMaxWorkingSetSize / (1024.0 * 1024.0 * 1024.0),
               (double)dev.maxBufferLength / (1024.0 * 1024.0 * 1024.0),
               (unsigned long)(dev.maxThreadgroupMemoryLength / 1024u));
        printf("Target Model  : MiniMax-H3 (D=%u, H=%u x %u = %u, FFN=%u, NoPE=%u)\n\n",
               H3_HIDDEN_SIZE, H3_NUM_HEADS, H3_HEAD_DIM, H3_ATTN_INNER_DIM, H3_FFN_DIM, H3_NOPE_DIM);

        id<MTLComputePipelineState> psoBw       = make_pso(dev, lib, "dram_bw_copy");
        id<MTLComputePipelineState> psoGemm32   = make_pso(dev, lib, "gemm_f16_acc32_32x32");
        id<MTLComputePipelineState> psoGemm64   = make_pso(dev, lib, "gemm_f16_acc32_64x64_staged");
        id<MTLComputePipelineState> psoW4Gemm32 = make_pso(dev, lib, "h3_w4_orbit_gemm_32x32");
        id<MTLComputePipelineState> psoW4Gemm64 = make_pso(dev, lib, "h3_w4_orbit_gemm_64x64");
        id<MTLComputePipelineState> psoW4Dequant= make_pso(dev, lib, "h3_w4_dequant_slab");
        id<MTLComputePipelineState> psoNormHad  = make_pso(dev, lib, "h3_fused_res_rmsnorm_adaln_hadamard");

        // ====================================================================
        // TEST 1: Roofline Gate — LPDDR5 BW, Apple MPS Ceiling, & Our Kernels
        // ====================================================================
        printf("[1/7] SILICON ROOFLINE GATE (LPDDR5 BW, Apple MPS Ceiling & Custom Metal)\n");
        {
            const size_t n_vec4 = 8u * 1024u * 1024u;
            const size_t bytes  = n_vec4 * 16u;
            id<MTLBuffer> src = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> dst = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            memset(src.contents, 0x3F, bytes);

            double times[7];
            for (int it = 0; it < 7; ++it) {
                double t0 = h3_now_sec();
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:psoBw];
                [enc setBuffer:src offset:0 atIndex:0];
                [enc setBuffer:dst offset:0 atIndex:1];
                [enc dispatchThreads:MTLSizeMake(n_vec4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                times[it] = h3_now_sec() - t0;
            }
            double med = median_of(times + 2, 5);
            printf("  LPDDR5 Sustained Copy (256 MB R+W) : %.1f GB/s (%.2f ms)\n",
                   (2.0 * (double)bytes / 1e9) / med, med * 1e3);
        }

        {
            const uint32_t M = 2048u, K = H3_HIDDEN_SIZE, N = H3_ATTN_INNER_DIM;
            id<MTLBuffer> bufA = [dev newBufferWithLength:(size_t)M * K * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufB = [dev newBufferWithLength:(size_t)K * N * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufC = [dev newBufferWithLength:(size_t)M * N * 2u options:MTLResourceStorageModeShared];

            uint64_t rng = 0x123456789ABCDEF0ULL;
            __fp16 *pA = (__fp16 *)bufA.contents;
            __fp16 *pB = (__fp16 *)bufB.contents;
            for (size_t i = 0; i < (size_t)M * K; ++i) pA[i] = (__fp16)h3_rand_uniform(&rng, -0.5f, 0.5f);
            for (size_t i = 0; i < (size_t)K * N; ++i) pB[i] = (__fp16)h3_rand_uniform(&rng, -0.05f, 0.05f);

            const double flops = 2.0 * (double)M * (double)N * (double)K;

            // Vendor ceiling: Apple MPSMatrixMultiplication (FP16)
            {
                MPSMatrixDescriptor *dA = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:K rowBytes:K * 2u dataType:MPSDataTypeFloat16];
                MPSMatrixDescriptor *dB = [MPSMatrixDescriptor matrixDescriptorWithRows:K columns:N rowBytes:N * 2u dataType:MPSDataTypeFloat16];
                MPSMatrixDescriptor *dC = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:N rowBytes:N * 2u dataType:MPSDataTypeFloat16];
                MPSMatrix *mA = [[MPSMatrix alloc] initWithBuffer:bufA descriptor:dA];
                MPSMatrix *mB = [[MPSMatrix alloc] initWithBuffer:bufB descriptor:dB];
                MPSMatrix *mC = [[MPSMatrix alloc] initWithBuffer:bufC descriptor:dC];
                MPSMatrixMultiplication *mm = [[MPSMatrixMultiplication alloc] initWithDevice:dev
                                                                                transposeLeft:NO
                                                                               transposeRight:NO
                                                                                   resultRows:M
                                                                                resultColumns:N
                                                                              interiorColumns:K
                                                                                        alpha:1.0
                                                                                         beta:0.0];
                double tmps[7];
                for (int it = 0; it < 7; ++it) {
                    double t0 = h3_now_sec();
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    [mm encodeToCommandBuffer:cb leftMatrix:mA rightMatrix:mB resultMatrix:mC];
                    [cb commit];
                    [cb waitUntilCompleted];
                    tmps[it] = h3_now_sec() - t0;
                }
                double med = median_of(tmps + 2, 5);
                printf("  Apple MPS FP16 Ceiling (H3 QKV)    : %.3f TFLOPS (%.2f ms)\n",
                       (flops / 1e12) / med, med * 1e3);
            }

            struct GemmDimsHost dims = { M, N, K, N, 0u };

            // Our 32x32 1-SG
            double t32[7];
            for (int it = 0; it < 7; ++it) {
                double t0 = h3_now_sec();
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:psoGemm32];
                [enc setBuffer:bufA offset:0 atIndex:0];
                [enc setBuffer:bufB offset:0 atIndex:1];
                [enc setBuffer:bufC offset:0 atIndex:2];
                [enc setBytes:&dims length:sizeof(dims) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(N / 32u, M / 32u, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                t32[it] = h3_now_sec() - t0;
            }
            double med32 = median_of(t32 + 2, 5);
            printf("  Custom Metal 32x32 (1 SG, Direct)  : %.3f TFLOPS (%.2f ms)\n",
                   (flops / 1e12) / med32, med32 * 1e3);

            // Our SLC-Swizzled 64x64 4-SG Staged
            double t64[7];
            for (int it = 0; it < 7; ++it) {
                double t0 = h3_now_sec();
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:psoGemm64];
                [enc setBuffer:bufA offset:0 atIndex:0];
                [enc setBuffer:bufB offset:0 atIndex:1];
                [enc setBuffer:bufC offset:0 atIndex:2];
                [enc setBytes:&dims length:sizeof(dims) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(N / 64u, M / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                t64[it] = h3_now_sec() - t0;
            }
            const __fp16 *pC = (const __fp16 *)bufC.contents;
            double max_err64 = 0.0;
            for (int s = 0; s < 64; ++s) {
                uint32_t m = (uint32_t)(h3_splitmix64(&rng) % M);
                uint32_t n = (uint32_t)(h3_splitmix64(&rng) % N);
                double ref = 0.0;
                for (uint32_t k = 0; k < K; ++k) ref += (double)(float)pA[(size_t)m * K + k] * (double)(float)pB[(size_t)k * N + n];
                double e = fabs((double)(float)pC[(size_t)m * N + n] - ref);
                if (e > max_err64) max_err64 = e;
            }
            double med64 = median_of(t64 + 2, 5);
            printf("  Custom Metal 64x64 (SLC-Swizzled)  : %.3f TFLOPS (%.2f ms) | max_err=%.2e\n\n",
                   (flops / 1e12) / med64, med64 * 1e3, max_err64);
        }

        // ====================================================================
        // TEST 2: OrbitQuant W4 simd_shuffle LUT GEMM (32x32 vs 64x64 Coop)
        // ====================================================================
        printf("[2/7] ORBITQUANT W4 simd_shuffle LUT GEMM (H3 SwiGLU 2048 x 5376 x 14336)\n");
        const uint32_t W4_M = 2048u, W4_K = H3_HIDDEN_SIZE, W4_N = H3_FFN_DIM;
        id<MTLBuffer> bufW4A  = [dev newBufferWithLength:(size_t)W4_M * W4_K * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufW4B  = [dev newBufferWithLength:((size_t)W4_K * W4_N) / 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufW4S  = [dev newBufferWithLength:((size_t)W4_K * W4_N / 32u) * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufW4CB = [dev newBufferWithLength:16u * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufW4C  = [dev newBufferWithLength:(size_t)W4_M * W4_N * 2u options:MTLResourceStorageModeShared];

        {
            uint64_t rng = 0xDEADBEEFCAFEBABEULL;
            __fp16 *pA = (__fp16 *)bufW4A.contents;
            for (size_t i = 0; i < (size_t)W4_M * W4_K; ++i) pA[i] = (__fp16)h3_rand_uniform(&rng, -0.5f, 0.5f);
            __fp16 *pCB = (__fp16 *)bufW4CB.contents;
            for (int i = 0; i < 16; ++i) pCB[i] = (__fp16)H3_LLOYD_MAX_4BIT[i];
            fill_w4_weights((uint32_t *)bufW4B.contents, (__fp16 *)bufW4S.contents, W4_K, W4_N, 0x77771111ULL);

            struct W4GemmDimsHost dims = { W4_M, W4_N, W4_K, W4_K / 32u, 0u, W4_K / 32u };
            const double flops = 2.0 * (double)W4_M * (double)W4_N * (double)W4_K;

            // 2A: 32x32 1-SG
            double tw32[7];
            for (int it = 0; it < 7; ++it) {
                double t0 = h3_now_sec();
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:psoW4Gemm32];
                [enc setBuffer:bufW4A  offset:0 atIndex:0];
                [enc setBuffer:bufW4B  offset:0 atIndex:1];
                [enc setBuffer:bufW4S  offset:0 atIndex:2];
                [enc setBuffer:bufW4CB offset:0 atIndex:3];
                [enc setBuffer:bufW4C  offset:0 atIndex:4];
                [enc setBytes:&dims length:sizeof(dims) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(W4_N / 32u, W4_M / 32u, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                tw32[it] = h3_now_sec() - t0;
            }
            double med32 = median_of(tw32 + 2, 5);
            printf("  W4 32x32 (1 SG)                    : %.3f TFLOPS (%.2f ms)\n",
                   (flops / 1e12) / med32, med32 * 1e3);

            // 2B: 64x64 4-SG Cooperative + SLC-Swizzled
            double tw64[7];
            for (int it = 0; it < 7; ++it) {
                double t0 = h3_now_sec();
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:psoW4Gemm64];
                [enc setBuffer:bufW4A  offset:0 atIndex:0];
                [enc setBuffer:bufW4B  offset:0 atIndex:1];
                [enc setBuffer:bufW4S  offset:0 atIndex:2];
                [enc setBuffer:bufW4CB offset:0 atIndex:3];
                [enc setBuffer:bufW4C  offset:0 atIndex:4];
                [enc setBytes:&dims length:sizeof(dims) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(W4_N / 64u, W4_M / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                tw64[it] = h3_now_sec() - t0;
            }
            const __fp16 *pC = (const __fp16 *)bufW4C.contents;
            double max_err = 0.0, sum_sq_err = 0.0, sum_sq_ref = 0.0;
            for (int s = 0; s < 64; ++s) {
                uint32_t m = (uint32_t)(h3_splitmix64(&rng) % W4_M);
                uint32_t n = (uint32_t)(h3_splitmix64(&rng) % W4_N);
                double ref = ref_w4_gemm_elem(pA, (const uint32_t *)bufW4B.contents, (const __fp16 *)bufW4S.contents, pCB, W4_K, m, n);
                double got = (double)(float)pC[(size_t)m * W4_N + n];
                double e = fabs(got - ref);
                if (e > max_err) max_err = e;
                sum_sq_err += e * e;
                sum_sq_ref += ref * ref;
            }
            double rel_l2 = sqrt(sum_sq_err / (sum_sq_ref + 1e-18));
            double med64 = median_of(tw64 + 2, 5);
            printf("  W4 64x64 Coop (4 SG, SLC-Swizzled) : %.3f TFLOPS (%.2f ms) | max_err=%.2e rel_l2=%.2e\n",
                   (flops / 1e12) / med64, med64 * 1e3, max_err, rel_l2);

            // 2C: SLC Slab Unpack (5376 x 1536 -> 15.8 MB FP16)
            const uint32_t SLAB_N = 1536u;
            id<MTLBuffer> bufSlabF16 = [dev newBufferWithLength:(size_t)W4_K * SLAB_N * 2u options:MTLResourceStorageModeShared];
            struct W4GemmDimsHost sdims = { 0, SLAB_N, W4_K, W4_K / 32u, 0u, W4_K / 32u };
            double tdq[7];
            for (int it = 0; it < 7; ++it) {
                double t0 = h3_now_sec();
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:psoW4Dequant];
                [enc setBuffer:bufW4B     offset:0 atIndex:0];
                [enc setBuffer:bufW4S     offset:0 atIndex:1];
                [enc setBuffer:bufW4CB    offset:0 atIndex:2];
                [enc setBuffer:bufSlabF16 offset:0 atIndex:3];
                [enc setBytes:&sdims length:sizeof(sdims) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(SLAB_N / 32u, W4_K / 32u, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                tdq[it] = h3_now_sec() - t0;
            }
            double med_dq = median_of(tdq + 2, 5);
            printf("  W4->FP16 SLC Slab Unpack (15.8 MB) : %.3f ms (%.1f GB/s out)\n\n",
                   med_dq * 1e3, ((double)W4_K * SLAB_N * 2.0 / 1e9) / med_dq);
        }

        // ====================================================================
        // TEST 3: Fused Residual + RMSNorm + AdaLN + 32-pt Walsh-Hadamard
        // ====================================================================
        printf("[3/7] FUSED RESIDUAL + RMSNORM + ADALN + simd_shuffle_xor HADAMARD\n");
        {
            const uint32_t S = 9480u, D = H3_HIDDEN_SIZE, TAGS = 6u;
            id<MTLBuffer> bRes   = [dev newBufferWithLength:(size_t)S * D * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bPrev  = [dev newBufferWithLength:(size_t)S * D * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bNw    = [dev newBufferWithLength:(size_t)D * 2u     options:MTLResourceStorageModeShared];
            id<MTLBuffer> bGate  = [dev newBufferWithLength:(size_t)TAGS * D * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bScale = [dev newBufferWithLength:(size_t)TAGS * D * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bShift = [dev newBufferWithLength:(size_t)TAGS * D * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bIdx   = [dev newBufferWithLength:S options:MTLResourceStorageModeShared];
            id<MTLBuffer> bSigns = [dev newBufferWithLength:(D / 32u) * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bResO  = [dev newBufferWithLength:(size_t)S * D * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bYRot  = [dev newBufferWithLength:(size_t)S * D * 2u options:MTLResourceStorageModeShared];

            uint64_t rng = 0x9999888877776666ULL;
            __fp16 *pRes = (__fp16 *)bRes.contents, *pPrev = (__fp16 *)bPrev.contents;
            for (size_t i = 0; i < (size_t)S * D; ++i) {
                pRes[i]  = (__fp16)h3_rand_uniform(&rng, -1.0f, 1.0f);
                pPrev[i] = (__fp16)h3_rand_uniform(&rng, -0.5f, 0.5f);
            }
            __fp16 *pNw = (__fp16 *)bNw.contents;
            for (uint32_t i = 0; i < D; ++i) pNw[i] = (__fp16)h3_rand_uniform(&rng, 0.8f, 1.2f);
            __fp16 *pG = (__fp16 *)bGate.contents, *pSc = (__fp16 *)bScale.contents, *pSh = (__fp16 *)bShift.contents;
            for (size_t i = 0; i < (size_t)TAGS * D; ++i) {
                pG[i]  = (__fp16)h3_rand_uniform(&rng, -0.5f, 0.5f);
                pSc[i] = (__fp16)h3_rand_uniform(&rng, -0.2f, 0.2f);
                pSh[i] = (__fp16)h3_rand_uniform(&rng, -0.2f, 0.2f);
            }
            uint8_t *pIdx = (uint8_t *)bIdx.contents;
            for (uint32_t i = 0; i < S; ++i) pIdx[i] = (uint8_t)(i % TAGS);
            uint32_t *pSgn = (uint32_t *)bSigns.contents;
            for (uint32_t i = 0; i < D / 32u; ++i) pSgn[i] = (uint32_t)h3_splitmix64(&rng);

            struct NormHadamardParamsHost params = { S, D, H3_NORM_EPS };
            double tnh[7];
            for (int it = 0; it < 7; ++it) {
                double t0 = h3_now_sec();
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:psoNormHad];
                [enc setBuffer:bRes   offset:0 atIndex:0];
                [enc setBuffer:bPrev  offset:0 atIndex:1];
                [enc setBuffer:bNw    offset:0 atIndex:2];
                [enc setBuffer:bGate  offset:0 atIndex:3];
                [enc setBuffer:bScale offset:0 atIndex:4];
                [enc setBuffer:bShift offset:0 atIndex:5];
                [enc setBuffer:bIdx   offset:0 atIndex:6];
                [enc setBuffer:bSigns offset:0 atIndex:7];
                [enc setBuffer:bResO  offset:0 atIndex:8];
                [enc setBuffer:bYRot  offset:0 atIndex:9];
                [enc setBytes:&params length:sizeof(params) atIndex:10];
                [enc dispatchThreadgroups:MTLSizeMake(S, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                tnh[it] = h3_now_sec() - t0;
            }
            double med = median_of(tnh + 2, 5);
            double eff_bytes = 4.0 * (double)S * (double)D * 2.0;
            printf("  Fused Pass (N=9480, D=5376)        : %.2f ms (%.1f GB/s eff) -> %.0f ms / 50L step\n\n",
                   med * 1e3, (eff_bytes / 1e9) / med, med * 1e3 * 100.0);
        }

        // ====================================================================
        // TEST 4: Bare-Metal Dual-AMX (L1D-Packed AMX_FMA16) & Bare-Metal NoPE-32 Scout
        // ====================================================================
        printf("[4/7] BARE-METAL DUAL-AMX (L1D-Packed AMX_FMA16) & AMX NoPE-32 SCOUT\n");
        {
            const uint32_t M = 1024u, K = H3_HIDDEN_SIZE, N = 1536u;
            __fp16 *A_raw  = (__fp16 *)h3_alloc_aligned(128, (size_t)M * K * 2u);
            __fp16 *A_pack = (__fp16 *)h3_alloc_aligned(128, (size_t)M * K * 2u);
            __fp16 *B_raw  = (__fp16 *)h3_alloc_aligned(128, (size_t)K * N * 2u);
            __fp16 *B_pack = (__fp16 *)h3_alloc_aligned(128, (size_t)K * N * 2u);
            __fp16 *C_f16  = (__fp16 *)h3_alloc_aligned(128, (size_t)M * N * 2u);
            float  *C_f32  = (float  *)h3_alloc_aligned(128, (size_t)M * N * 4u);

            uint64_t rng = 0x1122334455667788ULL;
            for (size_t i = 0; i < (size_t)M * K; ++i) A_raw[i] = (__fp16)h3_rand_uniform(&rng, -0.25f, 0.25f);
            for (size_t i = 0; i < (size_t)K * N; ++i) B_raw[i] = (__fp16)h3_rand_uniform(&rng, -0.05f, 0.05f);
            h3_amx_pack_a_f16(A_raw, A_pack, M, K);
            h3_amx_pack_b_f16(B_raw, B_pack, K, N);

            const double flops = 2.0 * (double)M * (double)N * (double)K;

            int tcounts[4] = { 1, 2, 4, 8 };
            for (int ti = 0; ti < 4; ++ti) {
                int nt = tcounts[ti];
                double ts[5];
                for (int it = 0; it < 5; ++it) {
                    double t0 = h3_now_sec();
                    h3_amx_gemm_f16_packed(A_pack, B_pack, C_f16, M, N, K, nt);
                    ts[it] = h3_now_sec() - t0;
                }
                double med = median_of(ts + 1, 4);
                if (ti == 3) {
                    double max_e = 0.0;
                    for (int s = 0; s < 64; ++s) {
                        uint32_t m = (uint32_t)(h3_splitmix64(&rng) % M);
                        uint32_t n = (uint32_t)(h3_splitmix64(&rng) % N);
                        double ref = 0.0;
                        for (uint32_t k = 0; k < K; ++k) ref += (double)(float)A_raw[(size_t)m * K + k] * (double)(float)B_raw[(size_t)k * N + n];
                        double e = fabs((double)(float)C_f16[(size_t)m * N + n] - ref);
                        if (e > max_e) max_e = e;
                    }
                    printf("  AMX_FMA16 Packed (%d threads)       : %.3f TFLOPS (%.2f ms) | max_err=%.2e\n",
                           nt, (flops / 1e12) / med, med * 1e3, max_e);
                } else {
                    printf("  AMX_FMA16 Packed (%d threads)       : %.3f TFLOPS (%.2f ms)\n",
                           nt, (flops / 1e12) / med, med * 1e3);
                }
            }

            // FP32-acc STZI on 8 threads
            {
                double ts[5];
                for (int it = 0; it < 5; ++it) {
                    double t0 = h3_now_sec();
                    h3_amx_gemm_f16_acc32(A_pack, B_raw, C_f32, M, N, K, 8);
                    ts[it] = h3_now_sec() - t0;
                }
                double med = median_of(ts + 1, 4);
                printf("  AMX_FMA16 FP32-acc STZI (8 thr)    : %.3f TFLOPS (%.2f ms)\n",
                       (flops / 1e12) / med, med * 1e3);
            }

            free(A_raw); free(A_pack); free(B_raw); free(B_pack); free(C_f16); free(C_f32);
        }

        // Bare-Metal AMX NoPE-32 Semantic Block Scout (56 heads, 320 cubes for 544p, topk=48)
        {
            const uint32_t H = H3_NUM_HEADS, CUBES = 320u, TOPK = 48u;
            __fp16   *Q_p = (__fp16   *)h3_alloc_aligned(128, (size_t)H * CUBES * 128u * 2u);
            __fp16   *K_p = (__fp16   *)h3_alloc_aligned(128, (size_t)H * CUBES * 128u * 2u);
            __fp16   *S_s = (__fp16   *)h3_alloc_aligned(128, (size_t)H * CUBES * CUBES * 2u);
            uint16_t *Idx = (uint16_t *)h3_alloc_aligned(64,  (size_t)H * CUBES * TOPK * 2u);
            uint64_t rng = 0x42424242ULL;
            for (size_t i = 0; i < (size_t)H * CUBES * 128u; ++i) {
                Q_p[i] = (__fp16)h3_rand_uniform(&rng, -0.5f, 0.5f);
                K_p[i] = (__fp16)h3_rand_uniform(&rng, -0.5f, 0.5f);
            }
            double ts[7];
            for (int it = 0; it < 7; ++it) {
                double t0 = h3_now_sec();
                h3_nope32_scout_amx(Q_p, K_p, S_s, Idx, H, CUBES, CUBES, CUBES, TOPK, 8);
                ts[it] = h3_now_sec() - t0;
            }
            double med = median_of(ts + 2, 5);
            printf("  Bare-Metal AMX NoPE-32 Scout (544p): %.2f ms / block (%.0f ms / 50L step!)\n\n",
                   med * 1e3, med * 1e3 * 50.0);
            free(Q_p); free(K_p); free(S_s); free(Idx);
        }

        // ====================================================================
        // TEST 5: Simultaneous Dual-Silicon Co-Execution (GPU 64x64 + Packed Dual-AMX!)
        // ====================================================================
        printf("[5/7] SIMULTANEOUS DUAL-SILICON CO-EXECUTION (GPU 64x64 + Packed 8T AMX)\n");
        {
            const uint32_t M_TOT = 4096u, K = H3_HIDDEN_SIZE, N = 1536u;
            const double total_flops = 2.0 * (double)M_TOT * (double)N * (double)K;

            id<MTLBuffer> bufA = [dev newBufferWithLength:(size_t)M_TOT * K * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufB = [dev newBufferWithLength:(size_t)K * N * 2u     options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufC = [dev newBufferWithLength:(size_t)M_TOT * N * 2u options:MTLResourceStorageModeShared];
            __fp16 *A_pack = (__fp16 *)h3_alloc_aligned(128, (size_t)M_TOT * K * 2u);
            __fp16 *B_pack = (__fp16 *)h3_alloc_aligned(128, (size_t)K * N * 2u);

            uint64_t rng = 0xABCDEF0123456789ULL;
            __fp16 *pA = (__fp16 *)bufA.contents;
            __fp16 *pB = (__fp16 *)bufB.contents;
            for (size_t i = 0; i < (size_t)M_TOT * K; ++i) pA[i] = (__fp16)h3_rand_uniform(&rng, -0.25f, 0.25f);
            for (size_t i = 0; i < (size_t)K * N; ++i)     pB[i] = (__fp16)h3_rand_uniform(&rng, -0.05f, 0.05f);
            h3_amx_pack_a_f16(pA, A_pack, M_TOT, K);
            h3_amx_pack_b_f16(pB, B_pack, K, N);

            // Standalone GPU (64x64 SLC-Swizzled)
            double tgpu[5];
            struct GemmDimsHost dAll = { M_TOT, N, K, N, 0u };
            for (int it = 0; it < 5; ++it) {
                double t0 = h3_now_sec();
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:psoGemm64];
                [enc setBuffer:bufA offset:0 atIndex:0];
                [enc setBuffer:bufB offset:0 atIndex:1];
                [enc setBuffer:bufC offset:0 atIndex:2];
                [enc setBytes:&dAll length:sizeof(dAll) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(N / 64u, M_TOT / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                tgpu[it] = h3_now_sec() - t0;
            }
            double med_gpu = median_of(tgpu + 1, 4);
            printf("  GPU 64x64 Alone (M=%u, 100%%)     : %.3f TFLOPS (%.2f ms)\n",
                   M_TOT, (total_flops / 1e12) / med_gpu, med_gpu * 1e3);

            // Standalone Dual-AMX Packed (8 threads)
            double tamx[5];
            for (int it = 0; it < 5; ++it) {
                double t0 = h3_now_sec();
                h3_amx_gemm_f16_packed(A_pack, B_pack, (__fp16 *)bufC.contents, M_TOT, N, K, 8);
                tamx[it] = h3_now_sec() - t0;
            }
            double med_amx = median_of(tamx + 1, 4);
            printf("  Dual-AMX Packed Alone (M=%u)     : %.3f TFLOPS (%.2f ms)\n",
                   M_TOT, (total_flops / 1e12) / med_amx, med_amx * 1e3);

            // Sweep GPU:AMX splits running CONCURRENTLY!
            uint32_t splits[3] = { 1792u, 2048u, 2304u };
            for (int si = 0; si < 3; ++si) {
                uint32_t m_gpu = splits[si];
                uint32_t m_amx = M_TOT - m_gpu;
                struct GemmDimsHost dGpu = { m_gpu, N, K, N, 0u };

                double tco[5];
                double last_gpu_ms = 0, last_amx_ms = 0;
                for (int it = 0; it < 5; ++it) {
                    double t0 = h3_now_sec();

                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:psoGemm64];
                    [enc setBuffer:bufA offset:0 atIndex:0];
                    [enc setBuffer:bufB offset:0 atIndex:1];
                    [enc setBuffer:bufC offset:0 atIndex:2];
                    [enc setBytes:&dGpu length:sizeof(dGpu) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(N / 64u, m_gpu / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc endEncoding];
                    [cb commit];

                    double ta0 = h3_now_sec();
                    h3_amx_gemm_f16_packed(A_pack + (size_t)m_gpu * K,
                                           B_pack,
                                           ((__fp16 *)bufC.contents) + (size_t)m_gpu * N,
                                           m_amx, N, K, 8);
                    last_amx_ms = (h3_now_sec() - ta0) * 1e3;

                    [cb waitUntilCompleted];
                    double t_end = h3_now_sec();
                    last_gpu_ms = (t_end - t0) * 1e3;
                    tco[it] = t_end - t0;
                }
                double med_co = median_of(tco + 1, 4);
                double tflops_co = (total_flops / 1e12) / med_co;
                printf("  CO-EXEC GPU(%u)+AMX(%u)       : %.3f TFLOPS (%.2f ms | GPU=%.1fms AMX=%.1fms) -> %.2fx vs GPU!\n",
                       m_gpu, m_amx, tflops_co, med_co * 1e3, last_gpu_ms, last_amx_ms, med_gpu / med_co);
            }
            printf("\n");
            free(A_pack); free(B_pack);
        }

        // ====================================================================
        // TEST 6: Zero-Stall NVMe-to-Metal Async Ring (QD8 Concurrent MTLIOCommandQueue)
        // ====================================================================
        printf("[6/7] ZERO-STALL NVMe-TO-METAL ASYNC RING (QD8 Concurrent MTLIOCommandQueue)\n");
        {
            const char *tmp_path = "/private/var/folders/dn/72vc0j857gn8hnk_vk436hr40000gq/T/opencode/h3_ring_test.bin";
            H3IoRingResult io = h3_io_ring_benchmark(dev, queue, psoW4Gemm64,
                                                     bufW4A, bufW4S, bufW4CB, bufW4C,
                                                     W4_M, W4_N, W4_K, tmp_path, 12u);
            printf("  Standalone QD8 NVMe->MTLBuffer     : %.2f GB/s (checksum=%s)\n",
                   io.standalone_gbps, io.checksum_ok ? "OK" : "FAIL");
            printf("  12x H3 Blocks (%.0f MB) ComputeOnly: %.1f ms\n",
                   (double)io.bytes_streamed / (1024.0 * 1024.0), io.standalone_compute_sec * 1e3);
            printf("  12x H3 Blocks Overlapped w/ NVMe IO: %.1f ms (steady-state stall = %+.2f%%)\n\n",
                   io.overlapped_compute_sec * 1e3, io.overlap_stall_pct);
        }

        // ====================================================================
        // TEST 7: Direct ANE Private Runtime Probe (macOS 27.2.1 Readiness)
        // ====================================================================
        printf("[7/7] DIRECT ANE PRIVATE RUNTIME PROBE (Milestone 4 Readiness)\n");
        {
            H3AneProbeResult ap = h3_probe_ane_runtime();
            printf("  AppleNeuralEngine.framework        : %s\n", ap.ane_framework_loaded ? "LOADED" : "MISSING");
            printf("    _ANEClient / sharedConnection    : %s / %s\n",
                   ap.has_ane_client ? "YES" : "NO", ap.client_connected ? "CONNECTED" : "NO");
            printf("    _ANEInMemoryModel / Descriptor   : %s / %s\n",
                   ap.has_ane_in_memory_model ? "YES" : "NO", ap.has_ane_in_memory_desc ? "YES" : "NO");
            printf("    _ANERequest / _ANEIOSurfaceObj   : %s / %s\n",
                   ap.has_ane_request ? "YES" : "NO", ap.has_ane_iosurface_obj ? "YES" : "NO");
            if (ap.ane_arch_cores_hint > 0) {
                printf("    _ANEDeviceInfo.numANECores       : %d\n", ap.ane_arch_cores_hint);
            }
            printf("  Espresso.framework (e5rt_*)        : %s (compiler=%s, exec=%s)\n",
                   ap.espresso_loaded ? "LOADED" : "MISSING",
                   ap.has_e5rt_compiler ? "YES" : "NO",
                   ap.has_e5rt_stream_exec ? "YES" : "NO");
        }

        printf("========================================================================\n");
        printf(" Milestone 1 Complete.\n");
        printf("========================================================================\n");
    }
    return 0;
}
