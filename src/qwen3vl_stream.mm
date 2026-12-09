#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <mach/mach.h>

#include "h3_common.h"
#include "h3enc_format.h"

#include <fcntl.h>
#include <unistd.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

struct W4GemmDimsHost {
    uint32_t M, N, K, num_k_tiles, kt_offset, total_k_tiles;
};

struct QwenNormParamsHost { uint32_t seq_len, hidden_size; float eps; };
struct QwenRopeParamsHost { uint32_t seq_len, num_q_heads, num_kv_heads; float eps, rope_theta; };
struct QwenAttnParamsHost { uint32_t seq_len, num_q_heads, num_kv_heads; float inv_sqrt_d; };

static id<MTLComputePipelineState> load_pso(id<MTLDevice> dev, id<MTLLibrary> lib, const char *name) {
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (!fn) { fprintf(stderr, "FATAL [h3_qwen3_enc]: missing kernel '%s'\n", name); exit(1); }
    NSError *err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) { fprintf(stderr, "FATAL [h3_qwen3_enc]: PSO '%s': %s\n", name, [[err localizedDescription] UTF8String]); exit(1); }
    return pso;
}

static id<MTLIOCommandBuffer> enqueue_layer_dma(id<MTLIOCommandQueue> ioQueue,
                                                id<MTLIOFileHandle> ioFile,
                                                id<MTLBuffer> dstBuf,
                                                uint64_t fileOff,
                                                uint64_t bytes)
{
    id<MTLIOCommandBuffer> cb = [ioQueue commandBuffer];
    const uint64_t stripes = 8ULL;
    const uint64_t slice = (bytes / stripes) & ~16383ULL;
    uint64_t off = 0ULL;
    for (uint64_t s = 0; s < stripes; ++s) {
        uint64_t sz = (s == stripes - 1ULL) ? (bytes - off) : slice;
        [cb loadBuffer:dstBuf offset:(NSUInteger)off size:(NSUInteger)sz
          sourceHandle:ioFile sourceHandleOffset:(NSUInteger)(fileOff + off)];
        off += sz;
    }
    [cb commit];
    return cb;
}

static double phys_gib(void) {
    task_vm_info_data_t vm;
    mach_msg_type_number_t cnt = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm, &cnt) == KERN_SUCCESS)
        return (double)vm.phys_footprint / (1024.0 * 1024.0 * 1024.0);
    return 0.0;
}

// Standalone Bare-Metal 50-Layer Streaming Qwen3-VL-32B Conditioner CLI:
//   Usage: h3_qwen3_enc <qwen3vl_50l.h3enc> <h3_kernels.metallib> <token_ids.bin> <out_embeds.bin>
//   Reads int32 token_ids from token_ids.bin, streams layers 0..49 via 2-slot NVMe ring (< 1.2 GiB RAM!),
//   and writes exact unnormalized layer-50 hidden states [T, 5120] float32 to out_embeds.bin!
int main(int argc, const char **argv) {
    @autoreleasepool {
        if (argc < 5) {
            fprintf(stderr, "Usage: %s <qwen3vl_50l.h3enc> <h3_kernels.metallib> <token_ids.bin> <out_embeds.bin>\n", argv[0]);
            return 1;
        }
        const char *enc_path = argv[1];
        const char *mlib_path = argv[2];
        const char *tok_path = argv[3];
        const char *out_path = argv[4];

        // 1. Read token_ids (int32 array)
        FILE *tf = fopen(tok_path, "rb");
        if (!tf) { fprintf(stderr, "FATAL: cannot open %s\n", tok_path); return 1; }
        fseek(tf, 0, SEEK_END);
        long tbytes = ftell(tf);
        fseek(tf, 0, SEEK_SET);
        uint32_t seq_len = (uint32_t)(tbytes / 4L);
        if (seq_len == 0 || seq_len > 4096u) { fprintf(stderr, "FATAL: invalid seq_len=%u\n", seq_len); fclose(tf); return 1; }
        int32_t *token_ids = (int32_t *)malloc((size_t)seq_len * 4u);
        if (fread(token_ids, 4u, seq_len, tf) != seq_len) { fprintf(stderr, "FATAL: short read on tokens\n"); return 1; }
        fclose(tf);

        // 2. Read .h3enc header & lazy pread() ONLY the seq_len rows of embed_tokens! (0 MiB table RAM!)
        int fd = open(enc_path, O_RDONLY);
        if (fd < 0) { fprintf(stderr, "FATAL: cannot open %s\n", enc_path); return 1; }
        H3EncHeader hdr;
        if (pread(fd, &hdr, sizeof(hdr), 0) != (ssize_t)sizeof(hdr) || hdr.magic != H3ENC_MAGIC) {
            fprintf(stderr, "FATAL: invalid .h3enc header in %s\n", enc_path);
            close(fd);
            return 1;
        }
        H3EncLayerLayout L = h3enc_compute_layer_layout();

        // Pad sequence to multiple of 32 for our native 32x32 W4 Metal GEMM kernel
        const uint32_t T_pad = ((seq_len + 31u) / 32u) * 32u;

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:mlib_path]] error:&err];
        id<MTLCommandQueue> queue = [dev newCommandQueue];

        id<MTLComputePipelineState> psoW4Gemm   = load_pso(dev, lib, "h3_w4_orbit_gemm_32x32");
        id<MTLComputePipelineState> psoNorm     = load_pso(dev, lib, "qwen3_rmsnorm");
        id<MTLComputePipelineState> psoQkRope   = load_pso(dev, lib, "qwen3_qk_norm_rope");
        id<MTLComputePipelineState> psoAttn     = load_pso(dev, lib, "qwen3_causal_gqa_attn");
        id<MTLComputePipelineState> psoSwiGlu   = load_pso(dev, lib, "qwen3_swiglu");
        id<MTLComputePipelineState> psoAdd      = load_pso(dev, lib, "qwen3_add_inplace");

        id<MTLBuffer> bufCB   = [dev newBufferWithLength:16u * 2u options:MTLResourceStorageModeShared];
        for (int i = 0; i < 16; ++i) ((__fp16 *)bufCB.contents)[i] = (__fp16)hdr.codebook[i];

        id<MTLBuffer> bufH    = [dev newBufferWithLength:(size_t)T_pad * QWEN3_HIDDEN * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufNorm = [dev newBufferWithLength:(size_t)T_pad * QWEN3_HIDDEN * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufQ    = [dev newBufferWithLength:(size_t)T_pad * QWEN3_Q_DIM  * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufK    = [dev newBufferWithLength:(size_t)T_pad * QWEN3_KV_DIM * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufV    = [dev newBufferWithLength:(size_t)T_pad * QWEN3_KV_DIM * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufO    = [dev newBufferWithLength:(size_t)T_pad * QWEN3_Q_DIM  * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufSub  = [dev newBufferWithLength:(size_t)T_pad * QWEN3_HIDDEN * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufGate = [dev newBufferWithLength:(size_t)T_pad * QWEN3_FFN    * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufUp   = [dev newBufferWithLength:(size_t)T_pad * QWEN3_FFN    * 2u options:MTLResourceStorageModeShared];

        memset(bufH.contents, 0, (size_t)T_pad * QWEN3_HIDDEN * 2u);
        for (uint32_t s = 0; s < seq_len; ++s) {
            uint64_t tid = (uint64_t)token_ids[s];
            if (tid >= hdr.vocab_size) tid = 0;
            uint64_t row_off = hdr.off_embed + tid * QWEN3_HIDDEN * 2ULL;
            if (pread(fd, ((uint8_t *)bufH.contents) + (size_t)s * QWEN3_HIDDEN * 2u,
                      QWEN3_HIDDEN * 2u, (off_t)row_off) != (ssize_t)(QWEN3_HIDDEN * 2u)) {
                fprintf(stderr, "FATAL: pread embed row failed\n");
                close(fd);
                return 1;
            }
        }
        close(fd);

        // 3. Setup 2-slot QD8 NVMe ring (2 x 261.6 MiB = 523 MiB RAM for all 50 layers!)
        id<MTLIOFileHandle> ioFile = [dev newIOFileHandleWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:enc_path]] error:&err];
        MTLIOCommandQueueDescriptor *ioDesc = [MTLIOCommandQueueDescriptor new];
        ioDesc.priority = MTLIOPriorityHigh;
        ioDesc.type = MTLIOCommandQueueTypeConcurrent;
        ioDesc.maxCommandsInFlight = 32;
        ioDesc.maxCommandBufferCount = 32;
        id<MTLIOCommandQueue> ioQueue = [dev newIOCommandQueueWithDescriptor:ioDesc error:&err];

        id<MTLBuffer> ring[2] = {
            [dev newBufferWithLength:(NSUInteger)hdr.layer_stride options:MTLResourceStorageModeShared],
            [dev newBufferWithLength:(NSUInteger)hdr.layer_stride options:MTLResourceStorageModeShared]
        };

        auto encodeW4 = ^(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> X, id<MTLBuffer> layerBuf,
                          uint64_t w4Off, uint64_t scOff, id<MTLBuffer> Y, uint32_t K, uint32_t N) {
            struct W4GemmDimsHost d = { T_pad, N, K, K / 32u, 0u, K / 32u };
            [enc setComputePipelineState:psoW4Gemm];
            [enc setBuffer:X        offset:0     atIndex:0];
            [enc setBuffer:layerBuf offset:w4Off atIndex:1];
            [enc setBuffer:layerBuf offset:scOff atIndex:2];
            [enc setBuffer:bufCB    offset:0     atIndex:3];
            [enc setBuffer:Y        offset:0     atIndex:4];
            [enc setBytes:&d length:sizeof(d) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(N / 32u, T_pad / 32u, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        };

        double t0 = h3_now_sec();
        id<MTLIOCommandBuffer> dmaCb = enqueue_layer_dma(ioQueue, ioFile, ring[0], hdr.off_layers, hdr.layer_stride);

        for (uint32_t l = 0; l < hdr.num_layers; ++l) {
            int slot = (int)(l & 1u);
            [dmaCb waitUntilCompleted];
            if (l + 1u < hdr.num_layers) {
                dmaCb = enqueue_layer_dma(ioQueue, ioFile, ring[slot ^ 1],
                                          hdr.off_layers + (uint64_t)(l + 1u) * hdr.layer_stride,
                                          hdr.layer_stride);
            }

            id<MTLBuffer> lb = ring[slot];
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            // 1. Input RMSNorm
            struct QwenNormParamsHost np = { seq_len, QWEN3_HIDDEN, hdr.rms_eps };
            [enc setComputePipelineState:psoNorm];
            [enc setBuffer:bufH    offset:0           atIndex:0];
            [enc setBuffer:lb      offset:L.off_in_norm atIndex:1];
            [enc setBuffer:bufNorm offset:0           atIndex:2];
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(seq_len, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            // 2. Q, K, V projections
            encodeW4(enc, bufNorm, lb, L.off_q_w4, L.off_q_sc, bufQ, QWEN3_HIDDEN, QWEN3_Q_DIM);
            encodeW4(enc, bufNorm, lb, L.off_k_w4, L.off_k_sc, bufK, QWEN3_HIDDEN, QWEN3_KV_DIM);
            encodeW4(enc, bufNorm, lb, L.off_v_w4, L.off_v_sc, bufV, QWEN3_HIDDEN, QWEN3_KV_DIM);

            // 3. Per-head QK-RMSNorm + 1-D RoPE (theta = 5,000,000)
            struct QwenRopeParamsHost rp = { seq_len, QWEN3_Q_HEADS, QWEN3_KV_HEADS, hdr.rms_eps, hdr.rope_theta };
            [enc setComputePipelineState:psoQkRope];
            [enc setBuffer:bufQ offset:0          atIndex:0];
            [enc setBuffer:bufK offset:0          atIndex:1];
            [enc setBuffer:lb   offset:L.off_q_norm atIndex:2];
            [enc setBuffer:lb   offset:L.off_k_norm atIndex:3];
            [enc setBytes:&rp length:sizeof(rp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(QWEN3_Q_HEADS, seq_len, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            // 4. Causal GQA Attention (64:8)
            struct QwenAttnParamsHost ap = { seq_len, QWEN3_Q_HEADS, QWEN3_KV_HEADS, 1.0f / sqrtf(128.0f) };
            [enc setComputePipelineState:psoAttn];
            [enc setBuffer:bufQ offset:0 atIndex:0];
            [enc setBuffer:bufK offset:0 atIndex:1];
            [enc setBuffer:bufV offset:0 atIndex:2];
            [enc setBuffer:bufO offset:0 atIndex:3];
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(QWEN3_Q_HEADS, seq_len, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            // 5. O projection + Residual Add
            encodeW4(enc, bufO, lb, L.off_o_w4, L.off_o_sc, bufSub, QWEN3_Q_DIM, QWEN3_HIDDEN);
            uint32_t n4_h = (seq_len * QWEN3_HIDDEN) / 4u;
            [enc setComputePipelineState:psoAdd];
            [enc setBuffer:bufH   offset:0 atIndex:0];
            [enc setBuffer:bufSub offset:0 atIndex:1];
            [enc setBytes:&n4_h length:4 atIndex:2];
            [enc dispatchThreads:MTLSizeMake(n4_h, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // 6. Post-Attention RMSNorm + SwiGLU MLP (5120 -> 25600 -> 5120) + Residual Add
            [enc setComputePipelineState:psoNorm];
            [enc setBuffer:bufH    offset:0             atIndex:0];
            [enc setBuffer:lb      offset:L.off_post_norm atIndex:1];
            [enc setBuffer:bufNorm offset:0             atIndex:2];
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(seq_len, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            encodeW4(enc, bufNorm, lb, L.off_gate_w4, L.off_gate_sc, bufGate, QWEN3_HIDDEN, QWEN3_FFN);
            encodeW4(enc, bufNorm, lb, L.off_up_w4,   L.off_up_sc,   bufUp,   QWEN3_HIDDEN, QWEN3_FFN);

            uint32_t n4_f = (T_pad * QWEN3_FFN) / 4u;
            [enc setComputePipelineState:psoSwiGlu];
            [enc setBuffer:bufGate offset:0 atIndex:0];
            [enc setBuffer:bufUp   offset:0 atIndex:1];
            [enc setBuffer:bufGate offset:0 atIndex:2]; // in-place
            [enc setBytes:&n4_f length:4 atIndex:3];
            [enc dispatchThreads:MTLSizeMake(n4_f, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            encodeW4(enc, bufGate, lb, L.off_down_w4, L.off_down_sc, bufSub, QWEN3_FFN, QWEN3_HIDDEN);
            [enc setComputePipelineState:psoAdd];
            [enc setBuffer:bufH   offset:0 atIndex:0];
            [enc setBuffer:bufSub offset:0 atIndex:1];
            [enc setBytes:&n4_h length:4 atIndex:2];
            [enc dispatchThreads:MTLSizeMake(n4_h, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }

        double sec = h3_now_sec() - t0;

        // 4. Write exact unnormalized layer-50 hidden states [seq_len, 5120] float32!
        FILE *of = fopen(out_path, "wb");
        if (!of) { fprintf(stderr, "FATAL: cannot write %s\n", out_path); return 1; }
        float *row_f32 = (float *)malloc(QWEN3_HIDDEN * sizeof(float));
        const __fp16 *h_out = (const __fp16 *)bufH.contents;
        double rms = 0.0;
        for (uint32_t s = 0; s < seq_len; ++s) {
            for (uint32_t d = 0; d < QWEN3_HIDDEN; ++d) {
                float v = (float)h_out[(size_t)s * QWEN3_HIDDEN + d];
                row_f32[d] = v;
                rms += (double)v * (double)v;
            }
            fwrite(row_f32, sizeof(float), QWEN3_HIDDEN, of);
        }
        fclose(of);
        free(row_f32);
        free(token_ids);

        rms = sqrt(rms / (double)((size_t)seq_len * QWEN3_HIDDEN));
        printf("[h3_qwen3_enc] Encoded %u tokens across 50L Qwen3-VL-32B in %.2f s (%.1f tok/s) | RSS=%.2f GiB | rms=%.3f\n",
               seq_len, sec, (double)seq_len / sec, phys_gib(), rms);
    }
    return 0;
}
