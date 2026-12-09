#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <Accelerate/Accelerate.h>
#include <mach/mach.h>

#include "h3_common.h"
#include "h3m1_format.h"
#include "adaln_cheb.h"
#include "dit_scheduler.h"
#include "h3_block.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

struct W4GemmDimsHost {
    uint32_t M, N, K, num_k_tiles, kt_offset, total_k_tiles;
};

static double current_phys_footprint_gib(void) {
    task_vm_info_data_t vm;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm, &count) == KERN_SUCCESS)
        return (double)vm.phys_footprint / (1024.0 * 1024.0 * 1024.0);
    return 0.0;
}

static id<MTLIOCommandBuffer> enqueue_block_dma(id<MTLIOCommandQueue> ioQueue,
                                                id<MTLIOFileHandle> fileHandle,
                                                id<MTLBuffer> dstBuf,
                                                uint64_t fileOff,
                                                uint64_t blockBytes)
{
    id<MTLIOCommandBuffer> ioCmd = [ioQueue commandBuffer];
    const uint64_t stripes = 8ULL;
    const uint64_t slice   = (blockBytes / stripes) & ~16383ULL;
    uint64_t off = 0ULL;
    for (uint64_t s = 0; s < stripes; ++s) {
        uint64_t sz = (s == stripes - 1ULL) ? (blockBytes - off) : slice;
        [ioCmd loadBuffer:dstBuf offset:(NSUInteger)off size:(NSUInteger)sz
             sourceHandle:fileHandle sourceHandleOffset:(NSUInteger)(fileOff + off)];
        off += sz;
    }
    [ioCmd commit];
    return ioCmd;
}

static H3BlockWeights bind_ring_slot(id<MTLBuffer> ringBuf, const H3M1BlockLayout *L, uint32_t adaln_rank) {
    H3BlockWeights bw = {};
    uint8_t *base = (uint8_t *)ringBuf.contents;
    bw.to_q    = (H3W4Linear){ ringBuf, ringBuf, L->off_to_q_w4,    L->off_to_q_sc,    H3_HIDDEN_SIZE,    H3_ATTN_INNER_DIM };
    bw.to_k    = (H3W4Linear){ ringBuf, ringBuf, L->off_to_k_w4,    L->off_to_k_sc,    H3_HIDDEN_SIZE,    H3_ATTN_INNER_DIM };
    bw.to_v    = (H3W4Linear){ ringBuf, ringBuf, L->off_to_v_w4,    L->off_to_v_sc,    H3_HIDDEN_SIZE,    H3_ATTN_INNER_DIM };
    bw.to_out  = (H3W4Linear){ ringBuf, ringBuf, L->off_to_out_w4,  L->off_to_out_sc,  H3_ATTN_INNER_DIM, H3_HIDDEN_SIZE    };
    bw.ff_gate = (H3W4Linear){ ringBuf, ringBuf, L->off_ff_gate_w4, L->off_ff_gate_sc, H3_HIDDEN_SIZE,    H3_FFN_DIM        };
    bw.ff_up   = (H3W4Linear){ ringBuf, ringBuf, L->off_ff_up_w4,   L->off_ff_up_sc,   H3_HIDDEN_SIZE,    H3_FFN_DIM        };
    bw.ff_down = (H3W4Linear){ ringBuf, ringBuf, L->off_ff_down_w4, L->off_ff_down_sc, H3_FFN_DIM,        H3_HIDDEN_SIZE    };

    bw.norm1_w    = ringBuf; bw.norm1_off  = L->off_norm1_w;
    bw.norm2_w    = ringBuf; bw.norm2_off  = L->off_norm2_w;
    bw.norm_q     = ringBuf; bw.norm_q_off = L->off_norm_q;
    bw.norm_k     = ringBuf; bw.norm_k_off = L->off_norm_k;
    bw.rpbh_signs = ringBuf; bw.signs_off  = L->off_rpbh_signs;

    bw.adaln.out_dim = 6u * H3_HIDDEN_SIZE * H3_MODALITY_NUM;
    bw.adaln.rank    = adaln_rank;
    bw.adaln.B_q8    = (int8_t *)(base + L->off_adaln_q8);
    bw.adaln.B_scale = (__fp16 *)(base + L->off_adaln_scale);
    bw.adaln.bias    = (__fp16 *)(base + L->off_adaln_bias);
    return bw;
}

// Deterministic Box-Muller N(0, 1) Gaussian draw
static void fill_randn(float *dst, size_t n, uint64_t seed) {
    uint64_t rng = seed ? seed : 42ULL;
    size_t i = 0;
    while (i < n) {
        double u1 = ((double)(h3_splitmix64(&rng) >> 11) + 0.5) / 9007199254740992.0;
        double u2 = ((double)(h3_splitmix64(&rng) >> 11) + 0.5) / 9007199254740992.0;
        double r  = sqrt(-2.0 * log(u1));
        double th = 2.0 * M_PI * u2;
        dst[i++] = (float)(r * cos(th));
        if (i < n) dst[i++] = (float)(r * sin(th));
    }
}

// CPU exact RMSNorm(5376, eps=1e-5) for small text stream (refiner_final_norm) or norm_out
static void rmsnorm_f32_rows(const float *x, const __fp16 *w, float *y, uint32_t rows, uint32_t D, float eps) {
    for (uint32_t r = 0; r < rows; ++r) {
        const float *xr = x + (size_t)r * D;
        float       *yr = y + (size_t)r * D;
        double sq = 0.0;
        for (uint32_t d = 0; d < D; ++d) sq += (double)xr[d] * (double)xr[d];
        float inv = 1.0f / sqrtf((float)(sq / (double)D) + eps);
        for (uint32_t d = 0; d < D; ++d) yr[d] = xr[d] * inv * (float)w[d];
    }
}

// Run 2-layer Token Refiner on GPU using exact W4 32x32 MMA + Dense FlashAttention (no AdaLN, no RoPE!)
static void run_token_refiner(id<MTLDevice> dev, id<MTLLibrary> lib, id<MTLCommandQueue> queue,
                              id<MTLBuffer> ref0, id<MTLBuffer> ref1, const H3M1BlockLayout *L,
                              const __fp16 *final_norm_w, const float *codebook,
                              float *text_h_f32, uint32_t T_text, uint32_t apply_hadamard)
{
    auto pso = ^id<MTLComputePipelineState>(const char *name) {
        NSError *localErr = nil;
        return [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:[NSString stringWithUTF8String:name]] error:&localErr];
    };
    id<MTLBuffer> refBuf[2] = { ref0, ref1 };
    id<MTLComputePipelineState> psoW4     = pso("h3_w4_orbit_gemm_32x32");
    id<MTLComputePipelineState> psoNorm   = pso("h3_fused_norm_adaln_dual_layout");
    id<MTLComputePipelineState> psoQkRope = pso("h3_qk_norm_rope_headmajor");
    id<MTLComputePipelineState> psoAttn   = pso("h3_flash_attn_dense");
    id<MTLComputePipelineState> psoSwiGlu = pso("h3_swiglu_dual_layout");
    id<MTLComputePipelineState> psoAdd    = pso("h3_gated_residual_add");

    const uint32_t T_pad = ((T_text + 31u) / 32u) * 32u;

    id<MTLBuffer> bCB   = [dev newBufferWithLength:16u * 2u options:MTLResourceStorageModeShared];
    for (int i = 0; i < 16; ++i) ((__fp16 *)bCB.contents)[i] = (__fp16)codebook[i];

    // FP32 residual stream bH (overflow-proof across Qwen3 massive activations!)
    id<MTLBuffer> bH    = [dev newBufferWithLength:(size_t)T_pad * H3_HIDDEN_SIZE * 4u options:MTLResourceStorageModeShared];
    id<MTLBuffer> bZ    = [dev newBufferWithLength:(size_t)T_pad * H3_HIDDEN_SIZE * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> bNrm  = [dev newBufferWithLength:(size_t)T_pad * H3_HIDDEN_SIZE * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> bQ    = [dev newBufferWithLength:(size_t)T_pad * H3_ATTN_INNER_DIM * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> bK    = [dev newBufferWithLength:(size_t)T_pad * H3_ATTN_INNER_DIM * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> bV    = [dev newBufferWithLength:(size_t)T_pad * H3_ATTN_INNER_DIM * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> bQhm  = [dev newBufferWithLength:(size_t)T_pad * H3_ATTN_INNER_DIM * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> bKhm  = [dev newBufferWithLength:(size_t)T_pad * H3_ATTN_INNER_DIM * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> bVhm  = [dev newBufferWithLength:(size_t)T_pad * H3_ATTN_INNER_DIM * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> bSub  = [dev newBufferWithLength:(size_t)T_pad * H3_HIDDEN_SIZE * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> bGate = [dev newBufferWithLength:(size_t)T_pad * H3_FFN_DIM * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> bUp   = [dev newBufferWithLength:(size_t)T_pad * H3_FFN_DIM * 2u options:MTLResourceStorageModeShared];

    id<MTLBuffer> bZeroMod = [dev newBufferWithLength:H3_HIDDEN_SIZE * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> bOneMod  = [dev newBufferWithLength:H3_HIDDEN_SIZE * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> bIdxZero = [dev newBufferWithLength:T_pad options:MTLResourceStorageModeShared];
    id<MTLBuffer> bCosOne  = [dev newBufferWithLength:(size_t)T_pad * 96u * 4u options:MTLResourceStorageModeShared];
    id<MTLBuffer> bSinZero = [dev newBufferWithLength:(size_t)T_pad * 96u * 4u options:MTLResourceStorageModeShared];

    memset(bZ.contents, 0, bZ.length);
    memset(bZeroMod.contents, 0, bZeroMod.length);
    for (uint32_t d = 0; d < H3_HIDDEN_SIZE; ++d) ((__fp16 *)bOneMod.contents)[d] = (__fp16)1.0f;
    memset(bIdxZero.contents, 0, bIdxZero.length);
    memset(bSinZero.contents, 0, bSinZero.length);
    for (size_t i = 0; i < (size_t)T_pad * 96u; ++i) ((float *)bCosOne.contents)[i] = 1.0f;

    memset(bH.contents, 0, bH.length);
    memcpy(bH.contents, text_h_f32, (size_t)T_text * H3_HIDDEN_SIZE * sizeof(float));

    auto encW4 = ^(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> X, id<MTLBuffer> B,
                   uint64_t w4o, uint64_t sco, id<MTLBuffer> Y, uint32_t K, uint32_t N) {
        struct W4GemmDimsHost d = { T_pad, N, K, K / 32u, 0u, K / 32u };
        [enc setComputePipelineState:psoW4];
        [enc setBuffer:X offset:0 atIndex:0]; [enc setBuffer:B offset:w4o atIndex:1];
        [enc setBuffer:B offset:sco atIndex:2]; [enc setBuffer:bCB offset:0 atIndex:3];
        [enc setBuffer:Y offset:0 atIndex:4]; [enc setBytes:&d length:sizeof(d) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(N / 32u, T_pad / 32u, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    };

    for (int r = 0; r < 2; ++r) {
        id<MTLBuffer> rb = refBuf[r];
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        struct { uint32_t seq_len, hidden_size, m_gpu; float eps; uint32_t had; float sub_sc; } np = { T_text, H3_HIDDEN_SIZE, T_pad, H3_NORM_EPS, apply_hadamard, 1.0f };
        [enc setComputePipelineState:psoNorm];
        [enc setBuffer:bH offset:0 atIndex:0]; [enc setBuffer:bZ offset:0 atIndex:1];
        [enc setBuffer:rb offset:L->off_norm1_w atIndex:2];
        [enc setBuffer:bZeroMod offset:0 atIndex:3]; [enc setBuffer:bZeroMod offset:0 atIndex:4];
        [enc setBuffer:bZeroMod offset:0 atIndex:5]; [enc setBuffer:bIdxZero offset:0 atIndex:6];
        [enc setBuffer:rb offset:L->off_rpbh_signs atIndex:7];
        [enc setBuffer:bH offset:0 atIndex:8]; [enc setBuffer:bNrm offset:0 atIndex:9]; [enc setBuffer:bZ offset:0 atIndex:10];
        [enc setBytes:&np length:sizeof(np) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(T_text, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        encW4(enc, bNrm, rb, L->off_to_q_w4, L->off_to_q_sc, bQ, H3_HIDDEN_SIZE, H3_ATTN_INNER_DIM);
        encW4(enc, bNrm, rb, L->off_to_k_w4, L->off_to_k_sc, bK, H3_HIDDEN_SIZE, H3_ATTN_INNER_DIM);
        encW4(enc, bNrm, rb, L->off_to_v_w4, L->off_to_v_sc, bV, H3_HIDDEN_SIZE, H3_ATTN_INNER_DIM);

        struct { uint32_t seq_len, heads, cubes; float eps; } rp = { T_text, H3_NUM_HEADS, 64u, H3_NORM_EPS };
        [enc setComputePipelineState:psoQkRope];
        [enc setBuffer:bQ offset:0 atIndex:0]; [enc setBuffer:bK offset:0 atIndex:1]; [enc setBuffer:bV offset:0 atIndex:2];
        [enc setBuffer:rb offset:L->off_norm_q atIndex:3]; [enc setBuffer:rb offset:L->off_norm_k atIndex:4];
        [enc setBuffer:bCosOne offset:0 atIndex:5]; [enc setBuffer:bSinZero offset:0 atIndex:6];
        [enc setBuffer:bQhm offset:0 atIndex:7]; [enc setBuffer:bKhm offset:0 atIndex:8]; [enc setBuffer:bVhm offset:0 atIndex:9];
        [enc setBytes:&rp length:sizeof(rp) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(H3_NUM_HEADS, T_text, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        struct { uint32_t seq_len, heads, cubes, topk; float inv_sd, log_c; uint32_t pin_tok; } fp = { T_text, H3_NUM_HEADS, 64u, 0u, 1.0f / sqrtf(128.0f), 0.0f, 0u };
        [enc setComputePipelineState:psoAttn];
        [enc setBuffer:bQhm offset:0 atIndex:0]; [enc setBuffer:bKhm offset:0 atIndex:1];
        [enc setBuffer:bVhm offset:0 atIndex:2]; [enc setBuffer:bQ offset:0 atIndex:3];
        [enc setBytes:&fp length:sizeof(fp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(H3_NUM_HEADS, (T_text + 15u) / 16u, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        encW4(enc, bQ, rb, L->off_to_out_w4, L->off_to_out_sc, bSub, H3_ATTN_INNER_DIM, H3_HIDDEN_SIZE);
        struct { uint32_t seq_len, hidden_size; float sub_sc; } gp1 = { T_text, H3_HIDDEN_SIZE, 1.0f };
        [enc setComputePipelineState:psoAdd];
        [enc setBuffer:bH offset:0 atIndex:0]; [enc setBuffer:bSub offset:0 atIndex:1];
        [enc setBuffer:bOneMod offset:0 atIndex:2]; [enc setBuffer:bIdxZero offset:0 atIndex:3];
        [enc setBytes:&gp1 length:sizeof(gp1) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(H3_HIDDEN_SIZE / 4u, T_text, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

        // Norm2 + Scaled SwiGLU (1/64 -> down_proj -> *64 into FP32 bH!)
        [enc setComputePipelineState:psoNorm];
        [enc setBuffer:bH offset:0 atIndex:0]; [enc setBuffer:bZ offset:0 atIndex:1];
        [enc setBuffer:rb offset:L->off_norm2_w atIndex:2];
        [enc setBuffer:bZeroMod offset:0 atIndex:3]; [enc setBuffer:bZeroMod offset:0 atIndex:4];
        [enc setBuffer:bZeroMod offset:0 atIndex:5]; [enc setBuffer:bIdxZero offset:0 atIndex:6];
        [enc setBuffer:rb offset:L->off_rpbh_signs atIndex:7];
        [enc setBuffer:bH offset:0 atIndex:8]; [enc setBuffer:bNrm offset:0 atIndex:9]; [enc setBuffer:bZ offset:0 atIndex:10];
        [enc setBytes:&np length:sizeof(np) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(T_text, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        encW4(enc, bNrm, rb, L->off_ff_gate_w4, L->off_ff_gate_sc, bGate, H3_HIDDEN_SIZE, H3_FFN_DIM);
        encW4(enc, bNrm, rb, L->off_ff_up_w4,   L->off_ff_up_sc,   bUp,   H3_HIDDEN_SIZE, H3_FFN_DIM);
        struct { uint32_t chunk_tok, ffn_dim, m_gpu; float act_scale; } sp = { T_pad, H3_FFN_DIM, T_pad, 1.0f / 256.0f };
        [enc setComputePipelineState:psoSwiGlu];
        [enc setBuffer:bGate offset:0 atIndex:0]; [enc setBuffer:bUp offset:0 atIndex:1];
        [enc setBuffer:bGate offset:0 atIndex:2]; [enc setBuffer:bZ offset:0 atIndex:3];
        [enc setBytes:&sp length:sizeof(sp) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(H3_FFN_DIM / 4u, T_pad, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

        encW4(enc, bGate, rb, L->off_ff_down_w4, L->off_ff_down_sc, bSub, H3_FFN_DIM, H3_HIDDEN_SIZE);
        struct { uint32_t seq_len, hidden_size; float sub_sc; } gp2 = { T_text, H3_HIDDEN_SIZE, 256.0f };
        [enc setComputePipelineState:psoAdd];
        [enc setBuffer:bH offset:0 atIndex:0]; [enc setBuffer:bSub offset:0 atIndex:1];
        [enc setBuffer:bOneMod offset:0 atIndex:2]; [enc setBuffer:bIdxZero offset:0 atIndex:3];
        [enc setBytes:&gp2 length:sizeof(gp2) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(H3_HIDDEN_SIZE / 4u, T_text, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }

    rmsnorm_f32_rows((const float *)bH.contents, final_norm_w, text_h_f32, T_text, H3_HIDDEN_SIZE, H3_NORM_EPS);
}

static void print_usage(const char *prog) {
    printf("Usage: %s <model.h3m1> <h3_kernels.metallib> [options]\n", prog);
    printf("  --prompt-embeds <path>  [T_text, 5120] fp32 binary from h3_qwen3_enc\n");
    printf("  --out-video <path>      Output [1, 24, T_lat, H_lat, W_lat] fp32 video latents\n");
    printf("  --out-audio <path>      Output [2, 32, T_audio] fp32 stereo audio latents\n");
    printf("  --height <H> --width <W> --frames <F>  Canvas (multiple of 32) & frames (17n+5) [384x640, 124f]\n");
    printf("  --steps <N>             Denoising steps [default: 4]\n");
    printf("  --shift-v <f> --shift-a <f>  Video/Audio flow shifts [default: 6.0 / 3.0 for 768p Turbo]\n");
    printf("  --mode A|B              A=Exact-Grid all steps, B=Pyramid+Taylor Audio-Exact [default: A]\n");
    printf("  --seed <N>              Deterministic RNG seed [default: 42]\n");
    printf("  --no-ane                Disable Direct ANE (GPU+AMX fallback)\n");
}

int main(int argc, const char **argv) {
    @autoreleasepool {
        if (argc < 3) { print_usage(argv[0]); return 1; }

        const char *h3m1_path   = argv[1];
        const char *mlib_path   = argv[2];
        const char *prompt_path = NULL;
        const char *out_vid     = NULL;
        const char *out_aud     = NULL;
        uint32_t height = 384u, width = 640u, num_frames = 124u, steps = 4u;
        float shift_v = 6.0f, shift_a = 3.0f;
        int mode_b = 0;
        uint64_t seed = 42ULL;
        BOOL use_ane = YES;

        int debug_layers = 0;
        int dense_attn = 0;
        uint32_t sparse_pct = 0u; // 0 = exact dense in Mode A; Mode B defaults to 50% Full-128d Audio-Exact Sparse!
        for (int i = 3; i < argc; ++i) {
            if      (strcmp(argv[i], "--prompt-embeds") == 0 && i + 1 < argc) prompt_path = argv[++i];
            else if (strcmp(argv[i], "--out-video") == 0     && i + 1 < argc) out_vid     = argv[++i];
            else if (strcmp(argv[i], "--out-audio") == 0     && i + 1 < argc) out_aud     = argv[++i];
            else if (strcmp(argv[i], "--height") == 0        && i + 1 < argc) height      = (uint32_t)atoi(argv[++i]);
            else if (strcmp(argv[i], "--width") == 0         && i + 1 < argc) width       = (uint32_t)atoi(argv[++i]);
            else if (strcmp(argv[i], "--frames") == 0        && i + 1 < argc) num_frames  = (uint32_t)atoi(argv[++i]);
            else if (strcmp(argv[i], "--steps") == 0         && i + 1 < argc) steps       = (uint32_t)atoi(argv[++i]);
            else if (strcmp(argv[i], "--shift-v") == 0       && i + 1 < argc) shift_v     = (float)atof(argv[++i]);
            else if (strcmp(argv[i], "--shift-a") == 0       && i + 1 < argc) shift_a     = (float)atof(argv[++i]);
            else if (strcmp(argv[i], "--mode") == 0          && i + 1 < argc) mode_b      = (argv[++i][0] == 'B' || argv[i][0] == 'b');
            else if (strcmp(argv[i], "--seed") == 0          && i + 1 < argc) seed        = (uint64_t)atoll(argv[++i]);
            else if (strcmp(argv[i], "--sparse-pct") == 0    && i + 1 < argc) sparse_pct  = (uint32_t)atoi(argv[++i]);
            else if (strcmp(argv[i], "--dense-attn") == 0)                    dense_attn  = 1;
            else if (strcmp(argv[i], "--no-ane") == 0)                        use_ane     = NO;
            else if (strcmp(argv[i], "--debug") == 0)                         debug_layers = 1;
        }

        // 1. Open .h3m1 v2 container & load resident Globals (~173 MiB)
        FILE *fp = fopen(h3m1_path, "rb");
        if (!fp) { fprintf(stderr, "FATAL: cannot open %s\n", h3m1_path); return 1; }
        H3M1Header hdr;
        if (fread(&hdr, sizeof(hdr), 1, fp) != 1 || hdr.magic != H3M1_MAGIC || hdr.version != H3M1_VERSION) {
            fprintf(stderr, "FATAL: invalid .h3m1 v2 header in %s\n", h3m1_path);
            fclose(fp);
            return 1;
        }

        H3M1GlobalsLayout G = h3m1_compute_globals_layout(hdr.adaln_rank);
        H3M1BlockLayout   L = h3m1_compute_block_layout(hdr.adaln_rank);
        uint8_t *gbuf = (uint8_t *)h3_alloc_aligned(128, (size_t)hdr.size_globals);
        fseek(fp, (long)hdr.off_globals, SEEK_SET);
        if (fread(gbuf, 1, (size_t)hdr.size_globals, fp) != (size_t)hdr.size_globals) {
            fprintf(stderr, "FATAL: short read on globals\n"); fclose(fp); return 1;
        }

        H3TimeEmbedder te = {
            (float *)(gbuf + G.off_te_w1), (float *)(gbuf + G.off_te_b1),
            (float *)(gbuf + G.off_te_w2), (float *)(gbuf + G.off_te_b2)
        };
        H3AdaLnManifoldBasis basis = { hdr.adaln_rank, H3_TIME_EMBED_DIM, (float *)(gbuf + G.off_adaln_vr), 0.0 };

        const float  *proj_in_w        = (const float  *)(gbuf + G.off_proj_in_w);
        const float  *proj_in_b        = (const float  *)(gbuf + G.off_proj_in_b);
        const float  *audio_proj_in_w  = (const float  *)(gbuf + G.off_audio_proj_in_w);
        const float  *audio_proj_in_b  = (const float  *)(gbuf + G.off_audio_proj_in_b);
        const __fp16 *ctx_emb_w        = (const __fp16 *)(gbuf + G.off_ctx_emb_w);
        const __fp16 *ctx_emb_b        = (const __fp16 *)(gbuf + G.off_ctx_emb_b);
        const __fp16 *refiner_fnorm    = (const __fp16 *)(gbuf + G.off_refiner_final_norm);
        const __fp16 *norm_out_norm    = (const __fp16 *)(gbuf + G.off_norm_out_norm);
        const __fp16 *norm_out_lin_w   = (const __fp16 *)(gbuf + G.off_norm_out_lin_w);
        const __fp16 *norm_out_lin_b   = (const __fp16 *)(gbuf + G.off_norm_out_lin_b);
        const float  *proj_out_w       = (const float  *)(gbuf + G.off_proj_out_w);
        const float  *proj_out_b       = (const float  *)(gbuf + G.off_proj_out_b);
        const float  *audio_proj_out_w = (const float  *)(gbuf + G.off_audio_proj_out_w);
        const float  *audio_proj_out_b = (const float  *)(gbuf + G.off_audio_proj_out_b);

        // 2. Load prompt embeddings [T_text, 5120] fp32
        uint32_t T_text = 64u;
        float *raw_text = NULL;
        if (prompt_path) {
            FILE *pf = fopen(prompt_path, "rb");
            if (!pf) { fprintf(stderr, "FATAL: cannot open prompt embeds %s\n", prompt_path); return 1; }
            fseek(pf, 0, SEEK_END);
            long pbytes = ftell(pf);
            fseek(pf, 0, SEEK_SET);
            T_text = (uint32_t)(pbytes / (long)(H3_TEXT_DIM * 4u));
            raw_text = (float *)h3_alloc_aligned(64, (size_t)T_text * H3_TEXT_DIM * 4u);
            if (fread(raw_text, 4u, (size_t)T_text * H3_TEXT_DIM, pf) != (size_t)T_text * H3_TEXT_DIM) {
                fprintf(stderr, "FATAL: short read on prompt embeds\n"); return 1;
            }
            fclose(pf);
        } else {
            raw_text = (float *)h3_alloc_aligned(64, (size_t)T_text * H3_TEXT_DIM * 4u);
            fill_randn(raw_text, (size_t)T_text * H3_TEXT_DIM, seed + 7ULL);
        }

        // 3. Init Metal + 2-slot QD8 NVMe ring
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:mlib_path]] error:&err];
        id<MTLCommandQueue> mainQueue = [dev newCommandQueue];
        id<MTLIOFileHandle> ioFile = [dev newIOFileHandleWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:h3m1_path]] error:&err];
        MTLIOCommandQueueDescriptor *ioDesc = [MTLIOCommandQueueDescriptor new];
        ioDesc.priority = MTLIOPriorityHigh;
        ioDesc.type = MTLIOCommandQueueTypeConcurrent;
        ioDesc.maxCommandsInFlight = 32;
        ioDesc.maxCommandBufferCount = 32;
        id<MTLIOCommandQueue> ioQueue = [dev newIOCommandQueueWithDescriptor:ioDesc error:&err];

        id<MTLBuffer> ring[2] = {
            [dev newBufferWithLength:(NSUInteger)hdr.block_stride options:MTLResourceStorageModeShared],
            [dev newBufferWithLength:(NSUInteger)hdr.block_stride options:MTLResourceStorageModeShared]
        };

        // 4. Context embedder (5120 -> 5376) + 2-Layer Token Refiner (run ONCE per clip!)
        float *text_embeds = (float *)h3_alloc_aligned(64, (size_t)T_text * H3_HIDDEN_SIZE * 4u);
        {
            float *ctx_w_f32 = (float *)h3_alloc_aligned(64, (size_t)H3_HIDDEN_SIZE * H3_TEXT_DIM * 4u);
            for (size_t i = 0; i < (size_t)H3_HIDDEN_SIZE * H3_TEXT_DIM; ++i) ctx_w_f32[i] = (float)ctx_emb_w[i];
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        (int)T_text, (int)H3_HIDDEN_SIZE, (int)H3_TEXT_DIM,
                        1.0f, raw_text, (int)H3_TEXT_DIM, ctx_w_f32, (int)H3_TEXT_DIM,
                        0.0f, text_embeds, (int)H3_HIDDEN_SIZE);
            for (uint32_t t = 0; t < T_text; ++t)
                for (uint32_t d = 0; d < H3_HIDDEN_SIZE; ++d)
                    text_embeds[(size_t)t * H3_HIDDEN_SIZE + d] += (float)ctx_emb_b[d];
            free(ctx_w_f32);
            free(raw_text);

            // Load both refiner blocks into ring[0] and ring[1] temporarily, run refiner, then reuse ring for 50L!
            fseek(fp, (long)hdr.off_refiner, SEEK_SET);
            if (fread(ring[0].contents, 1, (size_t)hdr.block_stride, fp) != (size_t)hdr.block_stride ||
                fread(ring[1].contents, 1, (size_t)hdr.block_stride, fp) != (size_t)hdr.block_stride) {
                fprintf(stderr, "FATAL: short read on refiner blocks\n"); return 1;
            }
            run_token_refiner(dev, lib, mainQueue, ring[0], ring[1], &L, refiner_fnorm, hdr.codebook,
                              text_embeds, T_text, hdr.apply_hadamard);
            if (debug_layers) {
                float mx = 0; int bad = 0;
                for (size_t i = 0; i < (size_t)T_text * H3_HIDDEN_SIZE; ++i) {
                    float v = text_embeds[i];
                    if (!isfinite(v)) bad++; else if (fabsf(v) > mx) mx = fabsf(v);
                }
                printf("[DEBUG] after token_refiner: max_abs=%.2f bad=%d\n", mx, bad);
            }
        }
        fclose(fp);

        // 5. Compute exact MiniMax-H3 latent geometry (17n+5 -> 5n+2, 40 Hz stereo audio)
        while ((num_frames % 17u) != 5u) num_frames++;
        const uint32_t T_lat   = ((num_frames - 5u) / 17u) * 5u + 2u;
        const uint32_t H_lat   = height / 16u;
        const uint32_t W_lat   = width  / 16u;
        const uint32_t H_patch = H_lat  / 2u;
        const uint32_t W_patch = W_lat  / 2u;
        const uint32_t T_audio = (uint32_t)lrint(((double)num_frames / 24.0) * 40.0);
        const uint32_t N_audio = T_audio * 2u; // Stereo channel-major

        H3PackedLayout fullL, coarseL;
        h3_layout_build(&fullL,   T_lat, H_patch, W_patch, N_audio, T_text, 0);
        h3_layout_build(&coarseL, T_lat, H_patch, W_patch, N_audio, T_text, 1);

        H3DualSchedule sched;
        h3_schedule_init(&sched, steps, shift_v, shift_a);

        double t_init0 = h3_now_sec();
        H3BlockEngine *engine = [[H3BlockEngine alloc] initWithDevice:dev library:lib maxSeqLen:fullL.seq_len enableAne:use_ane];
        double init_ms = (h3_now_sec() - t_init0) * 1e3;

        printf("========================================================================\n");
        printf(" h3-t6000 — MiniMax-H3 Bare-Metal Tri-Silicon Video+Audio DiT Engine\n");
        printf("========================================================================\n");
        printf("Model         : %s (50L + 2L Refiner, Turbo=%s)\n", h3m1_path, (hdr.flags & 1u) ? "YES" : "NO");
        printf("Compute Mode  : %s (init %.0f ms)\n",
               engine.aneActive ? "TRI-SILICON (GPU + Dual-AMX + Direct ANE)" : "DUAL-SILICON (GPU + Dual-AMX)", init_ms);
        printf("Output Target : %ux%u, %u frames (%.2fs @ 24fps) | Latents: (%u,%u,%u) Audio: 2x%u\n",
               width, height, num_frames, (double)num_frames / 24.0, T_lat, H_lat, W_lat, T_audio);
        printf("Packed Seq    : Full S=%u (%u video + %u audio + %u text) | Schedule: %u steps (sv=%.1f sa=%.1f)\n",
               fullL.seq_len, fullL.num_video, N_audio, T_text, steps, shift_v, shift_a);
        printf("Mode / Seed   : Mode %s | seed=%llu | Init RSS=%.2f GiB\n\n",
               mode_b ? "B (Pyramid+Taylor)" : "A (Exact-Grid)", (unsigned long long)seed, current_phys_footprint_gib());

        // 6. Draw exact initial Gaussian noise for video [num_video, 96] (raster) & audio [N_audio, 32]
        float *vid_eps_raster = (float *)h3_alloc_aligned(64, (size_t)fullL.num_video * H3_VIDEO_PATCH_DIM * 4u);
        float *vid_x_raster   = (float *)h3_alloc_aligned(64, (size_t)fullL.num_video * H3_VIDEO_PATCH_DIM * 4u);
        float *vid_x_coarse   = (float *)h3_alloc_aligned(64, (size_t)coarseL.num_video * H3_VIDEO_PATCH_DIM * 4u);
        float *aud_x          = (float *)h3_alloc_aligned(64, (size_t)N_audio * H3_AUDIO_CHANNELS * 4u);

        fill_randn(vid_eps_raster, (size_t)fullL.num_video * H3_VIDEO_PATCH_DIM, seed);
        memcpy(vid_x_raster, vid_eps_raster, (size_t)fullL.num_video * H3_VIDEO_PATCH_DIM * 4u);
        fill_randn(aud_x, (size_t)N_audio * H3_AUDIO_CHANNELS, seed + 100003ULL);

        if (mode_b && steps >= 4u) {
            h3_pyramid_downsample_2x2(vid_x_raster, vid_x_coarse, T_lat, H_patch, W_patch, H3_VIDEO_PATCH_DIM);
        }

        // Reusable working buffers — FP32 residual stream bufH & bufHAudio (full BF16/FP32 dynamic range!)
        id<MTLBuffer> bufH   = [dev newBufferWithLength:(size_t)fullL.seq_len * H3_HIDDEN_SIZE * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufMod = [dev newBufferWithLength:(size_t)6u * H3_MODALITY_NUM * H3_HIDDEN_SIZE * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufIdx = [dev newBufferWithLength:fullL.seq_len options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufCos = [dev newBufferWithLength:(size_t)fullL.seq_len * 96u * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufSin = [dev newBufferWithLength:(size_t)fullL.seq_len * 96u * 4u options:MTLResourceStorageModeShared];

        const uint32_t audioTextSeq = ((N_audio + T_text + 63u) / 64u) * 64u;
        id<MTLBuffer> bufHAudio   = [dev newBufferWithLength:(size_t)audioTextSeq * H3_HIDDEN_SIZE * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufIdxAudio = [dev newBufferWithLength:audioTextSeq options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufCosAudio = [dev newBufferWithLength:(size_t)audioTextSeq * 96u * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufSinAudio = [dev newBufferWithLength:(size_t)audioTextSeq * 96u * 4u options:MTLResourceStorageModeShared];

        float *vid_morton_in = (float *)h3_alloc_aligned(64, (size_t)fullL.num_video * H3_VIDEO_PATCH_DIM * 4u);
        float *proj_tmp      = (float *)h3_alloc_aligned(64, (size_t)fullL.seq_len * H3_HIDDEN_SIZE * 4u);
        float *vel_vid       = (float *)h3_alloc_aligned(64, (size_t)fullL.num_video * H3_VIDEO_PATCH_DIM * 4u);
        float *vel_aud       = (float *)h3_alloc_aligned(64, (size_t)N_audio * H3_AUDIO_CHANNELS * 4u);

        H3TaylorCache tcache;
        h3_taylor_cache_init(&tcache, fullL.seq_len);
        float *hStageSnap = (float *)h3_alloc_aligned(64, (size_t)fullL.seq_len * H3_HIDDEN_SIZE * 4u);

        double total_sec = 0.0, peak_rss = current_phys_footprint_gib();

        // ====================================================================
        // MAIN MINIMAX-H3 DENOISING LOOP
        // ====================================================================
        for (uint32_t step = 0; step < steps; ++step) {
            const float sig_v      = sched.sigmas_v[step];
            const float sig_v_next = sched.sigmas_v[step + 1u];
            const float sig_a      = sched.sigmas_a[step];
            const float sig_a_next = sched.sigmas_a[step + 1u];
            // MiniMax-H3 timestep convention: t = 1 - sigma (t=0 noise, t=1 clean)!
            const float t_v = 1.0f - sig_v;
            const float t_a = 1.0f - sig_a;

            int step_coarse = 0, step_record_tc = 0, step_taylor_skip = 0;
            if (mode_b && steps >= 4u) {
                if (step < 2u)       step_coarse = 1;
                else if (step == 2u) step_record_tc = 1;
                else if (step == 3u && steps == 4u) step_taylor_skip = 1;
                else if (step == 3u) step_taylor_skip = 1;
            }

            const H3PackedLayout *CurL = step_coarse ? &coarseL : &fullL;
            const uint32_t S = CurL->seq_len;
            const uint32_t NV = CurL->num_video;
            const float *cur_vid_raster = step_coarse ? vid_x_coarse : vid_x_raster;

            // Gather video patches in 3D Morton order -> FP32 proj_in (96 -> 5376)
            for (uint32_t m = 0; m < NV; ++m) {
                uint32_t r = CurL->morton_to_raster[m];
                memcpy(vid_morton_in + (size_t)m * H3_VIDEO_PATCH_DIM,
                       cur_vid_raster + (size_t)r * H3_VIDEO_PATCH_DIM,
                       H3_VIDEO_PATCH_DIM * sizeof(float));
            }
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        (int)NV, (int)H3_HIDDEN_SIZE, (int)H3_VIDEO_PATCH_DIM,
                        1.0f, vid_morton_in, (int)H3_VIDEO_PATCH_DIM, proj_in_w, (int)H3_VIDEO_PATCH_DIM,
                        0.0f, proj_tmp, (int)H3_HIDDEN_SIZE);

            // Audio proj_in (32 -> 5376)
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        (int)N_audio, (int)H3_HIDDEN_SIZE, (int)H3_AUDIO_CHANNELS,
                        1.0f, aud_x, (int)H3_AUDIO_CHANNELS, audio_proj_in_w, (int)H3_AUDIO_CHANNELS,
                        0.0f, proj_tmp + (size_t)NV * H3_HIDDEN_SIZE, (int)H3_HIDDEN_SIZE);

            // Pack into FP32 bufH: [video | audio | refined text | zero pad]
            float *hDst = (float *)bufH.contents;
            memset(hDst, 0, (size_t)S * H3_HIDDEN_SIZE * 4u);
            for (uint32_t r = 0; r < NV; ++r) {
                const float *src = proj_tmp + (size_t)r * H3_HIDDEN_SIZE;
                float *dst = hDst + (size_t)r * H3_HIDDEN_SIZE;
                for (uint32_t d = 0; d < H3_HIDDEN_SIZE; ++d) dst[d] = src[d] + proj_in_b[d];
            }
            for (uint32_t r = 0; r < N_audio; ++r) {
                const float *src = proj_tmp + (size_t)(NV + r) * H3_HIDDEN_SIZE;
                float *dst = hDst + (size_t)(NV + r) * H3_HIDDEN_SIZE;
                for (uint32_t d = 0; d < H3_HIDDEN_SIZE; ++d) dst[d] = src[d] + audio_proj_in_b[d];
            }
            memcpy(hDst + (size_t)(NV + N_audio) * H3_HIDDEN_SIZE, text_embeds, (size_t)T_text * H3_HIDDEN_SIZE * 4u);

            memcpy(bufIdx.contents, CurL->token_tags, S);
            memcpy(bufCos.contents, CurL->rope_cos, (size_t)S * 96u * 4u);
            memcpy(bufSin.contents, CurL->rope_sin, (size_t)S * 96u * 4u);

            const uint32_t validS = NV + N_audio + T_text;
            const uint32_t validAT = N_audio + T_text;
            if (step_taylor_skip) {
                memset(bufIdxAudio.contents, 1, audioTextSeq);
                memset(bufCosAudio.contents, 0, (size_t)audioTextSeq * 96u * 4u);
                memset(bufSinAudio.contents, 0, (size_t)audioTextSeq * 96u * 4u);
                memcpy(bufIdxAudio.contents, CurL->token_tags + NV, validAT);
                memcpy(bufCosAudio.contents, CurL->rope_cos + (size_t)NV * 96u, (size_t)validAT * 96u * 4u);
                memcpy(bufSinAudio.contents, CurL->rope_sin + (size_t)NV * 96u, (size_t)validAT * 96u * 4u);
            }

            uint32_t realCubes = (validS + 63u) / 64u;
            uint32_t pinStartCube = NV / 64u; // Pin ALL audio + text cubes (including boundary cube!)
            uint32_t eff_pct = (sparse_pct > 0u) ? sparse_pct : (mode_b ? 50u : 0u);
            uint32_t topk = 0u;
            // Mode A defaults to 100% exact dense FlashAttention-2; Mode B (or explicit --sparse-pct)
            // runs Full-128d Audio-Exact Sparse on middle layers (6..43) + exact dense on edge layers!
            if (!dense_attn && realCubes > 48u && eff_pct > 0u && eff_pct < 100u) {
                uint32_t pinnedCnt = (realCubes > pinStartCube ? (realCubes - pinStartCube) : 0u) + 3u;
                topk = (uint32_t)((realCubes * eff_pct + 99u) / 100u);
                if (topk < pinnedCnt + 16u) topk = pinnedCnt + 16u;
                if (topk >= realCubes) topk = 0u;
            }

            const double t_step0 = h3_now_sec();
            id<MTLIOCommandBuffer> dmaCb = enqueue_block_dma(ioQueue, ioFile, ring[0], hdr.off_blocks, hdr.block_stride);

            for (uint32_t l = 0; l < hdr.logical_layers; ++l) {
                int slot = (int)(l & 1u);
                [dmaCb waitUntilCompleted];
                if (l + 1u < hdr.logical_layers) {
                    uint32_t phys_next = (l + 1u) % hdr.num_layers;
                    dmaCb = enqueue_block_dma(ioQueue, ioFile, ring[slot ^ 1],
                                              hdr.off_blocks + (uint64_t)phys_next * hdr.block_stride,
                                              hdr.block_stride);
                }

                H3BlockWeights bw = bind_ring_slot(ring[slot], &L, hdr.adaln_rank);
                h3_adaln_eval_block_dual(&te, &basis, &bw.adaln, t_v, t_a, (__fp16 *)bufMod.contents);

                if (step_record_tc) {
                    for (uint32_t st = 0; st < 3u; ++st)
                        if (l == tcache.stage_start[st])
                            memcpy(hStageSnap, bufH.contents, (size_t)S * H3_HIDDEN_SIZE * 4u);
                }

                if (step_taylor_skip && l >= 8u && l <= 31u) {
                    if (l == 8u) {
                        h3_taylor_apply_video_extrap(&tcache, 0u, sig_v, (float *)bufH.contents, NV);
                        memset(bufHAudio.contents, 0, (size_t)audioTextSeq * H3_HIDDEN_SIZE * 4u);
                        memcpy(bufHAudio.contents, ((const float *)bufH.contents) + (size_t)NV * H3_HIDDEN_SIZE,
                               (size_t)validAT * H3_HIDDEN_SIZE * 4u);
                    } else if (l == 20u) {
                        h3_taylor_apply_video_extrap(&tcache, 1u, sig_v, (float *)bufH.contents, NV);
                    }
                    [engine runBlock:&bw hiddenStates:bufHAudio adalnModBuf:bufMod adalnIdx:bufIdxAudio
                             ropeCos:bufCosAudio ropeSin:bufSinAudio
                              seqLen:audioTextSeq validSeqLen:validAT pinStartCube:0u sparseTopK:0u useSummaryKV:NO applyHadamard:(hdr.apply_hadamard != 0u)];
                    if (l == 31u) {
                        memcpy(((float *)bufH.contents) + (size_t)NV * H3_HIDDEN_SIZE, bufHAudio.contents,
                               (size_t)validAT * H3_HIDDEN_SIZE * 4u);
                    }
                } else {
                    // Critical early/late edge layers (0..5, 44..49) always run 100% exact dense attention!
                    uint32_t blk_topk = (l < 6u || l >= 44u) ? 0u : topk;
                    [engine runBlock:&bw hiddenStates:bufH adalnModBuf:bufMod adalnIdx:bufIdx
                             ropeCos:bufCos ropeSin:bufSin
                              seqLen:S validSeqLen:validS pinStartCube:pinStartCube sparseTopK:blk_topk useSummaryKV:NO applyHadamard:(hdr.apply_hadamard != 0u)];
                }

                if (debug_layers) {
                    const float *hp = (const float *)bufH.contents;
                    float mx_v = 0, mx_a = 0, mx_t = 0; int bad = 0;
                    for (uint32_t r = 0; r < validS; ++r) {
                        for (uint32_t d = 0; d < H3_HIDDEN_SIZE; ++d) {
                            float v = hp[(size_t)r * H3_HIDDEN_SIZE + d];
                            if (!isfinite(v)) bad++;
                            else {
                                float av = fabsf(v);
                                if (r < NV) { if (av > mx_v) mx_v = av; }
                                else if (r < NV + N_audio) { if (av > mx_a) mx_a = av; }
                                else { if (av > mx_t) mx_t = av; }
                            }
                        }
                    }
                    printf("[DEBUG] step=%u block=%02u: max_v=%.1f max_a=%.1f max_t=%.1f bad=%d\n",
                           step, l, mx_v, mx_a, mx_t, bad);
                    fflush(stdout);
                    if (bad > 0) return 2;
                }

                if (step_record_tc) {
                    for (uint32_t st = 0; st < 3u; ++st)
                        if (l == tcache.stage_end[st])
                            h3_taylor_record_stage(&tcache, st, hStageSnap, (const float *)bufH.contents);
                }
            }
            if (step_record_tc) h3_taylor_advance_step(&tcache, sig_v);

            // Exact norm_out: shift, scale = norm_out.linear(silu(temb(t))) -> RMSNorm * (1 + scale) + shift
            float gamma_v[H3_TIME_EMBED_DIM], gamma_a[H3_TIME_EMBED_DIM];
            h3_eval_silu_temb(&te, t_v, gamma_v);
            h3_eval_silu_temb(&te, t_a, gamma_a);

            float shift_v_out[H3_HIDDEN_SIZE], scale_v_out[H3_HIDDEN_SIZE];
            float shift_a_out[H3_HIDDEN_SIZE], scale_a_out[H3_HIDDEN_SIZE];
            for (uint32_t d = 0; d < H3_HIDDEN_SIZE; ++d) {
                const __fp16 *ws = norm_out_lin_w + (size_t)d * H3_TIME_EMBED_DIM;
                const __fp16 *wc = norm_out_lin_w + (size_t)(H3_HIDDEN_SIZE + d) * H3_TIME_EMBED_DIM;
                double sv = (float)norm_out_lin_b[d], cv = (float)norm_out_lin_b[H3_HIDDEN_SIZE + d];
                double sa = sv, ca = cv;
                for (uint32_t k = 0; k < H3_TIME_EMBED_DIM; ++k) {
                    float wsv = (float)ws[k], wcv = (float)wc[k];
                    sv += wsv * gamma_v[k]; cv += wcv * gamma_v[k];
                    sa += wsv * gamma_a[k]; ca += wcv * gamma_a[k];
                }
                shift_v_out[d] = (float)sv; scale_v_out[d] = (float)cv;
                shift_a_out[d] = (float)sa; scale_a_out[d] = (float)ca;
            }

            // Normalize FP32 video & audio rows directly (overflow-proof!)
            for (uint32_t r = 0; r < NV + N_audio; ++r) {
                const float *hr = ((const float *)bufH.contents) + (size_t)r * H3_HIDDEN_SIZE;
                float *dst = proj_tmp + (size_t)r * H3_HIDDEN_SIZE;
                double sq = 0.0;
                for (uint32_t d = 0; d < H3_HIDDEN_SIZE; ++d) sq += (double)hr[d] * (double)hr[d];
                float inv = (float)(1.0 / sqrt(sq / (double)H3_HIDDEN_SIZE + (double)H3_NORM_EPS));
                const float *sh = (r < NV) ? shift_v_out : shift_a_out;
                const float *sc = (r < NV) ? scale_v_out : scale_a_out;
                for (uint32_t d = 0; d < H3_HIDDEN_SIZE; ++d) {
                    dst[d] = (hr[d] * inv * (float)norm_out_norm[d]) * (1.0f + sc[d]) + sh[d];
                }
            }

            // FP32 Output Heads: proj_out (5376 -> 96) & audio_proj_out (5376 -> 32)
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        (int)NV, (int)H3_VIDEO_PATCH_DIM, (int)H3_HIDDEN_SIZE,
                        1.0f, proj_tmp, (int)H3_HIDDEN_SIZE, proj_out_w, (int)H3_HIDDEN_SIZE,
                        0.0f, vel_vid, (int)H3_VIDEO_PATCH_DIM);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        (int)N_audio, (int)H3_AUDIO_CHANNELS, (int)H3_HIDDEN_SIZE,
                        1.0f, proj_tmp + (size_t)NV * H3_HIDDEN_SIZE, (int)H3_HIDDEN_SIZE,
                        audio_proj_out_w, (int)H3_HIDDEN_SIZE,
                        0.0f, vel_aud, (int)H3_AUDIO_CHANNELS);

            // Exact MiniMax-H3 Reversed-Sign Data-Ward Rectified-Flow Euler Step!
            //   x0 = x_t + sigma * v  (PLUS sign!)
            //   x_next = (sigma_next / sigma) * x_t + (1 - sigma_next / sigma) * x0
            const float ratio_v = (sig_v > 1e-8f) ? (sig_v_next / sig_v) : 0.0f;
            const float ratio_a = (sig_a > 1e-8f) ? (sig_a_next / sig_a) : 0.0f;

            float *vid_target = step_coarse ? vid_x_coarse : vid_x_raster;
            if (step_coarse && step == 1u) {
                // Transition from Coarse 2x2 Pyramid -> Full Resolution via exact clean x0 upsample + deterministic re-noise!
                float *x0_coarse = (float *)malloc((size_t)NV * H3_VIDEO_PATCH_DIM * sizeof(float));
                for (uint32_t m = 0; m < NV; ++m) {
                    uint32_t r = CurL->morton_to_raster[m];
                    const float *vm = vel_vid + (size_t)m * H3_VIDEO_PATCH_DIM;
                    const float *xm = vid_x_coarse + (size_t)r * H3_VIDEO_PATCH_DIM;
                    float       *x0 = x0_coarse + (size_t)r * H3_VIDEO_PATCH_DIM;
                    for (uint32_t c = 0; c < H3_VIDEO_PATCH_DIM; ++c) x0[c] = xm[c] + sig_v * (vm[c] + proj_out_b[c]);
                }
                h3_pyramid_upsample_renoise(x0_coarse, vid_eps_raster, vid_x_raster,
                                            T_lat, H_patch, W_patch, H3_VIDEO_PATCH_DIM, sig_v_next);
                free(x0_coarse);
            } else {
                for (uint32_t m = 0; m < NV; ++m) {
                    uint32_t r = CurL->morton_to_raster[m];
                    const float *vm = vel_vid + (size_t)m * H3_VIDEO_PATCH_DIM;
                    float       *xm = vid_target + (size_t)r * H3_VIDEO_PATCH_DIM;
                    for (uint32_t c = 0; c < H3_VIDEO_PATCH_DIM; ++c) {
                        float x0 = xm[c] + sig_v * (vm[c] + proj_out_b[c]);
                        xm[c] = ratio_v * xm[c] + (1.0f - ratio_v) * x0;
                    }
                }
            }

            for (uint32_t a = 0; a < N_audio; ++a) {
                const float *va = vel_aud + (size_t)a * H3_AUDIO_CHANNELS;
                float       *xa = aud_x   + (size_t)a * H3_AUDIO_CHANNELS;
                for (uint32_t c = 0; c < H3_AUDIO_CHANNELS; ++c) {
                    float x0 = xa[c] + sig_a * (va[c] + audio_proj_out_b[c]);
                    xa[c] = ratio_a * xa[c] + (1.0f - ratio_a) * x0;
                }
            }

            double step_sec = h3_now_sec() - t_step0;
            total_sec += step_sec;
            double rss = current_phys_footprint_gib();
            if (rss > peak_rss) peak_rss = rss;

            printf("  Step %u/%u | t_v=%.3f t_a=%.3f | S=%5u (topk=%2u) | %5.1fs | %.1f eff tok/s | RSS=%.2f GiB\n",
                   step + 1u, steps, t_v, t_a, S, topk, step_sec, (double)fullL.seq_len / step_sec, rss);
            fflush(stdout);
        }

        // 7. Unpatchify video [T_lat*H_p*W_p, 24*1*2*2] -> [1, 24, T_lat, H_lat, W_lat] & save!
        if (out_vid) {
            size_t total_v = (size_t)24u * T_lat * H_lat * W_lat;
            float *vid_out = (float *)h3_alloc_aligned(64, total_v * sizeof(float));
            // Inverse of patchify permute(0, 2, 4, 6, 1, 3, 5, 7) -> (c, t, hp*2+ph, wp*2+pw)
            for (uint32_t t = 0; t < T_lat; ++t) {
                for (uint32_t hp = 0; hp < H_patch; ++hp) {
                    for (uint32_t wp = 0; wp < W_patch; ++wp) {
                        uint32_t r = (t * H_patch + hp) * W_patch + wp;
                        const float *row = vid_x_raster + (size_t)r * 96u;
                        for (uint32_t c = 0; c < 24u; ++c) {
                            for (uint32_t ph = 0; ph < 2u; ++ph) {
                                for (uint32_t pw = 0; pw < 2u; ++pw) {
                                    float v = row[(c * 2u + ph) * 2u + pw];
                                    size_t idx = (((size_t)c * T_lat + t) * H_lat + (hp * 2u + ph)) * W_lat + (wp * 2u + pw);
                                    vid_out[idx] = v;
                                }
                            }
                        }
                    }
                }
            }
            FILE *vf = fopen(out_vid, "wb");
            if (vf) { fwrite(vid_out, sizeof(float), total_v, vf); fclose(vf); }
            free(vid_out);
        }

        // Reshape channel-major audio [2 * T_audio, 32] -> [2, 32, T_audio] & save!
        if (out_aud) {
            size_t total_a = (size_t)2u * 32u * T_audio;
            float *aud_out = (float *)h3_alloc_aligned(64, total_a * sizeof(float));
            for (uint32_t ch = 0; ch < 2u; ++ch) {
                for (uint32_t t = 0; t < T_audio; ++t) {
                    const float *row = aud_x + (size_t)(ch * T_audio + t) * 32u;
                    for (uint32_t c = 0; c < 32u; ++c) {
                        aud_out[((size_t)ch * 32u + c) * T_audio + t] = row[c];
                    }
                }
            }
            FILE *af = fopen(out_aud, "wb");
            if (af) { fwrite(aud_out, sizeof(float), total_a, af); fclose(af); }
            free(aud_out);
        }

        // Quick latent sanity report (RMS, max, non-finite count)
        {
            double vsq = 0.0, asq = 0.0; float vmax = 0.0f, amax = 0.0f; int vbad = 0, abad = 0;
            size_t nv = (size_t)fullL.num_video * H3_VIDEO_PATCH_DIM;
            size_t na = (size_t)N_audio * H3_AUDIO_CHANNELS;
            for (size_t i = 0; i < nv; ++i) {
                float v = vid_x_raster[i];
                if (!isfinite(v)) vbad++; else { vsq += (double)v * v; if (fabsf(v) > vmax) vmax = fabsf(v); }
            }
            for (size_t i = 0; i < na; ++i) {
                float v = aud_x[i];
                if (!isfinite(v)) abad++; else { asq += (double)v * v; if (fabsf(v) > amax) amax = fabsf(v); }
            }
            printf("[h3_t6000] Latents OK | video: rms=%.3f max=%.2f bad=%d | audio: rms=%.3f max=%.2f bad=%d\n",
                   sqrt(vsq / (double)nv), vmax, vbad, sqrt(asq / (double)na), amax, abad);
        }

        printf("\n[h3_t6000] Finished %u steps in %.1f s (%.2f min) | %.1f eff tok/s | Peak RSS=%.2f GiB\n",
               steps, total_sec, total_sec / 60.0, ((double)fullL.seq_len * steps) / total_sec, peak_rss);

        free(hStageSnap); h3_taylor_cache_free(&tcache);
        h3_layout_free(&fullL); h3_layout_free(&coarseL);
        free(vid_eps_raster); free(vid_x_raster); free(vid_x_coarse); free(aud_x);
        free(vid_morton_in); free(proj_tmp); free(vel_vid); free(vel_aud);
        free(text_embeds); free(gbuf);
    }
    return 0;
}
