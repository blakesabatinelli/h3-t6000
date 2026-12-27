#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <mach/mach.h>

#include "h3_common.h"
#include "h3m1_format.h"
#include "h3bt_format.h"
#include "adaln_cheb.h"
#include "dit_scheduler.h"
#include "h3_refs.h"
#include "h3_block.h"

#include <unistd.h>
#include <fcntl.h>
#include <sys/statvfs.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

struct W4GemmDimsHost {
    uint32_t M, N, K, num_k_tiles, kt_offset, total_k_tiles;
};

// System-wide paging counters, to see whether a slow step was waiting on memory rather than on math.
typedef struct { double pagein, comp, decomp, swapout, swapin, page_mb; } H3VmCounters;
static H3VmCounters h3_vm_counters(void) {
    H3VmCounters c = {};
    vm_statistics64_data_t v;
    mach_msg_type_number_t n = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&v, &n) == KERN_SUCCESS) {
        c.pagein = (double)v.pageins; c.comp = (double)v.compressions; c.decomp = (double)v.decompressions;
        c.swapout = (double)v.swapouts; c.swapin = (double)v.swapins;
        c.page_mb = (double)vm_kernel_page_size / 1048576.0;
    }
    return c;
}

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

static H3BlockWeights bind_ring_slot(id<MTLBuffer> ringBuf, const H3M1BlockLayout *L, uint32_t adaln_rank, uint32_t quant_type) {
    H3BlockWeights bw = {};
    uint8_t *base = (uint8_t *)ringBuf.contents;
    bw.to_q    = (H3W4Linear){ ringBuf, ringBuf, L->off_to_q_w4,    L->off_to_q_sc,    H3_HIDDEN_SIZE,    H3_ATTN_INNER_DIM, quant_type };
    bw.to_k    = (H3W4Linear){ ringBuf, ringBuf, L->off_to_k_w4,    L->off_to_k_sc,    H3_HIDDEN_SIZE,    H3_ATTN_INNER_DIM, quant_type };
    bw.to_v    = (H3W4Linear){ ringBuf, ringBuf, L->off_to_v_w4,    L->off_to_v_sc,    H3_HIDDEN_SIZE,    H3_ATTN_INNER_DIM, quant_type };
    bw.to_out  = (H3W4Linear){ ringBuf, ringBuf, L->off_to_out_w4,  L->off_to_out_sc,  H3_ATTN_INNER_DIM, H3_HIDDEN_SIZE,    quant_type };
    bw.ff_gate = (H3W4Linear){ ringBuf, ringBuf, L->off_ff_gate_w4, L->off_ff_gate_sc, H3_HIDDEN_SIZE,    H3_FFN_DIM,        quant_type };
    bw.ff_up   = (H3W4Linear){ ringBuf, ringBuf, L->off_ff_up_w4,   L->off_ff_up_sc,   H3_HIDDEN_SIZE,    H3_FFN_DIM,        quant_type };
    bw.ff_down = (H3W4Linear){ ringBuf, ringBuf, L->off_ff_down_w4, L->off_ff_down_sc, H3_FFN_DIM,        H3_HIDDEN_SIZE,    quant_type };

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

// Run 2-layer Token Refiner on GPU using exact W4 or W8 32x32 MMA + Dense FlashAttention (no AdaLN, no RoPE!)
static void run_token_refiner(id<MTLDevice> dev, id<MTLLibrary> lib, id<MTLCommandQueue> queue,
                              id<MTLBuffer> ref0, id<MTLBuffer> ref1, const H3M1BlockLayout *L,
                              const __fp16 *final_norm_w, const float *codebook,
                              float *text_h_f32, uint32_t T_text, uint32_t apply_hadamard, uint32_t quant_type)
{
    auto pso = ^id<MTLComputePipelineState>(const char *name) {
        NSError *localErr = nil;
        return [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:[NSString stringWithUTF8String:name]] error:&localErr];
    };
    id<MTLBuffer> refBuf[2] = { ref0, ref1 };
    const BOOL isW8 = (quant_type == H3M1_QUANT_W8_SYM);
    id<MTLComputePipelineState> psoW4     = pso(isW8 ? "h3_w8_gemm_32x32" : "h3_w4_orbit_gemm_32x32");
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
        if (isW8) {
            [enc setBuffer:X offset:0 atIndex:0]; [enc setBuffer:B offset:w4o atIndex:1];
            [enc setBuffer:B offset:sco atIndex:2]; [enc setBuffer:Y offset:0 atIndex:3];
            [enc setBytes:&d length:sizeof(d) atIndex:4];
        } else {
            [enc setBuffer:X offset:0 atIndex:0]; [enc setBuffer:B offset:w4o atIndex:1];
            [enc setBuffer:B offset:sco atIndex:2]; [enc setBuffer:bCB offset:0 atIndex:3];
            [enc setBuffer:Y offset:0 atIndex:4]; [enc setBytes:&d length:sizeof(d) atIndex:5];
        }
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

        struct { uint32_t seq_len, heads, cubes, topk; float inv_sd, log_c; uint32_t pin_tok, h_off; float out_sc;
                 uint32_t pk0, pk1, pqe; float pbl; uint32_t q_off; } fp = {
            T_text, H3_NUM_HEADS, 64u, 0u, 1.0f / sqrtf(128.0f), 0.0f, 0u, 0u, 1.0f / 64.0f, 0u, 0u, 0u, 0.0f, 0u
        };
        [enc setComputePipelineState:psoAttn];
        [enc setBuffer:bQhm offset:0 atIndex:0]; [enc setBuffer:bKhm offset:0 atIndex:1];
        [enc setBuffer:bVhm offset:0 atIndex:2]; [enc setBuffer:bQ offset:0 atIndex:3];
        [enc setBytes:&fp length:sizeof(fp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(H3_NUM_HEADS, (T_text + 15u) / 16u, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        encW4(enc, bQ, rb, L->off_to_out_w4, L->off_to_out_sc, bSub, H3_ATTN_INNER_DIM, H3_HIDDEN_SIZE);
        struct { uint32_t seq_len, hidden_size; float sub_sc; } gp1 = { T_text, H3_HIDDEN_SIZE, 64.0f };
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
    printf("  --prompt-embeds <path>   [T_text, 5120] fp32 binary from h3_qwen3_enc\n");
    printf("  --out-video <path>       Output [1, 24, T_lat, H_lat, W_lat] fp32 video latents\n");
    printf("  --out-audio <path>       Output [2, 32, T_audio] fp32 stereo audio latents\n");
    printf("  --init-video <path>      Optional Stage-2B hires initial video latents\n");
    printf("  --init-audio <path>      Optional Stage-2B initial stereo audio latents\n");
    printf("  --denoise-strength <f>   Partial denoise strength for hires refine (0.05..1.0) [default: 1.0]\n");
    printf("  --bg-strength <f>        Spatially-adaptive background strength (< denoise-strength) [default: 0=off]\n");
    printf("  --ode-beta <f>           IF-AB2-u 2nd-order ODE curvature weight (0=Euler, 0.35..1.0=AB2) [default: 0.0]\n");
    printf("  --knot-gamma <f>         Variational knot exponent (1.0=uniform, 1.35..1.5=variational) [default: 1.0]\n");
    printf("  --keep-audio             Pin init-audio at t=1.0 during hires video refinement\n");
    printf("  --keyframes <path>       fl2va keyframe latents [K, 24, H_lat, W_lat] fp32, K = 1 or 2 (Mode A only)\n");
    printf("  --keyframe-anchors <s>   first | last | first,last  [default: first, or first,last for K = 2]\n");
    printf("  --keyframe-t <f>         Level the keyframe rows are held at [default: 0.999]\n");
    printf("  --refs <path>            Reference pictures from tools/h3_refs.py (characters, places), up to 9\n");
    printf("  --graft <path>           Ref2VA modulation tables from tools/h3_ref_graft.py (.h3rg)\n");
    printf("  --graft-blocks <a-b>     Blocks that use them [default: 25-49]\n");
    printf("  --graft-scope all|refs   Every row, or only the conditioning rows [default: all]\n");
    printf("  --text-tags <path>       Optional [T_text] uint8 per-text-row AdaLN tag (1 = text, 0 = vision block)\n");
    printf("  --height <H> --width <W> --frames <F>  Canvas (multiple of 32) & frames (17n+5) [384x640, 124f]\n");
    printf("  --steps <N>              Denoising steps [default: 4; use 8 for v1.2_8step]\n");
    printf("  --shift-v <f> --shift-a <f>  Video/Audio flow shifts [6.0/3.0 for 4-step, 12.0/3.0 for 8-step]\n");
    printf("  --mode A|B               A=Exact-Grid, B=Validated Stack (1 tapered coarse + SVG-EAR 25%% + reuse 8..31) [default: A]\n");
    printf("  --dense-attn             Force 100%% exact dense Tri-Silicon FlashAttention-2 on all 50 layers\n");
    printf("  --sparse-pct <N>         Override Tri-Silicon SVG-EAR sparse percentage (0=auto)\n");
    printf("  --coarse-steps <0|1|2>   Override 2x2 spectral coarse steps before handoff (-1=auto: 0 in A, 1 in B)\n");
    printf("  --coarse-taper <f>       Raised-cosine spectral handoff taper 0..1 [default: 1.0]\n");
    printf("  --reuse-end <0|31|43>    Middle-layer reuse end block (8..N) on late steps (-1=auto: 0 in A, 31 in B)\n");
    printf("  --active-pct <0..100>    Active-Set Token Flow: top-p%% drifting video tokens kept exact on reused layers [default: 0]\n");
    printf("  --reuse-steps <a,b>      Steps whose middle layers (8-43) come from the step before, e.g. 5,7 [default: none]\n");
    printf("  --freeze refs|cond       Compute the reference (or all conditioning) rows once and reuse their keys and values [default: off]\n");
    printf("  --freeze-at <a,b>        Steps that compute them again [default: 1]\n");
    printf("  --drop-blocks <list>     Leave these blocks out of every step, e.g. 6-11,13,15 [default: none]\n");
    printf("  --dense-steps <n>        First steps with full attention [default: 2]\n");
    printf("  --small-steps <n>        First steps run on a smaller picture grid, where all that stands above the noise fits [default: 0]\n");
    printf("  --small-scale <f,f,..>   Side of that grid against the full one, 0.4 to 0.9; one value, or one per small step [default: 0.667]\n");
    printf("  --small-map <file>       Translate the small picture into full-size latents when the size changes (tools/parity/small_map_*.bin)\n");
    printf("  --taylor-damping <f>     Canonical-u 1st-order Taylor damping on reused residuals (0=zero-order copy) [default: 0.0]\n");
    printf("  --seed <N>               Deterministic RNG seed [default: 42]\n");
    printf("  --holobit <path>         HOLO-BIT / Balanced-Ternary .h3bt side-car (auto-detects <model>.h3bt)\n");
    printf("  --no-holobit             Disable HOLO-BIT even if <model>.h3bt exists alongside <model>.h3m1\n");
    printf("  --merge-pct <0..75>      Differential 3D-Morton V-Cycle Multigrid token compression pct [default: 0]\n");
    printf("  --merge-in <L>           V-Cycle restrict layer (default: 4)  --merge-out <L> prolong layer (default: 45)\n");
    printf("  --amx-i8                 Enable .S signed AMX_MATINT INT8 (sh=3, kc=512) on video AMX rows (Audio/Text exact FP16)\n");
    printf("  --no-ane                 Disable Direct ANE (GPU+AMX fallback)\n");
}

#define H3_MAX_SMALL 4u   // different grid sizes one render may use (--small-scale)

int main(int argc, const char **argv) {
    @autoreleasepool {
        if (argc < 3) { print_usage(argv[0]); return 1; }

        const char *h3m1_path   = argv[1];
        const char *mlib_path   = argv[2];
        const char *prompt_path = NULL;
        const char *out_vid     = NULL;
        const char *out_aud     = NULL;
        const char *init_vid    = NULL;
        const char *init_aud    = NULL;
        uint32_t height = 384u, width = 640u, num_frames = 124u, steps = 4u;
        float shift_v = 6.0f, shift_a = 3.0f, denoise_strength = 1.0f, bg_strength = 0.0f;
        float ode_beta = 0.0f, knot_gamma = 1.0f;
        float prompt_gain = 0.0f; // Annealed prompt-key logit bias on video queries (Steps 0..2, 0=off)
        float noise_corr  = 0.0f; // Variance-preserving AR(1) temporal noise correlation (0..0.5, 0=off)
        int   riflex      = 0;    // RIFLEx intrinsic temporal RoPE rescaling for extended clips (>124f)
        int   use_ear     = 1;    // SVG-EAR (ECCV 2026) error-aware routing + linear centroid compensation (default ON)
        int keep_audio = 0;
        int mode_b = 0;
        uint64_t seed = 42ULL;
        BOOL use_ane = YES;
        BOOL use_ane_attn = YES;
        const char *holobit_path = NULL;
        int no_holobit = 0;
        BOOL amx_i8 = NO;
        uint32_t merge_pct = 0u;   // Differential 3D-Morton V-Cycle Multigrid compression (0=off, 1..75%)
        uint32_t merge_in  = 4u;   // Restrict after layer merge_in - 1 (layers 0..merge_in-1 full res!)
        uint32_t merge_out = 45u;  // Prolongate after layer merge_out (layers merge_out+1..49 full res!)

        int debug_layers = 0;
        // fl2va keyframes: conditioning rows that are fed every step and never updated
        const char *kf_path = NULL;
        const char *kf_anchors = NULL;
        const char *text_tags_path = NULL;
        float keyframe_t = 0.999f;
        // ref2va references: more conditioning rows, plus the Ref2VA checkpoint's modulation tables
        const char *refs_path = NULL;
        const char *graft_path = NULL;
        unsigned graft_lo = 25u, graft_hi = 49u;
        int graft_refs_only = 0;
        int dense_attn = 0;
        uint32_t sparse_pct = 0u; // 0 = exact dense in Mode A; Mode B defaults to 25% Tri-Silicon SVG-EAR Sparse!
        int coarse_steps_opt = -1; // -1 = auto (0 in Mode A, 1 in Mode B)
        float coarse_taper = 1.0f; // Raised-cosine spectral handoff taper (0..1)
        int reuse_end_opt = -1;    // -1 = auto (0 in Mode A, 31 in Mode B); 0=off, 31=8..31, 43=8..43
        uint32_t active_pct = 0u;  // 0..100% highest-drift video tokens kept exact on reused middle layers
        uint32_t reuse_mask = 0u;  // --reuse-steps: bit s-1 = step s takes the middle layers from the step before it
        uint32_t dense_steps = 2u; // --dense-steps: first steps with full attention (sparse after that)
        uint32_t small_steps = 0u; // --small-steps: first steps on a smaller picture grid
        float small_scale[32];     // --small-scale: side of that grid / side of the full one, for each small step
        uint32_t small_given = 0u;
        const char *small_map_path = NULL;
        uint64_t drop_mask = 0ull; // --drop-blocks: bit l = block l is left out of every step
        int      freeze_opt = 0;   // --freeze: 1 = reference pictures, 2 = all conditioning rows (text, keyframes, references)
        uint32_t freeze_mask = 1u; // --freeze-at: steps that compute those rows and record them; the others reuse the last record
        float taylor_damping = 0.0f; // 0.0 = zero-order copy (cos=0.99+), 0.25..0.5 = damped canonical-u Taylor!
        for (int i = 3; i < argc; ++i) {
            if      (strcmp(argv[i], "--prompt-embeds") == 0 && i + 1 < argc) prompt_path = argv[++i];
            else if (strcmp(argv[i], "--out-video") == 0     && i + 1 < argc) out_vid     = argv[++i];
            else if (strcmp(argv[i], "--out-audio") == 0     && i + 1 < argc) out_aud     = argv[++i];
            else if (strcmp(argv[i], "--init-video") == 0    && i + 1 < argc) init_vid    = argv[++i];
            else if (strcmp(argv[i], "--init-audio") == 0    && i + 1 < argc) init_aud    = argv[++i];
            else if (strcmp(argv[i], "--denoise-strength") == 0 && i + 1 < argc) denoise_strength = (float)atof(argv[++i]);
            else if (strcmp(argv[i], "--bg-strength") == 0   && i + 1 < argc) bg_strength = (float)atof(argv[++i]);
            else if (strcmp(argv[i], "--ode-beta") == 0      && i + 1 < argc) ode_beta    = (float)atof(argv[++i]);
            else if (strcmp(argv[i], "--knot-gamma") == 0    && i + 1 < argc) knot_gamma  = (float)atof(argv[++i]);
            else if (strcmp(argv[i], "--prompt-gain") == 0   && i + 1 < argc) prompt_gain = (float)atof(argv[++i]);
            else if (strcmp(argv[i], "--noise-corr") == 0    && i + 1 < argc) noise_corr  = (float)atof(argv[++i]);
            else if (strcmp(argv[i], "--riflex") == 0)                        riflex      = 1;
            else if (strcmp(argv[i], "--ear") == 0)                           use_ear     = 1;
            else if (strcmp(argv[i], "--no-ear") == 0)                        use_ear     = 0;
            else if (strcmp(argv[i], "--keep-audio") == 0)                    keep_audio  = 1;
            else if (strcmp(argv[i], "--height") == 0        && i + 1 < argc) height      = (uint32_t)atoi(argv[++i]);
            else if (strcmp(argv[i], "--width") == 0         && i + 1 < argc) width       = (uint32_t)atoi(argv[++i]);
            else if (strcmp(argv[i], "--frames") == 0        && i + 1 < argc) num_frames  = (uint32_t)atoi(argv[++i]);
            else if (strcmp(argv[i], "--steps") == 0         && i + 1 < argc) steps       = (uint32_t)atoi(argv[++i]);
            else if (strcmp(argv[i], "--shift-v") == 0       && i + 1 < argc) shift_v     = (float)atof(argv[++i]);
            else if (strcmp(argv[i], "--shift-a") == 0       && i + 1 < argc) shift_a     = (float)atof(argv[++i]);
            else if (strcmp(argv[i], "--mode") == 0          && i + 1 < argc) mode_b      = (argv[++i][0] == 'B' || argv[i][0] == 'b');
            else if (strcmp(argv[i], "--seed") == 0          && i + 1 < argc) seed        = (uint64_t)atoll(argv[++i]);
            else if (strcmp(argv[i], "--sparse-pct") == 0    && i + 1 < argc) sparse_pct  = (uint32_t)atoi(argv[++i]);
            else if (strcmp(argv[i], "--coarse-steps") == 0  && i + 1 < argc) coarse_steps_opt = atoi(argv[++i]);
            else if (strcmp(argv[i], "--small-steps") == 0   && i + 1 < argc) small_steps = (uint32_t)atoi(argv[++i]);
            else if (strcmp(argv[i], "--small-map") == 0     && i + 1 < argc) small_map_path = argv[++i];
            else if (strcmp(argv[i], "--small-scale") == 0   && i + 1 < argc) {
                small_given = 0u;
                for (const char *q = argv[++i]; *q && small_given < 32u; ) {
                    char *e = NULL; const float v = strtof(q, &e);
                    if (e == q || !(v >= 0.4f && v <= 0.9f)) { fprintf(stderr, "FATAL: --small-scale wants 0.4 to 0.9, e.g. 0.667 or 0.5,0.5,0.667\n"); return 1; }
                    small_scale[small_given++] = v; q = (*e == ',') ? e + 1 : e;
                    if (e == q && *e) { fprintf(stderr, "FATAL: cannot read --small-scale %s\n", argv[i]); return 1; }
                }
            }
            else if (strcmp(argv[i], "--coarse-taper") == 0  && i + 1 < argc) coarse_taper = (float)atof(argv[++i]);
            else if (strcmp(argv[i], "--reuse-end") == 0     && i + 1 < argc) reuse_end_opt = atoi(argv[++i]);
            else if (strcmp(argv[i], "--active-pct") == 0    && i + 1 < argc) active_pct = (uint32_t)atoi(argv[++i]);
            else if (strcmp(argv[i], "--dense-steps") == 0   && i + 1 < argc) dense_steps = (uint32_t)atoi(argv[++i]);
            else if (strcmp(argv[i], "--freeze") == 0        && i + 1 < argc) {
                ++i; freeze_opt = strcmp(argv[i], "refs") == 0 ? 1 : (strcmp(argv[i], "cond") == 0 ? 2 : (strcmp(argv[i], "off") == 0 ? 0 : -1));
                if (freeze_opt < 0) { fprintf(stderr, "FATAL: --freeze wants refs, cond or off\n"); return 1; }
            }
            else if (strcmp(argv[i], "--freeze-at") == 0     && i + 1 < argc) {
                freeze_mask = 1u;   // step 1 always records
                for (const char *c = argv[++i]; *c;) {
                    const int k = atoi(c);
                    if (k < 1 || k > 32) { fprintf(stderr, "FATAL: --freeze-at wants step numbers, e.g. 1,5\n"); return 1; }
                    freeze_mask |= 1u << (k - 1);
                    while (*c && *c != ',') ++c;
                    if (*c == ',') ++c;
                }
            }
            else if (strcmp(argv[i], "--drop-blocks") == 0   && i + 1 < argc) {
                for (const char *c = argv[++i]; *c;) {
                    int a = 0, b = 0, used = 0;
                    if (sscanf(c, "%d-%d%n", &a, &b, &used) != 2) { used = 0; if (sscanf(c, "%d%n", &a, &used) != 1) used = 0; b = a; }
                    if (used == 0 || a < 1 || b < a || b > 62) { fprintf(stderr, "FATAL: --drop-blocks wants block numbers, e.g. 6-11,13,15\n"); return 1; }
                    for (int k = a; k <= b; ++k) drop_mask |= 1ull << k;
                    c += used;
                    if (*c == ',') ++c;
                }
            }
            else if (strcmp(argv[i], "--reuse-steps") == 0   && i + 1 < argc) {
                for (const char *c = argv[++i]; *c;) {
                    const int s = atoi(c);
                    if (s < 3 || s > 31) { fprintf(stderr, "FATAL: --reuse-steps wants step numbers from 3 up, e.g. 5,7\n"); return 1; }
                    reuse_mask |= 1u << (s - 1);
                    while (*c && *c != ',') ++c;
                    if (*c == ',') ++c;
                }
                if (reuse_mask & (reuse_mask << 1)) { fprintf(stderr, "FATAL: --reuse-steps cannot name two steps in a row\n"); return 1; }
            }
            else if (strcmp(argv[i], "--taylor-damping") == 0 && i + 1 < argc) taylor_damping = (float)atof(argv[++i]);
            else if (strcmp(argv[i], "--dense-attn") == 0)                    dense_attn  = 1;
            else if (strcmp(argv[i], "--holobit") == 0       && i + 1 < argc) holobit_path = argv[++i];
            else if (strcmp(argv[i], "--no-holobit") == 0)                    no_holobit  = 1;
            else if (strcmp(argv[i], "--merge-pct") == 0     && i + 1 < argc) merge_pct   = (uint32_t)atoi(argv[++i]);
            else if (strcmp(argv[i], "--merge-in") == 0      && i + 1 < argc) merge_in    = (uint32_t)atoi(argv[++i]);
            else if (strcmp(argv[i], "--merge-out") == 0     && i + 1 < argc) merge_out   = (uint32_t)atoi(argv[++i]);
            else if (strcmp(argv[i], "--amx-i8") == 0)                        amx_i8      = YES;
            else if (strcmp(argv[i], "--no-ane") == 0)                        use_ane     = NO;
            else if (strcmp(argv[i], "--no-ane-attn") == 0)                   use_ane_attn = NO;
            else if (strcmp(argv[i], "--debug") == 0)                         debug_layers = 1;
            else if (strcmp(argv[i], "--keyframes") == 0        && i + 1 < argc) kf_path        = argv[++i];
            else if (strcmp(argv[i], "--keyframe-anchors") == 0 && i + 1 < argc) kf_anchors     = argv[++i];
            else if (strcmp(argv[i], "--keyframe-t") == 0       && i + 1 < argc) keyframe_t     = (float)atof(argv[++i]);
            else if (strcmp(argv[i], "--refs") == 0             && i + 1 < argc) refs_path      = argv[++i];
            else if (strcmp(argv[i], "--graft") == 0            && i + 1 < argc) graft_path     = argv[++i];
            else if (strcmp(argv[i], "--graft-blocks") == 0     && i + 1 < argc) {
                if (sscanf(argv[++i], "%u-%u", &graft_lo, &graft_hi) != 2) { fprintf(stderr, "FATAL: --graft-blocks wants a-b, e.g. 25-49\n"); return 1; }
            }
            else if (strcmp(argv[i], "--graft-scope") == 0      && i + 1 < argc) graft_refs_only = (strcmp(argv[++i], "refs") == 0);
            else if (strcmp(argv[i], "--text-tags") == 0        && i + 1 < argc) text_tags_path = argv[++i];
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
        H3M1BlockLayout   L = h3m1_compute_block_layout_q(hdr.adaln_rank, hdr.quant_type);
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

        // Optional HOLO-BIT / Balanced-Ternary .h3bt side-car (explicit --holobit or auto <model>.h3bt!)
        char auto_bt_path[1024] = {0};
        const char *resolved_bt_path = NULL;
        BOOL explicit_bt = (holobit_path != NULL);
        if (holobit_path && !no_holobit) {
            resolved_bt_path = holobit_path;
        } else if (!no_holobit) {
            size_t plen = strlen(h3m1_path);
            if (plen > 5 && strcmp(h3m1_path + plen - 5, ".h3m1") == 0 && plen < sizeof(auto_bt_path) - 2) {
                memcpy(auto_bt_path, h3m1_path, plen - 5);
                memcpy(auto_bt_path + plen - 5, ".h3bt", 6);
                if (access(auto_bt_path, R_OK) == 0) resolved_bt_path = auto_bt_path;
            }
        }

        BOOL use_holo = NO;
        H3BTHeader btHdr = {};
        id<MTLIOFileHandle> btIoFile = nil;
        id<MTLBuffer> btRing[2] = { nil, nil };
        if (resolved_bt_path) {
            FILE *bfp = fopen(resolved_bt_path, "rb");
            BOOL ok = (bfp && fread(&btHdr, sizeof(btHdr), 1, bfp) == 1 &&
                       btHdr.magic == H3BT_MAGIC && btHdr.version == H3BT_VERSION &&
                       btHdr.num_layers == hdr.num_layers && btHdr.hidden_size == hdr.hidden_size &&
                       btHdr.src_apply_hadamard == hdr.apply_hadamard);
            if (bfp) fclose(bfp);
            if (ok) {
                btIoFile = [dev newIOFileHandleWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:resolved_bt_path]] error:&err];
                if (btIoFile) {
                    btRing[0] = [dev newBufferWithLength:(NSUInteger)btHdr.block_stride options:MTLResourceStorageModeShared];
                    btRing[1] = [dev newBufferWithLength:(NSUInteger)btHdr.block_stride options:MTLResourceStorageModeShared];
                    use_holo = YES;
                }
            }
            if (!use_holo) {
                if (explicit_bt) {
                    fprintf(stderr, "FATAL: invalid or mismatched .h3bt side-car %s\n", resolved_bt_path);
                    return 1;
                } else {
                    fprintf(stderr, "[WARN] Ignoring incompatible side-car %s; using exact FP16.\n", resolved_bt_path);
                }
            }
        }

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
                              text_embeds, T_text, hdr.apply_hadamard, hdr.quant_type);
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

        const int adaptive_hires = (init_vid != NULL && bg_strength > 0.0f && bg_strength < denoise_strength);

        // Resolve validated acceleration defaults:
        //   Mode A: coarse_steps=0, reuse_end=0 (unless explicitly requested via CLI!)
        //   Mode B: validated stack (1 tapered coarse step + SVG-EAR 25% + reuse 8..31)
        uint32_t coarse_steps = (coarse_steps_opt >= 0) ? (uint32_t)coarse_steps_opt : (mode_b ? 1u : 0u);
        if (coarse_steps > 2u) coarse_steps = 2u;
        if (init_vid != NULL || steps < 4u) coarse_steps = 0u;
        uint32_t reuse_end = (reuse_end_opt >= 0) ? (uint32_t)reuse_end_opt : (mode_b ? 31u : 0u);
        if (reuse_end > 0u && reuse_end != 31u && reuse_end != 43u) reuse_end = (reuse_end >= 38u) ? 43u : 31u;
        if (reuse_mask && reuse_end_opt < 0) reuse_end = 43u;
        if (steps < 4u) reuse_end = 0u;
        if (reuse_mask >> steps) { fprintf(stderr, "FATAL: --reuse-steps names a step past --steps\n"); return 1; }
        if (active_pct > 100u) active_pct = 100u;
        if (small_steps > 0u) {
            if (init_vid || coarse_steps > 0u || reuse_end > 0u || merge_pct > 0u) {
                fprintf(stderr, "FATAL: --small-steps cannot be combined with --init-video, --mode B, coarse steps, reuse or merge\n");
                return 1;
            }
            if (small_steps >= steps || small_steps > 31u) { fprintf(stderr, "FATAL: --small-steps must leave at least one full-size step\n"); return 1; }
            if (small_given > 1u && small_given != small_steps) { fprintf(stderr, "FATAL: --small-scale has %u sizes for %u small steps\n", small_given, small_steps); return 1; }
            for (uint32_t k = 0; k < small_steps; ++k) small_scale[k] = small_given == 0u ? 0.667f : (small_given == 1u ? small_scale[0] : small_scale[k]);
        }

        // fl2va keyframes: normalized VAE latents of the first and/or last frame, [K, 24, H_lat, W_lat] fp32
        uint32_t num_kf = 0u;
        uint8_t kf_is_last[H3_MAX_KEYFRAMES] = { 0u, 0u };
        float *kf_lat = NULL;
        if (kf_path) {
            if (coarse_steps > 0u) {
                fprintf(stderr, "FATAL: --keyframes cannot be combined with coarse pyramid steps (pass --coarse-steps 0 or --mode A)\n");
                return 1;
            }
            const size_t per_kf_bytes = (size_t)24u * H_lat * W_lat * sizeof(float);
            FILE *kff = fopen(kf_path, "rb");
            if (!kff) { fprintf(stderr, "FATAL: cannot open keyframe latents %s\n", kf_path); return 1; }
            fseek(kff, 0, SEEK_END);
            long kbytes = ftell(kff);
            fseek(kff, 0, SEEK_SET);
            if (kbytes <= 0 || ((size_t)kbytes % per_kf_bytes) != 0u || ((size_t)kbytes / per_kf_bytes) > H3_MAX_KEYFRAMES) {
                fprintf(stderr, "FATAL: %s is %ld bytes; expected 1 or 2 keyframes of [24, %u, %u] fp32 (%zu bytes each)\n",
                        kf_path, kbytes, H_lat, W_lat, per_kf_bytes);
                fclose(kff);
                return 1;
            }
            num_kf = (uint32_t)((size_t)kbytes / per_kf_bytes);
            kf_lat = (float *)h3_alloc_aligned(64, (size_t)kbytes);
            if (fread(kf_lat, 1u, (size_t)kbytes, kff) != (size_t)kbytes) {
                fprintf(stderr, "FATAL: short read on keyframe latents %s\n", kf_path);
                fclose(kff);
                return 1;
            }
            fclose(kff);
            const char *ap = kf_anchors;
            for (uint32_t i = 0; i < num_kf; ++i) {
                if (ap && *ap) {
                    kf_is_last[i] = (*ap == 'l' || *ap == 'L') ? 1u : 0u;
                    const char *comma = strchr(ap, ',');
                    ap = comma ? comma + 1 : NULL;
                } else {
                    kf_is_last[i] = (i == 1u) ? 1u : 0u;
                }
            }
        }

        // ref2va references: rows after the keyframe rows, each picture at its own size
        H3Refs refs = {};
        if (refs_path) {
            if (coarse_steps > 0u) {
                fprintf(stderr, "FATAL: --refs cannot be combined with coarse pyramid steps (pass --coarse-steps 0 or --mode A)\n");
                return 1;
            }
            if (h3_refs_load(refs_path, &refs) != 0) return 1;
        }

        const uint8_t kf_tag = adaptive_hires ? 4u : 3u;
        H3PackedLayout fullL, coarseL;
        h3_layout_build_refs(&fullL, T_lat, H_patch, W_patch, N_audio, T_text, 0, num_kf, kf_is_last, kf_tag, riflex,
                             refs.count, refs.h, refs.w);
        h3_layout_build(&coarseL, T_lat, H_patch, W_patch, N_audio, T_text, 1);
        // Small-grid steps: the layout of a real clip of that size, with the same text, sound, keyframes and references.
        // MiniMax-H3 spreads its picture positions over the same range at every size, so nothing else needs to change.
        H3PackedLayout smallL[H3_MAX_SMALL] = {};
        uint32_t Hs_patch[H3_MAX_SMALL] = {}, Ws_patch[H3_MAX_SMALL] = {}, num_small = 0u, small_of[32] = {};
        float small_r[H3_MAX_SMALL] = {};   // the picture part of a band-limited clip is this much stronger against unit noise there
        for (uint32_t k = 0; k < small_steps && k < 32u; ++k) {
            const uint32_t hs = (uint32_t)lrintf((float)H_patch * small_scale[k]), ws = (uint32_t)lrintf((float)W_patch * small_scale[k]);
            if (hs < 4u || ws < 4u) { fprintf(stderr, "FATAL: --small-scale %.2f is too small for %ux%u\n", small_scale[k], width, height); return 1; }
            uint32_t g = 0u;
            while (g < num_small && !(Hs_patch[g] == hs && Ws_patch[g] == ws)) ++g;
            if (g == num_small) {
                if (num_small == H3_MAX_SMALL) { fprintf(stderr, "FATAL: --small-scale allows %u different sizes\n", H3_MAX_SMALL); return 1; }
                Hs_patch[g] = hs; Ws_patch[g] = ws; num_small++;
                small_r[g] = sqrtf((float)(H_patch * W_patch) / (float)(hs * ws));
                h3_layout_build_refs(&smallL[g], T_lat, hs, ws, N_audio, T_text, 0, num_kf, kf_is_last, kf_tag, riflex, refs.count, refs.h, refs.w);
            }
            small_of[k] = g;
        }
        H3SmallMap small_map = {};
        if (small_map_path && small_steps > 0u) {
            if (h3_small_map_load(small_map_path, &small_map) != 0) return 1;
            if (num_small != 1u || small_map.Hs_p != Hs_patch[0] || small_map.Ws_p != Ws_patch[0]) {
                fprintf(stderr, "FATAL: %s is for a %ux%u small grid; this render uses %s\n", small_map_path, small_map.Ws_p * 32u, small_map.Hs_p * 32u,
                        num_small != 1u ? "more than one size" : "another size");
                return 1;
            }
        }

        // Ref2VA modulation tables. They are written against one container: check it is this one.
        H3Graft graft = {};
        __fp16 *graft_mod = NULL;
        if (graft_path) {
            if (h3_graft_load(graft_path, hdr.adaln_rank, 6u * H3_HIDDEN_SIZE * H3_MODALITY_NUM, graft_lo, graft_hi,
                              graft_refs_only, &graft) != 0) return 1;
            const size_t sc_bytes = (size_t)graft.hdr.out_dim * 2u;
            void *sc = malloc(sc_bytes);
            FILE *cf = fopen(h3m1_path, "rb");
            const uint64_t off = hdr.off_blocks + (uint64_t)graft.hdr.first_block * hdr.block_stride + L.off_adaln_scale;
            const int read_ok = sc && cf && fseeko(cf, (off_t)off, SEEK_SET) == 0 && fread(sc, 1u, sc_bytes, cf) == sc_bytes;
            if (cf) fclose(cf);
            const int same = read_ok && h3_fnv1a(sc, sc_bytes) == graft.hdr.table_hash &&
                             h3_fnv1a(basis.V_r, (size_t)hdr.adaln_rank * H3_TIME_EMBED_DIM * 4u) == graft.hdr.basis_hash;
            free(sc);
            if (!same) {
                fprintf(stderr, "FATAL: %s was not made for %s; rebuild it with tools/h3_ref_graft.py --dit <model>\n", graft_path, h3m1_path);
                return 1;
            }
            graft_mod = (__fp16 *)h3_alloc_aligned(64, (size_t)6u * 5u * H3_HIDDEN_SIZE * 2u);
        }

        // Optional per-text-row AdaLN tags (a keyframe's vision block is tagged video = 0 by MiniMax-H3)
        // Track where the user's trailing prompt text starts (right after the last vision token!)
        uint32_t prompt_text_offset = 0u;
        if (text_tags_path) {
            uint8_t *tt = (uint8_t *)malloc(T_text);
            FILE *ttf = fopen(text_tags_path, "rb");
            if (!tt || !ttf || fread(tt, 1u, T_text, ttf) != T_text) {
                fprintf(stderr, "FATAL: cannot read %u text tags from %s\n", T_text, text_tags_path);
                return 1;
            }
            fclose(ttf);
            for (uint32_t k = 0; k < T_text; ++k) {
                if (tt[k] > 2u) { fprintf(stderr, "FATAL: text tag %u at row %u (allowed: 0, 1, 2)\n", tt[k], k); return 1; }
                fullL.token_tags[fullL.num_video + N_audio + k]     = tt[k];
                coarseL.token_tags[coarseL.num_video + N_audio + k] = tt[k];
                for (uint32_t g = 0; g < num_small; ++g) smallL[g].token_tags[smallL[g].num_video + N_audio + k] = tt[k];
                if (tt[k] == 0u && k + 1u < T_text) prompt_text_offset = k + 1u;
            }
            free(tt);
        }

        // Frontier 5B: Collapse 57.8 MB norm_out.linear onto shared V_r manifold -> 672 KB (168x faster, 1.2e-9 err!)
        const uint32_t norm_out_rows = 2u * H3_HIDDEN_SIZE;
        float *norm_out_vr = (float *)h3_alloc_aligned(64, (size_t)norm_out_rows * hdr.adaln_rank * sizeof(float));
        {
            float *tmp_w = (float *)h3_alloc_aligned(64, (size_t)norm_out_rows * H3_TIME_EMBED_DIM * sizeof(float));
            for (size_t i = 0; i < (size_t)norm_out_rows * H3_TIME_EMBED_DIM; ++i) tmp_w[i] = (float)norm_out_lin_w[i];
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        (int)norm_out_rows, (int)hdr.adaln_rank, (int)H3_TIME_EMBED_DIM,
                        1.0f, tmp_w, (int)H3_TIME_EMBED_DIM, basis.V_r, (int)H3_TIME_EMBED_DIM,
                        0.0f, norm_out_vr, (int)hdr.adaln_rank);
            free(tmp_w);
        }

        auto inv_shift_sigma = [](float sig, float shift) -> float {
            if (sig <= 0.0f) return 0.0f;
            if (sig >= 0.9999f) return 1.0f;
            float denom = shift - (shift - 1.0f) * sig;
            return (denom > 1e-6f) ? (sig / denom) : 1.0f;
        };

        H3DualSchedule sched, sched_bg;
        // Map hires denoise_strength / bg_strength in true noise space (sigma_0 == strength!)
        // regardless of shift_v (avoids shift=12 turning str=0.24 into 79% noise!).
        float u_start_fg = (init_vid && denoise_strength < 0.999f) ? inv_shift_sigma(denoise_strength, shift_v) : 1.0f;
        h3_schedule_init_var(&sched, steps, shift_v, shift_a, knot_gamma, u_start_fg);
        if (keep_audio) {
            for (uint32_t i = 0; i <= steps; ++i) sched.sigmas_a[i] = 0.0f;
        }
        if (adaptive_hires) {
            float u_start_bg = inv_shift_sigma(bg_strength, shift_v);
            h3_schedule_init_var(&sched_bg, steps, shift_v, shift_a, knot_gamma, u_start_bg);
        } else {
            sched_bg = sched;
        }
        float t_start_fg = sched.sigmas_v[0];

        double t_init0 = h3_now_sec();
        H3BlockEngine *engine = [[H3BlockEngine alloc] initWithDevice:dev library:lib maxSeqLen:fullL.seq_len enableAne:use_ane enableHoloBit:use_holo];
        if (use_holo) [engine setHoloSgnBits:btHdr.sgn_bits];
        if (merge_pct > 0u) {
            uint32_t estMgSeq = (((fullL.num_video * (100u - merge_pct)) / 100u + N_audio + T_text + fullL.num_keyframe_rows + 63u) / 64u) * 64u;
            [engine prepareMultigridAneForSeq:estMgSeq];
        }
        // A clip this short leaves the ANE's normal slab too large for the smallest grid: compile a smaller one too.
        uint32_t minSmall = fullL.seq_len;
        for (uint32_t g = 0; g < num_small; ++g) if (smallL[g].seq_len < minSmall) minSmall = smallL[g].seq_len;
        if (num_small > 0u && minSmall < 7424u) [engine prepareMultigridAneForSeq:minSmall];
        engine.enableAneAttn = use_ane_attn;
        engine.useAmxInt8    = amx_i8;
        // AdaLN slots: 3 (base), 4 (adaptive hires OR keyframes), 5 (keyframe-anchored adaptive hires!)
        engine.modSlots = (adaptive_hires && fullL.num_keyframe_rows > 0u) ? 5u
                        : ((adaptive_hires || fullL.num_keyframe_rows > 0u) ? 4u : 3u);
        double init_ms = (h3_now_sec() - t_init0) * 1e3;

        auto bt_mode_name = [](uint32_t m) -> const char * {
            if (m == H3BT_MODE_BT1)   return "BT-1";
            if (m == H3BT_MODE_HBPG4) return "HBPG-4";
            if (m == H3BT_MODE_BT4)   return "BT-4";
            return "FP16";
        };

        printf("========================================================================\n");
        printf(" h3-t6000 — MiniMax-H3 Bare-Metal Tri-Silicon Video+Audio DiT Engine\n");
        printf("========================================================================\n");
        printf("Model         : %s (50L + 2L Refiner, Quant=%s, Turbo=%s)\n",
               h3m1_path, (hdr.quant_type == H3M1_QUANT_W8_SYM) ? "W8-SYM" : "W4-ORBIT", (hdr.flags & 1u) ? "YES" : "NO");
        if (use_holo) {
            printf("HOLO-BIT SBDR : %s (Early [0..%u): %s, Deep [%u..%u): %s, %.1f MiB/blk)\n",
                   resolved_bt_path, btHdr.early_layers, bt_mode_name(btHdr.early_mode),
                   btHdr.early_layers, btHdr.num_layers, bt_mode_name(btHdr.deep_mode),
                   (double)btHdr.block_stride / (1024.0 * 1024.0));
        }
        printf("Compute Mode  : %s (init %.0f ms)\n",
               engine.aneActive ? (use_holo ? "QUAD-ALGEBRA TRI-SILICON (HOLO-BIT GPU + Dual-AMX + Zero-XP ANE)"
                                            : "TRI-SILICON (GPU + Dual-AMX + Direct ANE)")
                                : (use_holo ? "DUAL-SILICON (HOLO-BIT GPU + Dual-AMX)"
                                            : "DUAL-SILICON (GPU + Dual-AMX)"), init_ms);
        printf("Output Target : %ux%u, %u frames (%.2fs @ 24fps) | Latents: (%u,%u,%u) Audio: 2x%u\n",
               width, height, num_frames, (double)num_frames / 24.0, T_lat, H_lat, W_lat, T_audio);
        printf("Packed Seq    : Full S=%u (%u video + %u audio + %u text) | Steps: %u (sv=%.1f sa=%.1f str=%.2f beta=%.2f gam=%.2f)\n",
               fullL.seq_len, fullL.num_video, N_audio, T_text, steps, shift_v, shift_a, t_start_fg, ode_beta, knot_gamma);
        for (uint32_t k = 0; k < small_steps; ++k) {
            uint32_t e = k; const uint32_t g = small_of[k];
            while (e + 1u < small_steps && small_of[e + 1u] == g) ++e;
            printf("Small grid    : steps %u-%u at %ux%u, S=%u (%u video) | noise clock x%.3f\n", k + 1u, e + 1u, Ws_patch[g] * 32u, Hs_patch[g] * 32u,
                   smallL[g].seq_len, smallL[g].num_video, small_r[g]);
            k = e;
        }
        if (small_map.m) printf("Small map     : %u bands, applied after step %u (%s)\n", small_map.knots, small_steps, small_map_path);
        printf("Mode / Seed   : Mode %s%s%s | seed=%llu | pGain=%.2f nCorr=%.2f riflex=%s ear=%s",
               mode_b ? "B (Stack)" : "A (Exact-Grid)", init_vid ? " [HIRES]" : "",
               (engine.modSlots == 5u) ? " [PENTA-5SLOT]" : (adaptive_hires ? " [ADAPTIVE-4SLOT]" : ""),
               (unsigned long long)seed, prompt_gain, noise_corr, riflex ? "ON" : "OFF", use_ear ? "SVG-EAR" : "DROP");
        if (coarse_steps > 0u || reuse_end > 0u || merge_pct > 0u) {
            printf(" | coarse=%u(tap=%.1f) reuse=%u(act=%u%% td=%.2f) mg=%u%%(L%u..%u)",
                   coarse_steps, coarse_taper, reuse_end, active_pct, taylor_damping, merge_pct, merge_in, merge_out);
        }
        printf(" | Init RSS=%.2f GiB\n\n", current_phys_footprint_gib());

        // 6. Draw exact initial Gaussian noise (or load & re-noise Stage-1 latents for 2-Stage Hires Refine!)
        float *vid_eps_raster = (float *)h3_alloc_aligned(64, (size_t)fullL.num_video * H3_VIDEO_PATCH_DIM * 4u);
        float *vid_x_raster   = (float *)h3_alloc_aligned(64, (size_t)fullL.num_video * H3_VIDEO_PATCH_DIM * 4u);
        float *vid_x_small    = small_steps > 0u ? (float *)h3_alloc_aligned(64, (size_t)fullL.num_video * H3_VIDEO_PATCH_DIM * 4u) : NULL;
        float *vid_x0_full    = small_steps > 0u ? (float *)h3_alloc_aligned(64, (size_t)fullL.num_video * H3_VIDEO_PATCH_DIM * 4u) : NULL;
        float *vid_x_coarse   = (float *)h3_alloc_aligned(64, (size_t)coarseL.num_video * H3_VIDEO_PATCH_DIM * 4u);
        float *aud_x          = (float *)h3_alloc_aligned(64, (size_t)N_audio * H3_AUDIO_CHANNELS * 4u);
        float *vid_D_prev     = (float *)h3_alloc_aligned(64, (size_t)fullL.num_video * H3_VIDEO_PATCH_DIM * 4u);
        float *aud_D_prev     = (float *)h3_alloc_aligned(64, (size_t)N_audio * H3_AUDIO_CHANNELS * 4u);
        uint8_t *vid_is_bg    = (uint8_t *)calloc(fullL.num_video, 1u);

        fill_randn(vid_eps_raster, (size_t)fullL.num_video * H3_VIDEO_PATCH_DIM, seed);
        // On-Manifold Variance-Preserving AR(1) Temporal Noise Prior:
        //   eps[t] = rho * eps[t-1] + sqrt(1 - rho^2) * eta[t]  -> exact N(0, 1) marginal at every frame!
        if (noise_corr > 0.0f && T_lat > 1u) {
            float rho = (noise_corr > 0.5f) ? 0.5f : noise_corr;
            float s1m = sqrtf(1.0f - rho * rho);
            const size_t frame_floats = (size_t)H_patch * W_patch * H3_VIDEO_PATCH_DIM;
            for (uint32_t t = 1u; t < T_lat; ++t) {
                const float *prev = vid_eps_raster + (size_t)(t - 1u) * frame_floats;
                float       *cur  = vid_eps_raster + (size_t)t * frame_floats;
                for (size_t k = 0; k < frame_floats; ++k) {
                    cur[k] = rho * prev[k] + s1m * cur[k];
                }
            }
        }
        memcpy(vid_x_raster, vid_eps_raster, (size_t)fullL.num_video * H3_VIDEO_PATCH_DIM * 4u);
        fill_randn(aud_x, (size_t)N_audio * H3_AUDIO_CHANNELS, seed + 100003ULL);

        // Keyframe rows: noised once to keyframe_t, patchified and projected once. The denoising loop feeds them
        // on every step at t = max(t_video, keyframe_t) and never writes them (MiniMax-H3 fl2va).
        const uint32_t N_kf = fullL.num_keyframe_rows;
        float *kf_hidden = NULL, *kf_hidden_small[H3_MAX_SMALL] = {};
        auto build_kf_rows = [&](const H3PackedLayout *KL, const float *klat, uint32_t Hk, uint32_t Wk) -> float * {
            const uint32_t nRows = KL->num_keyframe_rows;
            const size_t kf_n = (size_t)num_kf * 96u * Hk * Wk;
            size_t eps_n = kf_n;
            for (uint32_t i = 0; i < refs.count; ++i) {
                const size_t n = (size_t)96u * refs.h[i] * refs.w[i];
                if (n > eps_n) eps_n = n;
            }
            float *kf_eps  = (float *)h3_alloc_aligned(64, eps_n * sizeof(float));
            float *kf_rows = (float *)h3_alloc_aligned(64, (size_t)nRows * H3_VIDEO_PATCH_DIM * sizeof(float));
            float *out     = (float *)h3_alloc_aligned(64, (size_t)nRows * H3_HIDDEN_SIZE * sizeof(float));
            fill_randn(kf_eps, kf_n, seed + 500009ULL);
            if (num_kf > 0u) h3_keyframe_pack_rows(klat, kf_eps, keyframe_t, num_kf, Hk, Wk, kf_rows);
            // References: one noise draw each, same level, packed in the order given
            size_t ref_at = nRows - KL->num_ref_rows;
            for (uint32_t i = 0; i < refs.count; ++i) {
                fill_randn(kf_eps, (size_t)96u * refs.h[i] * refs.w[i], seed + 600011ULL + i);
                h3_keyframe_pack_rows(refs.lat[i], kf_eps, keyframe_t, 1u, refs.h[i], refs.w[i], kf_rows + ref_at * H3_VIDEO_PATCH_DIM);
                ref_at += (size_t)refs.h[i] * refs.w[i];
            }
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        (int)nRows, (int)H3_HIDDEN_SIZE, (int)H3_VIDEO_PATCH_DIM,
                        1.0f, kf_rows, (int)H3_VIDEO_PATCH_DIM, proj_in_w, (int)H3_VIDEO_PATCH_DIM,
                        0.0f, out, (int)H3_HIDDEN_SIZE);
            for (uint32_t r = 0; r < nRows; ++r) {
                float *dst = out + (size_t)r * H3_HIDDEN_SIZE;
                for (uint32_t d = 0; d < H3_HIDDEN_SIZE; ++d) dst[d] += proj_in_b[d];
            }
            free(kf_eps); free(kf_rows);
            return out;
        };
        if (N_kf > 0u) {
            const uint32_t N_kf_frames = N_kf - fullL.num_ref_rows;
            kf_hidden = build_kf_rows(&fullL, kf_lat, H_patch, W_patch);
            for (uint32_t g = 0; g < num_small; ++g) {
                const uint32_t hs = Hs_patch[g], ws = Ws_patch[g];
                float *klat_s = NULL;
                if (num_kf > 0u) {   // the same still at the small size: [K, 24, H, W] planes -> patch rows -> resize -> planes
                    const size_t nF = (size_t)num_kf * H_patch * W_patch * 96u, nS = (size_t)num_kf * hs * ws * 96u;
                    float *rf = (float *)h3_alloc_aligned(64, nF * 4u), *rs = (float *)h3_alloc_aligned(64, nS * 4u);
                    float *z = (float *)calloc(nF, 4u);
                    klat_s = (float *)h3_alloc_aligned(64, nS * 4u);
                    h3_keyframe_pack_rows(kf_lat, z, 1.0f, num_kf, H_patch, W_patch, rf);
                    h3_spectral_shrink(rf, rs, num_kf, H_patch, W_patch, hs, ws, 96u, 1.0f / small_r[g]);
                    for (uint32_t i = 0; i < num_kf; ++i)
                        for (uint32_t c = 0; c < 24u; ++c)
                            for (uint32_t y = 0; y < hs * 2u; ++y)
                                for (uint32_t x = 0; x < ws * 2u; ++x)
                                    klat_s[(((size_t)i * 24u + c) * (hs * 2u) + y) * (ws * 2u) + x] =
                                        rs[((size_t)(i * hs + y / 2u) * ws + x / 2u) * 96u + (c * 2u + (y & 1u)) * 2u + (x & 1u)];
                    free(rf); free(rs); free(z);
                }
                kf_hidden_small[g] = build_kf_rows(&smallL[g], klat_s, hs, ws);
                free(klat_s);
            }
            if (num_kf > 0u) printf("Keyframes     : %u (%s%s%s) -> %u conditioning rows held at t=%.4f\n",
                   num_kf, kf_is_last[0] ? "last" : "first", (num_kf > 1u) ? ", " : "",
                   (num_kf > 1u) ? (kf_is_last[1] ? "last" : "first") : "", N_kf_frames, keyframe_t);
            if (refs.count > 0u) printf("References    : %u pictures -> %u conditioning rows (%.0f%% of the sequence)\n",
                   refs.count, refs.rows, 100.0 * refs.rows / fullL.seq_len);
            if (graft.data) printf("Ref2VA graft  : blocks %u-%u, %s | %s\n", graft.lo, graft.hi,
                   graft.refs_only ? "conditioning rows only" : "all rows", graft.hdr.label);
            printf("\n");
        }

        if (init_vid) {
            size_t total_v = (size_t)24u * T_lat * H_lat * W_lat;
            float *vin = (float *)h3_alloc_aligned(64, total_v * sizeof(float));
            FILE *ivf = fopen(init_vid, "rb");
            if (!ivf || fread(vin, sizeof(float), total_v, ivf) != total_v) {
                fprintf(stderr, "FATAL: cannot read init video latents %s\n", init_vid);
                return 1;
            }
            fclose(ivf);

            // Spatially-Adaptive Per-Patch Detail Classification (Frontier 7):
            //   Compute local spatial+temporal gradient energy per patch -> bottom 45% = smooth bg (tag 3)!
            if (adaptive_hires) {
                float *energy = (float *)calloc(fullL.num_video, sizeof(float));
                float *sorted = (float *)malloc((size_t)fullL.num_video * sizeof(float));
                for (uint32_t t = 0; t < T_lat; ++t) {
                    uint32_t tn = (t + 1u < T_lat) ? (t + 1u) : t;
                    for (uint32_t hp = 0; hp < H_patch; ++hp) {
                        for (uint32_t wp = 0; wp < W_patch; ++wp) {
                            uint32_t r = (t * H_patch + hp) * W_patch + wp;
                            float e = 0.0f;
                            for (uint32_t c = 0; c < 24u; ++c) {
                                uint32_t y0 = hp * 2u, x0 = wp * 2u;
                                size_t i00 = (((size_t)c * T_lat + t)  * H_lat + y0)      * W_lat + x0;
                                size_t i01 = (((size_t)c * T_lat + t)  * H_lat + y0)      * W_lat + (x0 + 1u);
                                size_t i10 = (((size_t)c * T_lat + t)  * H_lat + (y0 + 1u))* W_lat + x0;
                                size_t i11 = (((size_t)c * T_lat + t)  * H_lat + (y0 + 1u))* W_lat + (x0 + 1u);
                                size_t itn = (((size_t)c * T_lat + tn) * H_lat + y0)      * W_lat + x0;
                                float gx = vin[i01] - vin[i00], gy = vin[i10] - vin[i00];
                                float gd = vin[i11] - vin[i00], gt = vin[itn] - vin[i00];
                                e += gx*gx + gy*gy + 0.5f*gd*gd + 0.5f*gt*gt;
                            }
                            energy[r] = e;
                            sorted[r] = e;
                        }
                    }
                }
                // Simple quick nth-element via qsort on float (NV ~ 9k takes <0.5 ms)
                for (uint32_t i = 0; i < fullL.num_video; ++i) sorted[i] = energy[i];
                // Sort ascending
                auto cmp_f = [](const void *a, const void *b) -> int {
                    float fa = *(const float *)a, fb = *(const float *)b;
                    return (fa < fb) ? -1 : ((fa > fb) ? 1 : 0);
                };
                qsort(sorted, fullL.num_video, sizeof(float), cmp_f);
                float thresh = sorted[(size_t)(fullL.num_video * 45u / 100u)];
                uint32_t bg_cnt = 0u;
                for (uint32_t r = 0; r < fullL.num_video; ++r) {
                    if (energy[r] <= thresh) { vid_is_bg[r] = 1u; bg_cnt++; }
                }
                // Tag Morton-ordered background video tokens with AdaLN slot 3!
                for (uint32_t m = 0; m < fullL.num_video; ++m) {
                    uint32_t r = fullL.morton_to_raster[m];
                    fullL.token_tags[m] = vid_is_bg[r] ? 3u : 0u;
                }
                printf("[Adaptive Hires] Tagged %u/%u (%.1f%%) smooth bg patches at str=%.2f, fg patches at str=%.2f\n",
                       bg_cnt, fullL.num_video, 100.0 * (double)bg_cnt / (double)fullL.num_video, bg_strength, t_start_fg);
                free(energy); free(sorted);
            }

            const float sig0_fg = sched.sigmas_v[0];
            const float sig0_bg = sched_bg.sigmas_v[0];
            for (uint32_t t = 0; t < T_lat; ++t) {
                for (uint32_t hp = 0; hp < H_patch; ++hp) {
                    for (uint32_t wp = 0; wp < W_patch; ++wp) {
                        uint32_t r = (t * H_patch + hp) * W_patch + wp;
                        const float sig0 = vid_is_bg[r] ? sig0_bg : sig0_fg;
                        float *dst = vid_x_raster + (size_t)r * 96u;
                        const float *eps = vid_eps_raster + (size_t)r * 96u;
                        for (uint32_t c = 0; c < 24u; ++c) {
                            for (uint32_t ph = 0; ph < 2u; ++ph) {
                                for (uint32_t pw = 0; pw < 2u; ++pw) {
                                    size_t idx = (((size_t)c * T_lat + t) * H_lat + (hp * 2u + ph)) * W_lat + (wp * 2u + pw);
                                    uint32_t p = (c * 2u + ph) * 2u + pw;
                                    dst[p] = (1.0f - sig0) * vin[idx] + sig0 * eps[p];
                                }
                            }
                        }
                    }
                }
            }
            free(vin);
        }
        if (init_aud) {
            size_t total_a = (size_t)2u * 32u * T_audio;
            float *ain = (float *)h3_alloc_aligned(64, total_a * sizeof(float));
            FILE *iaf = fopen(init_aud, "rb");
            if (!iaf || fread(ain, sizeof(float), total_a, iaf) != total_a) {
                fprintf(stderr, "FATAL: cannot read init audio latents %s\n", init_aud);
                return 1;
            }
            fclose(iaf);
            const float sig0 = keep_audio ? 0.0f : sched.sigmas_a[0];
            for (uint32_t ch = 0; ch < 2u; ++ch) {
                for (uint32_t t = 0; t < T_audio; ++t) {
                    float *dst = aud_x + (size_t)(ch * T_audio + t) * 32u;
                    for (uint32_t c = 0; c < 32u; ++c) {
                        float x0 = ain[((size_t)ch * 32u + c) * T_audio + t];
                        dst[c] = (1.0f - sig0) * x0 + sig0 * dst[c];
                    }
                }
            }
            free(ain);
        }

        if (coarse_steps > 0u && steps >= 4u) {
            h3_pyramid_downsample_2x2(vid_x_raster, vid_x_coarse, T_lat, H_patch, W_patch, H3_VIDEO_PATCH_DIM);
        }

        // Reusable working buffers — FP32 residual stream bufH; up to 5-slot bufMod (fg/txt/aud/bg/kf)!
        id<MTLBuffer> bufH   = [dev newBufferWithLength:(size_t)fullL.seq_len * H3_HIDDEN_SIZE * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufMod = [dev newBufferWithLength:(size_t)6u * 5u * H3_HIDDEN_SIZE * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufIdx = [dev newBufferWithLength:fullL.seq_len options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufCos = [dev newBufferWithLength:(size_t)fullL.seq_len * 96u * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufSin = [dev newBufferWithLength:(size_t)fullL.seq_len * 96u * 4u options:MTLResourceStorageModeShared];

        uint32_t max_act_vid = 0u;
        if (reuse_end > 0u && active_pct > 0u) {
            max_act_vid = ((((fullL.num_video * active_pct) / 100u) + 63u) / 64u) * 64u;
            if (max_act_vid > fullL.num_video) max_act_vid = fullL.num_video;
        }
        const uint32_t subMaxSeq = ((max_act_vid + N_audio + T_text + N_kf + 63u) / 64u) * 64u;
        id<MTLBuffer> bufHAudio   = (reuse_end > 0u) ? [dev newBufferWithLength:(size_t)subMaxSeq * H3_HIDDEN_SIZE * 4u options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> bufIdxAudio = (reuse_end > 0u) ? [dev newBufferWithLength:subMaxSeq options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> bufCosAudio = (reuse_end > 0u) ? [dev newBufferWithLength:(size_t)subMaxSeq * 96u * 4u options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> bufSinAudio = (reuse_end > 0u) ? [dev newBufferWithLength:(size_t)subMaxSeq * 96u * 4u options:MTLResourceStorageModeShared] : nil;

        float *vid_morton_in = (float *)h3_alloc_aligned(64, (size_t)fullL.num_video * H3_VIDEO_PATCH_DIM * 4u);
        float *proj_tmp      = (float *)h3_alloc_aligned(64, (size_t)fullL.seq_len * H3_HIDDEN_SIZE * 4u);
        float *vel_vid       = (float *)h3_alloc_aligned(64, (size_t)fullL.num_video * H3_VIDEO_PATCH_DIM * 4u);
        float *vel_aud       = (float *)h3_alloc_aligned(64, (size_t)N_audio * H3_AUDIO_CHANNELS * 4u);

        if (merge_pct > 75u) merge_pct = 75u;
        if (merge_in >= merge_out || merge_out >= hdr.logical_layers) { merge_in = 4u; merge_out = 45u; }

        // Differential 3D-Morton V-Cycle Multigrid scratch (only allocated when --merge-pct > 0!)
        id<MTLBuffer> bufHMg   = (merge_pct > 0u) ? [dev newBufferWithLength:(size_t)fullL.seq_len * H3_HIDDEN_SIZE * 4u options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> bufIdxMg = (merge_pct > 0u) ? [dev newBufferWithLength:fullL.seq_len options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> bufCosMg = (merge_pct > 0u) ? [dev newBufferWithLength:(size_t)fullL.seq_len * 96u * 4u options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> bufSinMg = (merge_pct > 0u) ? [dev newBufferWithLength:(size_t)fullL.seq_len * 96u * 4u options:MTLResourceStorageModeShared] : nil;
        float    *mg_delta     = (merge_pct > 0u) ? (float    *)h3_alloc_aligned(64, (size_t)fullL.num_video * H3_HIDDEN_SIZE * 4u) : NULL;
        uint32_t *mg_grp_of    = (merge_pct > 0u) ? (uint32_t *)h3_alloc_aligned(64, (size_t)fullL.num_video * sizeof(uint32_t)) : NULL;
        uint8_t  *mg_merged_q  = (merge_pct > 0u) ? (uint8_t  *)calloc(fullL.num_video / 4u + 1u, 1u) : NULL;
        uint8_t  *mg_merged_p  = (merge_pct > 0u) ? (uint8_t  *)calloc(fullL.num_video / 2u + 1u, 1u) : NULL;

        H3TaylorCache tcache = {};
        float    *hStageSnap = NULL;
        uint32_t *act_idx    = NULL;
        uint8_t  *act_mask   = NULL;
        if (reuse_end > 0u) {
            h3_taylor_cache_init(&tcache, fullL.seq_len);
            for (uint32_t st = 0; st < 3u; ++st) {   // a stage that starts or ends on a dropped block moves to the nearest kept one
                while (tcache.stage_start[st] < tcache.stage_end[st] && ((drop_mask >> tcache.stage_start[st]) & 1ull)) tcache.stage_start[st]++;
                if ((drop_mask >> tcache.stage_end[st]) & 1ull) { fprintf(stderr, "FATAL: --drop-blocks cannot take blocks 19, 31 or 43 together with reuse\n"); return 1; }
            }
            if (((drop_mask >> 20) & 1ull) || ((drop_mask >> 32) & 1ull)) { fprintf(stderr, "FATAL: --drop-blocks cannot take blocks 20 or 32 together with reuse\n"); return 1; }
            hStageSnap = (float    *)h3_alloc_aligned(64, (size_t)fullL.seq_len * H3_HIDDEN_SIZE * 4u);
            act_idx    = (uint32_t *)h3_alloc_aligned(64, (size_t)fullL.num_video * sizeof(uint32_t));
            act_mask   = (uint8_t  *)h3_alloc_aligned(64, (size_t)fullL.num_video);
        }

        double total_sec = 0.0, peak_rss = current_phys_footprint_gib();

        uint32_t keepL[64], nKeep = 0u;
        for (uint32_t l = 0; l < hdr.logical_layers && l < 64u; ++l) if (!((drop_mask >> l) & 1ull)) keepL[nKeep++] = l;
        if (hdr.logical_layers > 64u || nKeep < 4u) { fprintf(stderr, "FATAL: --drop-blocks leaves too few blocks\n"); return 1; }
        if (nKeep < hdr.logical_layers) printf("Blocks        : %u of %u run (--drop-blocks)\n", nKeep, hdr.logical_layers);

        // Frozen conditioning rows. Their keys and values (28 KB a row and block) go to a file next to the output and are streamed
        // back with the weights, so they cost no memory beyond two blocks' worth.
        const uint32_t frzFrom = freeze_opt == 1 ? fullL.num_video + N_audio + T_text + (N_kf - fullL.num_ref_rows) : fullL.num_video + N_audio;
        const uint32_t frzValid = fullL.num_video + N_audio + T_text + N_kf;
        const uint32_t frzRows = (freeze_opt && frzValid > frzFrom) ? frzValid - frzFrom : 0u;
        const size_t   frzBytes = (size_t)frzRows * 2u * H3_NUM_HEADS * 128u * 2u;
        const uint32_t frzLive = ((frzFrom + 63u) / 64u) * 64u;
        id<MTLBuffer> kvRing[2] = { nil, nil };
        id<MTLIOFileHandle> kvFile = nil;
        char kvPath[1100] = ""; int kvFd = -1;
        int freeze_on = (frzRows > 0u && frzValid > frzLive && reuse_end == 0u && merge_pct == 0u && coarse_steps == 0u && steps >= 2u);
        if (freeze_opt && !freeze_on) printf("Frozen rows   : off (nothing to freeze, or not possible with reuse, merge or coarse steps)\n");
        if (freeze_on) {
            snprintf(kvPath, sizeof(kvPath), "%s.kv", out_vid ? out_vid : "/tmp/h3_t6000");
            kvFd = open(kvPath, O_RDWR | O_CREAT | O_TRUNC, 0600);
            struct statvfs fs = {};
            const double need = (double)frzBytes * nKeep;
            if (kvFd < 0 || fstatvfs(kvFd, &fs) != 0 || (double)fs.f_bavail * (double)fs.f_frsize < need + 4e9) {
                printf("Frozen rows   : off (needs %.1f GB of free disk while it runs)\n", need * 1e-9 + 4.0);
                if (kvFd >= 0) { close(kvFd); unlink(kvPath); kvFd = -1; }
                freeze_on = 0;
            } else {
#ifdef F_NOCACHE
                fcntl(kvFd, F_NOCACHE, 1);   // keep these out of the file cache: memory is the scarce part on this machine
#endif
                kvRing[0] = [dev newBufferWithLength:frzBytes options:MTLResourceStorageModeShared];
                kvRing[1] = [dev newBufferWithLength:frzBytes options:MTLResourceStorageModeShared];
                if (num_kf > 0u && freeze_opt == 2)   // a start frame changes its number of rows with the grid: record again there
                    for (uint32_t k = 1; k <= small_steps && k < 32u; ++k) if (k == small_steps || small_of[k] != small_of[k - 1u]) freeze_mask |= 1u << k;
                printf("Frozen rows   : %u of %u (%s), %.1f GB on disk while it runs\n", frzRows, frzValid, freeze_opt == 1 ? "references" : "text, keyframes and references", need * 1e-9);
            }
        }

        // H3_BLOCK_INFLUENCE=1: how much each block turns the rows it is given (1 - cosine of a row before and after), on a
        // sample of video rows and every audio row. Printed at the end; the blocks with the smallest numbers are the ones to try dropping.
        const char *envInf = getenv("H3_BLOCK_INFLUENCE");
        const int   influence = (envInf && atoi(envInf) > 0 && reuse_end == 0u && merge_pct == 0u);
        const uint32_t infV = (fullL.num_video + 15u) / 16u, infN = infV + N_audio;
        float  *infH = influence ? (float *)h3_alloc_aligned(64, (size_t)infN * H3_HIDDEN_SIZE * 4u) : NULL;
        double infSum[64][2] = {}, infMax[64][2] = {};

        {
            NSMutableArray *res = [NSMutableArray arrayWithObjects:ring[0], ring[1], bufH, bufMod, bufIdx, bufCos, bufSin, nil];
            id<MTLBuffer> opt[] = { bufHAudio, bufIdxAudio, bufCosAudio, bufSinAudio, bufHMg, bufIdxMg, bufCosMg, bufSinMg, kvRing[0], kvRing[1] };
            for (size_t i = 0; i < sizeof(opt) / sizeof(opt[0]); ++i) if (opt[i]) [res addObject:opt[i]];
            if ([engine makeResident:res]) printf("Buffers       : held resident\n");
        }

        // ====================================================================
        // MAIN MINIMAX-H3 DENOISING LOOP
        // ====================================================================
        for (uint32_t step = 0; step < steps; ++step) {
            const float sig_v      = sched.sigmas_v[step];
            const float sig_v_next = sched.sigmas_v[step + 1u];
            const float sig_bg     = sched_bg.sigmas_v[step];
            const float sig_bg_next= sched_bg.sigmas_v[step + 1u];
            const float sig_a      = sched.sigmas_a[step];
            const float sig_a_next = sched.sigmas_a[step + 1u];
            // On the small grid the picture is small_r times stronger against the noise, so the model is asked about a later
            // moment: x = t*x0 + sig*eps becomes r*t*x0s + sig*eps, divided by (r*t + sig). The full-size clock is untouched.
            const int   step_small = (step < small_steps);
            const uint32_t sg      = step_small ? small_of[step] : 0u;
            const float small_div  = step_small ? (sig_v + small_r[sg] * (1.0f - sig_v)) : 1.0f;
            const float sig_m      = sig_v / small_div;      // noise level the model sees
            const float t_v  = 1.0f - sig_m;
            const float t_bg = 1.0f - sig_bg;
            const float t_a  = 1.0f - sig_a;
            const float t_kf = fmaxf(t_v, keyframe_t);
            const float t_slot3 = (!adaptive_hires && N_kf > 0u) ? t_kf : t_bg;

            int step_coarse = 0, step_record_tc = 0, step_taylor_skip = 0;
            if (coarse_steps > 0u && step < coarse_steps) {
                step_coarse = 1;
            }
            if (reuse_mask && reuse_end > 0u && !step_coarse) {
                // Every full step records what its middle layers added; the named steps add the last record instead.
                if ((reuse_mask >> step) & 1u) step_taylor_skip = (tcache.history_len >= 1);
                else if (step >= 1u && (reuse_mask >> step)) step_record_tc = 1;
            } else if (reuse_end > 0u && !step_coarse && steps >= 4u) {
                if (steps == 4u) {
                    if (step == 1u || step == 2u) step_record_tc = 1;
                    else if (step == 3u && tcache.history_len >= 1) step_taylor_skip = 1;
                } else {
                    // Multi-step (e.g. 6-8 step W8): record 2,3 -> reuse 4 -> refresh record 5 -> reuse 6,7!
                    if (step == 2u || step == 3u || step == 5u) step_record_tc = 1;
                    else if ((step == 4u || step >= 6u) && tcache.history_len >= 1) step_taylor_skip = 1;
                }
            }

            const H3PackedLayout *CurL = step_small ? &smallL[sg] : (step_coarse ? &coarseL : &fullL);
            const uint32_t S = CurL->seq_len;
            const uint32_t NV = CurL->num_video;
            if (step_small && !(small_map.m && step > 0u))   // with a map the small picture keeps its own state between steps
                h3_spectral_shrink(vid_x_raster, vid_x_small, T_lat, H_patch, W_patch, Hs_patch[sg], Ws_patch[sg], H3_VIDEO_PATCH_DIM, 1.0f / small_div);
            const float *cur_vid_raster = step_small ? vid_x_small : (step_coarse ? vid_x_coarse : vid_x_raster);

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
            const uint32_t stepKf = step_coarse ? 0u : CurL->num_keyframe_rows; // keyframe rows follow the text rows
            if (stepKf > 0u) {
                memcpy(hDst + (size_t)(NV + N_audio + T_text) * H3_HIDDEN_SIZE, step_small ? kf_hidden_small[sg] : kf_hidden, (size_t)stepKf * H3_HIDDEN_SIZE * 4u);
            }

            memcpy(bufIdx.contents, CurL->token_tags, S);
            memcpy(bufCos.contents, CurL->rope_cos, (size_t)S * 96u * 4u);
            memcpy(bufSin.contents, CurL->rope_sin, (size_t)S * 96u * 4u);

            const uint32_t validS = NV + N_audio + T_text + stepKf;
            const uint32_t validAT = N_audio + T_text + stepKf;
            uint32_t cur_n_act = 0u;
            uint32_t cur_sub_seq = ((validAT + 63u) / 64u) * 64u;
            uint32_t cur_sub_valid = validAT;

            uint32_t realCubes = (validS + 63u) / 64u;
            uint32_t pinStartCube = NV / 64u; // Pin ALL audio + text + keyframe cubes (including boundary cube!)
            uint32_t eff_pct = (sparse_pct > 0u) ? sparse_pct : (mode_b ? 25u : 0u);
            uint32_t topk = 0u;
            // Annealed Prompt-Key Logit Gain: steers video queries toward prompt text during
            // layout-forming Steps 0..1 (100%) and Step 2 (50%), tapering to 0 on Steps 3+!
            float step_pg = 0.0f;
            if (prompt_gain > 0.0f && !step_coarse) {
                if (step < 2u)       step_pg = prompt_gain;
                else if (step == 2u) step_pg = 0.5f * prompt_gain;
            }
            engine.promptKeyStart  = NV + N_audio + prompt_text_offset;
            engine.promptKeyEnd    = NV + N_audio + T_text;
            engine.promptQueryEnd  = NV;
            engine.promptLogitGain = step_pg;

            // Step-Adaptive Sparsity: On full generation (!init_vid), ALWAYS run 100% Exact Dense on
            // Steps 0..1 (where global prompt adherence, layout & 3D motion form!), then GPU+AMX
            // Co-Exec Audio/Keyframe-Exact Sparse on middle layers (6..43) for Steps 2..steps-1!
            const int allow_sparse_step = !step_small && ((init_vid != NULL) || (steps < 4u) || (step >= dense_steps));
            if (!dense_attn && allow_sparse_step && realCubes > 48u && eff_pct > 0u && eff_pct < 100u) {
                uint32_t pinnedCnt = (realCubes > pinStartCube ? (realCubes - pinStartCube) : 0u) + 3u;
                topk = (uint32_t)((realCubes * eff_pct + 99u) / 100u);
                if (topk < pinnedCnt + 16u) topk = pinnedCnt + 16u;
                if (topk >= realCubes) topk = 0u;
            }

            if (debug_layers) {
                float in_v = 0, in_a = 0, in_t = 0, in_k = 0;
                for (uint32_t r = 0; r < validS; ++r) {
                    float m = 0;
                    for (uint32_t d = 0; d < H3_HIDDEN_SIZE; ++d) { float av = fabsf(hDst[(size_t)r * H3_HIDDEN_SIZE + d]); if (av > m) m = av; }
                    if (r < NV) { if (m > in_v) in_v = m; }
                    else if (r < NV + N_audio) { if (m > in_a) in_a = m; }
                    else if (r < NV + N_audio + T_text) { if (m > in_t) in_t = m; }
                    else { if (m > in_k) in_k = m; }
                }
                printf("[DEBUG] step=%u input  : max_v=%.1f max_a=%.1f max_t=%.1f max_kf=%.1f | t_v=%.4f t_slot3=%.4f\n",
                       step, in_v, in_a, in_t, in_k, t_v, t_slot3);
                fflush(stdout);
            }
            const double t_step0 = h3_now_sec();
            const H3VmCounters vm0 = h3_vm_counters();
            double sum_dma_ms = 0.0, sum_attn_ms = 0.0, sum_attn_g = 0.0, sum_attn_a = 0.0, sum_attn_n = 0.0;
            double sum_lin_g = 0.0, sum_lin_a = 0.0, sum_lin_n = 0.0;
            H3BlockProfile stg = {}; // per-step wall time of every stage inside the blocks
            double sum_adaln_ms = 0.0;
            uint32_t last_hgpu = H3_NUM_HEADS, last_hane = 0u;
            // V-Cycle Multigrid per-step state (active on full-res non-taylor-skip steps when merge_pct > 0)
            const int step_mg = (merge_pct > 0u && !step_coarse && !step_taylor_skip && NV >= 512u);
            uint32_t mg_NV = NV, mg_valid = validS, mg_S = S, mg_pin_cube = pinStartCube, mg_topk = topk;
            id<MTLIOCommandBuffer> dmaCb   = enqueue_block_dma(ioQueue, ioFile, ring[0], hdr.off_blocks, hdr.block_stride);
            id<MTLIOCommandBuffer> btDmaCb = use_holo ? enqueue_block_dma(ioQueue, btIoFile, btRing[0], btHdr.off_blocks, btHdr.block_stride) : nil;

            const int frzMode = !freeze_on ? 0 : ((step == 0u || ((freeze_mask >> step) & 1u)) ? 1 : 2);
            // The same rows on this step's grid (only the picture rows before them, and a start frame's own rows, change in number)
            const uint32_t frzFromS = freeze_opt == 1 ? validS - fullL.num_ref_rows : NV + N_audio;
            const uint32_t frzLiveS = ((frzFromS + 63u) / 64u) * 64u;
            const size_t   frzBytesS = (size_t)(validS - frzFromS) * 2u * H3_NUM_HEADS * 128u * 2u;
            id<MTLIOCommandBuffer> kvCb = nil;
            if (frzMode == 2) {
                if (!kvFile) {
                    NSError *kvErr = nil;
                    kvFile = [dev newIOFileHandleWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:kvPath]] error:&kvErr];
                    if (!kvFile) { fprintf(stderr, "FATAL: cannot stream %s\n", kvPath); unlink(kvPath); return 1; }
                }
                kvCb = enqueue_block_dma(ioQueue, kvFile, kvRing[0], 0ull, frzBytesS);
            }

            for (uint32_t li = 0; li < nKeep; ++li) {   // li = position in the run, l = block number in the model
                const uint32_t l = keepL[li];
                int slot = (int)(li & 1u);
                uint32_t phys_cur = l % hdr.num_layers;
                double td0 = h3_now_sec();
                [dmaCb waitUntilCompleted];
                if (btDmaCb) [btDmaCb waitUntilCompleted];
                if (kvCb) {
                    [kvCb waitUntilCompleted];
                    if (kvCb.status != MTLIOStatusComplete) { fprintf(stderr, "FATAL: reading back the frozen rows failed at block %u\n", l); unlink(kvPath); return 1; }
                    kvCb = (li + 1u < nKeep) ? enqueue_block_dma(ioQueue, kvFile, kvRing[slot ^ 1], (uint64_t)(li + 1u) * frzBytesS, frzBytesS) : nil;
                }
                if (li > 0u) sum_dma_ms += (h3_now_sec() - td0) * 1e3;
                if (li + 1u < nKeep) {
                    uint32_t phys_next = keepL[li + 1u] % hdr.num_layers;
                    dmaCb = enqueue_block_dma(ioQueue, ioFile, ring[slot ^ 1],
                                              hdr.off_blocks + (uint64_t)phys_next * hdr.block_stride,
                                              hdr.block_stride);
                    if (use_holo) {
                        btDmaCb = enqueue_block_dma(ioQueue, btIoFile, btRing[slot ^ 1],
                                                    btHdr.off_blocks + (uint64_t)phys_next * btHdr.block_stride,
                                                    btHdr.block_stride);
                    }
                } else {
                    btDmaCb = nil;
                }

                H3BlockWeights bw = bind_ring_slot(ring[slot], &L, hdr.adaln_rank, hdr.quant_type);
                // Ref2VA modulation tables, for every row or (below) for the conditioning rows only
                H3AdaLnChebBlock graft_adaln = bw.adaln;
                uint8_t *gq = NULL, *gs = NULL, *gb = NULL;
                const int grafted = h3_graft_tables(&graft, phys_cur, &gq, &gs, &gb);
                if (grafted) {
                    graft_adaln.B_q8 = (int8_t *)gq; graft_adaln.B_scale = (__fp16 *)gs; graft_adaln.bias = (__fp16 *)gb;
                    if (!graft.refs_only) bw.adaln = graft_adaln;
                }
                if (use_holo && phys_cur < 64u) {
                    bw.holo = (H3HoloBlockWeights){
                        btRing[slot],
                        (uint32_t)btHdr.layer_mode[phys_cur],
                        (uint32_t)btHdr.layer_rank[phys_cur] * 4u
                    };
                }
                const double t_ad0 = h3_now_sec();
                if (adaptive_hires && N_kf > 0u) {
                    h3_adaln_eval_block_penta(&te, &basis, &bw.adaln, t_v, t_a, t_bg, t_kf, (__fp16 *)bufMod.contents);
                } else if (adaptive_hires || N_kf > 0u) {
                    h3_adaln_eval_block_quad(&te, &basis, &bw.adaln, t_v, t_a, t_slot3, (__fp16 *)bufMod.contents);
                } else {
                    h3_adaln_eval_block_dual(&te, &basis, &bw.adaln, t_v, t_a, (__fp16 *)bufMod.contents);
                }
                sum_adaln_ms += (h3_now_sec() - t_ad0) * 1e3;

                if (step_record_tc) {
                    if (l == tcache.stage_start[0]) h3_taylor_snapshot_b7(&tcache, (const float *)bufH.contents, NV);
                    for (uint32_t st = 0; st < 3u; ++st)
                        if (tcache.stage_end[st] <= reuse_end && l == tcache.stage_start[st])
                            memcpy(hStageSnap, bufH.contents, (size_t)S * H3_HIDDEN_SIZE * 4u);
                }

                if (grafted && graft.refs_only && N_kf > 0u) {
                    if (adaptive_hires) h3_adaln_eval_block_penta(&te, &basis, &graft_adaln, t_v, t_a, t_bg, t_kf, graft_mod);
                    else                h3_adaln_eval_block_quad(&te, &basis, &graft_adaln, t_v, t_a, t_slot3, graft_mod);
                    h3_copy_mod_slot(bufMod.contents, graft_mod, engine.modSlots, engine.modSlots - 1u, H3_HIDDEN_SIZE);
                }

                if (influence && !step_coarse && !step_small) {
                    const float *h = (const float *)bufH.contents;
                    for (uint32_t k = 0; k < infN; ++k)
                        memcpy(infH + (size_t)k * H3_HIDDEN_SIZE, h + (size_t)(k < infV ? k * 16u : NV + (k - infV)) * H3_HIDDEN_SIZE, H3_HIDDEN_SIZE * 4u);
                }

                H3BlockProfile bp = {};
                if (step_taylor_skip && l >= 8u && l <= reuse_end) {
                    if (l == tcache.stage_start[0]) {
                        // Active-Set Sparse Token Flow: pick top-p% highest-drift video tokens to run EXACT!
                        if (max_act_vid > 0u) {
                            cur_n_act = h3_taylor_select_active_tokens(&tcache, (const float *)bufH.contents,
                                                                       NV, max_act_vid, act_idx, act_mask);
                        } else {
                            cur_n_act = 0u;
                            memset(act_mask, 0, NV);
                        }
                        cur_sub_valid = cur_n_act + validAT;
                        cur_sub_seq   = ((cur_sub_valid + 63u) / 64u) * 64u;

                        // Pack [active_video | audio | text | keyframes] into bufHAudio + tags/RoPE!
                        float   *subH   = (float   *)bufHAudio.contents;
                        uint8_t *subIdx = (uint8_t *)bufIdxAudio.contents;
                        float   *subCos = (float   *)bufCosAudio.contents;
                        float   *subSin = (float   *)bufSinAudio.contents;
                        const float *fullH = (const float *)bufH.contents;
                        memset(subH,   0, (size_t)cur_sub_seq * H3_HIDDEN_SIZE * 4u);
                        memset(subIdx, 1, cur_sub_seq);
                        memset(subCos, 0, (size_t)cur_sub_seq * 96u * 4u);
                        memset(subSin, 0, (size_t)cur_sub_seq * 96u * 4u);
                        for (uint32_t i = 0; i < cur_n_act; ++i) {
                            uint32_t src_r = act_idx[i];
                            memcpy(subH + (size_t)i * H3_HIDDEN_SIZE, fullH + (size_t)src_r * H3_HIDDEN_SIZE,
                                   H3_HIDDEN_SIZE * sizeof(float));
                            subIdx[i] = CurL->token_tags[src_r];
                            memcpy(subCos + (size_t)i * 96u, CurL->rope_cos + (size_t)src_r * 96u, 96u * sizeof(float));
                            memcpy(subSin + (size_t)i * 96u, CurL->rope_sin + (size_t)src_r * 96u, 96u * sizeof(float));
                        }
                        memcpy(subH   + (size_t)cur_n_act * H3_HIDDEN_SIZE, fullH + (size_t)NV * H3_HIDDEN_SIZE,
                               (size_t)validAT * H3_HIDDEN_SIZE * sizeof(float));
                        memcpy(subIdx + cur_n_act, CurL->token_tags + NV, validAT);
                        memcpy(subCos + (size_t)cur_n_act * 96u, CurL->rope_cos + (size_t)NV * 96u, (size_t)validAT * 96u * sizeof(float));
                        memcpy(subSin + (size_t)cur_n_act * 96u, CurL->rope_sin + (size_t)NV * 96u, (size_t)validAT * 96u * sizeof(float));

                        // Apply cached macro-residual stage 0 ONLY to frozen video rows!
                        h3_taylor_apply_video_extrap_ex(&tcache, 0u, sched.u_knots[step], taylor_damping,
                                                        act_mask, (float *)bufH.contents, NV);
                    } else if (l == 20u) {
                        h3_taylor_apply_video_extrap_ex(&tcache, 1u, sched.u_knots[step], taylor_damping,
                                                        act_mask, (float *)bufH.contents, NV);
                    } else if (l == 32u) {
                        h3_taylor_apply_video_extrap_ex(&tcache, 2u, sched.u_knots[step], taylor_damping,
                                                        act_mask, (float *)bufH.contents, NV);
                    }

                    uint32_t saved_pk0 = engine.promptKeyStart, saved_pk1 = engine.promptKeyEnd, saved_pqe = engine.promptQueryEnd;
                    engine.promptKeyStart = cur_n_act + N_audio + prompt_text_offset;
                    engine.promptKeyEnd   = cur_n_act + N_audio + T_text;
                    engine.promptQueryEnd = cur_n_act;
                    H3BlockWeights bwExact = bw;
                    bwExact.holo = (H3HoloBlockWeights){ nil, H3BT_MODE_NONE, 0u };
                    bp = [engine runBlock:&bwExact hiddenStates:bufHAudio adalnModBuf:bufMod adalnIdx:bufIdxAudio
                                  ropeCos:bufCosAudio ropeSin:bufSinAudio
                                   seqLen:cur_sub_seq validSeqLen:cur_sub_valid pinStartCube:0u sparseTopK:0u useSummaryKV:NO applyHadamard:(hdr.apply_hadamard != 0u)];
                    engine.promptKeyStart = saved_pk0;
                    engine.promptKeyEnd   = saved_pk1;
                    engine.promptQueryEnd = saved_pqe;

                    if (l == reuse_end) {
                        // Scatter exact active video rows + exact audio/text/keyframe rows back into bufH!
                        float *fullH = (float *)bufH.contents;
                        const float *subH = (const float *)bufHAudio.contents;
                        for (uint32_t i = 0; i < cur_n_act; ++i) {
                            memcpy(fullH + (size_t)act_idx[i] * H3_HIDDEN_SIZE, subH + (size_t)i * H3_HIDDEN_SIZE,
                                   H3_HIDDEN_SIZE * sizeof(float));
                        }
                        memcpy(fullH + (size_t)NV * H3_HIDDEN_SIZE, subH + (size_t)cur_n_act * H3_HIDDEN_SIZE,
                               (size_t)validAT * H3_HIDDEN_SIZE * sizeof(float));
                    }
                } else if (step_mg && l >= merge_in && l <= merge_out) {
                    if (l == merge_in) {
                        // Differential 3D-Morton V-Cycle Restriction:
                        //   Merge ONLY the smoothest adjacent 3D Morton pairs (and quads if merge_pct > 45),
                        //   preserving exact high-frequency residual delta_m = x_m - mean_g and exact unit-norm midpoint RoPE!
                        const float *hFull = (const float *)bufH.contents;
                        const uint32_t nQuads = NV / 4u;
                        const uint32_t nPairs = NV / 2u;
                        memset(mg_merged_q, 0, nQuads);
                        memset(mg_merged_p, 0, nPairs);

                        typedef struct { float err; uint32_t idx; } MgScore;
                        const uint32_t dropTarget = (NV * merge_pct) / 100u;
                        uint32_t dropped = 0u;

                        // Pass 1 (only when merge_pct > 45): score & merge smoothest 2x2 Morton quads (each drops 3 tokens!)
                        if (merge_pct > 45u && nQuads > 0u) {
                            MgScore *qs = (MgScore *)malloc((size_t)nQuads * sizeof(MgScore));
                            dispatch_apply(nQuads, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t q_sz) {
                                uint32_t q = (uint32_t)q_sz;
                                uint32_t m0 = q * 4u;
                                uint8_t tag0 = CurL->token_tags[m0];
                                if (CurL->token_tags[m0+1] != tag0 || CurL->token_tags[m0+2] != tag0 || CurL->token_tags[m0+3] != tag0) {
                                    qs[q] = (MgScore){ 1e9f, q };
                                    return;
                                }
                                const float *x0 = hFull + (size_t)(m0+0)*H3_HIDDEN_SIZE;
                                const float *x1 = hFull + (size_t)(m0+1)*H3_HIDDEN_SIZE;
                                const float *x2 = hFull + (size_t)(m0+2)*H3_HIDDEN_SIZE;
                                const float *x3 = hFull + (size_t)(m0+3)*H3_HIDDEN_SIZE;
                                double mn2 = 0.0, d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0;
                                for (uint32_t d = 0; d < H3_HIDDEN_SIZE; ++d) {
                                    double mu = 0.25 * ((double)x0[d] + x1[d] + x2[d] + x3[d]);
                                    mn2 += mu * mu;
                                    double e0 = x0[d] - mu, e1 = x1[d] - mu, e2 = x2[d] - mu, e3 = x3[d] - mu;
                                    d0 += e0*e0; d1 += e1*e1; d2 += e2*e2; d3 += e3*e3;
                                }
                                double mx = fmax(fmax(d0, d1), fmax(d2, d3));
                                qs[q] = (MgScore){ (float)sqrt(mx / (mn2 + 1e-12)), q };
                            });
                            auto cmp_mg = [](const void *a, const void *b) -> int {
                                float ea = ((const MgScore *)a)->err, eb = ((const MgScore *)b)->err;
                                return (ea < eb) ? -1 : ((ea > eb) ? 1 : 0);
                            };
                            qsort(qs, nQuads, sizeof(MgScore), cmp_mg);
                            uint32_t qNeed = (dropTarget > nPairs) ? ((dropTarget - nPairs + 1u) / 2u) : 0u;
                            if (qNeed > nQuads) qNeed = nQuads;
                            for (uint32_t i = 0; i < qNeed && qs[i].err < 1e8f; ++i) {
                                mg_merged_q[qs[i].idx] = 1u;
                                dropped += 3u;
                            }
                            free(qs);
                        }

                        // Pass 2: score & merge smoothest remaining Morton pairs (each drops 1 token!)
                        if (dropped < dropTarget && nPairs > 0u) {
                            MgScore *ps = (MgScore *)malloc((size_t)nPairs * sizeof(MgScore));
                            dispatch_apply(nPairs, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t p_sz) {
                                uint32_t p = (uint32_t)p_sz;
                                if ((p / 2u) < nQuads && mg_merged_q[p / 2u]) {
                                    ps[p] = (MgScore){ 1e9f, p };
                                    return;
                                }
                                uint32_t m0 = p * 2u;
                                if (CurL->token_tags[m0] != CurL->token_tags[m0 + 1u]) {
                                    ps[p] = (MgScore){ 1e9f, p };
                                    return;
                                }
                                const float *x0 = hFull + (size_t)m0 * H3_HIDDEN_SIZE;
                                const float *x1 = hFull + (size_t)(m0 + 1u) * H3_HIDDEN_SIZE;
                                double diff2 = 0.0, sum2 = 0.0;
                                for (uint32_t d = 0; d < H3_HIDDEN_SIZE; ++d) {
                                    double a = x0[d], b = x1[d];
                                    double df = a - b, sm = a + b;
                                    diff2 += df * df; sum2 += sm * sm;
                                }
                                ps[p] = (MgScore){ (float)sqrt(diff2 / (sum2 + 1e-12)), p };
                            });
                            auto cmp_mg = [](const void *a, const void *b) -> int {
                                float ea = ((const MgScore *)a)->err, eb = ((const MgScore *)b)->err;
                                return (ea < eb) ? -1 : ((ea > eb) ? 1 : 0);
                            };
                            qsort(ps, nPairs, sizeof(MgScore), cmp_mg);
                            uint32_t pNeed = dropTarget - dropped;
                            for (uint32_t i = 0; i < nPairs && pNeed > 0u && ps[i].err < 1e8f; ++i) {
                                mg_merged_p[ps[i].idx] = 1u;
                                dropped++;
                                pNeed--;
                            }
                            free(ps);
                        }

                        // Build compact merged video stream + exact differential deltas + unit-norm circular-mean RoPE!
                        float   *hMg   = (float   *)bufHMg.contents;
                        uint8_t *idxMg = (uint8_t *)bufIdxMg.contents;
                        float   *cosMg = (float   *)bufCosMg.contents;
                        float   *sinMg = (float   *)bufSinMg.contents;
                        mg_NV = 0u;
                        uint32_t m = 0u;
                        while (m < NV) {
                            uint32_t cnt = 1u;
                            if ((m & 3u) == 0u && (m / 4u) < nQuads && mg_merged_q[m / 4u])      cnt = 4u;
                            else if ((m & 1u) == 0u && (m / 2u) < nPairs && mg_merged_p[m / 2u]) cnt = 2u;

                            uint32_t g = mg_NV++;
                            float *dst = hMg + (size_t)g * H3_HIDDEN_SIZE;
                            if (cnt == 1u) {
                                mg_grp_of[m] = g;
                                memcpy(dst, hFull + (size_t)m * H3_HIDDEN_SIZE, H3_HIDDEN_SIZE * sizeof(float));
                                memset(mg_delta + (size_t)m * H3_HIDDEN_SIZE, 0, H3_HIDDEN_SIZE * sizeof(float));
                                idxMg[g] = CurL->token_tags[m];
                                memcpy(cosMg + (size_t)g * 96u, CurL->rope_cos + (size_t)m * 96u, 96u * sizeof(float));
                                memcpy(sinMg + (size_t)g * 96u, CurL->rope_sin + (size_t)m * 96u, 96u * sizeof(float));
                            } else {
                                const float invC = 1.0f / (float)cnt;
                                memset(dst, 0, H3_HIDDEN_SIZE * sizeof(float));
                                for (uint32_t j = 0; j < cnt; ++j) {
                                    mg_grp_of[m + j] = g;
                                    const float *xj = hFull + (size_t)(m + j) * H3_HIDDEN_SIZE;
                                    for (uint32_t d = 0; d < H3_HIDDEN_SIZE; ++d) dst[d] += xj[d];
                                }
                                for (uint32_t d = 0; d < H3_HIDDEN_SIZE; ++d) dst[d] *= invC;
                                for (uint32_t j = 0; j < cnt; ++j) {
                                    const float *xj = hFull + (size_t)(m + j) * H3_HIDDEN_SIZE;
                                    float *dj = mg_delta + (size_t)(m + j) * H3_HIDDEN_SIZE;
                                    for (uint32_t d = 0; d < H3_HIDDEN_SIZE; ++d) dj[d] = xj[d] - dst[d];
                                }
                                idxMg[g] = CurL->token_tags[m];
                                float *cg = cosMg + (size_t)g * 96u;
                                float *sg = sinMg + (size_t)g * 96u;
                                for (uint32_t k = 0; k < 96u; ++k) {
                                    float cs = 0.0f, ss = 0.0f;
                                    for (uint32_t j = 0; j < cnt; ++j) {
                                        cs += CurL->rope_cos[(size_t)(m + j) * 96u + k];
                                        ss += CurL->rope_sin[(size_t)(m + j) * 96u + k];
                                    }
                                    float nrm = sqrtf(cs * cs + ss * ss);
                                    if (nrm > 1e-4f) { cg[k] = cs / nrm; sg[k] = ss / nrm; }
                                    else { cg[k] = CurL->rope_cos[(size_t)m * 96u + k]; sg[k] = CurL->rope_sin[(size_t)m * 96u + k]; }
                                }
                            }
                            m += cnt;
                        }
                        mg_valid = mg_NV + validAT;
                        mg_S     = ((mg_valid + 63u) / 64u) * 64u;
                        memcpy(hMg + (size_t)mg_NV * H3_HIDDEN_SIZE, hFull + (size_t)NV * H3_HIDDEN_SIZE, (size_t)validAT * H3_HIDDEN_SIZE * sizeof(float));
                        memcpy(idxMg + mg_NV, CurL->token_tags + NV, validAT);
                        memcpy(cosMg + (size_t)mg_NV * 96u, CurL->rope_cos + (size_t)NV * 96u, (size_t)validAT * 96u * sizeof(float));
                        memcpy(sinMg + (size_t)mg_NV * 96u, CurL->rope_sin + (size_t)NV * 96u, (size_t)validAT * 96u * sizeof(float));
                        if (mg_S > mg_valid) {
                            memset(hMg + (size_t)mg_valid * H3_HIDDEN_SIZE, 0, (size_t)(mg_S - mg_valid) * H3_HIDDEN_SIZE * sizeof(float));
                            memset(idxMg + mg_valid, 1, mg_S - mg_valid);
                            memset(cosMg + (size_t)mg_valid * 96u, 0, (size_t)(mg_S - mg_valid) * 96u * sizeof(float));
                            memset(sinMg + (size_t)mg_valid * 96u, 0, (size_t)(mg_S - mg_valid) * 96u * sizeof(float));
                        }
                        uint32_t mgRealCubes = (mg_valid + 63u) / 64u;
                        mg_pin_cube = mg_NV / 64u;
                        mg_topk = 0u;
                        if (!dense_attn && allow_sparse_step && mgRealCubes > 48u && eff_pct > 0u && eff_pct < 100u) {
                            uint32_t pCnt = (mgRealCubes > mg_pin_cube ? (mgRealCubes - mg_pin_cube) : 0u) + 3u;
                            mg_topk = (uint32_t)((mgRealCubes * eff_pct + 99u) / 100u);
                            if (mg_topk < pCnt + 16u) mg_topk = pCnt + 16u;
                            if (mg_topk >= mgRealCubes) mg_topk = 0u;
                        }
                    }

                    uint32_t saved_pk0 = engine.promptKeyStart, saved_pk1 = engine.promptKeyEnd, saved_pqe = engine.promptQueryEnd;
                    engine.promptKeyStart = mg_NV + N_audio + prompt_text_offset;
                    engine.promptKeyEnd   = mg_NV + N_audio + T_text;
                    engine.promptQueryEnd = mg_NV;
                    bp = [engine runBlock:&bw hiddenStates:bufHMg adalnModBuf:bufMod adalnIdx:bufIdxMg
                                  ropeCos:bufCosMg ropeSin:bufSinMg
                                   seqLen:mg_S validSeqLen:mg_valid pinStartCube:mg_pin_cube
                               sparseTopK:mg_topk useSummaryKV:(use_ear && mg_topk > 0u)
                            applyHadamard:(hdr.apply_hadamard != 0u)];
                    engine.promptKeyStart = saved_pk0;
                    engine.promptKeyEnd   = saved_pk1;
                    engine.promptQueryEnd = saved_pqe;

                    if (l == merge_out) {
                        // Differential Prolongation: x_m^out = mean_g^out + delta_m = x_m^in + (mean_g^out - mean_g^in)!
                        float *hFull = (float *)bufH.contents;
                        const float *hMg = (const float *)bufHMg.contents;
                        const uint32_t *gOf = mg_grp_of;
                        const float *dlt = mg_delta;
                        dispatch_apply(NV, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t m_sz) {
                            uint32_t m = (uint32_t)m_sz;
                            const float *mgRow = hMg + (size_t)gOf[m] * H3_HIDDEN_SIZE;
                            const float *dmRow = dlt + (size_t)m * H3_HIDDEN_SIZE;
                            float *dst = hFull + (size_t)m * H3_HIDDEN_SIZE;
                            for (uint32_t d = 0; d < H3_HIDDEN_SIZE; ++d) dst[d] = mgRow[d] + dmRow[d];
                        });
                        memcpy(hFull + (size_t)NV * H3_HIDDEN_SIZE, hMg + (size_t)mg_NV * H3_HIDDEN_SIZE,
                               (size_t)validAT * H3_HIDDEN_SIZE * sizeof(float));
                    }
                } else {
                    // Edge layers stay 100% exact dense: SVG-EAR preserves global context via centroid
                    // compensation so only 4 edge layers (0..1, 48..49) need dense; hard-drop keeps 12 (0..5, 44..49)!
                    const uint32_t edge_l = use_ear ? 2u : 6u;
                    uint32_t blk_topk = (l < edge_l || l >= (hdr.logical_layers - edge_l)) ? 0u : topk;
                    engine.debugCheckStages = (debug_layers && l >= 42u) ? YES : NO;
                    engine.frozenMode = frzMode;
                    engine.frozenFrom = frzFromS;
                    engine.frozenKV   = frzMode ? kvRing[slot] : nil;
                    bp = [engine runBlock:&bw hiddenStates:bufH adalnModBuf:bufMod adalnIdx:bufIdx
                                  ropeCos:bufCos ropeSin:bufSin
                                   seqLen:(frzMode == 2 ? frzLiveS : S) validSeqLen:validS pinStartCube:pinStartCube sparseTopK:blk_topk useSummaryKV:(use_ear && blk_topk > 0u) applyHadamard:(hdr.apply_hadamard != 0u)];
                    engine.frozenMode = 0;
                    if (frzMode == 1) {
                        const uint8_t *src = (const uint8_t *)kvRing[slot].contents;
                        size_t done = 0;
                        while (done < frzBytesS) {
                            const ssize_t n = pwrite(kvFd, src + done, frzBytesS - done, (off_t)((uint64_t)li * frzBytesS + done));
                            if (n <= 0) { fprintf(stderr, "FATAL: writing the frozen rows failed (disk full?)\n"); unlink(kvPath); return 1; }
                            done += (size_t)n;
                        }
                    }
                }
                if (influence && !step_coarse && !step_small) {
                    const float *h = (const float *)bufH.contents;
                    double acc[2] = { 0.0, 0.0 };
                    for (uint32_t k = 0; k < infN; ++k) {
                        const float *a = infH + (size_t)k * H3_HIDDEN_SIZE, *b = h + (size_t)(k < infV ? k * 16u : NV + (k - infV)) * H3_HIDDEN_SIZE;
                        double ab = 0.0, aa = 0.0, bb = 0.0;
                        for (uint32_t d = 0; d < H3_HIDDEN_SIZE; ++d) { ab += (double)a[d] * b[d]; aa += (double)a[d] * a[d]; bb += (double)b[d] * b[d]; }
                        acc[k < infV ? 0 : 1] += 1.0 - ab / sqrt(aa * bb + 1e-30);
                    }
                    acc[0] /= infV; acc[1] /= (N_audio > 0u ? N_audio : 1u);
                    for (int j = 0; j < 2; ++j) { infSum[l][j] += acc[j] / steps; if (acc[j] > infMax[l][j]) infMax[l][j] = acc[j]; }
                }
                sum_attn_ms += bp.ms_attn;
                sum_attn_g  += bp.ms_attn_gpu;
                sum_attn_a  += bp.ms_attn_amx;
                sum_attn_n  += bp.ms_attn_ane;
                sum_lin_g   += bp.ms_lin_gpu;
                sum_lin_a   += bp.ms_lin_amx;
                sum_lin_n   += bp.ms_lin_ane;
                stg.ms_norm1 += bp.ms_norm1; stg.ms_qkv      += bp.ms_qkv;      stg.ms_rope_pool += bp.ms_rope_pool;
                stg.ms_norm2 += bp.ms_norm2; stg.ms_out_proj += bp.ms_out_proj; stg.ms_nope_scout += bp.ms_nope_scout;
                stg.ms_ffn_swiglu += bp.ms_ffn_swiglu; stg.ms_total += bp.ms_total;
                last_hgpu    = bp.attn_gpu_heads;
                last_hane    = bp.attn_ane_heads;

                if (debug_layers) {
                    const float *hp = (const float *)bufH.contents;
                    float mx_v = 0, mx_a = 0, mx_t = 0, mx_k = 0;
                    int bad = 0; uint32_t br = 0, bd = 0; float bval = 0.0f;
                    for (uint32_t r = 0; r < validS; ++r) {
                        for (uint32_t d = 0; d < H3_HIDDEN_SIZE; ++d) {
                            float v = hp[(size_t)r * H3_HIDDEN_SIZE + d];
                            if (!isfinite(v)) {
                                if (bad == 0) { br = r; bd = d; bval = v; }
                                bad++;
                            } else {
                                float av = fabsf(v);
                                if (r < NV) { if (av > mx_v) mx_v = av; }
                                else if (r < NV + N_audio) { if (av > mx_a) mx_a = av; }
                                else if (r < NV + N_audio + T_text) { if (av > mx_t) mx_t = av; }
                                else { if (av > mx_k) mx_k = av; }
                            }
                        }
                    }
                    printf("[DEBUG] step=%u block=%02u: max_v=%.1f max_a=%.1f max_t=%.1f max_kf=%.1f bad=%d\n",
                           step, l, mx_v, mx_a, mx_t, mx_k, bad);
                    if (bad > 0) {
                        const char *mod = (br < NV) ? "video" : ((br < NV + N_audio) ? "audio" : ((br < NV + N_audio + T_text) ? "text" : "kf"));
                        const char *part = (br < bp.lin_m_gpu) ? "GPU" : ((br < bp.lin_m_gpu + bp.lin_m_ane) ? "ANE" : "AMX");
                        printf("[DEBUG] FIRST NON-FINITE: block=%02u row=%u dim=%u val=%g mod=%s part=%s (mG=%u mN=%u mA=%u)\n",
                               l, br, bd, bval, mod, part, bp.lin_m_gpu, bp.lin_m_ane, bp.lin_m_amx);
                    }
                    fflush(stdout);
                    if (bad > 0) return 2;
                }

                if (step_record_tc) {
                    for (uint32_t st = 0; st < 3u; ++st)
                        if (tcache.stage_end[st] <= reuse_end && l == tcache.stage_end[st]) {
                            if (reuse_mask) {
                                float dv[3], da[3];
                                h3_taylor_stage_drift(&tcache, st, hStageSnap, (const float *)bufH.contents, 0u, NV, sched.u_knots[step], dv);
                                h3_taylor_stage_drift(&tcache, st, hStageSnap, (const float *)bufH.contents, NV, validS, sched.u_knots[step], da);
                                if (dv[0] >= 0.0f)
                                    printf("       reuse check step %u layers %u-%u: copy off by %.3f, line %.3f (other rows %.3f), size %.2f\n", step + 1u,
                                           tcache.stage_start[st], tcache.stage_end[st], dv[0], dv[1], da[0], dv[2]);
                            }
                            h3_taylor_record_stage(&tcache, st, hStageSnap, (const float *)bufH.contents);
                        }
                }
            }
            if (step_record_tc) h3_taylor_advance_step(&tcache, sched.u_knots[step]);

            // Frontier 5B: 168x-faster V_r-Collapsed norm_out (1.22e-9 error!) for (t_v, t_a, t_bg)!
            float gamma_v[H3_TIME_EMBED_DIM], gamma_a[H3_TIME_EMBED_DIM], gamma_bg[H3_TIME_EMBED_DIM];
            float cv_no[64], ca_no[64], cbg_no[64];
            h3_eval_silu_temb(&te, t_v, gamma_v);
            h3_eval_silu_temb(&te, t_a, gamma_a);
            cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)hdr.adaln_rank, (int)H3_TIME_EMBED_DIM, 1.0f, basis.V_r, (int)H3_TIME_EMBED_DIM, gamma_v, 1, 0.0f, cv_no, 1);
            cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)hdr.adaln_rank, (int)H3_TIME_EMBED_DIM, 1.0f, basis.V_r, (int)H3_TIME_EMBED_DIM, gamma_a, 1, 0.0f, ca_no, 1);
            if (adaptive_hires) {
                h3_eval_silu_temb(&te, t_bg, gamma_bg);
                cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)hdr.adaln_rank, (int)H3_TIME_EMBED_DIM, 1.0f, basis.V_r, (int)H3_TIME_EMBED_DIM, gamma_bg, 1, 0.0f, cbg_no, 1);
            }

            float shift_v_out[H3_HIDDEN_SIZE], scale_v_out[H3_HIDDEN_SIZE];
            float shift_a_out[H3_HIDDEN_SIZE], scale_a_out[H3_HIDDEN_SIZE];
            float shift_bg_out[H3_HIDDEN_SIZE], scale_bg_out[H3_HIDDEN_SIZE];
            for (uint32_t d = 0; d < H3_HIDDEN_SIZE; ++d) {
                const float *ws = norm_out_vr + (size_t)d * hdr.adaln_rank;
                const float *wc = norm_out_vr + (size_t)(H3_HIDDEN_SIZE + d) * hdr.adaln_rank;
                float sv = (float)norm_out_lin_b[d], cv = (float)norm_out_lin_b[H3_HIDDEN_SIZE + d];
                float sa = sv, ca = cv, sb = sv, cb = cv;
                for (uint32_t k = 0; k < hdr.adaln_rank; ++k) {
                    sv += ws[k] * cv_no[k]; cv += wc[k] * cv_no[k];
                    sa += ws[k] * ca_no[k]; ca += wc[k] * ca_no[k];
                    if (adaptive_hires) { sb += ws[k] * cbg_no[k]; cb += wc[k] * cbg_no[k]; }
                }
                shift_v_out[d]  = sv; scale_v_out[d]  = cv;
                shift_a_out[d]  = sa; scale_a_out[d]  = ca;
                shift_bg_out[d] = sb; scale_bg_out[d] = cb;
            }

            // Normalize FP32 video (fg/bg!) & audio rows in parallel across all P-cores!
            const float *bufH_f32 = (const float *)bufH.contents;
            const uint32_t *m2r_ptr = CurL->morton_to_raster;
            const float *svo = shift_v_out, *cvo = scale_v_out;
            const float *sao = shift_a_out, *cao = scale_a_out;
            const float *sbo = shift_bg_out, *cbo = scale_bg_out;
            dispatch_apply(NV + N_audio, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t r_sz) {
                const uint32_t r = (uint32_t)r_sz;
                const float *hr = bufH_f32 + (size_t)r * H3_HIDDEN_SIZE;
                float *dst = proj_tmp + (size_t)r * H3_HIDDEN_SIZE;
                double sq = 0.0;
                for (uint32_t d = 0; d < H3_HIDDEN_SIZE; ++d) sq += (double)hr[d] * (double)hr[d];
                float inv = (float)(1.0 / sqrt(sq / (double)H3_HIDDEN_SIZE + (double)H3_NORM_EPS));
                const float *sh, *sc;
                if (r < NV) {
                    int bg = (adaptive_hires && !step_coarse && vid_is_bg[m2r_ptr[r]]);
                    sh = bg ? sbo : svo;
                    sc = bg ? cbo : cvo;
                } else {
                    sh = sao;
                    sc = cao;
                }
                for (uint32_t d = 0; d < H3_HIDDEN_SIZE; ++d) {
                    dst[d] = (hr[d] * inv * (float)norm_out_norm[d]) * (1.0f + sc[d]) + sh[d];
                }
            });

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

            // Frontier 1: Exact MiniMax-H3 Rectified-Flow Euler + Singularity-Free Canonical-u IF-AB2-u!
            const float ratio_v  = (sig_v  > 1e-8f) ? (sig_v_next  / sig_v)  : 0.0f;
            const float ratio_bg = (sig_bg > 1e-8f) ? (sig_bg_next / sig_bg) : 0.0f;
            const float ratio_a  = (sig_a  > 1e-8f) ? (sig_a_next  / sig_a)  : 0.0f;
            const int use_ab2_v  = (ode_beta > 1e-6f && step > small_steps && !step_coarse && !(coarse_steps > 0u && step == coarse_steps));
            const int use_ab2_a  = (ode_beta > 1e-6f && step > 0u && !keep_audio);
            const float c_ab2_v  = use_ab2_v ? (ode_beta * h3_if_ab2_u_coeff(sched.u_knots[step], sched.u_knots[step + 1u], sched.u_knots[step - 1u], shift_v)) : 0.0f;
            const float c_ab2_bg = (use_ab2_v && adaptive_hires) ? (ode_beta * h3_if_ab2_u_coeff(sched_bg.u_knots[step], sched_bg.u_knots[step + 1u], sched_bg.u_knots[step - 1u], shift_v)) : 0.0f;
            const float c_ab2_a  = use_ab2_a ? (ode_beta * h3_if_ab2_u_coeff(sched.u_knots[step], sched.u_knots[step + 1u], sched.u_knots[step - 1u], shift_a)) : 0.0f;

            float *vid_target = step_coarse ? vid_x_coarse : vid_x_raster;
            if (step_small) {
                // The model's clean picture goes back into the frequencies the small grid holds. Beyond them nothing stands above
                // the noise yet, so the clean estimate there is 0 and the step only scales the noise down, exactly.
                // The small picture's own noise level after this step; the same update either way, on its own clock.
                const float sig_mn = sig_v_next / (sig_v_next + small_r[sg] * (1.0f - sig_v_next));
                const float q_m = sig_m > 1e-8f ? sig_mn / sig_m : 0.0f;
                for (uint32_t m = 0; m < NV; ++m) {
                    const uint32_t r = CurL->morton_to_raster[m];
                    const float *vm = vel_vid + (size_t)m * H3_VIDEO_PATCH_DIM;
                    float       *xm = vid_x_small + (size_t)r * H3_VIDEO_PATCH_DIM;
                    for (uint32_t c = 0; c < H3_VIDEO_PATCH_DIM; ++c) {
                        const float x0 = xm[c] + sig_m * (vm[c] + proj_out_b[c]);
                        xm[c] = small_map.m ? q_m * xm[c] + (1.0f - q_m) * x0 : x0;
                    }
                }
                if (small_map.m && step + 1u == small_steps) {
                    // x = t*s + sig*eps with the noise known exactly: take it out, translate the picture s, put the full-size noise back
                    float *eps_s = (float *)h3_alloc_aligned(64, (size_t)NV * H3_VIDEO_PATCH_DIM * 4u);
                    h3_spectral_shrink(vid_eps_raster, eps_s, T_lat, H_patch, W_patch, Hs_patch[sg], Ws_patch[sg], H3_VIDEO_PATCH_DIM, 1.0f);
                    const float inv_t = 1.0f / (1.0f - sig_mn);
                    for (size_t i = 0; i < (size_t)NV * H3_VIDEO_PATCH_DIM; ++i) vid_x_small[i] = (vid_x_small[i] - sig_mn * eps_s[i]) * inv_t;
                    free(eps_s);
                    h3_spectral_grow_mapped(vid_x_small, vid_x0_full, T_lat, H_patch, W_patch, Hs_patch[sg], Ws_patch[sg], &small_map);
                    for (size_t i = 0; i < (size_t)fullL.num_video * H3_VIDEO_PATCH_DIM; ++i)
                        vid_x_raster[i] = (1.0f - sig_v_next) * vid_x0_full[i] + sig_v_next * vid_eps_raster[i];
                } else if (!small_map.m) {
                    h3_spectral_grow(vid_x_small, vid_x0_full, T_lat, H_patch, W_patch, Hs_patch[sg], Ws_patch[sg], H3_VIDEO_PATCH_DIM, small_r[sg], 0.15f);
                    for (size_t i = 0; i < (size_t)fullL.num_video * H3_VIDEO_PATCH_DIM; ++i)
                        vid_x_raster[i] = ratio_v * vid_x_raster[i] + (1.0f - ratio_v) * vid_x0_full[i];
                }
            } else if (step_coarse && step + 1u == coarse_steps) {
                // Frontier 4: Spectral-Exact 2D DCT-II + Wiener HF Bridge + Raised-Cosine Taper from Coarse -> Full!
                float *x0_coarse = (float *)malloc((size_t)NV * H3_VIDEO_PATCH_DIM * sizeof(float));
                for (uint32_t m = 0; m < NV; ++m) {
                    uint32_t r = CurL->morton_to_raster[m];
                    const float *vm = vel_vid + (size_t)m * H3_VIDEO_PATCH_DIM;
                    const float *xm = vid_x_coarse + (size_t)r * H3_VIDEO_PATCH_DIM;
                    float       *x0 = x0_coarse + (size_t)r * H3_VIDEO_PATCH_DIM;
                    for (uint32_t c = 0; c < H3_VIDEO_PATCH_DIM; ++c) x0[c] = xm[c] + sig_v * (vm[c] + proj_out_b[c]);
                }
                h3_pyramid_upsample_renoise_tapered(x0_coarse, vid_eps_raster, vid_x_raster,
                                                    T_lat, H_patch, W_patch, H3_VIDEO_PATCH_DIM, sig_v_next, coarse_taper);
                free(x0_coarse);
            } else {
                for (uint32_t m = 0; m < NV; ++m) {
                    uint32_t r = CurL->morton_to_raster[m];
                    const int bg = (adaptive_hires && !step_coarse && vid_is_bg[r]);
                    const float sv = bg ? sig_bg : sig_v;
                    const float rv = bg ? ratio_bg : ratio_v;
                    const float cv = bg ? c_ab2_bg : c_ab2_v;
                    const float *vm = vel_vid + (size_t)m * H3_VIDEO_PATCH_DIM;
                    float       *xm = vid_target + (size_t)r * H3_VIDEO_PATCH_DIM;
                    float       *dp = vid_D_prev + (size_t)r * H3_VIDEO_PATCH_DIM;
                    for (uint32_t c = 0; c < H3_VIDEO_PATCH_DIM; ++c) {
                        float x0 = xm[c] + sv * (vm[c] + proj_out_b[c]);
                        float x_next = rv * xm[c] + (1.0f - rv) * x0;
                        if (use_ab2_v) x_next += cv * (x0 - dp[c]);
                        xm[c] = x_next;
                        if (!step_coarse) dp[c] = x0;
                    }
                }
            }

            if (!keep_audio) {
                for (uint32_t a = 0; a < N_audio; ++a) {
                    const float *va = vel_aud + (size_t)a * H3_AUDIO_CHANNELS;
                    float       *xa = aud_x   + (size_t)a * H3_AUDIO_CHANNELS;
                    float       *dp = aud_D_prev + (size_t)a * H3_AUDIO_CHANNELS;
                    for (uint32_t c = 0; c < H3_AUDIO_CHANNELS; ++c) {
                        float x0 = xa[c] + sig_a * (va[c] + audio_proj_out_b[c]);
                        float x_next = ratio_a * xa[c] + (1.0f - ratio_a) * x0;
                        if (use_ab2_a) x_next += c_ab2_a * (x0 - dp[c]);
                        xa[c] = x_next;
                        dp[c] = x0;
                    }
                }
            }

            // Fast 0.3 ms per-step NaN/Inf check so we NEVER silently output black/silent MP4s!
            int step_bad_v = 0, step_bad_a = 0;
            for (size_t i = 0; i < (size_t)(step_small ? fullL.num_video : NV) * H3_VIDEO_PATCH_DIM; ++i)
                if (!isfinite(vid_target[i])) step_bad_v++;
            if (step_small)
                for (size_t i = 0; i < (size_t)NV * H3_VIDEO_PATCH_DIM; ++i) if (!isfinite(vid_x_small[i])) step_bad_v++;
            for (size_t i = 0; i < (size_t)N_audio * H3_AUDIO_CHANNELS; ++i)
                if (!isfinite(aud_x[i])) step_bad_a++;

            double step_sec = h3_now_sec() - t_step0;
            total_sec += step_sec;
            double rss = current_phys_footprint_gib();
            if (rss > peak_rss) peak_rss = rss;

            printf("  Step %u/%u | t_v=%.3f t_a=%.3f | S=%5u (topk=%2u) | %5.1fs | %.1f tok/s | Attn=%.1fs(G=%.1f/A=%.1f/N=%.1f h=%u/%u/%u) Lin(G=%.1f/A=%.1f/N=%.1f) DMA=%.0fms | RSS=%.2f GiB%s\n",
                   step + 1u, steps, t_v, t_a, S, topk, step_sec, (double)fullL.seq_len / step_sec,
                   sum_attn_ms * 1e-3, sum_attn_g * 1e-3, sum_attn_a * 1e-3, sum_attn_n * 1e-3,
                   last_hgpu, H3_NUM_HEADS - last_hgpu - last_hane, last_hane,
                   sum_lin_g * 1e-3, sum_lin_a * 1e-3, sum_lin_n * 1e-3, sum_dma_ms, rss,
                   (step_bad_v + step_bad_a) ? " [NON-FINITE!]" : "");
            {
                static uint32_t held_before = 0u;
                const uint32_t held = engine.aneHeldBlocks;
                if (held > held_before)
                    printf("       another program is using the Neural Engine: left out of %u blocks this step\n", held - held_before);
                held_before = held;
            }
            {
                // Wall seconds per stage. qkv+out+ffn minus the busiest processor's linear time = waiting between slabs.
                const double linWall = stg.ms_qkv + stg.ms_out_proj + stg.ms_ffn_swiglu;
                const double linBusy = fmax(sum_lin_g, fmax(sum_lin_a, sum_lin_n));
                const H3VmCounters vm1 = h3_vm_counters();
                printf("       memory: read back %.0f MB, compressed %.0f MB, uncompressed %.0f MB, swapped out %.0f MB, swapped in %.0f MB\n",
                       (vm1.pagein - vm0.pagein) * vm1.page_mb, (vm1.comp - vm0.comp) * vm1.page_mb, (vm1.decomp - vm0.decomp) * vm1.page_mb,
                       (vm1.swapout - vm0.swapout) * vm1.page_mb, (vm1.swapin - vm0.swapin) * vm1.page_mb);
                printf("       stages (s): adaln=%.1f norm1=%.1f qkv=%.1f rope=%.1f scout=%.1f attn=%.1f out=%.1f norm2=%.1f ffn=%.1f outside=%.1f | slab wait=%.1f\n",
                       sum_adaln_ms * 1e-3, stg.ms_norm1 * 1e-3, stg.ms_qkv * 1e-3, stg.ms_rope_pool * 1e-3, stg.ms_nope_scout * 1e-3,
                       sum_attn_ms * 1e-3, stg.ms_out_proj * 1e-3, stg.ms_norm2 * 1e-3, stg.ms_ffn_swiglu * 1e-3,
                       step_sec - (stg.ms_total + sum_adaln_ms) * 1e-3, (linWall - linBusy) * 1e-3);
            }
            fflush(stdout);
            if (step_bad_v > 0 || step_bad_a > 0) {
                fprintf(stderr, "FATAL [h3_t6000]: Non-finite latents at step %u (bad_v=%d bad_a=%d)! Aborting before decode.\n",
                        step + 1u, step_bad_v, step_bad_a);
                return 2;
            }
        }

        if (influence) {
            printf("Block influence (1 - cosine, x1000): block video-mean video-max audio-mean audio-max\n");
            for (uint32_t li = 0; li < nKeep; ++li)
                printf("  influence %2u %7.2f %7.2f %7.2f %7.2f\n", keepL[li], 1e3 * infSum[keepL[li]][0], 1e3 * infMax[keepL[li]][0], 1e3 * infSum[keepL[li]][1], 1e3 * infMax[keepL[li]][1]);
            free(infH);
        }

        if (kvFd >= 0) { kvFile = nil; close(kvFd); unlink(kvPath); }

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

        free(mg_delta); free(mg_grp_of); free(mg_merged_q); free(mg_merged_p);
        free(hStageSnap); free(act_idx); free(act_mask); h3_taylor_cache_free(&tcache);
        h3_layout_free(&fullL); h3_layout_free(&coarseL); for (uint32_t g = 0; g < num_small; ++g) h3_layout_free(&smallL[g]); h3_small_map_free(&small_map);
        free(vid_eps_raster); free(vid_x_raster); free(vid_x_coarse); free(vid_x_small); free(vid_x0_full); for (uint32_t g = 0; g < num_small; ++g) free(kf_hidden_small[g]); free(aud_x);
        free(vid_D_prev); free(aud_D_prev); free(vid_is_bg); free(norm_out_vr); free(kf_lat); free(kf_hidden);
        h3_refs_free(&refs); h3_graft_free(&graft); free(graft_mod);
        free(vid_morton_in); free(proj_tmp); free(vel_vid); free(vel_aud);
        free(text_embeds); free(gbuf);
    }
    return 0;
}
