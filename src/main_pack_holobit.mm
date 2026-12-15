#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <mach/mach_time.h>

#include "h3_common.h"
#include "h3m1_format.h"
#include "h3bt_format.h"

// ============================================================================
// h3_pack_holobit — ~15-second Bare-Metal GPU Packer: .h3m1 -> .h3bt
//   Reads each of the 50 blocks from a W4-ORBIT or W8-SYM .h3m1 file,
//   dequantizes each 1792-wide slab of (to_q, to_k, to_v, ff_gate, ff_up) on
//   the GPU, applies FWHT-256 + hardware `simd_ballot` bit-plane packing, and
//   writes a 16 KB page-aligned .h3bt side-car for QD8 MTLIO streaming!
//
//   Usage:
//     ./build/h3_pack_holobit <in.h3m1> <out.h3bt> <h3_kernels.metallib> <h3_holobit_metal.metallib>
//                             [--deep hbpg4|bt4] [--early bt1|hbpg4|bt4] [--early-layers 10]
// ============================================================================

struct W4GemmDimsHost { uint32_t M, N, K, num_k_tiles, kt_offset, total_k_tiles; };
struct BitPackParams  { uint32_t rows, K, n_bits; float clip_sigma; };

static double now_sec(void) {
    static mach_timebase_info_data_t tb = {0, 0};
    if (!tb.denom) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * (double)tb.numer / ((double)tb.denom * 1e9);
}

static void pread_all(int fd, void *buf, size_t len, uint64_t off) {
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t r = pread(fd, p + done, len - done, (off_t)(off + done));
        if (r <= 0) { fprintf(stderr, "FATAL: short pread at %llu\n", (unsigned long long)off); exit(1); }
        done += (size_t)r;
    }
}

static void write_all(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t w = write(fd, p + done, len - done);
        if (w <= 0) { fprintf(stderr, "FATAL: short write\n"); exit(1); }
        done += (size_t)w;
    }
}

static uint32_t parse_mode(const char *s) {
    if (strcmp(s, "bt1") == 0)   return H3BT_MODE_BT1;
    if (strcmp(s, "hbpg4") == 0) return H3BT_MODE_HBPG4;
    if (strcmp(s, "bt4") == 0)   return H3BT_MODE_BT4;
    fprintf(stderr, "Unknown mode '%s' (use bt1, hbpg4, or bt4)\n", s);
    exit(1);
}

static const char *mode_str(uint32_t m) {
    if (m == H3BT_MODE_BT1)   return "BT-1 (1-pop 1b x 1t)";
    if (m == H3BT_MODE_HBPG4) return "HBPG-4 (4-pop 2b x 2b)";
    if (m == H3BT_MODE_BT4)   return "BT-4 (4-pop 2b x 2t 9-lvl)";
    return "NONE";
}

int main(int argc, const char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <in.h3m1> <out.h3bt> <h3_kernels.metallib> [--deep hbpg4|bt4] [--early bt1|hbpg4|bt4] [--early-layers N]\n", argv[0]);
        return 1;
    }
    const char *inPath   = argv[1];
    const char *outPath  = argv[2];
    const char *mlibMain = argv[3];
    const char *mlibHolo = mlibMain;
    int argStart = 4;
    if (argc >= 5 && argv[4][0] != '-') {
        mlibHolo = argv[4];
        argStart = 5;
    }

    uint32_t earlyMode   = H3BT_MODE_BT1;
    uint32_t deepMode    = H3BT_MODE_HBPG4; // 3.43 GiB, fastest (use --deep bt4 for 9-level Balanced Ternary!)
    uint32_t earlyLayers = 8u;              // Blocks 0..7 are ultra-low-entropy early layers -> BT-1 hits 25+ dB!
    uint32_t lateLayers  = 0u;              // Optional trailing blocks [N-lateLayers..N) using earlyMode (e.g. BT-1)
    uint32_t rankOverride = 128u;           // Optimal SBDR spectral rank (128 default; use --rank 192 for max fidelity)

    for (int i = argStart; i < argc; ++i) {
        if (strcmp(argv[i], "--deep") == 0 && i + 1 < argc)          deepMode     = parse_mode(argv[++i]);
        else if (strcmp(argv[i], "--early") == 0 && i + 1 < argc)    earlyMode    = parse_mode(argv[++i]);
        else if (strcmp(argv[i], "--early-layers") == 0 && i+1<argc) earlyLayers  = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--late-layers") == 0 && i+1<argc)  lateLayers   = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--rank") == 0 && i + 1 < argc)     rankOverride = (uint32_t)atoi(argv[++i]);
    }

    @autoreleasepool {
        int fdIn = open(inPath, O_RDONLY);
        if (fdIn < 0) { fprintf(stderr, "FATAL: cannot open %s\n", inPath); return 1; }
        H3M1Header hdr;
        pread_all(fdIn, &hdr, sizeof(hdr), 0);
        if (hdr.magic != H3M1_MAGIC) { fprintf(stderr, "FATAL: bad .h3m1 magic\n"); return 1; }

        H3M1BlockLayout BL = h3m1_compute_block_layout_q(hdr.adaln_rank, hdr.quant_type);
        const BOOL isW8 = (hdr.quant_type == H3M1_QUANT_W8_SYM);

        H3BTSlabLayout slEarly = h3bt_compute_slab_layout(earlyMode);
        H3BTSlabLayout slDeep  = h3bt_compute_slab_layout(deepMode);
        uint64_t maxSlabBytes  = (slEarly.slab_bytes > slDeep.slab_bytes) ? slEarly.slab_bytes : slDeep.slab_bytes;
        uint64_t blockStride   = h3bt_align_up((uint64_t)H3BT_SLABS_PER_BLOCK * maxSlabBytes, H3BT_PAGE_ALIGN);

        H3BTHeader outHdr;
        memset(&outHdr, 0, sizeof(outHdr));
        outHdr.magic              = H3BT_MAGIC;
        outHdr.version            = H3BT_VERSION;
        outHdr.num_layers         = hdr.num_layers;
        outHdr.hidden_size        = hdr.hidden_size;
        outHdr.early_layers       = earlyLayers;
        outHdr.early_mode         = earlyMode;
        outHdr.deep_mode          = deepMode;
        outHdr.src_quant_type     = hdr.quant_type;
        outHdr.src_apply_hadamard = hdr.apply_hadamard;
        outHdr.off_blocks         = H3BT_PAGE_ALIGN;
        outHdr.block_stride       = blockStride;
        outHdr.total_file_bytes   = outHdr.off_blocks + (uint64_t)hdr.num_layers * blockStride;
        for (uint32_t i = 0; i < H3BT_KW; ++i) outHdr.sgn_bits[i] = (i * 2654435761u) ^ 0xA5A55A5Au;
        for (uint32_t l = 0; l < hdr.num_layers && l < 64u; ++l) {
            BOOL isEdge = (l < earlyLayers) || (lateLayers > 0u && l + lateLayers >= hdr.num_layers);
            outHdr.layer_mode[l] = (uint8_t)(isEdge ? earlyMode : deepMode);
            uint32_t r = (rankOverride >= 64u) ? rankOverride : ((l < 10u || l >= 40u) ? 128u : 192u);
            outHdr.layer_rank[l] = (uint8_t)(r / 4u);
        }

        printf("========================================================================\n");
        printf(" h3_pack_holobit — Bare-Metal GPU .h3m1 -> .h3bt Bit-Plane Packer\n");
        printf("========================================================================\n");
        printf("Source      : %s (%uL, Quant=%s, Hadamard=%u)\n", inPath, hdr.num_layers, isW8 ? "W8-SYM" : "W4-ORBIT", hdr.apply_hadamard);
        printf("Output      : %s (%.2f GiB, stride=%.2f MiB/block)\n", outPath, (double)outHdr.total_file_bytes / (1024.0*1024.0*1024.0), (double)blockStride / (1024.0*1024.0));
        printf("Early [0..%u)%s: %s\n", earlyLayers, lateLayers ? " + Late" : "", mode_str(earlyMode));
        printf("Deep        : %s | Rank=%u\n", mode_str(deepMode), rankOverride ? rankOverride : 192u);

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        NSError *err = nil;
        id<MTLLibrary> libM = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:mlibMain]] error:&err];
        id<MTLLibrary> libH = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:mlibHolo]] error:&err];
        if (!libM || !libH) { fprintf(stderr, "FATAL metallib load\n"); return 1; }

        auto loadPso = [&](id<MTLLibrary> L, NSString *nm) {
            id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:[L newFunctionWithName:nm] error:&err];
            if (!p) { fprintf(stderr, "FATAL pso %s: %s\n", [nm UTF8String], [[err localizedDescription] UTF8String]); exit(1); }
            return p;
        };
        id<MTLComputePipelineState> psoDeqW4  = loadPso(libM, @"h3_w4_dequant_slab_dual");
        id<MTLComputePipelineState> psoDeqW8  = loadPso(libM, @"h3_w8_dequant_slab_dual");
        id<MTLComputePipelineState> psoPackB  = loadPso(libH, @"holobit_fwht256_pack");
        id<MTLComputePipelineState> psoPackT  = loadPso(libH, @"holobit_fwht256_pack_ternary_w");

        id<MTLBuffer> bufBlk   = [dev newBufferWithLength:BL.total_block_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufCb    = [dev newBufferWithLength:16u * 2u             options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufSgn   = [dev newBufferWithBytes:outHdr.sgn_bits length:sizeof(outHdr.sgn_bits) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufGpu   = [dev newBufferWithLength:(size_t)H3BT_K * H3BT_SLAB_N * 2u options:MTLResourceStorageModeShared]; // [K, N]
        id<MTLBuffer> bufAmx   = [dev newBufferWithLength:(size_t)H3BT_K * H3BT_SLAB_N * 2u options:MTLResourceStorageModeShared]; // dummy
        id<MTLBuffer> bufWT    = [dev newBufferWithLength:(size_t)H3BT_SLAB_N * H3BT_K * 2u options:MTLResourceStorageModeShared]; // [N, K]
        id<MTLBuffer> bufOutB  = [dev newBufferWithLength:blockStride options:MTLResourceStorageModeShared];

        __fp16 *cb = (__fp16 *)bufCb.contents;
        for (int i = 0; i < 16; ++i) cb[i] = (__fp16)hdr.codebook[i];

        int fdOut = open(outPath, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fdOut < 0) { fprintf(stderr, "FATAL: cannot create %s\n", outPath); return 1; }
        uint8_t hdrPage[H3BT_PAGE_ALIGN];
        memset(hdrPage, 0, sizeof(hdrPage));
        memcpy(hdrPage, &outHdr, sizeof(outHdr));
        write_all(fdOut, hdrPage, sizeof(hdrPage));

        struct MatSpec { uint64_t offW; uint64_t offSc; uint32_t numSlabs; uint32_t slabBase; };
        MatSpec mats[5] = {
            { BL.off_to_q_w4,    BL.off_to_q_sc,    4u, H3BT_SLAB_TO_Q    },
            { BL.off_to_k_w4,    BL.off_to_k_sc,    4u, H3BT_SLAB_TO_K    },
            { BL.off_to_v_w4,    BL.off_to_v_sc,    4u, H3BT_SLAB_TO_V    },
            { BL.off_ff_gate_w4, BL.off_ff_gate_sc, 8u, H3BT_SLAB_FF_GATE },
            { BL.off_ff_up_w4,   BL.off_ff_up_sc,   8u, H3BT_SLAB_FF_UP   },
        };

        const size_t wordsPerTile = isW8 ? 256u : 128u;
        const uint32_t numKt = H3BT_K / 32u;
        double t0 = now_sec();

        for (uint32_t l = 0; l < hdr.num_layers; ++l) {
            pread_all(fdIn, bufBlk.contents, BL.total_block_bytes, hdr.off_blocks + (uint64_t)l * hdr.block_stride);
            memset(bufOutB.contents, 0, blockStride);

            uint32_t mode = outHdr.layer_mode[l];
            H3BTSlabLayout SL = h3bt_compute_slab_layout(mode);

            for (int mi = 0; mi < 5; ++mi) {
                for (uint32_t s = 0; s < mats[mi].numSlabs; ++s) {
                    uint32_t nTile0 = (s * H3BT_SLAB_N) / 32u;
                    size_t wOff  = mats[mi].offW  + (size_t)nTile0 * numKt * wordsPerTile * 4u;
                    size_t scOff = mats[mi].offSc + (size_t)nTile0 * numKt * 32u * 2u;
                    W4GemmDimsHost d = { 0u, H3BT_SLAB_N, H3BT_K, numKt, 0u, numKt };

                    // 1. Dequantize W4/W8 slab -> bufGpu [K, 1792]
                    {
                        id<MTLCommandBuffer> cbM = [q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cbM computeCommandEncoder];
                        if (isW8) {
                            [enc setComputePipelineState:psoDeqW8];
                            [enc setBuffer:bufBlk offset:wOff atIndex:0];
                            [enc setBuffer:bufBlk offset:scOff atIndex:1];
                            [enc setBuffer:bufGpu offset:0 atIndex:2];
                            [enc setBuffer:bufAmx offset:0 atIndex:3];
                            [enc setBytes:&d length:sizeof(d) atIndex:4];
                        } else {
                            [enc setComputePipelineState:psoDeqW4];
                            [enc setBuffer:bufBlk offset:wOff atIndex:0];
                            [enc setBuffer:bufBlk offset:scOff atIndex:1];
                            [enc setBuffer:bufCb  offset:0 atIndex:2];
                            [enc setBuffer:bufGpu offset:0 atIndex:3];
                            [enc setBuffer:bufAmx offset:0 atIndex:4];
                            [enc setBytes:&d length:sizeof(d) atIndex:5];
                        }
                        [enc dispatchThreadgroups:MTLSizeMake(H3BT_SLAB_N / 32u, numKt, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        [enc endEncoding]; [cbM commit]; [cbM waitUntilCompleted];
                    }

                    // 2. Transpose [K, 1792] -> [1792, K] (1.2 ms in parallel across P-cores!)
                    const __fp16 *gSrc = (const __fp16 *)bufGpu.contents;
                    __fp16 *wtDst = (__fp16 *)bufWT.contents;
                    dispatch_apply(H3BT_SLAB_N, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t n) {
                        __fp16 *row = wtDst + n * H3BT_K;
                        for (uint32_t k = 0; k < H3BT_K; ++k) row[k] = gSrc[(size_t)k * H3BT_SLAB_N + n];
                    });

                    // 3. FWHT-256 + simd_ballot Bit-Plane Pack directly into bufOutB at slab offset!
                    size_t dstBase = (size_t)(mats[mi].slabBase + s) * SL.slab_bytes;
                    {
                        id<MTLCommandBuffer> cbM = [q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cbM computeCommandEncoder];
                        if (mode == H3BT_MODE_HBPG4) {
                            BitPackParams bp = { H3BT_SLAB_N, H3BT_K, 2u, 1.80f };
                            [enc setComputePipelineState:psoPackB];
                            [enc setBuffer:bufWT   offset:0 atIndex:0];
                            [enc setBuffer:bufSgn  offset:0 atIndex:1];
                            [enc setBuffer:bufOutB offset:dstBase + SL.off_bits0 atIndex:2];
                            [enc setBuffer:bufOutB offset:dstBase + SL.off_sc    atIndex:3];
                            [enc setBytes:&bp length:sizeof(bp) atIndex:4];
                        } else {
                            uint32_t nt = (mode == H3BT_MODE_BT1) ? 1u : 2u;
                            float clip  = (mode == H3BT_MODE_BT1) ? 1.22f : 2.55f;
                            BitPackParams bp = { H3BT_SLAB_N, H3BT_K, nt, clip };
                            [enc setComputePipelineState:psoPackT];
                            [enc setBuffer:bufWT   offset:0 atIndex:0];
                            [enc setBuffer:bufSgn  offset:0 atIndex:1];
                            [enc setBuffer:bufOutB offset:dstBase + SL.off_bits0 atIndex:2];
                            [enc setBuffer:bufOutB offset:dstBase + SL.off_bits1 atIndex:3];
                            [enc setBuffer:bufOutB offset:dstBase + SL.off_sc    atIndex:4];
                            [enc setBuffer:bufOutB offset:dstBase + SL.off_cnt   atIndex:5];
                            [enc setBytes:&bp length:sizeof(bp) atIndex:6];
                        }
                        [enc dispatchThreadgroups:MTLSizeMake(H3BT_NG, H3BT_SLAB_N, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc endEncoding]; [cbM commit]; [cbM waitUntilCompleted];
                    }
                }
            }

            write_all(fdOut, bufOutB.contents, blockStride);
            if (((l + 1u) % 10u) == 0u || l + 1u == hdr.num_layers) {
                printf("  Packed layer %2u/%u (%5.1f s)\n", l + 1u, hdr.num_layers, now_sec() - t0);
                fflush(stdout);
            }
        }

        close(fdOut);
        close(fdIn);
        printf("[DONE] Wrote %s in %.1f s!\n", outPath, now_sec() - t0);
    }
    return 0;
}
