#pragma once

#include <stdint.h>
#include <stddef.h>
#include "adaln_cheb.h"

#ifdef __OBJC__
#import <Metal/Metal.h>

typedef struct {
    id<MTLBuffer> w4;         // W4: [N/32, K/32, 4, 32] uint32 | W8: [N/32, K/32, 8, 32] uint32
    id<MTLBuffer> scales;     // [N/32, K/32, 32] half
    size_t        w4_off;     // byte offset inside w4 buffer (for contiguous NVMe ring slots!)
    size_t        sc_off;     // byte offset inside scales buffer
    uint32_t      K;
    uint32_t      N;
    uint32_t      quant_type; // 0/1 = W4 OrbitQuant, 2 = W8 Symmetric INT8
} H3W4Linear;

typedef struct {
    id<MTLBuffer> buf;         // Optional .h3bt bit-plane ring slot buffer (nil = exact FP16)
    uint32_t      mode;        // H3BT_MODE_NONE / BT1 / HBPG4 / BT4
    uint32_t      rank;        // SBDR spectral rank r (e.g. 128 or 192, multiple of 64)
} H3HoloBlockWeights;

typedef struct {
    H3W4Linear to_q;      // 5376 -> 7168
    H3W4Linear to_k;      // 5376 -> 7168
    H3W4Linear to_v;      // 5376 -> 7168
    H3W4Linear to_out;    // 7168 -> 5376
    H3W4Linear ff_gate;   // 5376 -> 14336
    H3W4Linear ff_up;     // 5376 -> 14336
    H3W4Linear ff_down;   // 14336 -> 5376

    id<MTLBuffer> norm1_w;    size_t norm1_off;
    id<MTLBuffer> norm2_w;    size_t norm2_off;
    id<MTLBuffer> norm_q;     size_t norm_q_off;
    id<MTLBuffer> norm_k;     size_t norm_k_off;
    id<MTLBuffer> rpbh_signs; size_t signs_off;
    H3AdaLnChebBlock adaln;
    H3HoloBlockWeights holo;
} H3BlockWeights;

typedef struct {
    double ms_adaln;
    double ms_norm1;
    double ms_qkv;
    double ms_rope_pool;
    double ms_nope_scout;
    double ms_attn;
    double ms_attn_gpu;
    double ms_attn_amx;
    double ms_attn_ane;
    double ms_out_proj;
    double ms_norm2;
    double ms_ffn_swiglu;
    double ms_lin_gpu;
    double ms_lin_amx;
    double ms_lin_ane;
    double ms_total;
    uint32_t attn_gpu_heads;
    uint32_t attn_ane_heads;
    uint32_t lin_m_gpu;
    uint32_t lin_m_ane;
    uint32_t lin_m_amx;
    size_t peak_scratch_bytes;
} H3BlockProfile;

@interface H3BlockEngine : NSObject

- (instancetype)initWithDevice:(id<MTLDevice>)device
                       library:(id<MTLLibrary>)library
                     maxSeqLen:(uint32_t)maxSeqLen
                     enableAne:(BOOL)enableAne;

- (instancetype)initWithDevice:(id<MTLDevice>)device
                       library:(id<MTLLibrary>)library
                     maxSeqLen:(uint32_t)maxSeqLen
                     enableAne:(BOOL)enableAne
                 enableHoloBit:(BOOL)enableHoloBit;

- (void)setHoloSgnBits:(const uint32_t *)sgnBits;
- (void)prepareMultigridAneForSeq:(uint32_t)mgSeqLen; // Optional lockstep ANE slots for V-Cycle compressed S!
- (BOOL)makeResident:(NSArray *)extra; // hold the engine's buffers and `extra` resident on the queue (macOS 15+)

@property (nonatomic, readonly) BOOL aneActive;
@property (nonatomic, readonly) BOOL holoActive;
@property (nonatomic) BOOL enableAneAttn; // Tri-Silicon Direct ANE Exact Dense FlashAttn-2 (GPU+AMX+ANE!)
@property (nonatomic) BOOL useAmxInt8;    // Optional .S signed AMX_MATINT INT8 (sh=3, kc=512, Audio/Text-exact hybrid!)
@property (nonatomic) uint32_t modSlots; // 3 (base), 4 (hires OR kf), 5 (kf-anchored adaptive hires!)
@property (nonatomic) BOOL debugCheckStages; // When YES, checks each intermediate stage for non-finite values!
@property (nonatomic) uint32_t promptKeyStart;   // Inclusive key index for annealed prompt-key logit gain
@property (nonatomic) uint32_t promptKeyEnd;     // Exclusive key index for annealed prompt-key logit gain
@property (nonatomic) uint32_t promptQueryEnd;   // Apply prompt logit gain only on video queries (< promptQueryEnd)
@property (nonatomic) float    promptLogitGain;  // Natural logit bias on prompt keys (0.0 = off)
// Frozen conditioning rows: rows [frozenFrom, validSeqLen) keep the keys and values they had in an earlier step.
//   frozenMode 1 = record them into frozenKV, 2 = take them from frozenKV; then only rows below seqLen are computed, and
//   the caller passes seqLen = live rows (multiple of 64) with validSeqLen still the full count. 0 = off.
//   frozenKV: K then V, each [56 heads][frozen rows][128] half.
@property (nonatomic) int      frozenMode;
@property (nonatomic, readonly) uint32_t aneHeldBlocks;   // blocks that left the ANE out because another program had it
@property (nonatomic) uint32_t frozenFrom;
@property (nonatomic, strong) id<MTLBuffer> frozenKV;

// Execute one complete MiniMaxH3TransformerBlock over packed sequence H[seq_len, 5376] (in-place)
//   sparse_topk == 0  -> exact dense FlashAttention-2
//   sparse_topk >  0  -> NoPE-32 Dual-AMX Scout + Block-Sparse FlashAttention-2 (+ Spark summary tail)
//   apply_hadamard    -> 1 for OrbitQuant RPBH, 0 for raw FP16/unrotated parity testing
- (H3BlockProfile)runBlock:(const H3BlockWeights *)weights
              hiddenStates:(id<MTLBuffer>)bufH
              adalnModBuf:(id<MTLBuffer>)bufMod6x3 // [6 * 3 * 5376] half from h3_adaln_eval_block
                 adalnIdx:(id<MTLBuffer>)bufAdalnIdx // [seq_len] uint8
                   ropeCos:(id<MTLBuffer>)bufCos     // [seq_len, 96] float
                   ropeSin:(id<MTLBuffer>)bufSin     // [seq_len, 96] float
                    seqLen:(uint32_t)seqLen          // padded multiple of 64 for GEMM tiling
               validSeqLen:(uint32_t)validSeqLen     // exact unpadded token count for attention (0 -> seqLen)
              pinStartCube:(uint32_t)pinStartCube    // cubes [pinStartCube..realCubes) always pinned (audio+text!)
                sparseTopK:(uint32_t)sparseTopK
              useSummaryKV:(BOOL)useSummaryKV
             applyHadamard:(BOOL)applyHadamard;

@end
#endif
