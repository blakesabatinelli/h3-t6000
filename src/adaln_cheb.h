#pragma once

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// Exact MiniMax-H3 TimestepEmbedding (FP32, matches diffusers TimestepEmbedding):
//   sinusoid(t, dim=256, flip_sin_to_cos=True) -> Linear(256->5376) -> SiLU -> Linear(5376->2688)
typedef struct {
    float *w1; // [5376, 256]
    float *b1; // [5376]
    float *w2; // [2688, 5376]
    float *b2; // [2688]
} H3TimeEmbedder;

// Chebyshev-SVD Collapsed AdaLN for ONE MiniMax-H3 block:
//   Replaces W_adaln[96768, 2688] (520 MB BF16) with:
//     B_q8[96768, rank] (INT8) + B_scale[96768] (FP16) + bias[96768] (FP16)
//   Total size at rank=16: ~1.84 MB/block (~92 MB for all 50 blocks — 282x smaller!)
typedef struct {
    uint32_t out_dim;    // 6 * 5376 * 3 = 96,768
    uint32_t rank;       // typically 16
    int8_t  *B_q8;       // [out_dim, rank]
    __fp16  *B_scale;    // [out_dim]
    __fp16  *bias;       // [out_dim]
} H3AdaLnChebBlock;

// Shared 1-D manifold basis V_r[rank, 2688] fitted on K=256 Chebyshev-Lobatto nodes in [0, 1]
typedef struct {
    uint32_t rank;
    uint32_t temb_dim;   // 2688
    float   *V_r;        // [rank, 2688] row-major orthonormal right singular vectors
    double   rel_approx_err; // Measured SVD truncation relative Frobenius error
} H3AdaLnManifoldBasis;

// Compute exact MiniMax-H3 SiLU(time_embedder(sinusoid(t))) in FP32
void h3_eval_silu_temb(const H3TimeEmbedder *te, float t, float *out_2688);

// Fit shared rank-r SVD basis on K=256 Chebyshev-Lobatto nodes in [0, 1] via Accelerate LAPACK
int h3_adaln_fit_basis(const H3TimeEmbedder *te, uint32_t rank, H3AdaLnManifoldBasis *basis);

// Compress one full AdaLN projection W[out_dim, 2688] + b[out_dim] onto basis V_r (INT8+FP16 scale)
// Note: W can be streamed row-by-row from disk in chunks; here takes contiguous W or chunked callback
int h3_adaln_compress_block(const H3AdaLnManifoldBasis *basis,
                            const float *W_full, const float *b_full,
                            uint32_t out_dim, H3AdaLnChebBlock *out_blk);

// Fast runtime evaluation (< 0.05 ms/block!) for ANY continuous scalar timestep t in [0, 1]:
// Writes 6 modulation tables of shape [3 modalities, 5376] into `out_mod_6x3x5376` (fp16)
// Layout matches diffusers MiniMaxH3AdaLayerNormModulation:
//   For modality m in {0=video, 1=text, 2=audio}, param p in {0..5 = shift1,scale1,gate1,shift2,scale2,gate2}:
//   out_6[p][m * 5376 + d]
void h3_adaln_eval_block(const H3TimeEmbedder *te,
                         const H3AdaLnManifoldBasis *basis,
                         const H3AdaLnChebBlock *blk,
                         float t,
                         __fp16 *out_mod_6x3x5376);

// Dual-timestep AdaLN evaluation matching MiniMax-H3's exact schedule:
//   modality 0 (video) & modality 1 (text) use t_video = 1 - sigma_v
//   modality 2 (audio)                     uses t_audio = 1 - sigma_a
void h3_adaln_eval_block_dual(const H3TimeEmbedder *te,
                              const H3AdaLnManifoldBasis *basis,
                              const H3AdaLnChebBlock *blk,
                              float t_video, float t_audio,
                              __fp16 *out_mod_6x3x5376);

// Quad-slot AdaLN evaluation for Spatially-Adaptive Per-Patch Hires Refinement:
//   slot 0 = video_fg (t_video_fg), slot 1 = text (t_video_fg),
//   slot 2 = audio (t_audio),       slot 3 = video_bg (t_video_bg, uses video modality weights!)
void h3_adaln_eval_block_quad(const H3TimeEmbedder *te,
                              const H3AdaLnManifoldBasis *basis,
                              const H3AdaLnChebBlock *blk,
                              float t_video_fg, float t_audio, float t_video_bg,
                              __fp16 *out_mod_6x4x5376);

// Penta-slot AdaLN evaluation for Keyframe-Anchored Spatially-Adaptive Hires Refinement:
//   slot 0 = video_fg (t_video_fg), slot 1 = text (t_video_fg), slot 2 = audio (t_audio),
//   slot 3 = video_bg (t_video_bg), slot 4 = keyframe (t_kf, uses video modality weights!)
void h3_adaln_eval_block_penta(const H3TimeEmbedder *te,
                               const H3AdaLnManifoldBasis *basis,
                               const H3AdaLnChebBlock *blk,
                               float t_video_fg, float t_audio, float t_video_bg, float t_kf,
                               __fp16 *out_mod_6x5x5376);

void h3_adaln_free_basis(H3AdaLnManifoldBasis *basis);
void h3_adaln_free_block(H3AdaLnChebBlock *blk);

#ifdef __cplusplus
}
#endif
