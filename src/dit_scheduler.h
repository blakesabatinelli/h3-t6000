#pragma once

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// MiniMax-H3 Dual Rectified-Flow Scheduler + 3D Morton Packer +
// Nyquist Spectral Pyramid + Modality-Asymmetric Taylor-Hermite Cache
// ============================================================================

typedef struct {
    uint32_t T_lat;          // Video latent frames (e.g. 37 for 124 pixel frames = 5.1s @ 24fps)
    uint32_t H_patch;        // Height / 32 (e.g. 12 for 384p, 17 for 544p, 24 for 768p)
    uint32_t W_patch;        // Width  / 32 (e.g. 20 for 640p, 30 for 960p, 42 for 1344p)
    uint32_t num_video;      // T_lat * H_patch * W_patch
    uint32_t num_audio;      // 2 * ceil(duration * 40 Hz) = e.g. 408 stereo tokens
    uint32_t num_text;       // e.g. 192 tokens
    uint32_t seq_len;        // num_video + num_audio + num_text (padded to multiple of 64!)
    uint32_t pad_tokens;

    // 3D Morton Z-order mapping for video tokens: morton_to_raster[morton_idx] = raster_idx
    uint32_t *morton_to_raster;
    uint32_t *raster_to_morton;
    uint8_t  *token_tags;    // [seq_len] 0=video, 1=text, 2=audio
    float    *rope_cos;      // [seq_len, 96]
    float    *rope_sin;      // [seq_len, 96]

    // Keyframe conditioning rows (fl2va). They sit after the text rows: [video | audio | text | keyframes | pad].
    uint32_t num_keyframes;       // 0, 1 or 2
    uint32_t num_keyframe_rows;   // num_keyframes * H_patch * W_patch
    uint32_t keyframe_row_start;  // num_video + num_audio + num_text
} H3PackedLayout;

// Dual-schedule sigma table (video_shift=12.0 or 6.0, audio_shift=3.0)
typedef struct {
    uint32_t num_steps;
    float    video_shift;
    float    audio_shift;
    float    u_knots[65];    // Canonical u in [1.0 .. 0.0] (supports variational knots!)
    float    sigmas_v[65];   // [num_steps + 1], sigmas_v[0]=1.0, sigmas_v[num_steps]=0.0
    float    sigmas_a[65];   // [num_steps + 1]
} H3DualSchedule;

// Modality-Asymmetric Taylor-Hermite Macro-Residual Cache:
//   Stores 3 macro-stage residuals (blocks 8..19, 20..31, 32..43) in symmetric INT8
//   per-token format (~150 MB at S=9,472). Allows skipping video middle blocks on
//   low-drift steps while ALWAYS running Audio+Text tokens exact!
typedef struct {
    uint32_t seq_len;
    uint32_t num_stages;       // 3 macro-stages: [8..19], [20..31], [32..43]
    uint32_t stage_start[3];   // { 8, 20, 32 }
    uint32_t stage_end[3];     // { 19, 31, 43 }

    int8_t  *res_prev1_q8[3];  // [seq_len, 5376] INT8 residual at step k-1
    float   *res_prev1_sc[3];  // [seq_len] per-token scale at step k-1
    int8_t  *res_prev2_q8[3];  // [seq_len, 5376] INT8 residual at step k-2
    float   *res_prev2_sc[3];  // [seq_len] per-token scale at step k-2
    float    sigma_prev1;
    float    sigma_prev2;
    int      history_len;      // 0, 1, or >=2

    // Block-7 probe snapshot for L1 relative drift gating
    float   *h8_prev;          // [seq_len * 64] strided 64-ch fingerprint (only 2.4 MB!)
} H3TaylorCache;

void  h3_schedule_init(H3DualSchedule *sched, uint32_t num_steps, float video_shift, float audio_shift);
void  h3_schedule_init_var(H3DualSchedule *sched, uint32_t num_steps, float video_shift, float audio_shift,
                           float knot_gamma, float t_start);
// Frontier 1: Exact singularity-free closed-form canonical-u IF-AB2-u curvature multiplier!
float h3_if_ab2_u_coeff(float u_k, float u_next, float u_prev, float shift);

// Build 3D Morton Z-order packed layout + exact 96-dim MM-RoPE tables
// Set `coarse_2x2 = 1` for Nyquist Spectral Pyramid Steps 1-2 (midpoint (t, h+0.5, w+0.5) coords!)
void h3_layout_build(H3PackedLayout *L, uint32_t T_lat, uint32_t H_patch, uint32_t W_patch,
                     uint32_t num_audio, uint32_t num_text, int coarse_2x2);

// Same layout with `num_keyframes` first/last-frame conditioning blocks appended after the text rows.
//   anchor_is_last[i] = 0 anchors block i at the first frame, 1 at the last frame (MiniMax-H3 `fl2va` rotary anchors).
//   keyframe_tag is the AdaLN slot those rows read (3 = the fourth slot, video weights at the keyframe timestep).
// Keyframes are not supported on the coarse pyramid layout; pass num_keyframes = 0 there.
#define H3_MAX_KEYFRAMES 2u
void h3_layout_build_kf(H3PackedLayout *L, uint32_t T_lat, uint32_t H_patch, uint32_t W_patch,
                        uint32_t num_audio, uint32_t num_text, int coarse_2x2,
                        uint32_t num_keyframes, const uint8_t *anchor_is_last, uint8_t keyframe_tag);

// Extended layout builder supporting RIFLEx intrinsic temporal frequency rescaling for long clips (>5.2s / 124f)!
void h3_layout_build_kf_ex(H3PackedLayout *L, uint32_t T_lat, uint32_t H_patch, uint32_t W_patch,
                           uint32_t num_audio, uint32_t num_text, int coarse_2x2,
                           uint32_t num_keyframes, const uint8_t *anchor_is_last, uint8_t keyframe_tag,
                           int riflex);
void h3_layout_free(H3PackedLayout *L);

// Pack keyframe conditioning latents into transformer rows, noised to the keyframe level:
//   x = t_kf * latent + (1 - t_kf) * noise        (MiniMax-H3 holds its anchors at t = 0.999)
//   latents, noise : [num_keyframes, 24, H_patch*2, W_patch*2] float32 (normalized VAE latents)
//   rows_out       : [num_keyframes * H_patch * W_patch, 96] float32, raster (h, w) order per keyframe
void h3_keyframe_pack_rows(const float *latents, const float *noise, float t_kf,
                           uint32_t num_keyframes, uint32_t H_patch, uint32_t W_patch, float *rows_out);

// Nyquist Spectral Pyramid: 2x2 spatial downsample (Step 1) and bilinear x0 lift + flow re-noise (Step 2->3)
void h3_pyramid_downsample_2x2(const float *x_full, float *x_coarse,
                               uint32_t T, uint32_t H, uint32_t W, uint32_t C);
void h3_pyramid_upsample_renoise(const float *x0_coarse, const float *eps_full, float *x_next_full,
                                 uint32_t T, uint32_t H, uint32_t W, uint32_t C, float sigma_next);
void h3_pyramid_upsample_renoise_tapered(const float *x0_coarse, const float *eps_full, float *x_next_full,
                                         uint32_t T, uint32_t H, uint32_t W, uint32_t C,
                                         float sigma_next, float taper);

// Modality-Asymmetric Taylor-Hermite Cache + Active-Set Sparse Token Flow operations
void  h3_taylor_cache_init(H3TaylorCache *tc, uint32_t seq_len);
void  h3_taylor_cache_free(H3TaylorCache *tc);
float h3_taylor_measure_drift(H3TaylorCache *tc, const float *h_after_b7, uint32_t num_video);
void  h3_taylor_record_stage(H3TaylorCache *tc, uint32_t stage_idx,
                             const float *h_in, const float *h_out);
void  h3_taylor_advance_step(H3TaylorCache *tc, float u_cur);
void  h3_taylor_apply_video_extrap(const H3TaylorCache *tc, uint32_t stage_idx,
                                   float u_cur, float *h_io, uint32_t num_video);
void  h3_taylor_apply_video_extrap_ex(const H3TaylorCache *tc, uint32_t stage_idx,
                                      float u_cur, float damping,
                                      const uint8_t *skip_mask,
                                      float *h_io, uint32_t num_video);
// Snapshot 64-ch fingerprint of h_after_b7 on record steps, and rank top-n_active highest-drift
// video tokens (sorted ascending for Morton locality) on reuse steps!
void  h3_taylor_snapshot_b7(H3TaylorCache *tc, const float *h_after_b7, uint32_t num_video);
uint32_t h3_taylor_select_active_tokens(const H3TaylorCache *tc, const float *h_after_b7,
                                        uint32_t num_video, uint32_t n_active,
                                        uint32_t *out_indices, uint8_t *out_active_mask);

#ifdef __cplusplus
}
#endif
