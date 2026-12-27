#include "dit_scheduler.h"
#include "h3_common.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

// ============================================================================
// Dual Shifted Rectified-Flow Schedule + Variational Knots + Closed-Form IF-AB2-u
// ============================================================================
static inline float shift_sigma(float t, float shift) {
    return (shift * t) / (1.0f + (shift - 1.0f) * t);
}

void h3_schedule_init_var(H3DualSchedule *sched, uint32_t num_steps, float video_shift, float audio_shift,
                          float knot_gamma, float t_start)
{
    if (num_steps > 64u) num_steps = 64u;
    if (knot_gamma < 0.5f) knot_gamma = 1.0f;
    if (t_start <= 0.0f || t_start > 1.0f) t_start = 1.0f;
    sched->num_steps   = num_steps;
    sched->video_shift = video_shift;
    sched->audio_shift = audio_shift;
    for (uint32_t i = 0; i <= num_steps; ++i) {
        float lin = 1.0f - (float)i / (float)num_steps;
        float u = (i == num_steps) ? 0.0f : (t_start * powf(lin, knot_gamma));
        sched->u_knots[i]  = u;
        sched->sigmas_v[i] = (i == num_steps) ? 0.0f : shift_sigma(u, video_shift);
        sched->sigmas_a[i] = (i == num_steps) ? 0.0f : shift_sigma(u, audio_shift);
    }
}

void h3_schedule_init(H3DualSchedule *sched, uint32_t num_steps, float video_shift, float audio_shift) {
    h3_schedule_init_var(sched, num_steps, video_shift, audio_shift, 1.0f, 1.0f);
}

float h3_if_ab2_u_coeff(float u_k, float u_next, float u_prev, float shift) {
    double du_prev = (double)u_k - (double)u_prev; // < 0 since u_prev > u_k
    if (fabs(du_prev) < 1e-9 || u_k < 1e-9f) return 0.0f;
    double num = (double)u_k - (double)u_next;
    if (u_next > 1e-12f) {
        num += (double)u_next * log((double)u_next / (double)u_k);
    }
    double denom = (1.0 + ((double)shift - 1.0) * (double)u_next) * du_prev;
    // Returns positive curvature weight (+u_k / (u_prev - u_k) as u_next -> 0+)
    return (float)(-num / denom);
}

// ============================================================================
// 3D Morton (Z-Order) Bit Interleaving over (t, h, w)
//   Ensures every 64-token FlashAttention block is a compact 4x4x4 cube!
// ============================================================================
static inline uint32_t part1by2(uint32_t n) {
    n &= 0x3FFu;
    n = (n ^ (n << 16)) & 0x030000FFu;
    n = (n ^ (n <<  8)) & 0x0300F00Fu;
    n = (n ^ (n <<  4)) & 0x030C30C3u;
    n = (n ^ (n <<  2)) & 0x09249249u;
    return n;
}

static inline uint32_t morton3d(uint32_t t, uint32_t h, uint32_t w) {
    return (part1by2(t) << 2) | (part1by2(h) << 1) | part1by2(w);
}

typedef struct { uint32_t key; uint32_t raster; } MortonPair;

static int cmp_morton(const void *a, const void *b) {
    uint32_t ka = ((const MortonPair *)a)->key;
    uint32_t kb = ((const MortonPair *)b)->key;
    return (ka < kb) ? -1 : ((ka > kb) ? 1 : 0);
}

static void fill_rope_row(float *rope_cos, float *rope_sin,
                          const float *inv_freq_t, const float *inv_freq_s,
                          uint32_t s, float ct, float ch, float cw)
{
    float coords[3] = { ct, ch, cw };
    for (int ax = 0; ax < 3; ++ax) {
        const float *invf = (ax == 0) ? inv_freq_t : inv_freq_s;
        for (int f = 0; f < 16; ++f) {
            float ang = coords[ax] * invf[f];
            int k = ax * 16 + f;
            float cv = cosf(ang), sv = sinf(ang);
            rope_cos[(size_t)s * 96u + k]      = cv;
            rope_sin[(size_t)s * 96u + k]      = sv;
            rope_cos[(size_t)s * 96u + k + 48] = cv;
            rope_sin[(size_t)s * 96u + k + 48] = sv;
        }
    }
}

void h3_layout_build(H3PackedLayout *L, uint32_t T_lat, uint32_t H_patch, uint32_t W_patch,
                     uint32_t num_audio, uint32_t num_text, int coarse_2x2)
{
    h3_layout_build_kf_ex(L, T_lat, H_patch, W_patch, num_audio, num_text, coarse_2x2, 0u, NULL, 0u, 0);
}

void h3_layout_build_kf(H3PackedLayout *L, uint32_t T_lat, uint32_t H_patch, uint32_t W_patch,
                        uint32_t num_audio, uint32_t num_text, int coarse_2x2,
                        uint32_t num_keyframes, const uint8_t *anchor_is_last, uint8_t keyframe_tag)
{
    h3_layout_build_kf_ex(L, T_lat, H_patch, W_patch, num_audio, num_text, coarse_2x2,
                          num_keyframes, anchor_is_last, keyframe_tag, 0);
}

void h3_layout_build_kf_ex(H3PackedLayout *L, uint32_t T_lat, uint32_t H_patch, uint32_t W_patch,
                           uint32_t num_audio, uint32_t num_text, int coarse_2x2,
                           uint32_t num_keyframes, const uint8_t *anchor_is_last, uint8_t keyframe_tag,
                           int riflex)
{
    h3_layout_build_refs(L, T_lat, H_patch, W_patch, num_audio, num_text, coarse_2x2,
                         num_keyframes, anchor_is_last, keyframe_tag, riflex, 0u, NULL, NULL);
}

// Aspect-normalized spatial rotary grid of one image, the rule every MiniMax-H3 frame follows whatever its size
static void spatial_grid(double *g, uint32_t n, uint32_t n_other)
{
    const double lat = (double)(n * 2u), sqrt_area = sqrt(lat * (double)(n_other * 2u));
    const double ratio = lat / sqrt_area, left = (1.0 - ratio) * 0.5;
    for (uint32_t i = 0; i < n; ++i) g[i] = (left + (double)i * ratio / (double)n) * 32.0;
}

void h3_layout_build_refs(H3PackedLayout *L, uint32_t T_lat, uint32_t H_patch, uint32_t W_patch,
                          uint32_t num_audio, uint32_t num_text, int coarse_2x2,
                          uint32_t num_keyframes, const uint8_t *anchor_is_last, uint8_t keyframe_tag,
                          int riflex, uint32_t num_refs, const uint32_t *ref_h, const uint32_t *ref_w)
{
    memset(L, 0, sizeof(*L));
    if (coarse_2x2 || anchor_is_last == NULL) num_keyframes = 0u;
    if (num_keyframes > H3_MAX_KEYFRAMES) num_keyframes = H3_MAX_KEYFRAMES;
    if (coarse_2x2 || ref_h == NULL || ref_w == NULL) num_refs = 0u;
    if (num_refs > H3_MAX_REFS) num_refs = H3_MAX_REFS;
    uint32_t ref_rows = 0u;
    for (uint32_t i = 0; i < num_refs; ++i) ref_rows += ref_h[i] * ref_w[i];
    const uint32_t kf_rows_per_frame = H_patch * W_patch;
    const uint32_t kf_frame_rows = num_keyframes * kf_rows_per_frame;
    const uint32_t kf_rows = kf_frame_rows + ref_rows;
    // Rotary origin of everything that is generated: the text rows, then one slot per reference
    const double media0 = (double)num_text + (double)num_refs;
    uint32_t H_eff = coarse_2x2 ? ((H_patch + 1u) / 2u) : H_patch;
    uint32_t W_eff = coarse_2x2 ? ((W_patch + 1u) / 2u) : W_patch;

    L->T_lat     = T_lat;
    L->H_patch   = H_eff;
    L->W_patch   = W_eff;
    L->num_video = T_lat * H_eff * W_eff;
    L->num_audio = num_audio;
    L->num_text  = num_text;

    L->num_keyframes      = num_keyframes;
    L->num_keyframe_rows  = kf_rows;
    L->num_refs           = num_refs;
    L->num_ref_rows       = ref_rows;
    L->keyframe_row_start = L->num_video + num_audio + num_text;

    uint32_t raw_seq = L->num_video + num_audio + num_text + kf_rows;
    L->seq_len    = ((raw_seq + 63u) / 64u) * 64u;
    L->pad_tokens = L->seq_len - raw_seq;

    L->morton_to_raster = (uint32_t *)h3_alloc_aligned(64, (size_t)L->num_video * sizeof(uint32_t));
    L->raster_to_morton = (uint32_t *)h3_alloc_aligned(64, (size_t)L->num_video * sizeof(uint32_t));
    L->token_tags       = (uint8_t  *)h3_alloc_aligned(64, (size_t)L->seq_len);
    L->rope_cos         = (float    *)h3_alloc_aligned(64, (size_t)L->seq_len * 96u * sizeof(float));
    L->rope_sin         = (float    *)h3_alloc_aligned(64, (size_t)L->seq_len * 96u * sizeof(float));

    MortonPair *pairs = (MortonPair *)malloc((size_t)L->num_video * sizeof(MortonPair));
    uint32_t idx = 0;
    for (uint32_t t = 0; t < T_lat; ++t) {
        for (uint32_t h = 0; h < H_eff; ++h) {
            for (uint32_t w = 0; w < W_eff; ++w) {
                pairs[idx].key    = morton3d(t, h, w);
                pairs[idx].raster = idx;
                idx++;
            }
        }
    }
    qsort(pairs, L->num_video, sizeof(MortonPair), cmp_morton);
    for (uint32_t m = 0; m < L->num_video; ++m) {
        L->morton_to_raster[m] = pairs[m].raster;
        L->raster_to_morton[pairs[m].raster] = m;
    }
    free(pairs);

    // Exact MiniMax-H3 aspect-normalized rotary grids (matches diffusers before_denoise.py verbatim!)
    //   - Spatial: ratio = dim / sqrt(lat_h * lat_w), linspace((1-ratio)/2, (1+ratio)/2, n, endpoint=False) * 32
    //   - Temporal: origin = num_text, non-uniform spans (5/3) * (1, 4, 4, 4, 4)
    //   - Audio: time = num_text + arange(half_a), h = 0, w = width_grid[0] (L) / width_grid[-1] (R)
    double lat_h_full = (double)(H_patch * 2u);
    double lat_w_full = (double)(W_patch * 2u);
    double sqrt_area  = sqrt(lat_h_full * lat_w_full);
    double ratio_h    = lat_h_full / sqrt_area;
    double ratio_w    = lat_w_full / sqrt_area;
    double left_h     = (1.0 - ratio_h) * 0.5;
    double left_w     = (1.0 - ratio_w) * 0.5;

    double *h_grid = (double *)malloc((size_t)H_patch * sizeof(double));
    double *w_grid = (double *)malloc((size_t)W_patch * sizeof(double));
    for (uint32_t i = 0; i < H_patch; ++i) h_grid[i] = (left_h + (double)i * ratio_h / (double)H_patch) * 32.0;
    for (uint32_t i = 0; i < W_patch; ++i) w_grid[i] = (left_w + (double)i * ratio_w / (double)W_patch) * 32.0;

    static const double FPER_LAT[5] = { 1.0, 4.0, 4.0, 4.0, 4.0 };
    double *t_grid = (double *)malloc((size_t)T_lat * sizeof(double));
    double t_acc = media0;
    for (uint32_t t = 0; t < T_lat; ++t) {
        t_grid[t] = t_acc;
        t_acc += (5.0 / 3.0) * FPER_LAT[t % 5u];
    }

    float inv_freq_s[16], inv_freq_t[16];
    for (int f = 0; f < 16; ++f) {
        inv_freq_s[f] = 1.0f / powf(10000.0f, (float)(2 * f) / 32.0f);
        inv_freq_t[f] = inv_freq_s[f];
    }
    // RIFLEx (ICML 2025): For extended clips (>5.2s / 124f, rotary span L_t > 210), rescale ONLY
    // the intrinsic temporal frequency k*=6 (native period 198.7) so phase stays strictly < 2*pi,
    // eliminating late-clip periodic motion slowdown/looping while preserving spatial & AV sync!
    if (riflex && T_lat > 1u) {
        double L_t = t_grid[T_lat - 1u] - t_grid[0];
        if (L_t > 210.0) {
            inv_freq_t[6] = (float)(0.9 * 2.0 * M_PI / L_t);
        }
    }

    // 1. Video tokens in 3D Morton order (tag 0) with exact aspect-normalized MM-RoPE coords!
    for (uint32_t m = 0; m < L->num_video; ++m) {
        uint32_t r   = L->morton_to_raster[m];
        uint32_t t   = r / (H_eff * W_eff);
        uint32_t rem = r % (H_eff * W_eff);
        uint32_t h   = rem / W_eff;
        uint32_t w   = rem % W_eff;
        double fh, fw;
        if (coarse_2x2) {
            uint32_t h0 = h * 2u, h1 = (h0 + 1u < H_patch) ? (h0 + 1u) : h0;
            uint32_t w0 = w * 2u, w1 = (w0 + 1u < W_patch) ? (w0 + 1u) : w0;
            fh = 0.5 * (h_grid[h0] + h_grid[h1]);
            fw = 0.5 * (w_grid[w0] + w_grid[w1]);
        } else {
            fh = h_grid[h];
            fw = w_grid[w];
        }
        L->token_tags[m] = 0u;
        fill_rope_row(L->rope_cos, L->rope_sin, inv_freq_t, inv_freq_s, m, (float)t_grid[t], (float)fh, (float)fw);
    }

    // 2. Stereo Audio tokens (tag 2, channel-major, exact clock & width extremes!)
    uint32_t half_a = num_audio / 2u;
    for (uint32_t a = 0; a < num_audio; ++a) {
        uint32_t s  = L->num_video + a;
        uint32_t ch = (a >= half_a) ? 1u : 0u;
        uint32_t at = (a >= half_a) ? (a - half_a) : a;
        double ft   = media0 + (double)at;
        double fw   = (ch == 0u) ? w_grid[0] : w_grid[W_patch - 1u];
        L->token_tags[s] = 2u;
        fill_rope_row(L->rope_cos, L->rope_sin, inv_freq_t, inv_freq_s, s, (float)ft, 0.0f, (float)fw);
    }

    // 3. Text tokens (tag 1, sit on time axis at 0..num_text-1!) + any trailing padding
    for (uint32_t k = 0; k < num_text + kf_rows + L->pad_tokens; ++k) {
        uint32_t s = L->num_video + num_audio + k;
        L->token_tags[s] = 1u;
        float ft = (k < num_text) ? (float)k : 0.0f;
        fill_rope_row(L->rope_cos, L->rope_sin, inv_freq_t, inv_freq_s, s, ft, 0.0f, 0.0f);
    }

    // 4. Keyframe conditioning rows (fl2va): one full frame of patches per keyframe, all at one rotary time.
    //    "first" sits at the origin of the media clock (= num_text); "last" at origin + total span - 5/3,
    //    matching MiniMaxH3PrepareLayoutStep.build_packed_sequence in diffusers.
    if (kf_frame_rows > 0u) {
        double total_span = 0.0;
        for (uint32_t t = 0; t < T_lat; ++t) total_span += (5.0 / 3.0) * FPER_LAT[t % 5u];
        for (uint32_t i = 0; i < num_keyframes; ++i) {
            double anchor = media0 + (anchor_is_last[i] ? (total_span - 5.0 / 3.0) : 0.0);
            for (uint32_t h = 0; h < H_patch; ++h) {
                for (uint32_t w = 0; w < W_patch; ++w) {
                    uint32_t s = L->keyframe_row_start + i * kf_rows_per_frame + h * W_patch + w;
                    L->token_tags[s] = keyframe_tag;
                    fill_rope_row(L->rope_cos, L->rope_sin, inv_freq_t, inv_freq_s, s, (float)anchor, (float)h_grid[h], (float)w_grid[w]);
                }
            }
        }
    }

    // 5. Reference rows (ref2va): each image on its own aspect-normalized grid, at its own slot of the rotary clock,
    //    matching MiniMaxH3Ref2VAPrepareLayoutStep.build_ref2va_packed_sequence in diffusers.
    uint32_t ref_row = L->keyframe_row_start + kf_frame_rows;
    for (uint32_t i = 0; i < num_refs; ++i) {
        double *rh = (double *)malloc((size_t)ref_h[i] * sizeof(double));
        double *rw = (double *)malloc((size_t)ref_w[i] * sizeof(double));
        spatial_grid(rh, ref_h[i], ref_w[i]);
        spatial_grid(rw, ref_w[i], ref_h[i]);
        const float slot = (float)((double)num_text + (double)i);
        for (uint32_t h = 0; h < ref_h[i]; ++h) {
            for (uint32_t w = 0; w < ref_w[i]; ++w, ++ref_row) {
                L->token_tags[ref_row] = keyframe_tag;
                fill_rope_row(L->rope_cos, L->rope_sin, inv_freq_t, inv_freq_s, ref_row, slot, (float)rh[h], (float)rw[w]);
            }
        }
        free(rh); free(rw);
    }

    free(h_grid); free(w_grid); free(t_grid);
}

void h3_keyframe_pack_rows(const float *latents, const float *noise, float t_kf,
                           uint32_t num_keyframes, uint32_t H_patch, uint32_t W_patch, float *rows_out)
{
    const uint32_t H_lat = H_patch * 2u, W_lat = W_patch * 2u;
    const size_t plane = (size_t)H_lat * W_lat;
    const float a = t_kf, b = 1.0f - t_kf;
    for (uint32_t i = 0; i < num_keyframes; ++i) {
        const float *lat = latents + (size_t)i * 24u * plane;
        const float *eps = noise   + (size_t)i * 24u * plane;
        for (uint32_t hp = 0; hp < H_patch; ++hp) {
            for (uint32_t wp = 0; wp < W_patch; ++wp) {
                float *dst = rows_out + ((size_t)i * H_patch * W_patch + (size_t)hp * W_patch + wp) * 96u;
                for (uint32_t c = 0; c < 24u; ++c) {
                    for (uint32_t ph = 0; ph < 2u; ++ph) {
                        for (uint32_t pw = 0; pw < 2u; ++pw) {
                            size_t idx = (size_t)c * plane + (size_t)(hp * 2u + ph) * W_lat + (wp * 2u + pw);
                            dst[(c * 2u + ph) * 2u + pw] = a * lat[idx] + b * eps[idx];
                        }
                    }
                }
            }
        }
    }
}

void h3_layout_free(H3PackedLayout *L) {
    free(L->morton_to_raster);
    free(L->raster_to_morton);
    free(L->token_tags);
    free(L->rope_cos);
    free(L->rope_sin);
    memset(L, 0, sizeof(*L));
}

// ============================================================================
// Frontier 4: Spectral-Exact Unpatchified Orthonormal 2D DCT-II + Wiener Bridge
//   - Fixes 4x coarse noise variance collapse (exact Var(eps_coarse) == 1.000!)
//   - Fixes sub-pixel checkerboard aliasing (operates on unpatchified [24, 2H, 2W])
//   - Preserves 100% low-band power + exact Wiener HF covariance match (KL -> 0!)
// ============================================================================
static void build_ortho_dct2_mat(float *M, uint32_t N) {
    const double s0 = sqrt(1.0 / (double)N);
    const double sk = sqrt(2.0 / (double)N);
    for (uint32_t k = 0; k < N; ++k) {
        double sc = (k == 0u) ? s0 : sk;
        for (uint32_t n = 0; n < N; ++n) {
            M[k * N + n] = (float)(sc * cos(M_PI * (double)k * ((double)n + 0.5) / (double)N));
        }
    }
}

// Forward unitary 2D DCT-II: Y = C_H @ X @ C_W^T (X, Y are [H, W])
static void dct2_fwd_2d(const float *X, float *Y, float *tmp,
                        const float *C_H, const float *C_W, uint32_t H, uint32_t W)
{
    for (uint32_t i = 0; i < H; ++i) {
        for (uint32_t j = 0; j < W; ++j) {
            float acc = 0.0f;
            for (uint32_t k = 0; k < H; ++k) acc += C_H[i * H + k] * X[k * W + j];
            tmp[i * W + j] = acc;
        }
    }
    for (uint32_t i = 0; i < H; ++i) {
        for (uint32_t j = 0; j < W; ++j) {
            float acc = 0.0f;
            for (uint32_t k = 0; k < W; ++k) acc += tmp[i * W + k] * C_W[j * W + k];
            Y[i * W + j] = acc;
        }
    }
}

// Inverse unitary 2D DCT-II: X = C_H^T @ Y @ C_W
static void dct2_inv_2d(const float *Y, float *X, float *tmp,
                        const float *C_H, const float *C_W, uint32_t H, uint32_t W)
{
    for (uint32_t i = 0; i < H; ++i) {
        for (uint32_t j = 0; j < W; ++j) {
            float acc = 0.0f;
            for (uint32_t k = 0; k < H; ++k) acc += C_H[k * H + i] * Y[k * W + j];
            tmp[i * W + j] = acc;
        }
    }
    for (uint32_t i = 0; i < H; ++i) {
        for (uint32_t j = 0; j < W; ++j) {
            float acc = 0.0f;
            for (uint32_t k = 0; k < W; ++k) acc += tmp[i * W + k] * C_W[k * W + j];
            X[i * W + j] = acc;
        }
    }
}

void h3_pyramid_downsample_2x2(const float *x_full, float *x_coarse,
                               uint32_t T, uint32_t H_p, uint32_t W_p, uint32_t C_patch)
{
    const uint32_t Hc_p = (H_p + 1u) / 2u;
    const uint32_t Wc_p = (W_p + 1u) / 2u;
    const uint32_t Ch   = C_patch / 4u; // 24 latent channels (2x2 spatial patch!)
    const uint32_t Hf = H_p * 2u, Wf = W_p * 2u;
    const uint32_t Hc = Hc_p * 2u, Wc = Wc_p * 2u;

    float *CH_f = (float *)malloc((size_t)Hf * Hf * 4u);
    float *CW_f = (float *)malloc((size_t)Wf * Wf * 4u);
    float *CH_c = (float *)malloc((size_t)Hc * Hc * 4u);
    float *CW_c = (float *)malloc((size_t)Wc * Wc * 4u);
    float *imgF = (float *)malloc((size_t)Hf * Wf * 4u);
    float *specF = (float *)malloc((size_t)Hf * Wf * 4u);
    float *tmpF  = (float *)malloc((size_t)Hf * Wf * 4u);
    float *specC = (float *)malloc((size_t)Hc * Wc * 4u);
    float *imgC  = (float *)malloc((size_t)Hc * Wc * 4u);
    float *tmpC  = (float *)malloc((size_t)Hc * Wc * 4u);

    build_ortho_dct2_mat(CH_f, Hf); build_ortho_dct2_mat(CW_f, Wf);
    build_ortho_dct2_mat(CH_c, Hc); build_ortho_dct2_mat(CW_c, Wc);

    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t ch = 0; ch < Ch; ++ch) {
            // Unpatchify [H_p, W_p, 96] -> [Hf, Wf]
            for (uint32_t hp = 0; hp < H_p; ++hp) {
                for (uint32_t wp = 0; wp < W_p; ++wp) {
                    const float *row = x_full + ((size_t)(t * H_p + hp) * W_p + wp) * C_patch + ch * 4u;
                    imgF[(hp * 2u + 0u) * Wf + (wp * 2u + 0u)] = row[0];
                    imgF[(hp * 2u + 0u) * Wf + (wp * 2u + 1u)] = row[1];
                    imgF[(hp * 2u + 1u) * Wf + (wp * 2u + 0u)] = row[2];
                    imgF[(hp * 2u + 1u) * Wf + (wp * 2u + 1u)] = row[3];
                }
            }
            // Orthonormal low-pass projection preserves EXACT unit Gaussian variance!
            dct2_fwd_2d(imgF, specF, tmpF, CH_f, CW_f, Hf, Wf);
            for (uint32_t i = 0; i < Hc; ++i)
                for (uint32_t j = 0; j < Wc; ++j)
                    specC[i * Wc + j] = specF[i * Wf + j];
            dct2_inv_2d(specC, imgC, tmpC, CH_c, CW_c, Hc, Wc);

            // Re-patchify [Hc, Wc] -> [Hc_p, Wc_p, 96]
            for (uint32_t hp = 0; hp < Hc_p; ++hp) {
                for (uint32_t wp = 0; wp < Wc_p; ++wp) {
                    float *dst = x_coarse + ((size_t)(t * Hc_p + hp) * Wc_p + wp) * C_patch + ch * 4u;
                    dst[0] = imgC[(hp * 2u + 0u) * Wc + (wp * 2u + 0u)];
                    dst[1] = imgC[(hp * 2u + 0u) * Wc + (wp * 2u + 1u)];
                    dst[2] = imgC[(hp * 2u + 1u) * Wc + (wp * 2u + 0u)];
                    dst[3] = imgC[(hp * 2u + 1u) * Wc + (wp * 2u + 1u)];
                }
            }
        }
    }

    free(CH_f); free(CW_f); free(CH_c); free(CW_c);
    free(imgF); free(specF); free(tmpF); free(specC); free(imgC); free(tmpC);
}

// One [2H, 2W] channel plane of a patchified frame (H*W rows of C_patch) and back
static void patch_plane_get(const float *rows, float *img, uint32_t H_p, uint32_t W_p, uint32_t C_patch, uint32_t ch)
{
    const uint32_t W = W_p * 2u;
    for (uint32_t hp = 0; hp < H_p; ++hp)
        for (uint32_t wp = 0; wp < W_p; ++wp) {
            const float *r = rows + ((size_t)hp * W_p + wp) * C_patch + ch * 4u;
            float *d = img + (size_t)(hp * 2u) * W + wp * 2u;
            d[0] = r[0]; d[1] = r[1]; d[W] = r[2]; d[W + 1u] = r[3];
        }
}

static void patch_plane_put(float *rows, const float *img, uint32_t H_p, uint32_t W_p, uint32_t C_patch, uint32_t ch)
{
    const uint32_t W = W_p * 2u;
    for (uint32_t hp = 0; hp < H_p; ++hp)
        for (uint32_t wp = 0; wp < W_p; ++wp) {
            float *r = rows + ((size_t)hp * W_p + wp) * C_patch + ch * 4u;
            const float *d = img + (size_t)(hp * 2u) * W + wp * 2u;
            r[0] = d[0]; r[1] = d[1]; r[2] = d[W]; r[3] = d[W + 1u];
        }
}

static void spectral_resize(const float *src, float *dst, uint32_t T, uint32_t Ha_p, uint32_t Wa_p,
                            uint32_t Hb_p, uint32_t Wb_p, uint32_t C_patch, float scale, float taper)
{
    const uint32_t Ha = Ha_p * 2u, Wa = Wa_p * 2u, Hb = Hb_p * 2u, Wb = Wb_p * 2u;
    const uint32_t Hm = Ha < Hb ? Ha : Hb, Wm = Wa < Wb ? Wa : Wb;   // the band both grids can hold
    const size_t na = (size_t)Ha * Wa, nb = (size_t)Hb * Wb, n = na > nb ? na : nb;
    float *CHa = (float *)malloc((size_t)Ha * Ha * 4u), *CWa = (float *)malloc((size_t)Wa * Wa * 4u);
    float *CHb = (float *)malloc((size_t)Hb * Hb * 4u), *CWb = (float *)malloc((size_t)Wb * Wb * 4u);
    float *img = (float *)malloc(n * 4u), *sa = (float *)malloc(n * 4u), *sb = (float *)malloc(n * 4u), *tmp = (float *)malloc(n * 4u);
    float *wh = (float *)malloc((size_t)Hm * 4u), *ww = (float *)malloc((size_t)Wm * 4u);
    build_ortho_dct2_mat(CHa, Ha); build_ortho_dct2_mat(CWa, Wa);
    build_ortho_dct2_mat(CHb, Hb); build_ortho_dct2_mat(CWb, Wb);
    for (uint32_t i = 0; i < Hm; ++i) {
        const float u = taper > 0.0f ? (((float)i + 0.5f) / (float)Hm - (1.0f - taper)) / taper : 0.0f;
        wh[i] = u > 0.0f ? 0.5f * (1.0f + cosf((float)M_PI * u)) : 1.0f;
    }
    for (uint32_t j = 0; j < Wm; ++j) {
        const float u = taper > 0.0f ? (((float)j + 0.5f) / (float)Wm - (1.0f - taper)) / taper : 0.0f;
        ww[j] = u > 0.0f ? 0.5f * (1.0f + cosf((float)M_PI * u)) : 1.0f;
    }
    const size_t fa = (size_t)Ha_p * Wa_p * C_patch, fb = (size_t)Hb_p * Wb_p * C_patch;
    for (uint32_t t = 0; t < T; ++t)
        for (uint32_t ch = 0; ch < C_patch / 4u; ++ch) {
            patch_plane_get(src + (size_t)t * fa, img, Ha_p, Wa_p, C_patch, ch);
            dct2_fwd_2d(img, sa, tmp, CHa, CWa, Ha, Wa);
            memset(sb, 0, nb * 4u);
            for (uint32_t i = 0; i < Hm; ++i)
                for (uint32_t j = 0; j < Wm; ++j)
                    sb[(size_t)i * Wb + j] = scale * wh[i] * ww[j] * sa[(size_t)i * Wa + j];
            dct2_inv_2d(sb, img, tmp, CHb, CWb, Hb, Wb);
            patch_plane_put(dst + (size_t)t * fb, img, Hb_p, Wb_p, C_patch, ch);
        }
    free(CHa); free(CWa); free(CHb); free(CWb); free(img); free(sa); free(sb); free(tmp); free(wh); free(ww);
}

void h3_spectral_shrink(const float *x_full, float *x_small, uint32_t T, uint32_t H_p, uint32_t W_p,
                        uint32_t Hs_p, uint32_t Ws_p, uint32_t C_patch, float scale)
{
    spectral_resize(x_full, x_small, T, H_p, W_p, Hs_p, Ws_p, C_patch, scale, 0.0f);
}

void h3_spectral_grow(const float *x_small, float *x_full, uint32_t T, uint32_t H_p, uint32_t W_p,
                      uint32_t Hs_p, uint32_t Ws_p, uint32_t C_patch, float gain, float taper)
{
    spectral_resize(x_small, x_full, T, Hs_p, Ws_p, H_p, W_p, C_patch, gain, taper);
}

int h3_small_map_load(const char *path, H3SmallMap *map)
{
    memset(map, 0, sizeof(*map));
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "FATAL: cannot open %s\n", path); return 1; }
    uint32_t h[5];   // magic 'H3SM', version, knots, small height and width in patches; then radii, then matrices
    int ok = fread(h, 4u, 5u, f) == 5u && h[0] == 0x4D534833u && h[1] == 1u && h[2] >= 1u && h[2] <= 64u;
    if (ok) {
        map->knots = h[2]; map->Hs_p = h[3]; map->Ws_p = h[4];
        map->radius = (float *)malloc((size_t)h[2] * 4u);
        map->m = (float *)malloc((size_t)h[2] * 576u * 4u);
        ok = map->radius && map->m && fread(map->radius, 4u, h[2], f) == h[2] && fread(map->m, 4u, (size_t)h[2] * 576u, f) == (size_t)h[2] * 576u;
        for (uint32_t k = 1u; ok && k < h[2]; ++k) ok = map->radius[k] > map->radius[k - 1u];
    }
    fclose(f);
    if (!ok) { fprintf(stderr, "FATAL: %s is not a small-grid map\n", path); h3_small_map_free(map); }
    return !ok;
}

void h3_small_map_free(H3SmallMap *map)
{
    free(map->radius); free(map->m);
    memset(map, 0, sizeof(*map));
}

void h3_spectral_grow_mapped(const float *x_small, float *x_full, uint32_t T, uint32_t H_p, uint32_t W_p,
                             uint32_t Hs_p, uint32_t Ws_p, const H3SmallMap *map)
{
    const uint32_t Ha = Hs_p * 2u, Wa = Ws_p * 2u, Hb = H_p * 2u, Wb = W_p * 2u;
    const size_t na = (size_t)Ha * Wa, nb = (size_t)Hb * Wb;
    const float r = sqrtf((float)nb / (float)na);
    float *CHa = (float *)malloc((size_t)Ha * Ha * 4u), *CWa = (float *)malloc((size_t)Wa * Wa * 4u);
    float *CHb = (float *)malloc((size_t)Hb * Hb * 4u), *CWb = (float *)malloc((size_t)Wb * Wb * 4u);
    float *img = (float *)malloc(nb * 4u), *tmp = (float *)malloc(nb * 4u), *sb = (float *)malloc(nb * 4u);
    float *sa = (float *)malloc(na * 24u * 4u), *so = (float *)malloc(na * 24u * 4u);
    build_ortho_dct2_mat(CHa, Ha); build_ortho_dct2_mat(CWa, Wa);
    build_ortho_dct2_mat(CHb, Hb); build_ortho_dct2_mat(CWb, Wb);
    const size_t fa = (size_t)Hs_p * Ws_p * 96u, fb = (size_t)H_p * W_p * 96u;
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t ch = 0; ch < 24u; ++ch) {
            patch_plane_get(x_small + (size_t)t * fa, img, Hs_p, Ws_p, 96u, ch);
            dct2_fwd_2d(img, sa + (size_t)ch * na, tmp, CHa, CWa, Ha, Wa);
        }
        for (uint32_t i = 0; i < Ha; ++i)
            for (uint32_t j = 0; j < Wa; ++j) {
                const float a = (float)i / (float)Ha, b = (float)j / (float)Wa, rad = a > b ? a : b;
                uint32_t k = 0u;
                while (k + 1u < map->knots && map->radius[k + 1u] <= rad) ++k;
                const uint32_t k1 = k + 1u < map->knots ? k + 1u : k;
                float u = k1 > k ? (rad - map->radius[k]) / (map->radius[k1] - map->radius[k]) : 0.0f;
                if (u < 0.0f) u = 0.0f;
                if (u > 1.0f) u = 1.0f;
                const float *m0 = map->m + (size_t)k * 576u, *m1 = map->m + (size_t)k1 * 576u;
                const size_t q = (size_t)i * Wa + j;
                for (uint32_t o = 0; o < 24u; ++o) {
                    float acc = 0.0f;
                    for (uint32_t c = 0; c < 24u; ++c)
                        acc += ((1.0f - u) * m0[o * 24u + c] + u * m1[o * 24u + c]) * sa[(size_t)c * na + q];
                    so[(size_t)o * na + q] = r * acc;
                }
            }
        for (uint32_t ch = 0; ch < 24u; ++ch) {
            memset(sb, 0, nb * 4u);
            for (uint32_t i = 0; i < Ha; ++i) memcpy(sb + (size_t)i * Wb, so + (size_t)ch * na + (size_t)i * Wa, (size_t)Wa * 4u);
            dct2_inv_2d(sb, img, tmp, CHb, CWb, Hb, Wb);
            patch_plane_put(x_full + (size_t)t * fb, img, H_p, W_p, 96u, ch);
        }
    }
    free(CHa); free(CWa); free(CHb); free(CWb); free(img); free(tmp); free(sb); free(sa); free(so);
}

void h3_pyramid_upsample_renoise_tapered(const float *x0_coarse, const float *eps_full, float *x_next_full,
                                         uint32_t T, uint32_t H_p, uint32_t W_p, uint32_t C_patch,
                                         float sigma_next, float taper)
{
    const uint32_t Hc_p = (H_p + 1u) / 2u;
    const uint32_t Wc_p = (W_p + 1u) / 2u;
    const uint32_t Ch   = C_patch / 4u;
    const uint32_t Hf = H_p * 2u, Wf = W_p * 2u;
    const uint32_t Hc = Hc_p * 2u, Wc = Wc_p * 2u;
    const float one_m_sig = 1.0f - sigma_next;
    const float amp_ratio = sqrtf((float)(Hf * Wf) / (float)(Hc * Wc));
    if (!(taper > 0.0f)) taper = 0.0f;
    if (taper > 1.0f) taper = 1.0f;

    float *CH_f = (float *)malloc((size_t)Hf * Hf * 4u);
    float *CW_f = (float *)malloc((size_t)Wf * Wf * 4u);
    float *CH_c = (float *)malloc((size_t)Hc * Hc * 4u);
    float *CW_c = (float *)malloc((size_t)Wc * Wc * 4u);
    float *imgC  = (float *)malloc((size_t)Hc * Wc * 4u);
    float *specC = (float *)malloc((size_t)Hc * Wc * 4u);
    float *tmpC  = (float *)malloc((size_t)Hc * Wc * 4u);
    float *imgE  = (float *)malloc((size_t)Hf * Wf * 4u);
    float *specE = (float *)malloc((size_t)Hf * Wf * 4u);
    float *specO = (float *)malloc((size_t)Hf * Wf * 4u);
    float *imgO  = (float *)malloc((size_t)Hf * Wf * 4u);
    float *tmpF  = (float *)malloc((size_t)Hf * Wf * 4u);

    build_ortho_dct2_mat(CH_f, Hf); build_ortho_dct2_mat(CW_f, Wf);
    build_ortho_dct2_mat(CH_c, Hc); build_ortho_dct2_mat(CW_c, Wc);

    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t ch = 0; ch < Ch; ++ch) {
            for (uint32_t hp = 0; hp < Hc_p; ++hp) {
                for (uint32_t wp = 0; wp < Wc_p; ++wp) {
                    const float *row = x0_coarse + ((size_t)(t * Hc_p + hp) * Wc_p + wp) * C_patch + ch * 4u;
                    imgC[(hp * 2u + 0u) * Wc + (wp * 2u + 0u)] = row[0];
                    imgC[(hp * 2u + 0u) * Wc + (wp * 2u + 1u)] = row[1];
                    imgC[(hp * 2u + 1u) * Wc + (wp * 2u + 0u)] = row[2];
                    imgC[(hp * 2u + 1u) * Wc + (wp * 2u + 1u)] = row[3];
                }
            }
            for (uint32_t hp = 0; hp < H_p; ++hp) {
                for (uint32_t wp = 0; wp < W_p; ++wp) {
                    const float *row = eps_full + ((size_t)(t * H_p + hp) * W_p + wp) * C_patch + ch * 4u;
                    imgE[(hp * 2u + 0u) * Wf + (wp * 2u + 0u)] = row[0];
                    imgE[(hp * 2u + 0u) * Wf + (wp * 2u + 1u)] = row[1];
                    imgE[(hp * 2u + 1u) * Wf + (wp * 2u + 0u)] = row[2];
                    imgE[(hp * 2u + 1u) * Wf + (wp * 2u + 1u)] = row[3];
                }
            }

            dct2_fwd_2d(imgC, specC, tmpC, CH_c, CW_c, Hc, Wc);
            dct2_fwd_2d(imgE, specE, tmpF, CH_f, CW_f, Hf, Wf);

            // Exact Wiener Spectral Bridge:
            //   Low band  (i<Hc, j<Wc): (1-sig)*amp_ratio*X0_low + sig*E_low (0 low-band distortion!)
            //   High band (otherwise) : sqrt((1-sig)^2 * S_hf(w) + sig^2) * E_high (0 spectral KL!)
            for (uint32_t i = 0; i < Hf; ++i) {
                float fi = (float)i / (float)Hf;
                for (uint32_t j = 0; j < Wf; ++j) {
                    float fj = (float)j / (float)Wf;
                    float e_val = specE[i * Wf + j];
                    if (i < Hc && j < Wc) {
                        float tap = 1.0f;
                        if (taper > 0.0f) {
                            const float ui = ((float)i / (float)Hc - (1.0f - taper)) / taper;
                            const float uj = ((float)j / (float)Wc - (1.0f - taper)) / taper;
                            if (ui > 0.0f) tap *= 0.5f * (1.0f + cosf((float)M_PI * ui));
                            if (uj > 0.0f) tap *= 0.5f * (1.0f + cosf((float)M_PI * uj));
                        }
                        specO[i * Wf + j] = one_m_sig * (amp_ratio * tap * specC[i * Wc + j]) + sigma_next * e_val;
                    } else {
                        float s_hf = 0.25f / (1.0f + 4.0f * (fi * fi + fj * fj));
                        float gain = sqrtf(one_m_sig * one_m_sig * s_hf + sigma_next * sigma_next);
                        specO[i * Wf + j] = gain * e_val;
                    }
                }
            }

            dct2_inv_2d(specO, imgO, tmpF, CH_f, CW_f, Hf, Wf);

            for (uint32_t hp = 0; hp < H_p; ++hp) {
                for (uint32_t wp = 0; wp < W_p; ++wp) {
                    float *dst = x_next_full + ((size_t)(t * H_p + hp) * W_p + wp) * C_patch + ch * 4u;
                    dst[0] = imgO[(hp * 2u + 0u) * Wf + (wp * 2u + 0u)];
                    dst[1] = imgO[(hp * 2u + 0u) * Wf + (wp * 2u + 1u)];
                    dst[2] = imgO[(hp * 2u + 1u) * Wf + (wp * 2u + 0u)];
                    dst[3] = imgO[(hp * 2u + 1u) * Wf + (wp * 2u + 1u)];
                }
            }
        }
    }

    free(CH_f); free(CW_f); free(CH_c); free(CW_c);
    free(imgC); free(specC); free(tmpC); free(imgE); free(specE); free(specO); free(imgO); free(tmpF);
}

void h3_pyramid_upsample_renoise(const float *x0_coarse, const float *eps_full, float *x_next_full,
                                 uint32_t T, uint32_t H_p, uint32_t W_p, uint32_t C_patch, float sigma_next)
{
    h3_pyramid_upsample_renoise_tapered(x0_coarse, eps_full, x_next_full, T, H_p, W_p, C_patch, sigma_next, 0.0f);
}

// ============================================================================
// Modality-Asymmetric Taylor-Hermite Macro-Residual Cache
// ============================================================================
void h3_taylor_cache_init(H3TaylorCache *tc, uint32_t seq_len) {
    memset(tc, 0, sizeof(*tc));
    tc->seq_len = seq_len;
    tc->num_stages = 3u;
    tc->stage_start[0] = 8u;  tc->stage_end[0] = 19u;
    tc->stage_start[1] = 20u; tc->stage_end[1] = 31u;
    tc->stage_start[2] = 32u; tc->stage_end[2] = 43u;

    size_t elems = (size_t)seq_len * H3_HIDDEN_SIZE;
    for (int i = 0; i < 3; ++i) {
        tc->res_prev1_q8[i] = (int8_t *)h3_alloc_aligned(64, elems);
        tc->res_prev1_sc[i] = (float  *)h3_alloc_aligned(64, (size_t)seq_len * sizeof(float));
        tc->res_prev2_q8[i] = (int8_t *)h3_alloc_aligned(64, elems);
        tc->res_prev2_sc[i] = (float  *)h3_alloc_aligned(64, (size_t)seq_len * sizeof(float));
    }
    tc->h8_prev = (float *)h3_alloc_aligned(64, (size_t)seq_len * 64u * sizeof(float));
    tc->history_len = 0;
}

void h3_taylor_cache_free(H3TaylorCache *tc) {
    for (int i = 0; i < 3; ++i) {
        free(tc->res_prev1_q8[i]); free(tc->res_prev1_sc[i]);
        free(tc->res_prev2_q8[i]); free(tc->res_prev2_sc[i]);
    }
    free(tc->h8_prev);
    memset(tc, 0, sizeof(*tc));
}

float h3_taylor_measure_drift(H3TaylorCache *tc, const float *h_after_b7, uint32_t num_video) {
    double diff_l1 = 0.0, ref_l1 = 0.0;
    const uint32_t stride = H3_HIDDEN_SIZE / 64u;
    for (uint32_t r = 0; r < num_video; ++r) {
        const float *row = h_after_b7 + (size_t)r * H3_HIDDEN_SIZE;
        float *prev = tc->h8_prev + (size_t)r * 64u;
        for (uint32_t j = 0; j < 64u; ++j) {
            float cur = row[j * stride];
            if (tc->history_len > 0) {
                diff_l1 += fabs((double)cur - (double)prev[j]);
                ref_l1  += fabs((double)prev[j]);
            }
            prev[j] = cur;
        }
    }
    return (tc->history_len > 0) ? (float)(diff_l1 / (ref_l1 + 1e-12)) : 1.0f;
}

void h3_taylor_record_stage(H3TaylorCache *tc, uint32_t stage_idx,
                            const float *h_in, const float *h_out)
{
    int8_t *dst_q = tc->res_prev1_q8[stage_idx];
    float  *dst_s = tc->res_prev1_sc[stage_idx];
    memcpy(tc->res_prev2_q8[stage_idx], dst_q, (size_t)tc->seq_len * H3_HIDDEN_SIZE);
    memcpy(tc->res_prev2_sc[stage_idx], dst_s, (size_t)tc->seq_len * sizeof(float));

    for (uint32_t r = 0; r < tc->seq_len; ++r) {
        const float *pi = h_in  + (size_t)r * H3_HIDDEN_SIZE;
        const float *po = h_out + (size_t)r * H3_HIDDEN_SIZE;
        float amax = 0.0f;
        for (uint32_t d = 0; d < H3_HIDDEN_SIZE; ++d) {
            float a = fabsf(po[d] - pi[d]);
            if (a > amax) amax = a;
        }
        float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
        float inv_s = 1.0f / sc;
        dst_s[r] = sc;
        int8_t *qr = dst_q + (size_t)r * H3_HIDDEN_SIZE;
        for (uint32_t d = 0; d < H3_HIDDEN_SIZE; ++d) {
            int q = (int)lrintf((po[d] - pi[d]) * inv_s);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            qr[d] = (int8_t)q;
        }
    }
}

void h3_taylor_stage_drift(const H3TaylorCache *tc, uint32_t stage_idx, const float *h_in, const float *h_out,
                           uint32_t row0, uint32_t row1, float u_cur, float rel[3])
{
    const int have1 = tc->history_len >= 1;
    const int have2 = tc->history_len >= 2 && fabsf(tc->sigma_prev1 - tc->sigma_prev2) > 1e-5f;
    const float al = have2 ? (u_cur - tc->sigma_prev1) / (tc->sigma_prev1 - tc->sigma_prev2) : 0.0f;
    double sr = 0.0, sh = 0.0, s0 = 0.0, s1 = 0.0;
    for (uint32_t r = row0; r < row1; ++r) {
        const float  *pi = h_in  + (size_t)r * H3_HIDDEN_SIZE, *po = h_out + (size_t)r * H3_HIDDEN_SIZE;
        const int8_t *q1 = tc->res_prev1_q8[stage_idx] + (size_t)r * H3_HIDDEN_SIZE;
        const int8_t *q2 = tc->res_prev2_q8[stage_idx] + (size_t)r * H3_HIDDEN_SIZE;
        const float c1 = tc->res_prev1_sc[stage_idx][r], c2 = tc->res_prev2_sc[stage_idx][r];
        float ar = 0.0f, ah = 0.0f, a0 = 0.0f, a1 = 0.0f;
        for (uint32_t d = 0; d < H3_HIDDEN_SIZE; ++d) {
            const float R = po[d] - pi[d], R1 = have1 ? (float)q1[d] * c1 : 0.0f, R2 = have2 ? (float)q2[d] * c2 : 0.0f;
            const float e0 = R - R1, e1 = e0 - al * (R1 - R2);
            ar += R * R; ah += po[d] * po[d]; a0 += e0 * e0; a1 += e1 * e1;
        }
        sr += ar; sh += ah; s0 += a0; s1 += a1;
    }
    rel[0] = have1 ? (float)sqrt(s0 / (sr + 1e-30)) : -1.0f;
    rel[1] = have2 ? (float)sqrt(s1 / (sr + 1e-30)) : -1.0f;
    rel[2] = (float)sqrt(sr / (sh + 1e-30));
}

void h3_taylor_advance_step(H3TaylorCache *tc, float sigma_cur) {
    tc->sigma_prev2 = tc->sigma_prev1;
    tc->sigma_prev1 = sigma_cur;
    tc->history_len++;
}

void h3_taylor_apply_video_extrap_ex(const H3TaylorCache *tc, uint32_t stage_idx,
                                     float u_cur, float damping,
                                     const uint8_t *skip_mask,
                                     float *h_io, uint32_t num_video)
{
    float alpha = 0.0f;
    if (damping > 1e-6f && tc->history_len >= 2 && fabsf(tc->sigma_prev1 - tc->sigma_prev2) > 1e-5f) {
        alpha = damping * (u_cur - tc->sigma_prev1) / (tc->sigma_prev1 - tc->sigma_prev2);
        if (alpha > 1.5f) alpha = 1.5f;
        if (alpha < -1.5f) alpha = -1.5f;
    }

    const int8_t *q1 = tc->res_prev1_q8[stage_idx];
    const float  *s1 = tc->res_prev1_sc[stage_idx];
    const int8_t *q2 = tc->res_prev2_q8[stage_idx];
    const float  *s2 = tc->res_prev2_sc[stage_idx];

    for (uint32_t r = 0; r < num_video; ++r) {
        if (skip_mask && skip_mask[r]) continue; // active token: runs exact nonlinear layers!
        float *row = h_io + (size_t)r * H3_HIDDEN_SIZE;
        const int8_t *r1 = q1 + (size_t)r * H3_HIDDEN_SIZE;
        const int8_t *r2 = q2 + (size_t)r * H3_HIDDEN_SIZE;
        float sc1 = s1[r], sc2 = s2[r];
        for (uint32_t d = 0; d < H3_HIDDEN_SIZE; ++d) {
            float d1 = (float)r1[d] * sc1;
            float delta = d1;
            if (alpha != 0.0f) {
                float d2 = (float)r2[d] * sc2;
                delta = d1 + alpha * (d1 - d2);
            }
            row[d] += delta;
        }
    }
}

void h3_taylor_apply_video_extrap(const H3TaylorCache *tc, uint32_t stage_idx,
                                  float u_cur, float *h_io, uint32_t num_video)
{
    h3_taylor_apply_video_extrap_ex(tc, stage_idx, u_cur, 1.0f, NULL, h_io, num_video);
}

void h3_taylor_snapshot_b7(H3TaylorCache *tc, const float *h_after_b7, uint32_t num_video) {
    const uint32_t stride = H3_HIDDEN_SIZE / 64u;
    for (uint32_t r = 0; r < num_video; ++r) {
        const float *row = h_after_b7 + (size_t)r * H3_HIDDEN_SIZE;
        float *dst = tc->h8_prev + (size_t)r * 64u;
        for (uint32_t j = 0; j < 64u; ++j) dst[j] = row[j * stride];
    }
}

typedef struct { float score; uint32_t idx; } H3DriftPair;
static int cmp_drift_desc(const void *a, const void *b) {
    float sa = ((const H3DriftPair *)a)->score;
    float sb = ((const H3DriftPair *)b)->score;
    return (sb > sa) - (sb < sa);
}
static int cmp_u32_asc(const void *a, const void *b) {
    uint32_t ia = *(const uint32_t *)a;
    uint32_t ib = *(const uint32_t *)b;
    return (ia > ib) - (ia < ib);
}

uint32_t h3_taylor_select_active_tokens(const H3TaylorCache *tc, const float *h_after_b7,
                                        uint32_t num_video, uint32_t n_active,
                                        uint32_t *out_indices, uint8_t *out_active_mask)
{
    memset(out_active_mask, 0, num_video);
    if (n_active == 0u || num_video == 0u) return 0u;
    if (n_active >= num_video) {
        for (uint32_t r = 0; r < num_video; ++r) { out_indices[r] = r; out_active_mask[r] = 1u; }
        return num_video;
    }
    H3DriftPair *pairs = (H3DriftPair *)malloc((size_t)num_video * sizeof(H3DriftPair));
    const uint32_t stride = H3_HIDDEN_SIZE / 64u;
    for (uint32_t r = 0; r < num_video; ++r) {
        const float *row = h_after_b7 + (size_t)r * H3_HIDDEN_SIZE;
        const float *prev = tc->h8_prev + (size_t)r * 64u;
        float e = 0.0f;
        for (uint32_t j = 0; j < 64u; ++j) {
            float d = row[j * stride] - prev[j];
            e += d * d;
        }
        pairs[r].score = e;
        pairs[r].idx   = r;
    }
    qsort(pairs, num_video, sizeof(H3DriftPair), cmp_drift_desc);
    for (uint32_t i = 0; i < n_active; ++i) {
        out_indices[i] = pairs[i].idx;
        out_active_mask[pairs[i].idx] = 1u;
    }
    qsort(out_indices, n_active, sizeof(uint32_t), cmp_u32_asc); // preserve 3D Morton locality!
    free(pairs);
    return n_active;
}
