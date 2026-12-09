#include "dit_scheduler.h"
#include "h3_common.h"

#include <stdlib.h>
#include <string.h>
#include <math.h>

// ============================================================================
// Dual Shifted Rectified-Flow Schedule (MiniMax-H3: video shift=12/6, audio=3)
// ============================================================================
static inline float shift_sigma(float t, float shift) {
    return (shift * t) / (1.0f + (shift - 1.0f) * t);
}

void h3_schedule_init(H3DualSchedule *sched, uint32_t num_steps, float video_shift, float audio_shift) {
    if (num_steps > 64u) num_steps = 64u;
    sched->num_steps   = num_steps;
    sched->video_shift = video_shift;
    sched->audio_shift = audio_shift;
    for (uint32_t i = 0; i <= num_steps; ++i) {
        float t = 1.0f - (float)i / (float)num_steps;
        sched->sigmas_v[i] = (i == num_steps) ? 0.0f : shift_sigma(t, video_shift);
        sched->sigmas_a[i] = (i == num_steps) ? 0.0f : shift_sigma(t, audio_shift);
    }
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

static void fill_rope_row(float *rope_cos, float *rope_sin, const float *inv_freq,
                          uint32_t s, float ct, float ch, float cw)
{
    float coords[3] = { ct, ch, cw };
    for (int ax = 0; ax < 3; ++ax) {
        for (int f = 0; f < 16; ++f) {
            float ang = coords[ax] * inv_freq[f];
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
    memset(L, 0, sizeof(*L));
    uint32_t H_eff = coarse_2x2 ? ((H_patch + 1u) / 2u) : H_patch;
    uint32_t W_eff = coarse_2x2 ? ((W_patch + 1u) / 2u) : W_patch;

    L->T_lat     = T_lat;
    L->H_patch   = H_eff;
    L->W_patch   = W_eff;
    L->num_video = T_lat * H_eff * W_eff;
    L->num_audio = num_audio;
    L->num_text  = num_text;

    uint32_t raw_seq = L->num_video + num_audio + num_text;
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
    double t_acc = (double)num_text;
    for (uint32_t t = 0; t < T_lat; ++t) {
        t_grid[t] = t_acc;
        t_acc += (5.0 / 3.0) * FPER_LAT[t % 5u];
    }

    float inv_freq[16];
    for (int f = 0; f < 16; ++f) {
        inv_freq[f] = 1.0f / powf(10000.0f, (float)(2 * f) / 32.0f);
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
        fill_rope_row(L->rope_cos, L->rope_sin, inv_freq, m, (float)t_grid[t], (float)fh, (float)fw);
    }

    // 2. Stereo Audio tokens (tag 2, channel-major, exact clock & width extremes!)
    uint32_t half_a = num_audio / 2u;
    for (uint32_t a = 0; a < num_audio; ++a) {
        uint32_t s  = L->num_video + a;
        uint32_t ch = (a >= half_a) ? 1u : 0u;
        uint32_t at = (a >= half_a) ? (a - half_a) : a;
        double ft   = (double)num_text + (double)at;
        double fw   = (ch == 0u) ? w_grid[0] : w_grid[W_patch - 1u];
        L->token_tags[s] = 2u;
        fill_rope_row(L->rope_cos, L->rope_sin, inv_freq, s, (float)ft, 0.0f, (float)fw);
    }

    // 3. Text tokens (tag 1, sit on time axis at 0..num_text-1!) + any trailing padding
    for (uint32_t k = 0; k < num_text + L->pad_tokens; ++k) {
        uint32_t s = L->num_video + num_audio + k;
        L->token_tags[s] = 1u;
        float ft = (k < num_text) ? (float)k : 0.0f;
        fill_rope_row(L->rope_cos, L->rope_sin, inv_freq, s, ft, 0.0f, 0.0f);
    }

    free(h_grid); free(w_grid); free(t_grid);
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
// Nyquist Spectral Pyramid: 2x2 Spatial Coarsening & Exact Flow Re-Noising
// ============================================================================
void h3_pyramid_downsample_2x2(const float *x_full, float *x_coarse,
                               uint32_t T, uint32_t H, uint32_t W, uint32_t C)
{
    uint32_t Hc = (H + 1u) / 2u;
    uint32_t Wc = (W + 1u) / 2u;
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t hc = 0; hc < Hc; ++hc) {
            for (uint32_t wc = 0; wc < Wc; ++wc) {
                uint32_t h0 = hc * 2u, h1 = (h0 + 1u < H) ? (h0 + 1u) : h0;
                uint32_t w0 = wc * 2u, w1 = (w0 + 1u < W) ? (w0 + 1u) : w0;
                const float *p00 = x_full + ((size_t)(t * H + h0) * W + w0) * C;
                const float *p01 = x_full + ((size_t)(t * H + h0) * W + w1) * C;
                const float *p10 = x_full + ((size_t)(t * H + h1) * W + w0) * C;
                const float *p11 = x_full + ((size_t)(t * H + h1) * W + w1) * C;
                float       *dst = x_coarse + ((size_t)(t * Hc + hc) * Wc + wc) * C;
                for (uint32_t c = 0; c < C; ++c) {
                    dst[c] = 0.25f * (p00[c] + p01[c] + p10[c] + p11[c]);
                }
            }
        }
    }
}

void h3_pyramid_upsample_renoise(const float *x0_coarse, const float *eps_full, float *x_next_full,
                                 uint32_t T, uint32_t H, uint32_t W, uint32_t C, float sigma_next)
{
    uint32_t Hc = (H + 1u) / 2u;
    uint32_t Wc = (W + 1u) / 2u;
    const float one_m_sig = 1.0f - sigma_next;

    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t h = 0; h < H; ++h) {
            float fh = ((float)h + 0.5f) * 0.5f - 0.5f;
            if (fh < 0.0f) fh = 0.0f;
            uint32_t hc0 = (uint32_t)fh;
            uint32_t hc1 = (hc0 + 1u < Hc) ? (hc0 + 1u) : (Hc - 1u);
            float wy = fh - (float)hc0;
            for (uint32_t w = 0; w < W; ++w) {
                float fw = ((float)w + 0.5f) * 0.5f - 0.5f;
                if (fw < 0.0f) fw = 0.0f;
                uint32_t wc0 = (uint32_t)fw;
                uint32_t wc1 = (wc0 + 1u < Wc) ? (wc0 + 1u) : (Wc - 1u);
                float wx = fw - (float)wc0;

                const float *q00 = x0_coarse + ((size_t)(t * Hc + hc0) * Wc + wc0) * C;
                const float *q01 = x0_coarse + ((size_t)(t * Hc + hc0) * Wc + wc1) * C;
                const float *q10 = x0_coarse + ((size_t)(t * Hc + hc1) * Wc + wc0) * C;
                const float *q11 = x0_coarse + ((size_t)(t * Hc + hc1) * Wc + wc1) * C;

                size_t fidx = ((size_t)(t * H + h) * W + w) * C;
                const float *ep = eps_full + fidx;
                float       *ds = x_next_full + fidx;

                float w00 = (1.0f - wy) * (1.0f - wx);
                float w01 = (1.0f - wy) * wx;
                float w10 = wy * (1.0f - wx);
                float w11 = wy * wx;
                for (uint32_t c = 0; c < C; ++c) {
                    float x0_up = w00 * q00[c] + w01 * q01[c] + w10 * q10[c] + w11 * q11[c];
                    ds[c] = one_m_sig * x0_up + sigma_next * ep[c];
                }
            }
        }
    }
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

void h3_taylor_advance_step(H3TaylorCache *tc, float sigma_cur) {
    tc->sigma_prev2 = tc->sigma_prev1;
    tc->sigma_prev1 = sigma_cur;
    tc->history_len++;
}

void h3_taylor_apply_video_extrap(const H3TaylorCache *tc, uint32_t stage_idx,
                                  float sigma_cur, float *h_io, uint32_t num_video)
{
    float alpha = 0.0f;
    if (tc->history_len >= 2 && fabsf(tc->sigma_prev1 - tc->sigma_prev2) > 1e-5f) {
        alpha = (sigma_cur - tc->sigma_prev1) / (tc->sigma_prev1 - tc->sigma_prev2);
        if (alpha > 1.5f) alpha = 1.5f;
        if (alpha < -1.5f) alpha = -1.5f;
    }

    const int8_t *q1 = tc->res_prev1_q8[stage_idx];
    const float  *s1 = tc->res_prev1_sc[stage_idx];
    const int8_t *q2 = tc->res_prev2_q8[stage_idx];
    const float  *s2 = tc->res_prev2_sc[stage_idx];

    for (uint32_t r = 0; r < num_video; ++r) {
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
