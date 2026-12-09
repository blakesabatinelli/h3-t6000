#include "adaln_cheb.h"
#include "h3_common.h"

#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static inline float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

// Matches diffusers Timesteps(num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=0)
static void eval_sinusoid_256(float t, float *out_256) {
    const int half = 128;
    const float log_max = logf(10000.0f);
    for (int i = 0; i < half; ++i) {
        float freq = expf(-log_max * (float)i / (float)half);
        float arg  = t * freq;
        // flip_sin_to_cos = True -> [cos, sin]
        out_256[i]        = cosf(arg);
        out_256[half + i] = sinf(arg);
    }
}

void h3_eval_silu_temb(const H3TimeEmbedder *te, float t, float *out_2688) {
    float sin_emb[256];
    eval_sinusoid_256(t, sin_emb);

    float h1[H3_HIDDEN_SIZE];
    // h1 = w1[5376, 256] @ sin_emb[256] + b1
    cblas_sgemv(CblasRowMajor, CblasNoTrans,
                (int)H3_HIDDEN_SIZE, 256,
                1.0f, te->w1, 256, sin_emb, 1, 0.0f, h1, 1);
    for (uint32_t i = 0; i < H3_HIDDEN_SIZE; ++i) {
        h1[i] = silu_f32(h1[i] + te->b1[i]);
    }

    // temb = w2[2688, 5376] @ h1[5376] + b2
    cblas_sgemv(CblasRowMajor, CblasNoTrans,
                (int)H3_TIME_EMBED_DIM, (int)H3_HIDDEN_SIZE,
                1.0f, te->w2, (int)H3_HIDDEN_SIZE, h1, 1, 0.0f, out_2688, 1);

    // Every AdaLN block applies silu(temb) before its linear projection!
    for (uint32_t i = 0; i < H3_TIME_EMBED_DIM; ++i) {
        out_2688[i] = silu_f32(out_2688[i] + te->b2[i]);
    }
}

int h3_adaln_fit_basis(const H3TimeEmbedder *te, uint32_t rank, H3AdaLnManifoldBasis *basis) {
    const int K = 256; // Chebyshev-Lobatto nodes on [0, 1]
    const int D = (int)H3_TIME_EMBED_DIM;
    if (rank == 0 || rank > (uint32_t)K) return -1;

    // LAPACK uses column-major: store Gamma^T of shape (D x K) col-major so its
    // left singular vectors U[:, 0..rank-1] ARE the right singular vectors V_r of Gamma[K, D]!
    double *A = (double *)h3_alloc_aligned(64, (size_t)D * (size_t)K * sizeof(double));
    double *S = (double *)h3_alloc_aligned(64, (size_t)K * sizeof(double));
    double *U = (double *)h3_alloc_aligned(64, (size_t)D * (size_t)K * sizeof(double));
    double *VT = (double *)h3_alloc_aligned(64, (size_t)K * (size_t)K * sizeof(double));
    if (!A || !S || !U || !VT) {
        free(A); free(S); free(U); free(VT);
        return -1;
    }

    float tmp[H3_TIME_EMBED_DIM];
    for (int k = 0; k < K; ++k) {
        // Chebyshev-Lobatto node in [0, 1]: clusters densely near t=0 and t=1 (exact shift=12 regime!)
        double t = 0.5 * (1.0 - cos(M_PI * (double)k / (double)(K - 1)));
        h3_eval_silu_temb(te, (float)t, tmp);
        for (int d = 0; d < D; ++d) {
            A[(size_t)k * (size_t)D + (size_t)d] = (double)tmp[d];
        }
    }

    // Query workspace for dgesdd_ ('S' economy SVD of D x K, D >= K)
    char jobz = 'S';
    __LAPACK_int m = D, n = K, lda = D, ldu = D, ldvt = K, lwork = -1, info = 0;
    __LAPACK_int *iwork = (__LAPACK_int *)malloc(8u * (size_t)K * sizeof(__LAPACK_int));
    double wkopt = 0.0;
    dgesdd_(&jobz, &m, &n, A, &lda, S, U, &ldu, VT, &ldvt, &wkopt, &lwork, iwork, &info);
    lwork = (__LAPACK_int)wkopt;
    double *work = (double *)malloc((size_t)lwork * sizeof(double));
    dgesdd_(&jobz, &m, &n, A, &lda, S, U, &ldu, VT, &ldvt, work, &lwork, iwork, &info);

    free(work);
    free(iwork);
    free(A);
    free(VT);

    if (info != 0) {
        free(S); free(U);
        return -1;
    }

    // Compute relative truncation Frobenius error: sqrt(sum_{i>=r} S[i]^2 / sum S[i]^2)
    double total_e = 0.0, tail_e = 0.0;
    for (int i = 0; i < K; ++i) {
        double s2 = S[i] * S[i];
        total_e += s2;
        if ((uint32_t)i >= rank) tail_e += s2;
    }

    basis->rank = rank;
    basis->temb_dim = H3_TIME_EMBED_DIM;
    basis->rel_approx_err = sqrt(tail_e / (total_e + 1e-30));
    basis->V_r = (float *)h3_alloc_aligned(64, (size_t)rank * (size_t)D * sizeof(float));

    // U is col-major (D x K); column r of U is row r of V_r[rank, D]
    for (uint32_t r = 0; r < rank; ++r) {
        for (int d = 0; d < D; ++d) {
            basis->V_r[(size_t)r * (size_t)D + (size_t)d] = (float)U[(size_t)r * (size_t)D + (size_t)d];
        }
    }

    free(S);
    free(U);
    return 0;
}

int h3_adaln_compress_block(const H3AdaLnManifoldBasis *basis,
                            const float *W_full, const float *b_full,
                            uint32_t out_dim, H3AdaLnChebBlock *out_blk)
{
    const uint32_t R = basis->rank;
    const uint32_t D = basis->temb_dim;

    // B_f32[out_dim, R] = W_full[out_dim, D] @ V_r^T[D, R]
    float *B_f32 = (float *)h3_alloc_aligned(64, (size_t)out_dim * (size_t)R * sizeof(float));
    if (!B_f32) return -1;

    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                (int)out_dim, (int)R, (int)D,
                1.0f, W_full, (int)D, basis->V_r, (int)D,
                0.0f, B_f32, (int)R);

    out_blk->out_dim = out_dim;
    out_blk->rank    = R;
    out_blk->B_q8    = (int8_t *)h3_alloc_aligned(64, (size_t)out_dim * (size_t)R);
    out_blk->B_scale = (__fp16 *)h3_alloc_aligned(64, (size_t)out_dim * sizeof(__fp16));
    out_blk->bias    = (__fp16 *)h3_alloc_aligned(64, (size_t)out_dim * sizeof(__fp16));

    // Symmetric per-row INT8 quantization (127 levels -> < 0.4% error on each basis coeff)
    for (uint32_t row = 0; row < out_dim; ++row) {
        const float *src = B_f32 + (size_t)row * R;
        float amax = 0.0f;
        for (uint32_t r = 0; r < R; ++r) {
            float a = fabsf(src[r]);
            if (a > amax) amax = a;
        }
        float scale = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
        float inv_s = 1.0f / scale;
        out_blk->B_scale[row] = (__fp16)scale;
        out_blk->bias[row]    = (__fp16)b_full[row];
        int8_t *dst = out_blk->B_q8 + (size_t)row * R;
        for (uint32_t r = 0; r < R; ++r) {
            int q = (int)lrintf(src[r] * inv_s);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            dst[r] = (int8_t)q;
        }
    }

    free(B_f32);
    return 0;
}

void h3_adaln_eval_block(const H3TimeEmbedder *te,
                         const H3AdaLnManifoldBasis *basis,
                         const H3AdaLnChebBlock *blk,
                         float t,
                         __fp16 *out_mod_6x3x5376)
{
    h3_adaln_eval_block_dual(te, basis, blk, t, t, out_mod_6x3x5376);
}

void h3_adaln_eval_block_dual(const H3TimeEmbedder *te,
                              const H3AdaLnManifoldBasis *basis,
                              const H3AdaLnChebBlock *blk,
                              float t_video, float t_audio,
                              __fp16 *out_mod_6x3x5376)
{
    const uint32_t R = basis->rank;
    const uint32_t D = basis->temb_dim;

    float gamma_v[H3_TIME_EMBED_DIM], gamma_a[H3_TIME_EMBED_DIM];
    float c_v[64], c_a[64];

    h3_eval_silu_temb(te, t_video, gamma_v);
    cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)R, (int)D, 1.0f, basis->V_r, (int)D, gamma_v, 1, 0.0f, c_v, 1);

    if (fabsf(t_audio - t_video) < 1e-7f) {
        memcpy(c_a, c_v, R * sizeof(float));
    } else {
        h3_eval_silu_temb(te, t_audio, gamma_a);
        cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)R, (int)D, 1.0f, basis->V_r, (int)D, gamma_a, 1, 0.0f, c_a, 1);
    }

    const uint32_t out_dim = blk->out_dim;
    const int8_t *Bq = blk->B_q8;
    const __fp16 *Bs = blk->B_scale;
    const __fp16 *Bb = blk->bias;

    for (uint32_t row = 0; row < out_dim; ++row) {
        uint32_t mod   = row / (6u * H3_HIDDEN_SIZE);
        uint32_t rem   = row % (6u * H3_HIDDEN_SIZE);
        uint32_t param = rem / H3_HIDDEN_SIZE;
        uint32_t dim   = rem % H3_HIDDEN_SIZE;

        // Modality 0 (video) & 1 (text) -> t_video; Modality 2 (audio) -> t_audio!
        const float *c = (mod == 2u) ? c_a : c_v;
        const int8_t *br = Bq + (size_t)row * R;
        float acc = 0.0f;
        for (uint32_t r = 0; r < R; ++r) acc += (float)br[r] * c[r];
        float val = acc * (float)Bs[row] + (float)Bb[row];

        out_mod_6x3x5376[(size_t)(param * H3_MODALITY_NUM + mod) * H3_HIDDEN_SIZE + dim] = (__fp16)val;
    }
}

void h3_adaln_eval_block_quad(const H3TimeEmbedder *te,
                              const H3AdaLnManifoldBasis *basis,
                              const H3AdaLnChebBlock *blk,
                              float t_video_fg, float t_audio, float t_video_bg,
                              __fp16 *out_mod_6x4x5376)
{
    const uint32_t R = basis->rank;
    const uint32_t D = basis->temb_dim;

    float gamma_fg[H3_TIME_EMBED_DIM], gamma_a[H3_TIME_EMBED_DIM], gamma_bg[H3_TIME_EMBED_DIM];
    float c_fg[64], c_a[64], c_bg[64];

    h3_eval_silu_temb(te, t_video_fg, gamma_fg);
    cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)R, (int)D, 1.0f, basis->V_r, (int)D, gamma_fg, 1, 0.0f, c_fg, 1);

    if (fabsf(t_audio - t_video_fg) < 1e-7f) {
        memcpy(c_a, c_fg, R * sizeof(float));
    } else {
        h3_eval_silu_temb(te, t_audio, gamma_a);
        cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)R, (int)D, 1.0f, basis->V_r, (int)D, gamma_a, 1, 0.0f, c_a, 1);
    }

    if (fabsf(t_video_bg - t_video_fg) < 1e-7f) {
        memcpy(c_bg, c_fg, R * sizeof(float));
    } else {
        h3_eval_silu_temb(te, t_video_bg, gamma_bg);
        cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)R, (int)D, 1.0f, basis->V_r, (int)D, gamma_bg, 1, 0.0f, c_bg, 1);
    }

    const uint32_t out_dim = blk->out_dim;
    const int8_t *Bq = blk->B_q8;
    const __fp16 *Bs = blk->B_scale;
    const __fp16 *Bb = blk->bias;

    for (uint32_t row = 0; row < out_dim; ++row) {
        uint32_t mod   = row / (6u * H3_HIDDEN_SIZE);
        uint32_t rem   = row % (6u * H3_HIDDEN_SIZE);
        uint32_t param = rem / H3_HIDDEN_SIZE;
        uint32_t dim   = rem % H3_HIDDEN_SIZE;

        const float *c = (mod == 2u) ? c_a : c_fg;
        const int8_t *br = Bq + (size_t)row * R;
        float acc = 0.0f;
        for (uint32_t r = 0; r < R; ++r) acc += (float)br[r] * c[r];
        float val = acc * (float)Bs[row] + (float)Bb[row];
        out_mod_6x4x5376[(size_t)(param * 4u + mod) * H3_HIDDEN_SIZE + dim] = (__fp16)val;

        // Slot 3 = video_bg (same video modality weights mod==0, evaluated at t_video_bg!)
        if (mod == 0u) {
            float acc_bg = 0.0f;
            for (uint32_t r = 0; r < R; ++r) acc_bg += (float)br[r] * c_bg[r];
            float val_bg = acc_bg * (float)Bs[row] + (float)Bb[row];
            out_mod_6x4x5376[(size_t)(param * 4u + 3u) * H3_HIDDEN_SIZE + dim] = (__fp16)val_bg;
        }
    }
}

void h3_adaln_eval_block_penta(const H3TimeEmbedder *te,
                               const H3AdaLnManifoldBasis *basis,
                               const H3AdaLnChebBlock *blk,
                               float t_video_fg, float t_audio, float t_video_bg, float t_kf,
                               __fp16 *out_mod_6x5x5376)
{
    const uint32_t R = basis->rank;
    const uint32_t D = basis->temb_dim;

    float gamma_fg[H3_TIME_EMBED_DIM], gamma_a[H3_TIME_EMBED_DIM], gamma_bg[H3_TIME_EMBED_DIM], gamma_kf[H3_TIME_EMBED_DIM];
    float c_fg[64], c_a[64], c_bg[64], c_kf[64];

    h3_eval_silu_temb(te, t_video_fg, gamma_fg);
    cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)R, (int)D, 1.0f, basis->V_r, (int)D, gamma_fg, 1, 0.0f, c_fg, 1);

    if (fabsf(t_audio - t_video_fg) < 1e-7f) memcpy(c_a, c_fg, R * sizeof(float));
    else { h3_eval_silu_temb(te, t_audio, gamma_a); cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)R, (int)D, 1.0f, basis->V_r, (int)D, gamma_a, 1, 0.0f, c_a, 1); }

    if (fabsf(t_video_bg - t_video_fg) < 1e-7f) memcpy(c_bg, c_fg, R * sizeof(float));
    else { h3_eval_silu_temb(te, t_video_bg, gamma_bg); cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)R, (int)D, 1.0f, basis->V_r, (int)D, gamma_bg, 1, 0.0f, c_bg, 1); }

    if (fabsf(t_kf - t_video_fg) < 1e-7f) memcpy(c_kf, c_fg, R * sizeof(float));
    else { h3_eval_silu_temb(te, t_kf, gamma_kf); cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)R, (int)D, 1.0f, basis->V_r, (int)D, gamma_kf, 1, 0.0f, c_kf, 1); }

    const uint32_t out_dim = blk->out_dim;
    const int8_t *Bq = blk->B_q8;
    const __fp16 *Bs = blk->B_scale;
    const __fp16 *Bb = blk->bias;

    for (uint32_t row = 0; row < out_dim; ++row) {
        uint32_t mod   = row / (6u * H3_HIDDEN_SIZE);
        uint32_t rem   = row % (6u * H3_HIDDEN_SIZE);
        uint32_t param = rem / H3_HIDDEN_SIZE;
        uint32_t dim   = rem % H3_HIDDEN_SIZE;

        const float *c = (mod == 2u) ? c_a : c_fg;
        const int8_t *br = Bq + (size_t)row * R;
        float acc = 0.0f;
        for (uint32_t r = 0; r < R; ++r) acc += (float)br[r] * c[r];
        float val = acc * (float)Bs[row] + (float)Bb[row];
        out_mod_6x5x5376[(size_t)(param * 5u + mod) * H3_HIDDEN_SIZE + dim] = (__fp16)val;

        if (mod == 0u) {
            float acc_bg = 0.0f, acc_kf = 0.0f;
            for (uint32_t r = 0; r < R; ++r) {
                float bv = (float)br[r];
                acc_bg += bv * c_bg[r];
                acc_kf += bv * c_kf[r];
            }
            out_mod_6x5x5376[(size_t)(param * 5u + 3u) * H3_HIDDEN_SIZE + dim] = (__fp16)(acc_bg * (float)Bs[row] + (float)Bb[row]);
            out_mod_6x5x5376[(size_t)(param * 5u + 4u) * H3_HIDDEN_SIZE + dim] = (__fp16)(acc_kf * (float)Bs[row] + (float)Bb[row]);
        }
    }
}

void h3_adaln_free_basis(H3AdaLnManifoldBasis *basis) {
    free(basis->V_r);
    basis->V_r = NULL;
}

void h3_adaln_free_block(H3AdaLnChebBlock *blk) {
    free(blk->B_q8);
    free(blk->B_scale);
    free(blk->bias);
    blk->B_q8 = NULL;
    blk->B_scale = NULL;
    blk->bias = NULL;
}
