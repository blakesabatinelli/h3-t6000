// look_cpu.c on any 64-bit ARM Linux machine. The matrix unit is emulated, the result compared with a plain loop in 64 bits.
//   look_test                    shapes, masks, formats, normalizing and turning on the way in
//   look_test FILE S [T]         real heads: FILE has q, k, v as [heads][S][128] float16, 8 heads
//   built with -DW=256: heads that are twice as wide
//   built with -DNOAMX: the matrix unit does nothing, which leaves the time of everything around it
#include <stdint.h>
#include <stdio.h>
#include <math.h>
#include <time.h>
#include <stdlib.h>
#include <string.h>
#include <arm_neon.h>
typedef struct { __fp16 x[256], y[256], z[64][32]; } Amx;
static __thread Amx amx_state;
static __thread long amx_n;
#ifdef NOAMX
static inline void emu_ld(__fp16 *to, uint64_t g) { __asm__ volatile("" : : "r"(to), "r"(g) : "memory"); }
static inline void emu_stz(uint64_t g) { __asm__ volatile("" : : "r"(g) : "memory"); }
static inline void emu_fma16(uint64_t g) { __asm__ volatile("" : : "r"(g) : "memory"); }
#else
static inline void emu_ld(__fp16 *to, uint64_t g) {
    const __fp16 *p = (const __fp16 *)(uintptr_t)(g & 0x00FFFFFFFFFFFFFFULL);
    const int reg = (int)(g >> 56) & 7, pair = (int)(g >> 62) & 1;
    if (pair && (((uintptr_t)p & 127) || (reg & 1))) { fprintf(stderr, "bad pair load\n"); abort(); }
    memcpy(to + reg * 32, p, pair ? 128 : 64);
}
static inline void emu_stz(uint64_t g) {
    __fp16 *p = (__fp16 *)(uintptr_t)(g & 0x00FFFFFFFFFFFFFFULL);
    const int row = (int)(g >> 56) & 63, pair = (int)(g >> 62) & 1;
    if (pair && ((uintptr_t)p & 127)) { fprintf(stderr, "bad pair store\n"); abort(); }
    memcpy(p, amx_state.z[row], 64);
    if (pair) memcpy(p + 32, amx_state.z[row + 1], 64);
}
static inline void emu_fma16(uint64_t g) {
    const int xo = (int)(g >> 10) & 511, yo = (int)g & 511, zr = (int)(g >> 20) & 1, skip = (int)(g >> 27) & 1;
    const __fp16 *x = (const __fp16 *)((const char *)amx_state.x + xo), *y = (const __fp16 *)((const char *)amx_state.y + yo);
    for (int j = 0; j < 32; ++j) {                                                   // one rounding, like the real unit
        __fp16 *z = amx_state.z[2 * j + zr]; const float16x8_t yj = vdupq_n_f16(y[j]);
        for (int i = 0; i < 32; i += 8) vst1q_f16(z + i, skip ? vmulq_f16(vld1q_f16(x + i), yj) : vfmaq_f16(vld1q_f16(z + i), vld1q_f16(x + i), yj));
    }
}
#endif
#include "look_cpu.c"
#ifndef W
#define W 128
#endif

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static uint64_t sd = 88172645463325252ull;
static double uni(void) { sd ^= sd << 13; sd ^= sd >> 7; sd ^= sd << 17; return (double)(sd >> 11) / 9007199254740992.0; }
static double gauss(void) { return sqrt(-2 * log(uni() + 1e-300)) * cos(6.283185307179586 * uni()); }
static double val(uint16_t u, int bf16) { if (bf16) { uint32_t x = (uint32_t)u << 16; float f; memcpy(&f, &x, 4); return f; } __fp16 h; memcpy(&h, &u, 2); return (double)h; }
static uint16_t enc(double v, int bf16) { if (bf16) { float f = (float)v; uint32_t u; memcpy(&u, &f, 4); return (uint16_t)((u + 0x8000u) >> 16); } __fp16 h = (__fp16)v; uint16_t u; memcpy(&u, &h, 2); return u; }

static void prep(const TrioLook *a, const uint16_t *x, const __fp16 *norm, uint32_t s, double *y)
{
    double ss = 0;
    for (int d = 0; d < W; ++d) { y[d] = val(x[d], a->bf16); ss += y[d] * y[d]; }
    if (norm) for (int d = 0; d < W; ++d) y[d] *= (double)norm[d] / sqrt(ss / W + (double)a->eps);
    if (a->cos) for (uint32_t d = 0; d < a->turned / 2; ++d) {
        const double p = y[d], q = y[d + a->turned / 2], c = a->cos[s * a->angle_row + d], n = a->sin[s * a->angle_row + d];
        y[d] = p * c - q * n; y[d + a->turned / 2] = q * c + p * n;
    }
}
// relative error of heads [h0, h1), queries [t0, t1), every `skip`-th
static int check(const TrioLook *a, const char *name, uint32_t skip, double limit, double *err)
{
    double e2 = 0, u2 = 0, worst = 0; int bad = 0;
    double *K = malloc((size_t)a->S * W * 8), *w = malloc(a->S * 8);
    for (uint32_t h = a->h0; h < a->h1; ++h) {
        const uint32_t kv = h / (a->nq / a->nkv);
        for (uint32_t s = 0; s < a->S; ++s) prep(a, a->K + kv * a->k_head + s * a->k_row, a->k_norm, s, K + (size_t)s * W);
        for (uint32_t t = a->t0; t < a->t1; t += skip) {
            double q[W], m = -1e300, l = 0, ref[W] = {0}, re = 0, ru = 0;
            prep(a, a->Q + h * a->q_head + t * a->q_row, a->q_norm, a->causal ? a->S - a->T + t : t, q);
            const uint32_t n = a->causal ? a->S - a->T + t + 1 : a->S;
            for (uint32_t c = 0; c < n; ++c) { double s = 0; for (int d = 0; d < W; ++d) s += q[d] * K[(size_t)c * W + d]; w[c] = s * (double)a->scale; if (w[c] > m) m = w[c]; }
            for (uint32_t c = 0; c < n; ++c) { const double p = exp(w[c] - m); l += p; const uint16_t *v = a->V + kv * a->v_head + c * a->v_row; for (int d = 0; d < W; ++d) ref[d] += p * val(v[d], a->bf16); }
            const __fp16 *o = a->O + (h - a->h0) * a->o_head + t * a->o_row;
            for (int d = 0; d < W; ++d) { const double x = ref[d] / l * (double)a->out_scale, e = (double)o[d] - x; re += e * e; ru += x * x; if (!isfinite((double)o[d])) bad++; }
            e2 += re; u2 += ru; if (sqrt(re / ru) > worst) worst = sqrt(re / ru);
        }
    }
    free(K); free(w);
    *err = sqrt(e2 / u2);
    const int f = bad || !(*err < limit);
    if (name) printf("%-78s error %.2e, worst row %.2e %s\n", name, *err, worst, f ? "BAD" : "ok");
    return f;
}

static int test(uint32_t T, uint32_t S, uint32_t nq, uint32_t nkv, uint32_t h0, uint32_t h1, uint32_t t0, uint32_t t1, int causal, int bf16, uint32_t turned, int rowmajor, double corr, double vsize, int threads)
{
    const size_t qn = (size_t)(T + 5) * W * nq, kn = (size_t)(S + 9) * W * nkv;
    uint16_t *Q = malloc(qn * 2), *K = malloc(kn * 2), *V = malloc(kn * 2); __fp16 *O = malloc(((size_t)T * W * (h1 - h0) + W) * 2);
    __fp16 qnorm[W], knorm[W]; float *cs = NULL, *sn = NULL;
    TrioLook a = { .Q = Q, .K = K, .V = V, .bf16 = bf16, .eps = 1e-6f, .turned = turned, .O = O, .scale = (float)(1 / sqrt(W)), .out_scale = 0.25f, .T = T, .S = S, .nq = nq, .nkv = nkv, .h0 = h0, .h1 = h1, .t0 = t0, .t1 = t1, .causal = causal, .d = W };
    if (rowmajor) { a.q_row = W * nq; a.k_row = a.v_row = W * nkv; a.q_head = a.k_head = a.v_head = W; }
    else { a.q_row = a.k_row = a.v_row = W; a.q_head = (size_t)(T + 5) * W; a.k_head = a.v_head = (size_t)(S + 9) * W; }
    a.o_row = (size_t)W * (h1 - h0); a.o_head = W;
    for (size_t i = 0; i < kn; ++i) K[i] = V[i] = 0x7fff;
    for (size_t i = 0; i < qn; ++i) Q[i] = 0x7fff;
    double mean[W], vm[W]; for (int d = 0; d < W; ++d) { mean[d] = 1.5 * gauss(); vm[d] = gauss(); }
    for (uint32_t g = 0; g < nkv; ++g) for (uint32_t s = 0; s < S; ++s) for (int d = 0; d < W; ++d) { K[g * a.k_head + s * a.k_row + d] = enc(gauss() + mean[d], bf16); V[g * a.v_head + s * a.v_row + d] = enc(vsize * (gauss() + vm[d]), bf16); }
    for (uint32_t h = 0; h < nq; ++h) for (uint32_t t = 0; t < T; ++t) {
        const uint32_t lim = causal ? S - T + t : S - 1, c = (uint32_t)(uni() * (lim + 1));
        for (int d = 0; d < W; ++d) Q[h * a.q_head + t * a.q_row + d] = enc(corr * (val(K[(h / (nq / nkv)) * a.k_head + c * a.k_row + d], bf16)) + gauss() * sqrt(1 - corr * corr), bf16);
    }
    if (turned) {
        for (int d = 0; d < W; ++d) { qnorm[d] = (__fp16)(1 + 0.2 * gauss()); knorm[d] = (__fp16)(1 + 0.2 * gauss()); }
        a.q_norm = qnorm; a.k_norm = knorm; a.angle_row = turned;
        cs = malloc((size_t)S * turned * 4); sn = malloc((size_t)S * turned * 4);
        for (uint32_t s = 0; s < S; ++s) for (uint32_t d = 0; d < turned; ++d) { const double w = s * pow(1e4, -(double)(d % (turned / 2)) / (turned / 2)); cs[s * turned + d] = (float)cos(w); sn[s * turned + d] = (float)sin(w); }
        a.cos = cs; a.sin = sn;
    }
    for (size_t i = 0; i < (size_t)T * W * (h1 - h0) + W; ++i) O[i] = -77.0f;
    trio_look_cpu(&a, threads);
    int stray = 0;
    for (uint32_t t = 0; t < T; ++t) for (size_t d = 0; d < a.o_row; ++d) if ((t < t0 || t >= t1) && O[t * a.o_row + d] != -77.0f) stray++;
    for (int d = 0; d < W; ++d) stray += O[(size_t)T * W * (h1 - h0) + d] != -77.0f;
    char name[160]; double e;
    snprintf(name, sizeof(name), "%u queries [%u,%u) %u keys, heads %u/%u [%u,%u)%s%s%s%s threads %d%s", T, t0, t1, S, nq, nkv, h0, h1, causal ? " causal" : "", bf16 ? " bf16" : "", turned ? " prep" : "", rowmajor ? " by row" : "", threads, stray ? " WROTE OUTSIDE" : "");
    const int f = check(&a, name, 1, 0.01, &e) + (stray != 0);
    free(Q); free(K); free(V); free(O); free(cs); free(sn);
    return f;
}

int main(int argc, char **argv)
{
    if (argc > 2) {
        const uint32_t S = (uint32_t)atoi(argv[2]), T = argc > 3 ? (uint32_t)atoi(argv[3]) : S;
        const size_t n = (size_t)8 * S * W;
        uint16_t *x = malloc(n * 3 * 2); __fp16 *O = aligned_alloc(W, (size_t)S * 8 * 256 + W);
        FILE *f = fopen(argv[1], "rb"); if (!f || fread(x, 2, n * 3, f) != n * 3) { printf("cannot read %s\n", argv[1]); return 1; } fclose(f);
        TrioLook a = { .Q = x, .K = x + n, .V = x + 2 * n, .q_row = W, .k_row = W, .v_row = W, .q_head = (size_t)S * W, .k_head = (size_t)S * W, .v_head = (size_t)S * W,
                       .O = O, .o_row = 1024, .o_head = W, .scale = (float)(1 / sqrt(W)), .out_scale = 1.0f, .T = S, .S = S, .nq = 8, .nkv = 8, .h0 = 0, .h1 = 8, .t0 = 0, .t1 = T };
        const int th = getenv("THREADS") ? atoi(getenv("THREADS")) : 4;
#ifdef NOAMX
        for (int r = 0; r < 3; ++r) {
            double t0 = now(); trio_look_cpu(&a, th); const double t1 = now();
            __fp16 *kp = h3_alloc_aligned(W, ((size_t)S / 64 + 1) * 64 * W * 2), *o2 = h3_alloc_aligned(W, n * 2);
            const double t2 = now(); h3_amx_flash_attn_dense((const __fp16 *)a.Q, (const __fp16 *)a.K, (const __fp16 *)a.V, o2, kp, S, 8, 0, 8, a.scale, 1.0f, th); const double t3 = now();
            printf("around the matrix unit, ms a head, %d threads: new %.2f, engine %.2f\n", th, (t1 - t0) * 1e3 / 8, (t3 - t2) * 1e3 / 8);
            free(kp); free(o2);
        }
        return 0;
#else
        for (int c = 0; c < 2; ++c) {
            a.no_center = !c; trio_look_cpu(&a, th);
            for (uint32_t h = 0; h < 8; ++h) { double e; TrioLook b = a; b.h0 = h; b.h1 = h + 1; b.O = O + h * W; check(&b, NULL, 7, 1, &e); printf("%s%.2e%s", h ? " " : c ? "  new, centered      " : "  new, not centered  ", e, h == 7 ? "\n" : ""); }
        }
        if (T == S) {
            __fp16 *kp = h3_alloc_aligned(W, ((size_t)S / 64 + 1) * 64 * W * 2);
            h3_amx_flash_attn_dense((const __fp16 *)a.Q, (const __fp16 *)a.K, (const __fp16 *)a.V, O, kp, S, 8, 0, 8, a.scale, 1.0f, th);
            for (uint32_t h = 0; h < 8; ++h) { double e; TrioLook b = a; b.h0 = h; b.h1 = h + 1; b.O = O + h * W; check(&b, NULL, 7, 1, &e); printf("%s%.2e%s", h ? " " : "  engine today       ", e, h == 7 ? "\n" : ""); }
        }
        return 0;
#endif
    }
    int f = 0;
    for (int b = 0; b < 2; ++b) {
        f += test(64, 64, 4, 1, 0, 4, 0, 64, 1, b, 0, 0, 0.9, 1, 4);
        f += test(1, 1, 4, 1, 0, 4, 0, 1, 1, b, 0, 0, 0.9, 1, 4);
        f += test(1, 777, 4, 1, 0, 4, 0, 1, 1, b, W, 0, 0.9, 1, 4);
        f += test(33, 100, 4, 2, 1, 4, 0, 33, 1, b, W, 1, 0.9, 1, 8);
        f += test(256, 300, 8, 2, 3, 8, 32, 200, 1, b, 0, 0, 0.95, 1, 8);
        f += test(100, 1123, 8, 2, 5, 8, 0, 100, 1, b, W, 1, 0.95, 1, 5);
        f += test(511, 1535, 4, 1, 2, 4, 0, 511, 1, b, 0, 0, 0.97, 1, 8);
        f += test(200, 200, 2, 1, 0, 2, 0, 200, 0, b, 96, 1, 0.9, 1, 3);
        f += test(641, 641, 2, 2, 0, 2, 64, 641, 0, b, 96, 0, 0.9, 1, 8);
        f += test(1024, 4097, 2, 1, 1, 2, 0, 1024, 1, b, 0, 0, 0.98, 1, 8);
        f += test(256, 2048, 4, 4, 0, 4, 0, 256, 1, b, W, 0, 0.0, 1, 8);
        f += test(130, 700, 4, 2, 0, 4, 0, 130, 1, b, 64, 1, 0.95, 1, 4);
        f += test(300, 1000, 2, 2, 0, 2, 0, 300, 1, b, 0, 0, 0.0, 400, 4);       // sums that would not fit into 16 bits
    }
    if (f) printf("%d FAILED\n", f); else printf("all passed\n");
    return f != 0;
}
