// trio_cpu.c - the CPU feeds its matrix unit itself: weights from their packed formats, rows into the unit's order.
#include "look_cpu.c"
#include "trio_cpu.h"

typedef struct { const TrioPart *p; uint32_t K; __fp16 *out; uint32_t c0, c1; const __fp16 *X; size_t ld; __fp16 *A; } FeedJob;

static inline float num16(uint16_t u, uint32_t bf16)
{
    if (bf16) { const uint32_t x = (uint32_t)u << 16; float f; memcpy(&f, &x, 4); return f; }
    __fp16 h; memcpy(&h, &u, 2);
    return (float)h;
}

// the video model's format, 32 outputs at a time: [K / 32][8][32] words of four signed weights, one scale per output and tile
static void unpack_h3w8(const TrioPart *p, uint32_t K, uint32_t c, __fp16 *out)
{
    const uint32_t col = p->at + c, nt = (p->n0 + c) / 32u;
    __fp16 *dst = out + (size_t)(col / 64u) * K * 64u + col % 64u;
    for (uint32_t kt = 0; kt < K / 32u; ++kt) {
        const size_t tile = (size_t)nt * (p->all / 32u) + p->k0 / 32u + kt;
        const int8_t *w = (const int8_t *)p->w + tile * 1024u;
        const __fp16 *s = (const __fp16 *)p->s + tile * 32u;
        const float16x8_t s0 = vld1q_f16(s), s1 = vld1q_f16(s + 8), s2 = vld1q_f16(s + 16), s3 = vld1q_f16(s + 24);
        for (uint32_t g = 0; g < 8u; ++g, w += 128) {
            const int8x16x4_t a = vld4q_s8(w), b = vld4q_s8(w + 64);
            __fp16 *d = dst + ((size_t)kt * 32u + g * 4u) * 64u;
            #define ROW(j) \
                vst1q_f16(d,      vmulq_f16(vcvtq_f16_s16(vmovl_s8(vget_low_s8(a.val[j]))),  s0)); \
                vst1q_f16(d + 8,  vmulq_f16(vcvtq_f16_s16(vmovl_high_s8(a.val[j])),          s1)); \
                vst1q_f16(d + 16, vmulq_f16(vcvtq_f16_s16(vmovl_s8(vget_low_s8(b.val[j]))),  s2)); \
                vst1q_f16(d + 24, vmulq_f16(vcvtq_f16_s16(vmovl_high_s8(b.val[j])),          s3)); \
                d += 64;
            ROW(0) ROW(1) ROW(2) ROW(3)
            #undef ROW
        }
    }
}

// MLX's format, 8 outputs at a time: the K weights of an output lie together, a scale and a bias for every group of them
static void unpack_mlx(const TrioPart *p, uint32_t K, uint32_t c, __fp16 *out)
{
    const uint32_t col = p->at + c, n = p->n0 + c, bits = p->fmt == TRIO_MLX4 ? 4u : p->fmt == TRIO_MLX2 ? 2u : 8u, groups = p->all / p->group;
    const size_t line = (size_t)p->all * bits / 8u;
    const uint8_t *w = (const uint8_t *)p->w + (size_t)n * line + (size_t)p->k0 * bits / 8u;
    const uint16_t *s = (const uint16_t *)p->s + (size_t)n * groups + p->k0 / p->group, *b = (const uint16_t *)p->b + (size_t)n * groups + p->k0 / p->group;
    __fp16 *dst = out + (size_t)(col / 64u) * K * 64u + col % 64u;
    for (uint32_t g = 0; g < K / p->group; ++g) {
        float sc[8], bi[8];
        for (uint32_t i = 0; i < 8u; ++i) { sc[i] = num16(s[(size_t)i * groups + g], p->bf16); bi[i] = num16(b[(size_t)i * groups + g], p->bf16); }
        const float32x4_t s0 = vld1q_f32(sc), s1 = vld1q_f32(sc + 4), b0 = vld1q_f32(bi), b1 = vld1q_f32(bi + 4);
        for (uint32_t k = g * p->group; k < (g + 1u) * p->group; k += 8u) {
            uint8x8_t r[8];
            for (uint32_t i = 0; i < 8u; ++i) {
                const uint8_t *x = w + (size_t)i * line + (size_t)k * bits / 8u;
                if (bits == 8u) r[i] = vld1_u8(x);
                else if (bits == 2u) {
                    static const uint8_t which[8] = { 0, 0, 0, 0, 1, 1, 1, 1 };
                    static const int8_t  down[8] = { 0, -2, -4, -6, 0, -2, -4, -6 };
                    uint16_t u; memcpy(&u, x, 2);
                    r[i] = vand_u8(vshl_u8(vtbl1_u8(vreinterpret_u8_u16(vdup_n_u16(u)), vld1_u8(which)), vld1_s8(down)), vdup_n_u8(3));
                } else {
                    uint32_t u; memcpy(&u, x, 4);
                    const uint8x8_t v = vreinterpret_u8_u32(vdup_n_u32(u));
                    r[i] = vzip1_u8(vand_u8(v, vdup_n_u8(15)), vshr_n_u8(v, 4));
                }
            }
            const uint8x8_t a0 = vtrn1_u8(r[0], r[1]), a1 = vtrn2_u8(r[0], r[1]), a2 = vtrn1_u8(r[2], r[3]), a3 = vtrn2_u8(r[2], r[3]);
            const uint8x8_t a4 = vtrn1_u8(r[4], r[5]), a5 = vtrn2_u8(r[4], r[5]), a6 = vtrn1_u8(r[6], r[7]), a7 = vtrn2_u8(r[6], r[7]);
            #define T4(f, x, y) f(vreinterpret_u16_u8(x), vreinterpret_u16_u8(y))
            const uint16x4_t c0 = T4(vtrn1_u16, a0, a2), c1 = T4(vtrn1_u16, a1, a3), c2 = T4(vtrn2_u16, a0, a2), c3 = T4(vtrn2_u16, a1, a3);
            const uint16x4_t c4 = T4(vtrn1_u16, a4, a6), c5 = T4(vtrn1_u16, a5, a7), c6 = T4(vtrn2_u16, a4, a6), c7 = T4(vtrn2_u16, a5, a7);
            #undef T4
            #define T8(f, x, y) vreinterpret_u8_u32(f(vreinterpret_u32_u16(x), vreinterpret_u32_u16(y)))
            const uint8x8_t t[8] = { T8(vtrn1_u32, c0, c4), T8(vtrn1_u32, c1, c5), T8(vtrn1_u32, c2, c6), T8(vtrn1_u32, c3, c7),
                                     T8(vtrn2_u32, c0, c4), T8(vtrn2_u32, c1, c5), T8(vtrn2_u32, c2, c6), T8(vtrn2_u32, c3, c7) };
            #undef T8
            for (uint32_t j = 0; j < 8u; ++j) {
                const uint16x8_t u = vmovl_u8(t[j]);
                const float32x4_t x = vfmaq_f32(b0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u))), s0), y = vfmaq_f32(b1, vcvtq_f32_u32(vmovl_high_u16(u)), s1);
                vst1q_f16(dst + (size_t)(k + j) * 64u, vcombine_f16(vcvt_f16_f32(x), vcvt_f16_f32(y)));
            }
        }
    }
}

// 16-bit numbers, 8 outputs at a time
static void unpack_half(const TrioPart *p, uint32_t K, uint32_t c, __fp16 *out)
{
    const uint32_t col = p->at + c;
    const __fp16 *w = (const __fp16 *)p->w + (size_t)(p->n0 + c) * p->all + p->k0;
    __fp16 *dst = out + (size_t)(col / 64u) * K * 64u + col % 64u;
    for (uint32_t k = 0; k < K; k += 8u) neon_transpose_8x8_f16(w + k, p->all, dst + (size_t)k * 64u, 64u);
}

// weights of -1, 0 and 1, 32 outputs at a time: a byte is five digits to the base of 3, see trio.metal
static void unpack_three(const TrioPart *p, uint32_t K, uint32_t c, __fp16 *out)
{
    const uint32_t col = p->at + c;
    __fp16 *dst = out + (size_t)(col / 64u) * K * 64u + col % 64u;
    const uint8x16_t third = vdupq_n_u8(171), three = vdupq_n_u8(3);
    for (uint32_t k0 = 0; k0 < K; k0 += 128u) {
        const size_t at = (size_t)((p->k0 + k0) / 256u) * (p->N / 32u) + (p->n0 + c) / 32u;
        const uint32_t g = (p->k0 + k0) / 128u & 1u;
        const uint8_t *w = (const uint8_t *)p->w + at * 1664u;
        const __fp16 *s = (const __fp16 *)p->s + (at * 2u + g) * 32u;
        const float16x8_t s0 = vld1q_f16(s), s1 = vld1q_f16(s + 8), s2 = vld1q_f16(s + 16), s3 = vld1q_f16(s + 24);
        for (uint32_t i = 0; i < 26u; ++i) {
            const uint32_t b = g * 26u + i;
            const uint8x16x4_t lo = vld4q_u8(w + b / 4u * 128u), hi = vld4q_u8(w + b / 4u * 128u + 64u);
            uint8x16_t x = b % 4u == 0 ? lo.val[0] : b % 4u == 1 ? lo.val[1] : b % 4u == 2 ? lo.val[2] : lo.val[3];
            uint8x16_t y = b % 4u == 0 ? hi.val[0] : b % 4u == 1 ? hi.val[1] : b % 4u == 2 ? hi.val[2] : hi.val[3];
            for (uint32_t j = 0; j < (i < 25u ? 5u : 3u); ++j) {
                #define THIRD(v) vcombine_u8(vshrn_n_u16(vmull_u8(vget_low_u8(v), vget_low_u8(third)), 8), vshrn_n_u16(vmull_high_u8(v, third), 8))      // times 171 / 256, half of it is a third
                const uint8x16_t qx = vshrq_n_u8(THIRD(x), 1), qy = vshrq_n_u8(THIRD(y), 1);
                #undef THIRD
                const int8x16_t dx = vsubq_s8(vreinterpretq_s8_u8(vmlsq_u8(x, qx, three)), vdupq_n_s8(1)), dy = vsubq_s8(vreinterpretq_s8_u8(vmlsq_u8(y, qy, three)), vdupq_n_s8(1));
                __fp16 *d = dst + (size_t)(k0 + i * 5u + j) * 64u;
                vst1q_f16(d,      vmulq_f16(vcvtq_f16_s16(vmovl_s8(vget_low_s8(dx))), s0));
                vst1q_f16(d + 8,  vmulq_f16(vcvtq_f16_s16(vmovl_high_s8(dx)),         s1));
                vst1q_f16(d + 16, vmulq_f16(vcvtq_f16_s16(vmovl_s8(vget_low_s8(dy))), s2));
                vst1q_f16(d + 24, vmulq_f16(vcvtq_f16_s16(vmovl_high_s8(dy)),         s3));
                x = qx; y = qy;
            }
        }
    }
}

static void *unpack_thread(void *arg)
{
    const FeedJob *j = (const FeedJob *)arg;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    const uint32_t step = j->p->fmt == TRIO_H3W8 || j->p->fmt == TRIO_THREE ? 32u : 8u;
    for (uint32_t c = j->c0; c < j->c1; c += step)
        (j->p->fmt == TRIO_H3W8 ? unpack_h3w8 : j->p->fmt == TRIO_THREE ? unpack_three : j->p->fmt == TRIO_HALF ? unpack_half : unpack_mlx)(j->p, j->K, c, j->out);
    return NULL;
}

void trio_unpack_cpu(const TrioPart *part, int parts, uint32_t K, __fp16 *panels, int threads)
{
    if (threads < 1) threads = 1;
    if (threads > 8) threads = 8;
    for (int i = 0; i < parts; ++i) {
        FeedJob jobs[8];
        const uint32_t tiles = part[i].cols / 32u, n = (uint32_t)threads < tiles ? (uint32_t)threads : tiles;
        for (uint32_t t = 0, at = 0; t < n; ++t) {
            const uint32_t c = tiles / n + (t < tiles % n ? 1u : 0u);
            jobs[t] = (FeedJob){ .p = &part[i], .K = K, .out = panels, .c0 = at * 32u, .c1 = (at + c) * 32u };
            at += c;
        }
        amx_pool_run(unpack_thread, jobs, sizeof(FeedJob), (int)n);
    }
}

static void *rows_thread(void *arg)
{
    const FeedJob *j = (const FeedJob *)arg;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    for (uint32_t t = j->c0; t < j->c1; ++t)
        for (uint32_t r = 0; r < 32u; r += 8u)
            for (uint32_t k = 0; k < j->K; k += 8u)
                neon_transpose_8x8_f16(j->X + (size_t)(t * 32u + r) * j->ld + k, j->ld, j->A + ((size_t)t * j->K + k) * 32u + r, 32u);
    return NULL;
}

void trio_pack_rows(const __fp16 *X, size_t ld, uint32_t rows, uint32_t K, __fp16 *A, int threads)
{
    if (threads < 1) threads = 1;
    if (threads > 8) threads = 8;
    FeedJob jobs[8];
    const uint32_t tiles = rows / 32u, n = (uint32_t)threads < tiles ? (uint32_t)threads : tiles;
    for (uint32_t t = 0, at = 0; t < n; ++t) {
        const uint32_t c = tiles / n + (t < tiles % n ? 1u : 0u);
        jobs[t] = (FeedJob){ .K = K, .c0 = at, .c1 = at + c, .X = X, .ld = ld, .A = A };
        at += c;
    }
    if (n) amx_pool_run(rows_thread, jobs, sizeof(FeedJob), (int)n);
}
