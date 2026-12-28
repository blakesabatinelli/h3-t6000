// look_cpu.c - attention on the CPU's matrix unit (AMX): every query of a head against all keys it may see. Exact.
//
// What makes it faster and more accurate than h3_amx_flash_attn_dense, with the same matrix unit work:
//   * scores are laid out with 32 queries side by side, so the softmax runs down the columns: no transposing, no sums across a vector
//   * the softmax works on 16-bit numbers, 8 at a time, with 32-bit sums
//   * keys and values are centered first. softmax(q k) = softmax(q (k - c)) and sum p v = c + sum p (v - c) for every fixed c, so this
//     changes nothing in exact arithmetic, but the 16-bit scores are several times smaller and lose that much less in rounding
//   * normalizing, turning (rotary positions) and unpacking to the matrix unit's order happen in one pass over a head
// The engine's file is included whole because its thread pool and AMX macros are private to it; this object replaces amx_worker.o.
#include <pthread.h>
#ifdef __APPLE__
#include <pthread/qos.h>
#endif
#define QOS_CLASS_USER_INTERACTIVE QOS_CLASS_USER_INITIATED              // a program whose window is used comes first, also when all cores compute
#include "amx_worker.c"
#include "look_cpu.h"

#define LOOK_STEP 4u                       // blocks of 64 keys between two additions to the 32-bit result

typedef struct {
    const TrioLook *a;
    uint32_t head, kv;
    __fp16  *Kp, *Vp;                      // [S / 64][D][64], [S / 64][D / 64][64][64]
    float   *vmax;                         // largest |value| of a block of keys
    const float *ck, *cv;                  // centers
    uint32_t begin, end, step;
} LookJob;

static inline void load8(const uint16_t *p, int bf16, float32x4_t *lo, float32x4_t *hi)
{
    const uint16x8_t u = vld1q_u16(p);
    if (bf16) {
        *lo = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u), 16));
        *hi = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(u), 16));
    } else {
        const float16x8_t x = vreinterpretq_f16_u16(u);
        *lo = vcvt_f32_f16(vget_low_f16(x));
        *hi = vcvt_f32_f16(vget_high_f16(x));
    }
}

// adds P V of 64 keys, 64 channels, to what the matrix unit holds. Pt as St above, V [64][64].
static inline void look_values(const __fp16 *Pt, const __fp16 *V, int first_block)
{
    for (uint32_t j = 0; j < 32u; j += 2u) {
        const int first = first_block && j == 0u;
        AMX_LDY(amx_ldst_op(0, Pt + j * 64u,       1));
        AMX_LDX(amx_ldst_op(0, V + j * 64u,        1));
        AMX_LDX(amx_ldst_op(2, V + (j + 32u) * 64u, 1));
        AMX_FMA16(amx_fma16_op(0, 0, 0, first, 0));
        AMX_FMA16(amx_fma16_op(1, 0, 1, first, 0));
        AMX_LDY(amx_ldst_op(2, Pt + j * 64u + 64u, 1));
        AMX_LDX(amx_ldst_op(4, V + (j + 1u) * 64u, 1));
        AMX_FMA16(amx_fma16_op(2, 1, 0, 0, 0));
        AMX_FMA16(amx_fma16_op(3, 1, 1, 0, 0));
        AMX_LDX(amx_ldst_op(6, V + (j + 33u) * 64u, 1));
        AMX_FMA16(amx_fma16_op(4, 2, 0, 0, 0));
        AMX_FMA16(amx_fma16_op(5, 2, 1, 0, 0));
        AMX_FMA16(amx_fma16_op(6, 3, 0, 0, 0));
        AMX_FMA16(amx_fma16_op(7, 3, 1, 0, 0));
    }
}

// 2^x for x <= 0, down to the smallest 16-bit number. The polynomial is scaled by 2^10 so the exponent can be added as an integer.
static inline float16x8_t exp2_f16(float16x8_t x)
{
    x = vmaxq_f16(x, vdupq_n_f16(-24.0f));
    const float16x8_t n = vrndnq_f16(x), f = vsubq_f16(x, n);
    float16x8_t p = vfmaq_f16(vdupq_n_f16(56.84f), f, vdupq_n_f16(9.85f));
    p = vfmaq_f16(vdupq_n_f16(246.0f), f, p);
    p = vfmaq_f16(vdupq_n_f16(709.8f), f, p);
    p = vfmaq_f16(vdupq_n_f16(1024.0f), f, p);
    p = vreinterpretq_f16_s16(vaddq_s16(vreinterpretq_s16_f16(p), vshlq_n_s16(vcvtq_s16_f16(n), 10)));
    return vmulq_n_f16(p, (__fp16)0.0009765625f);
}

#define D 128u
#define FN(name) name##_128
#include "look_cpu_d.h"
#undef D
#undef FN
#define D 256u
#define FN(name) name##_256
#include "look_cpu_d.h"
#undef D
#undef FN

static __fp16 *g_look_k, *g_look_v;
static float  *g_look_vmax, g_look_ck[256], g_look_cv[256];
static uint32_t g_look_kv, g_look_S, g_look_d;
static size_t g_look_room;
static uint64_t g_look_tag;

void trio_look_cpu(const TrioLook *a, int threads)
{
    if (a->h0 >= a->h1 || a->t0 >= a->t1 || !a->S) return;
    if (threads < 1) threads = 1;
    if (threads > 8) threads = 8;
    const uint32_t blocks = (a->S + 63u) / 64u, tiles = (a->t1 - a->t0 + 31u) / 32u, share = a->nq / a->nkv;
    const uint32_t D = a->d == 256u ? 256u : 128u;
    const size_t room = (size_t)blocks * D * 128u;
    if (room > g_look_room) {
        free(g_look_k); free(g_look_v); free(g_look_vmax);
        g_look_k = (__fp16 *)h3_alloc_aligned(128, room);
        g_look_v = (__fp16 *)h3_alloc_aligned(128, room);
        g_look_vmax = (float *)h3_alloc_aligned(128, room / 4096u);
        g_look_room = room;
        g_look_tag = 0;
    }
    LookJob jobs[8];
    float *ck = g_look_ck, *cv = g_look_cv;
    uint32_t packed = a->tag && a->tag == g_look_tag && a->S == g_look_S && D == g_look_d ? g_look_kv : UINT32_MAX;
    for (uint32_t h = a->h0; h < a->h1; ++h) {
        const uint32_t kv = h / share;
        if (kv != packed) {
            memset(ck, 0, 1024); memset(cv, 0, 1024);
            if (!a->no_center) (D == 256u ? look_center_256 : look_center_128)(a, kv, ck, cv);
            const uint32_t n = (uint32_t)threads < blocks ? (uint32_t)threads : blocks;
            for (uint32_t t = 0, at = 0; t < n; ++t) {
                const uint32_t c = blocks / n + (t < blocks % n ? 1u : 0u);
                jobs[t] = (LookJob){ a, h, kv, g_look_k, g_look_v, g_look_vmax, ck, cv, at, at + c, 1u };
                at += c;
            }
            amx_pool_run(D == 256u ? look_pack_256 : look_pack_128, jobs, sizeof(LookJob), (int)n);
            packed = g_look_kv = kv;
            g_look_tag = a->tag; g_look_S = a->S; g_look_d = D;
        }
        const uint32_t n = (uint32_t)threads < tiles ? (uint32_t)threads : tiles;
        for (uint32_t t = 0; t < n; ++t) jobs[t] = (LookJob){ a, h, kv, g_look_k, g_look_v, g_look_vmax, ck, cv, t, tiles, n };
        amx_pool_run(D == 256u ? look_tiles_256 : look_tiles_128, jobs, sizeof(LookJob), (int)n);
    }
}
