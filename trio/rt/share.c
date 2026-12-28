// share.c - the processor's part of the products while words are written
//
// The GPU multiplies with most of a matrix, the processor with the rest of it, at the same time. Neither calls the other: that would take longer than
// the product. A GPU program writes the input to memory both can see, and then a number next to it; these threads watch the number, multiply, write
// their outputs down and a number next to them, which the GPU program that needs them waits for (share.py).
//
// A product is made of looking things up, as on the GPU (five.py), from the same bytes. There are two ways. For one or two rows the sums of three and of
// two inputs are computed once, in 12 bits, and a byte says which of them an output wants; one instruction looks up 16 of them. 12 bits because 8 would
// be seen in the answers. From three rows on a whole byte is looked up at once, in 16 bits, and what is found there are the sums of four rows. A load
// brings no more than one of these, but these tables stay in a core's first cache, which can do two or three loads in every cycle.
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#ifdef __aarch64__
#include <arm_neon.h>
#else
typedef _Float16 float16_t;
#endif
#ifdef __APPLE__
#include <mach/mach_time.h>
#include <pthread/qos.h>
#endif

enum { SLOTS = 4, FLAGS = 1024, ROWS = 12, POS = 52, TABLES = POS * 96, CHUNKS = 128, BLOCK = POS * 32, MOST = 8, GROUPS = 512, LOG = 4096,
       MANY_ROWS = 3, ENTRIES = 244, STRIPES = 8, PARTS = 16, WIDTH = 112 };      // the second way: from so many rows on; entries of a table; pieces and groups of outputs; blocks of 32 outputs in a group
// The numbers that say something is ready: one for every 1,024 inputs of a row, written by the GPU, and one for the outputs of a slot, written here. Each
// has 128 bytes for itself, because the GPU's cores write theirs at the same time and do not know of each other
#define INPUT(slot, row, block) (S.post + (((slot) * ROWS + (row)) * 32u + (block)) * 32u)
#define OUTPUT(slot) (S.post + (SLOTS * ROWS * 32u + (slot)) * 32u)
#define LOST (S.post + (SLOTS * ROWS * 32u + SLOTS) * 32u)             // from the GPU: it did not wait any longer
#define TOP 1900.0f                        // 30 * 64 - 20: four high parts fit into 8 bits, however they are rounded

// ---------------------------------------------------------------------------------------------------------------------- the arithmetic
#ifdef __aarch64__
void trio_open(const uint8_t *q, uint8_t *lh);                                                             // share.S: 52 bytes for each of 32 outputs -> first three digits, last two
void trio_row(const uint8_t *lh, const int8_t *tables, const float16_t *scales, float step, float *out, const float16_t *others);  // 256 inputs of a row, added to 32 outputs. others: the scales of the second 128
void trio_wide0(const uint8_t *w, const int16_t *t, const float16_t *scales, const float *steps, float *sums, uint64_t blocks, size_t ahead, size_t skip);      // the first 128 of 256 inputs, four rows. skip: bytes from the end of 32 scales to the next ones
void trio_wide1(const uint8_t *w, const int16_t *t, const float16_t *scales, const float *steps, float *sums, uint64_t blocks, size_t ahead, size_t skip);      // the other 128

// x [256] -> for every byte the 27 sums of its first three inputs and the 9 of its last two, high and low parts. Returns what a step of 1 means
static float make_tables(const float16_t *x, int8_t *t)
{
    float v[2][136] = {{0}}, top = 1e-9f;
    for (int g = 0; g < 2; ++g)
        for (int i = 0; i < 128; i += 8) {
            const float16x8_t h = vld1q_f16(x + g * 128 + i);
            vst1q_f32(v[g] + i, vcvt_f32_f16(vget_low_f16(h)));
            vst1q_f32(v[g] + i + 4, vcvt_high_f32_f16(h));
        }
    for (int p = 0; p < POS; ++p) {
        const float *y = v[p / 26] + p % 26 * 5, s = vaddvq_f32(vabsq_f32(vld1q_f32(y))) + fabsf(y[4]);
        if (s > top) top = s;
    }
    const float f = TOP / top;
    static const float d0[8] = {-1, 0, 1, -1, 0, 1, -1, 0}, d1[8] = {-1, -1, -1, 0, 0, 0, 1, 1};           // digits of 0 to 7; 8 is 1, 1
    const float32x4_t d00 = vld1q_f32(d0), d01 = vld1q_f32(d0 + 4), d10 = vld1q_f32(d1), d11 = vld1q_f32(d1 + 4);
    const int16x8_t low = vdupq_n_s16(63), none = vdupq_n_s16(0);
#define ROUND(u, w) vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(u)), vqmovn_s32(vcvtnq_s32_f32(w)))
#define HIGH(u, w) vcombine_s8(vshrn_n_s16(u, 6), vshrn_n_s16(w, 6))
#define LOW(u, w) vcombine_s8(vmovn_s16(vandq_s16(u, low)), vmovn_s16(vandq_s16(w, low)))
    for (int p = 0; p < POS; ++p, t += 96) {
        const float *y = v[p / 26] + p % 26 * 5, last = (y[0] + y[1]) * f;
        const float32x4_t a = vfmaq_n_f32(vmulq_n_f32(d00, y[0] * f), d10, y[1] * f), b = vfmaq_n_f32(vmulq_n_f32(d01, y[0] * f), d11, y[1] * f), z = vdupq_n_f32(y[2] * f);
        const float32x4_t c = vfmaq_n_f32(vmulq_n_f32(d00, y[3] * f), d10, y[4] * f), d = vfmaq_n_f32(vmulq_n_f32(d01, y[3] * f), d11, y[4] * f);
        const float32x4_t e = {last - y[2] * f, last, last + y[2] * f, (y[3] + y[4]) * f};
        const int16x8_t eight = ROUND(e, e);
        int16_t s[48];
        vst1q_s16(s, ROUND(vsubq_f32(a, z), vsubq_f32(b, z)));
        vst1q_s16(s + 9, ROUND(a, b));
        vst1q_s16(s + 18, ROUND(vaddq_f32(a, z), vaddq_f32(b, z)));
        s[8] = vgetq_lane_s16(eight, 0);
        s[17] = vgetq_lane_s16(eight, 1);
        vst1q_s16(s + 26, vsetq_lane_s16(vgetq_lane_s16(eight, 2), none, 0));
        vst1q_s16(s + 32, ROUND(c, d));
        vst1q_s16(s + 40, vsetq_lane_s16(vgetq_lane_s16(eight, 3), none, 0));
        const int16x8x3_t q0 = vld1q_s16_x3(s), q1 = vld1q_s16_x3(s + 24);
        vst1q_s8(t, HIGH(q0.val[0], q0.val[1]));
        vst1q_s8(t + 16, HIGH(q0.val[2], q1.val[0]));
        vst1q_s8(t + 32, LOW(q0.val[0], q0.val[1]));
        vst1q_s8(t + 48, LOW(q0.val[2], q1.val[0]));
        vst1q_s8(t + 64, HIGH(q1.val[1], q1.val[2]));
        vst1q_s8(t + 80, LOW(q1.val[1], q1.val[2]));
    }
    return top / TOP;
}
// 128 inputs of up to four rows -> for each of 26 bytes the 243 sums, four rows next to each other. steps: what 1 means in every row. No sum of the
// first 14 or the last 14 tables can be too large for 16 bits
static void make_wide(const float16_t *x, size_t stride, uint32_t rows, int16_t *t, float *steps)
{
    _Alignas(16) int16_t v[4][136];
    int16x4_t q[136];
    for (uint32_t r = 0; r < 4; ++r) {
        if (r >= rows) { steps[r] = 0; memset(v[r], 0, sizeof v[r]); continue; }
        const float16_t *y = x + r * stride;
        float32x4_t part[3] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)};
        for (int i = 0; i < 128; i += 8) {
            const float32x4_t a = vabsq_f32(vcvt_f32_f16(vld1_f16(y + i))), b = vabsq_f32(vcvt_f32_f16(vld1_f16(y + i + 4)));
            float32x4_t *to = &part[i < 56 ? 0 : i < 72 ? 1 : 2];
            *to = vaddq_f32(*to, vaddq_f32(a, b));
        }
        const float a = vaddvq_f32(part[0]), b = vaddvq_f32(part[2]), top = (a > b ? a : b) + vaddvq_f32(part[1]) + 1e-9f, f = 32000.0f / top;
        steps[r] = top / 32000.0f;
        for (int i = 0; i < 128; i += 8)
            vst1q_s16(v[r] + i, vcombine_s16(vmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vcvt_f32_f16(vld1_f16(y + i)), f))), vmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vcvt_f32_f16(vld1_f16(y + i + 4)), f)))));
        vst1q_s16(v[r] + 128, vdupq_n_s16(0));
    }
    for (int i = 0; i < 136; i += 8) {
        const int16x8_t a = vld1q_s16(v[0] + i), b = vld1q_s16(v[1] + i), c = vld1q_s16(v[2] + i), d = vld1q_s16(v[3] + i);
        const int16x8_t e = vzip1q_s16(a, c), f = vzip2q_s16(a, c), g = vzip1q_s16(b, d), h = vzip2q_s16(b, d);
        vst1q_s16((int16_t *)(q + i), vzip1q_s16(e, g));
        vst1q_s16((int16_t *)(q + i + 2), vzip2q_s16(e, g));
        vst1q_s16((int16_t *)(q + i + 4), vzip1q_s16(f, h));
        vst1q_s16((int16_t *)(q + i + 6), vzip2q_s16(f, h));
    }
    // Two entries at a time. The first three digits make 27 sums, 13 pairs and one more, so two times 27 are 27 pairs: 13, the last with the first, 13
    for (int p = 0; p < 26; ++p, t += ENTRIES * 4) {
#define TWO(a, b) vcombine_s16(a, b)
#define M(k) TWO(m[k], m[k])
#define N(k) TWO(m[k], m[(k) + 1])
        const int16x4_t *y = q + p * 5, zero = vdup_n_s16(0), n0 = vneg_s16(y[0]);
        const int16x8_t a01 = TWO(n0, zero), a12 = TWO(zero, y[0]), a20 = TWO(y[0], n0);
        const int16x4_t s = vadd_s16(y[1], y[2]), d = vsub_s16(y[1], y[2]), m[9] = {vneg_s16(s), vneg_s16(y[2]), d, vneg_s16(y[1]), zero, y[1], vneg_s16(d), y[2], s};
        const int16x8_t even[13] = {vaddq_s16(M(0), a01), vaddq_s16(N(0), a20), vaddq_s16(M(1), a12), vaddq_s16(M(2), a01), vaddq_s16(N(2), a20), vaddq_s16(M(3), a12), vaddq_s16(M(4), a01),
                                    vaddq_s16(N(4), a20), vaddq_s16(M(5), a12), vaddq_s16(M(6), a01), vaddq_s16(N(6), a20), vaddq_s16(M(7), a12), vaddq_s16(M(8), a01)};
        const int16x8_t odd[13] = {vaddq_s16(M(0), a12), vaddq_s16(M(1), a01), vaddq_s16(N(1), a20), vaddq_s16(M(2), a12), vaddq_s16(M(3), a01), vaddq_s16(N(3), a20), vaddq_s16(M(4), a12),
                                   vaddq_s16(M(5), a01), vaddq_s16(N(5), a20), vaddq_s16(M(6), a12), vaddq_s16(M(7), a01), vaddq_s16(N(7), a20), vaddq_s16(M(8), a12)};
        const int16x8_t both = vaddq_s16(TWO(m[8], m[0]), a20);
        const int16x4_t u = vadd_s16(y[3], y[4]), z = vsub_s16(y[3], y[4]), off[10] = {vneg_s16(u), vneg_s16(y[4]), z, vneg_s16(y[3]), zero, y[3], vneg_s16(z), y[4], u, zero};
        int16_t *to = t;
        for (int j = 0;; j += 2) {
            const int16x8_t f = TWO(off[j], off[j]), g = TWO(off[j + 1], off[j + 1]);
#pragma GCC unroll 13
            for (int k = 0; k < 13; ++k, to += 8) vst1q_s16(to, vaddq_s16(even[k], f));
            vst1q_s16(to, vaddq_s16(both, TWO(off[j], off[j + 1])));
            to += 8;
            if (j == 8) break;
#pragma GCC unroll 13
            for (int k = 0; k < 13; ++k, to += 8) vst1q_s16(to, vaddq_s16(odd[k], g));
        }
    }
}
// [n][4] -> the numbers of four rows, in half precision
static void write_wide(const float *sums, uint32_t n, uint32_t rows, float16_t *y, size_t stride)
{
    for (uint32_t i = 0; i < n; i += 8, sums += 32) {
        const float32x4x4_t a = vld4q_f32(sums), b = vld4q_f32(sums + 16);
        for (uint32_t r = 0; r < rows; ++r) vst1q_f16(y + r * stride + i, vcombine_f16(vcvt_f16_f32(a.val[r]), vcvt_f16_f32(b.val[r])));
    }
}
#define PAUSE() __asm__ volatile("yield")
#else
// the same in plain C, for tests on other machines
static void trio_open(const uint8_t *q, uint8_t *lh)
{
    for (int p = 0; p < POS; ++p)
        for (int n = 0; n < 32; ++n) { const uint8_t c = q[p / 4 * 128 + n * 4 + p % 4]; lh[p * 64 + n] = c % 27; lh[p * 64 + 32 + n] = c / 27; }
}
static void trio_row(const uint8_t *lh, const int8_t *t, const float16_t *scales, float step, float *out, const float16_t *others)
{
    for (int n = 0; n < 32; ++n) {
        float a = 0;
        for (int g = 0; g < 2; ++g) {
            int hi = 0, lo = 0;
            for (int p = g * 26; p < g * 26 + 26; ++p) {
                const uint8_t l = lh[p * 64 + n], h = lh[p * 64 + 32 + n];
                hi += t[p * 96 + l] + t[p * 96 + 64 + h];
                lo += t[p * 96 + 32 + l] + t[p * 96 + 80 + h];
            }
            a += (float)(hi * 64 + lo) * (float)(g ? others : scales)[n];
        }
        out[n] += a * step;
    }
}
static float make_tables(const float16_t *x, int8_t *t)
{
    float v[2][136] = {{0}}, top = 1e-9f;
    for (int i = 0; i < 256; ++i) v[i / 128][i % 128] = (float)x[i];
    for (int p = 0; p < POS; ++p) { float s = 0; for (int i = 0; i < 5; ++i) s += fabsf(v[p / 26][p % 26 * 5 + i]); if (s > top) top = s; }
    for (int p = 0; p < POS; ++p, t += 96) {
        const float *y = v[p / 26] + p % 26 * 5;
        for (int k = 0; k < 32; ++k) { const int s = k < 27 ? (int)lrintf(TOP / top * (y[0] * (float)(k % 3 - 1) + y[1] * (float)(k / 3 % 3 - 1) + y[2] * (float)(k / 9 - 1))) : 0; t[k] = (int8_t)(s >> 6); t[32 + k] = (int8_t)(s & 63); }
        for (int k = 0; k < 16; ++k) { const int s = k < 9 ? (int)lrintf(TOP / top * (y[3] * (float)(k % 3 - 1) + y[4] * (float)(k / 3 - 1))) : 0; t[64 + k] = (int8_t)(s >> 6); t[80 + k] = (int8_t)(s & 63); }
    }
    return top / TOP;
}
static void make_wide(const float16_t *x, size_t stride, uint32_t rows, int16_t *t, float *steps)
{
    float v[4][130] = {{0}};
    for (uint32_t r = 0; r < 4; ++r) {
        float a = 0, b = 0;
        for (int i = 0; i < 128 && r < rows; ++i) { v[r][i] = (float)x[r * stride + i]; if (i < 72) a += fabsf(v[r][i]); if (i >= 56) b += fabsf(v[r][i]); }
        steps[r] = r < rows ? ((a > b ? a : b) + 1e-9f) / 32000.0f : 0.0f;
        for (int i = 0; i < 130 && r < rows; ++i) v[r][i] = rintf(v[r][i] / steps[r]);
    }
    for (int p = 0; p < 26; ++p)
        for (int c = 0; c < 243; ++c)
            for (int r = 0; r < 4; ++r) { const float *y = v[r] + p * 5; t[(p * ENTRIES + c) * 4 + r] = (int16_t)(y[0] * (float)(c % 3 - 1) + y[1] * (float)(c / 3 % 3 - 1) + y[2] * (float)(c / 9 % 3 - 1) + y[3] * (float)(c / 27 % 3 - 1) + y[4] * (float)(c / 81 - 1)); }
}
static void trio_wide(int half, const uint8_t *w, const int16_t *t, const float16_t *scales, const float *steps, float *sums, uint64_t blocks, size_t ahead, size_t skip)
{
    (void)ahead;
    for (uint64_t b = 0; b < blocks; ++b, w += BLOCK, scales += 32 + skip / 2)
        for (int n = 0; n < 32; ++n, sums += 4) {
            int a[4] = {0};
            for (int k = 0; k < 26; ++k) { const int p = half * 26 + k; const int16_t *e = t + (k * ENTRIES + w[p / 4 * 128 + n * 4 + p % 4]) * 4; for (int r = 0; r < 4; ++r) a[r] += e[r]; }
            for (int r = 0; r < 4; ++r) sums[r] += (float)a[r] * steps[r] * (float)scales[n];
        }
}
static void trio_wide0(const uint8_t *w, const int16_t *t, const float16_t *scales, const float *steps, float *sums, uint64_t blocks, size_t ahead, size_t skip) { trio_wide(0, w, t, scales, steps, sums, blocks, ahead, skip); }
static void trio_wide1(const uint8_t *w, const int16_t *t, const float16_t *scales, const float *steps, float *sums, uint64_t blocks, size_t ahead, size_t skip) { trio_wide(1, w, t, scales, steps, sums, blocks, ahead, skip); }
static void write_wide(const float *sums, uint32_t n, uint32_t rows, float16_t *y, size_t stride)
{
    for (uint32_t i = 0; i < n; ++i) for (uint32_t r = 0; r < rows; ++r) y[r * stride + i] = (float16_t)sums[i * 4 + r];
}
#include <sched.h>
#define PAUSE() sched_yield()
#endif

static uint64_t now(void)
{
#ifdef __APPLE__
    static mach_timebase_info_data_t b;
    if (!b.denom) mach_timebase_info(&b);
    return mach_absolute_time() * b.numer / b.denom;
#else
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000u + (uint64_t)t.tv_nsec;
#endif
}

// ---------------------------------------------------------------------------------------------------------------------- the threads
typedef struct { const uint8_t *w; const float16_t *s; uint32_t K, N, slot, kind, apart; } Product;      // apart: scales for 256 inputs and 32 outputs: 64, or 32 if both halves have the same (five.py)
typedef struct { uint32_t base, rows, take[8], last; } Turn;             // a step: its products have the numbers base, base + 1, ...; take: how many blocks of 32 outputs, the last ones of a matrix, are ours; last: our last product
typedef struct { const Product *p; uint32_t number, rows, tasks, units, first, count, each, parts, last, wide, whole, split; } Job;      // a unit: `each` blocks of outputs, one part of the inputs. wide: the second way, for four rows of a group of outputs. There, `whole` units are 128 inputs for all outputs of a group, the others are for one of `split` pieces of them
typedef struct { uint64_t seen, done; uint32_t number, rows; } Note;

static struct {
    _Atomic uint32_t *post;                                              // what the GPU says, what we say
    float16_t *box;
    uint32_t x[SLOTS], y[SLOTS];                                         // where the inputs and the outputs of a slot begin: a row is as long as the product's own
    Product products[FLAGS];
    uint32_t count;                                                      // products of a step
    Turn turns[64];
    int threads, wanted;
    uint32_t ahead, soon, pause;                                         // so many blocks of 32 outputs further on the weights are asked for; so many products ahead when there is nothing to do, but not before `pause` us
    pthread_t id[16];
    pthread_mutex_t lock;
    pthread_cond_t wake;
    int asleep;
    volatile int stop;
    _Atomic int touched;                                                 // threads that have seen their part of the weights
    _Atomic uint32_t newest, finished;                                   // the last step that was announced, the last one that is over
    _Atomic uint64_t stirred;                                            // when something happened last
    Job job[8];
    // which job << 44 | how many tasks it has << 32 | which one is next. In one number, because a thread can be stopped by the system at any place for longer
    // than several jobs take: what it holds then has to be right without looking at a job that may be another one by now
    _Alignas(128) _Atomic uint64_t tables;
    _Alignas(128) _Atomic uint64_t units;
    struct { _Alignas(128) _Atomic uint64_t next; } list[16];            // the same for units of the second way: every thread has its own, and takes from the others when they are done
    _Alignas(128) _Atomic uint32_t left;
    _Atomic uint32_t current;                                            // the product that was begun last
    _Alignas(128) _Atomic uint32_t ready[CHUNKS / 4][ROWS];
    float step[CHUNKS][ROWS];
    struct { _Alignas(128) atomic_flag busy; uint32_t done; float sum[ROWS][MOST * 32]; } group[GROUPS];      // where the parts of the inputs come together
    struct { _Alignas(128) atomic_flag busy; uint32_t done; } stripe[PARTS][STRIPES];                          // the same for the second way: groups of outputs of four rows, in pieces
    float *sums;                                                         // [PARTS][WIDTH * 32][4]
    int8_t *t;                                                           // [CHUNKS][ROWS][TABLES]
    Note notes[LOG];
    _Atomic uint32_t noted;
    uint64_t seen;
    struct { _Alignas(128) _Atomic uint32_t what; _Atomic uint32_t number, place; } where[16];      // what every thread is doing, for share_state()
    _Atomic int caught;                                                  // something took far too long, and this is how it was the last time:
    _Atomic uint64_t shot;
    uint32_t snap[16 + 16 * 3 + SLOTS + SLOTS * ROWS * 32];
} S = {.lock = PTHREAD_MUTEX_INITIALIZER, .wake = PTHREAD_COND_INITIALIZER, .asleep = 1};

enum { IDLE = 0, FOR_INPUT = 1, TABLES_NOW = 2, FOR_TABLES = 3, MULTIPLYING = 4, FOR_SUM = 5, ASLEEP = 6 };
static _Thread_local uint32_t self_;
static void at(uint32_t what, uint32_t number, uint32_t place)
{
    atomic_store_explicit(&S.where[self_].number, number, memory_order_relaxed);
    atomic_store_explicit(&S.where[self_].place, place, memory_order_relaxed);
    atomic_store_explicit(&S.where[self_].what, what, memory_order_relaxed);
}
#define JOB(v) ((uint32_t)((v) >> 44))
#define MANY(v) ((uint32_t)((v) >> 32) & 4095u)

// what is going on: newest step, last one that is over, asleep, units left, job, units and tables given out, threads, for how many us nothing has
// happened; then (what, number, place) for every thread; what we said about every slot, and what the GPU said
static void picture(uint32_t *to)
{
    const uint64_t u = atomic_load(&S.units), t = atomic_load(&S.tables);
    const uint32_t head[16] = {atomic_load(&S.newest), atomic_load(&S.finished), (uint32_t)S.asleep, atomic_load(&S.left), JOB(u), (uint32_t)u, (uint32_t)t, MANY(u) << 16 | MANY(t), (uint32_t)S.threads,
                               (uint32_t)((now() - atomic_load(&S.stirred)) / 1000u)};
    memcpy(to, head, sizeof head);
    to += 16;
    for (int i = 0; i < 16; ++i, to += 3) { to[0] = atomic_load(&S.where[i].what); to[1] = atomic_load(&S.where[i].number); to[2] = atomic_load(&S.where[i].place); }
    for (uint32_t s = 0; s < SLOTS; ++s) *to++ = atomic_load(OUTPUT(s));
    for (uint32_t i = 0; i < SLOTS * ROWS * 32; ++i) *to++ = atomic_load(S.post + i * 32u);
}

static void stuck(void)                                                  // whoever waits asks from time to time
{
    const uint64_t s = atomic_load_explicit(&S.stirred, memory_order_relaxed);
    if (now() - s < 60000000u || atomic_load(LOST) || atomic_exchange(&S.shot, s) == s) return;
    picture(S.snap);
    atomic_store(&S.caught, 1);
}

static int build(void)                                                   // tables for 1024 inputs of a row; 0 if there is nothing left to do
{
    const uint64_t v = atomic_fetch_add_explicit(&S.tables, 1, memory_order_acq_rel);
    const uint32_t i = (uint32_t)v;
    if (i >= MANY(v)) return 0;
    const Job *j = &S.job[JOB(v) & 7];                                   // it cannot be over as long as this task is not done
    const uint32_t block = i / j->rows, row = i % j->rows, slot = j->p->slot;
    at(FOR_INPUT, j->number, row << 16 | block);
    for (uint32_t n = 1; atomic_load_explicit(INPUT(slot, row, block), memory_order_acquire) != j->number; ++n) { if (S.stop) return 0; if (n % 4096u) PAUSE(); else stuck(); }
    at(TABLES_NOW, j->number, row << 16 | block);
    const float16_t *x = S.box + S.x[slot] + (size_t)row * j->p->K + block * 1024u;
    for (uint32_t c = block * 4; c < block * 4 + 4; ++c, x += 256) S.step[c][row] = make_tables(x, S.t + ((size_t)c * ROWS + row) * TABLES);
    atomic_store_explicit(&S.ready[block][row], j->number, memory_order_release);
    return 1;
}

static void finish(const Job *j)
{
    atomic_thread_fence(memory_order_seq_cst);
    atomic_store_explicit(OUTPUT(j->p->slot), j->number, memory_order_seq_cst);
    const uint64_t t = now();
    S.notes[atomic_fetch_add_explicit(&S.noted, 1, memory_order_relaxed) % LOG] = (Note){S.seen, t, j->number, j->rows};
    atomic_store_explicit(&S.stirred, t, memory_order_relaxed);
    if (j->last) atomic_store_explicit(&S.finished, j->number & ~(uint32_t)(FLAGS - 1), memory_order_release);
}

// The second way. A thread has tables and sums of its own. As long as it gets units of the same group (the same outputs, four of the rows), it adds them to
// its sums; then these are added to what the others have, piece by piece, and whoever comes last with a piece writes it down
static _Thread_local struct { int16_t *t; float *sums; const Job *j; uint32_t id, units; } my;

// how a product is cut into units. A unit is 128 inputs of four rows, and as many outputs as possible, because the tables have to be made for each. The last
// ones are smaller, two or more for every thread, so that all are done at the same time
static Job plan(const Product *p, uint32_t number, uint32_t rows, uint32_t take, uint32_t last)
{
    const uint32_t groups = (take + WIDTH - 1) / WIDTH, H = p->K / 128, sets = (rows + 3) / 4, T = (uint32_t)S.threads, whole = (H - 1) / T * T, split = (2 * T + H - whole - 1) / (H - whole), parts = whole + (H - whole) * split;
    return (Job){p, number, rows, 0, sets * groups * parts, p->N / 32 - take, take, (take + groups - 1) / groups, parts, last, 1, whole, split};
}

typedef struct { uint32_t id, set, h, b0, n, lo, hi; } Place;            // which group, its first row, which 128 inputs, its first block of outputs and how many, which of them
static Place where(const Job *j, uint32_t i)
{
    const uint32_t id = i / j->parts, u = i % j->parts, more = u < j->whole ? 0 : u - j->whole, groups = (j->count + j->each - 1) / j->each, b0 = id % groups * j->each, n = b0 + j->each < j->count ? j->each : j->count - b0;
    const int all = u < j->whole;
    return (Place){id, id / groups * 4, all ? u : j->whole + more / j->split, b0, n, all ? 0 : n * (more % j->split) / j->split, all ? n : n * (more % j->split + 1) / j->split};
}

static void join(void)
{
    const Job *j = my.j;
    const Product *p = j->p;
    const uint32_t B = p->N / 32, groups = (j->count + j->each - 1) / j->each, set = my.id / groups * 4, b0 = my.id % groups * j->each, n = b0 + j->each < j->count ? j->each : j->count - b0;
    const uint32_t rows = j->rows - set < 4 ? j->rows - set : 4;
    float *all = S.sums + (size_t)my.id * WIDTH * 128;
    for (uint32_t i = 0; i < STRIPES; ++i) {
        const uint32_t k = (i + self_) % STRIPES, lo = n * k / STRIPES * 128, hi = n * (k + 1) / STRIPES * 128;
        at(FOR_SUM, j->number, my.id << 16 | k);
        while (atomic_flag_test_and_set_explicit(&S.stripe[my.id][k].busy, memory_order_acquire)) PAUSE();
        if (S.stripe[my.id][k].done) for (uint32_t x = lo; x < hi; ++x) all[x] += my.sums[x];
        else memcpy(all + lo, my.sums + lo, (hi - lo) * 4);
        const int last = (S.stripe[my.id][k].done += my.units) == j->parts;
        if (last) S.stripe[my.id][k].done = 0;
        atomic_flag_clear_explicit(&S.stripe[my.id][k].busy, memory_order_release);
        if (!last) continue;
        write_wide(all + lo, (hi - lo) / 4, rows, S.box + S.y[p->slot] + (size_t)set * p->N + (B - j->count + b0) * 32 + lo / 4, p->N);
        if (atomic_fetch_sub_explicit(&S.left, 1, memory_order_acq_rel) == 1) finish(j);
    }
    my.units = 0;
}

static int wide(const Job *j, uint32_t i)
{
    const Product *p = j->p;
    const Place a = where(j, i);
    const uint32_t B = p->N / 32, half = a.h % 2, rows = j->rows - a.set < 4 ? j->rows - a.set : 4;
    float steps[4];
    at(FOR_INPUT, j->number, a.set << 16 | a.h / 8);
    for (uint32_t r = a.set, turns = 0; r < a.set + rows; ++r)
        while (atomic_load_explicit(INPUT(p->slot, r, a.h / 8), memory_order_acquire) != j->number) { if (S.stop) return 0; if (++turns % 4096u) PAUSE(); else stuck(); }
    at(MULTIPLYING, j->number, i);
    const uint32_t soon = a.hi - a.lo < S.ahead ? a.hi - a.lo : S.ahead;
    const size_t place = (size_t)(a.h / 2) * B + (B - j->count + a.b0 + a.lo);
    const uint8_t *w = p->w + place * BLOCK;
    my.j = j;
    my.id = a.id;
    if (S.ahead >= 1000) { ++my.units; return 1; }                       // for tests: what does the GPU do if we do nothing?
    // While the GPU works, memory needs a long time to answer. So we ask for the first weights before the tables are made, and then always for some further on
    for (uint32_t b = 0; b < soon; ++b) for (uint32_t l = 6 * half; l < 7 + 6 * half; ++l) __builtin_prefetch(w + b * BLOCK + l * 128);
    make_wide(S.box + S.x[p->slot] + (size_t)a.set * p->K + a.h * 128, p->K, rows, my.t, steps);
    if (!my.units) memset(my.sums, 0, a.n * 512);
    for (uint32_t b = a.lo; b < a.hi;) {                                 // the last ones have been asked for
        const uint32_t some = b + soon < a.hi ? a.hi - soon - b : a.hi - b;
        const size_t ahead = b + soon < a.hi ? soon * BLOCK : 0;
        (half ? trio_wide1 : trio_wide0)(w + (b - a.lo) * BLOCK, my.t, p->s + (place + b - a.lo) * p->apart + half * (p->apart - 32), steps, my.sums + b * 128, some, ahead, (p->apart - 32) * 2);
        b += some;
    }
    ++my.units;
    return 1;
}

static int next(void)                                                    // a unit of the second way: one of ours, or one of somebody who has not come to it yet
{
    const uint32_t T = (uint32_t)S.threads;
    for (uint32_t k = 0; k < T; ++k) {
        const uint32_t who = (self_ + k) % T;
        const uint64_t w = atomic_load_explicit(&S.list[who].next, memory_order_acquire);
        if ((uint32_t)w >= MANY(w)) continue;
        const uint64_t v = atomic_fetch_add_explicit(&S.list[who].next, 1, memory_order_acq_rel);
        if ((uint32_t)v >= MANY(v)) continue;
        const Job *j = &S.job[JOB(v) & 7];                               // it cannot be over as long as this unit is not done
        const uint32_t i = who + (uint32_t)v * T;
        if (my.units && my.id != i / j->parts) join();
        return wide(j, i);
    }
    if (my.units) join();
    return 0;
}

// Nothing to do: the GPU is adding up, or doing one of the small things between two products, and does not need the memory. So this is the time to bring the
// weights of our next units into the cache. A few at a time, so that a new product does not wait. Returns 0 if there is nothing to bring
static int prepare(void)
{
    static _Thread_local struct { Job j; uint32_t number, u, b, sum; } c;
    const uint32_t now_ = atomic_load_explicit(&S.current, memory_order_acquire), base = now_ & ~(uint32_t)(FLAGS - 1);
    if (!S.soon || !now_ || S.ahead >= 1000) return 0;
    if (S.pause && now() - atomic_load_explicit(&S.stirred, memory_order_relaxed) < S.pause * 1000u) return 1;
    if ((int32_t)(c.number - now_) <= 0 || c.number - base >= 2 * FLAGS) { c.number = now_; c.j.units = 0; c.u = self_; c.b = 0; }
    while (c.u >= c.j.units) {                                           // this one is done: the next product of this step, or the first ones of the step after it
        uint32_t n = c.number + 1;
        if ((n & (FLAGS - 1)) >= S.count) n = (n & ~(uint32_t)(FLAGS - 1)) + FLAGS;
        const uint32_t far = n - now_ < FLAGS && (n & ~(uint32_t)(FLAGS - 1)) == base ? n - now_ : n - base - FLAGS + S.count - (now_ - base);
        if (far > S.soon) return 0;
        const Turn *t = &S.turns[(n / FLAGS) % 64];
        const Product *p = &S.products[n & (FLAGS - 1)];
        if (t->base != (n & ~(uint32_t)(FLAGS - 1)) || t->rows < MANY_ROWS) return 0;
        const uint32_t B = p->N / 32, take = t->take[p->kind] < B ? t->take[p->kind] : B;
        c.number = n;
        c.u = self_;
        c.b = 0;
        if (take) c.j = plan(p, n, t->rows, take, 0); else c.j.units = 0;
    }
    const Place a = where(&c.j, c.u);
    const Product *p = c.j.p;
    const uint32_t b = a.lo + c.b, half = a.h % 2;
    if (b < a.hi) {
        const size_t place = (size_t)(a.h / 2) * (p->N / 32) + (p->N / 32 - c.j.count + a.b0 + b);
        const volatile uint8_t *w = p->w + place * BLOCK + half * 768;
        for (uint32_t l = 0; l < 7; ++l) c.sum += w[l * 128];
        c.sum += *(const volatile uint8_t *)(p->s + place * p->apart + half * (p->apart - 32));
        ++c.b;
        return 1;
    }
    c.u += (uint32_t)S.threads;
    c.b = 0;
    return 1;
}

static int unit(uint32_t *last)                                          // a few outputs of all rows, from all inputs or a part of them
{
    const uint64_t v = atomic_fetch_add_explicit(&S.units, 1, memory_order_acq_rel);
    const uint32_t i = (uint32_t)v;
    *last = JOB(v);
    const Job *j = &S.job[JOB(v) & 7];
    if (i >= MANY(v)) return 0;
    const Product *p = j->p;
    const uint32_t g = i / j->parts, part = i % j->parts, inputs = p->K / 1024, rows = j->rows, B = p->N / 32;
    const uint32_t b0 = j->first + g * j->each, end = j->first + j->count, n = b0 + j->each < end ? j->each : end - b0;
    _Alignas(128) float mine[ROWS][MOST * 32];
    _Alignas(128) uint8_t lh[POS * 64];
    uint32_t turns = 0;
    for (uint32_t r = 0; r < rows; ++r) memset(mine[r], 0, n * 128);
    for (uint32_t c = part * inputs / j->parts * 4, to = (part + 1) * inputs / j->parts * 4; c < to; ++c) {
        if (c % 4 == 0)
            for (uint32_t r = 0; r < rows; ++r, at(MULTIPLYING, j->number, i))
                while (atomic_load_explicit(&S.ready[c / 4][r], memory_order_acquire) != j->number) { if (S.stop) return 0; if (!build()) { at(FOR_TABLES, j->number, r << 16 | c / 4); if (++turns % 4096u) PAUSE(); else stuck(); } }
        const uint8_t *w = p->w + ((size_t)c * B + b0) * BLOCK;
        const float16_t *s = p->s + ((size_t)c * B + b0) * p->apart;
        for (uint32_t b = 0; b < n; ++b, w += BLOCK, s += p->apart) {
            for (uint32_t k = 0; k < BLOCK; k += 128) __builtin_prefetch(w + (size_t)B * BLOCK + k);
            __builtin_prefetch(s + (size_t)B * p->apart);
            trio_open(w, lh);
            for (uint32_t r = 0; r < rows; ++r) trio_row(lh, S.t + ((size_t)c * ROWS + r) * TABLES, s, S.step[c][r], mine[r] + b * 32, s + p->apart - 32);
        }
    }
    float (*sum)[MOST * 32] = mine;
    if (j->parts > 1) {                                                  // whoever comes last writes it down
        at(FOR_SUM, j->number, g);
        while (atomic_flag_test_and_set_explicit(&S.group[g].busy, memory_order_acquire)) PAUSE();
        sum = S.group[g].sum;
        const uint32_t before = S.group[g].done++;
        for (uint32_t r = 0; r < rows; ++r)
            for (uint32_t k = 0; k < n * 32; ++k) sum[r][k] = before ? sum[r][k] + mine[r][k] : mine[r][k];
        if (before + 1 < j->parts) sum = 0; else S.group[g].done = 0;
        atomic_flag_clear_explicit(&S.group[g].busy, memory_order_release);
    }
    if (sum)
        for (uint32_t r = 0; r < rows; ++r) {
            float16_t *y = S.box + S.y[p->slot] + (size_t)r * p->N + b0 * 32;
            for (uint32_t k = 0; k < n * 32; ++k) y[k] = (float16_t)sum[r][k];
        }
    if (atomic_fetch_sub_explicit(&S.left, 1, memory_order_acq_rel) == 1) finish(j);
    return 1;
}

static int look(uint32_t *seen)                                          // the first thread: is there a new product?
{
    if (atomic_load_explicit(&S.left, memory_order_acquire)) return 0;   // the others are not done with the last one
    // The GPU does what it can without our part of a product, and may say that a part of the next input is ready. If the system stops this thread between
    // looking at two slots, it could see the second product and not the first, and both sides would wait for each other. So: when there is something,
    // look at all of them again, and take the first one
    uint32_t s = SLOTS, v = 0;
    for (uint32_t k = 0; k < SLOTS; ++k) if (atomic_load_explicit(INPUT(k, 0, 0), memory_order_acquire) != seen[k]) s = k;
    if (s == SLOTS) return 0;
    atomic_thread_fence(memory_order_seq_cst);
    for (uint32_t k = 0; k < SLOTS; ++k) {
        const uint32_t a = atomic_load_explicit(INPUT(k, 0, 0), memory_order_acquire);
        if (a != seen[k] && (!v || (int32_t)(a - v) < 0)) { v = a; s = k; }
    }
    seen[s] = v;
    const uint32_t base = v & ~(uint32_t)(FLAGS - 1), what = v & (FLAGS - 1);
    const Turn *t = &S.turns[(base / FLAGS) % 64];
    if (!v || t->base != base || what >= S.count) return 1;
    const Product *p = &S.products[what];
    const uint32_t B = p->N / 32, take = t->take[p->kind] < B ? t->take[p->kind] : B;
    if (!take) return 1;
    const uint32_t q = (JOB(atomic_load_explicit(&S.units, memory_order_relaxed)) + 1) & 0xfffffu;
    Job *j = &S.job[q & 7];
    if (t->rows >= MANY_ROWS) *j = plan(p, v, t->rows, take, what == t->last);
    else {
        // a unit should take some 20 to 30 us: 1,024 inputs of 4 rows and 32 outputs are 1.7 us. A few blocks at a time, because each needs all the tables
        const uint32_t inputs = p->K / 1024, parts = (inputs + 5) / 6;
        uint32_t each = 70u * parts / (inputs * (t->rows + 1u));
        each = each < 1 ? 1 : each > MOST ? MOST : each;
        while ((take + each - 1) / each > GROUPS) ++each;
        *j = (Job){p, v, t->rows, inputs * t->rows, (take + each - 1) / each * parts, B - take, take, each, parts, what == t->last, 0, 0, 0};
    }
    S.seen = now();
    atomic_store_explicit(&S.stirred, S.seen, memory_order_relaxed);
    atomic_store_explicit(&S.left, j->wide ? j->units / j->parts * STRIPES : j->units, memory_order_relaxed);
    atomic_store_explicit(&S.current, v, memory_order_release);
    for (uint32_t k = 0, T = (uint32_t)S.threads; k < T; ++k) atomic_store_explicit(&S.list[k].next, (uint64_t)q << 44 | (uint64_t)(j->wide ? (j->units + T - 1 - k) / T : 0) << 32, memory_order_release);
    atomic_store_explicit(&S.tables, (uint64_t)q << 44 | (uint64_t)j->tasks << 32, memory_order_release);
    atomic_store_explicit(&S.units, (uint64_t)q << 44 | (uint64_t)(j->wide ? 0 : j->units) << 32, memory_order_release);
    return 1;
}

// The first look at a page of memory takes a millionth of a second or more, and there are 100,000 of them: not in the middle of a step
static void touch(uint32_t me)
{
    const size_t page = (size_t)sysconf(_SC_PAGESIZE);
    volatile uint8_t sum = 0;
    for (uint32_t i = 0; i < S.count; ++i) {
        const Product *p = &S.products[i];
        const uint32_t B = p->N / 32, first = p->kind ? B * 5 / 9 : 0;      // share.py: kind 0 can be ours as a whole
        for (uint32_t c = me; c < p->K / 256; c += (uint32_t)S.wanted) {
            const uint8_t *w = p->w + ((size_t)c * B + first) * BLOCK, *s = (const uint8_t *)(p->s + ((size_t)c * B + first) * p->apart);
            for (size_t at = 0; at < (size_t)(B - first) * BLOCK; at += page) sum += w[at];
            for (size_t at = 0; at < (size_t)(B - first) * p->apart * 2; at += page) sum += s[at];
        }
    }
    atomic_fetch_add(&S.touched, 1);
}

static void *work(void *arg)
{
    const int first = !arg;
    uint32_t last = 0, seen[SLOTS] = {0}, idle = 0;
#ifdef __APPLE__
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
    pthread_setname_np("trio share");
#endif
    self_ = (uint32_t)(long)arg;
    if (posix_memalign((void **)&my.t, 16384, 26 * ENTRIES * 8 + 64) || posix_memalign((void **)&my.sums, 16384, WIDTH * 512)) return 0;
    memset(my.t, 0, 26 * ENTRIES * 8);
    memset(my.sums, 0, WIDTH * 512);
    touch((uint32_t)(long)arg);
    while (!S.stop) {
        if (JOB(atomic_load_explicit(&S.units, memory_order_acquire)) != last) {
            while (build()) {}
            while (next()) {}
            while (unit(&last)) {}
            at(IDLE, last, 0);
            idle = 0;
            continue;
        }
        if (first && look(seen)) continue;
        if (prepare()) continue;
        if (++idle % 256) { PAUSE(); continue; }
        if (now() - atomic_load_explicit(&S.stirred, memory_order_relaxed) < 300000u) continue;
        if (atomic_load(&S.newest) != atomic_load(&S.finished)) stuck();
        // nothing to do. When a step is over, or announced and does not come, these threads should not cost anything
        pthread_mutex_lock(&S.lock);
        at(ASLEEP, last, 0);
        while (!S.stop) {
            if (!first) {
                if (!S.asleep) break;
                pthread_cond_wait(&S.wake, &S.lock);
                continue;
            }
            const uint64_t t = now(), s = atomic_load_explicit(&S.stirred, memory_order_relaxed), quiet = t > s ? t - s : 0;
            const int over = atomic_load_explicit(&S.newest, memory_order_acquire) == atomic_load_explicit(&S.finished, memory_order_acquire);
            if (quiet < (over ? 300000u : 2000000000u)) {
                if (S.asleep) { S.asleep = 0; pthread_cond_broadcast(&S.wake); }
                break;
            }
            S.asleep = 1;
            if (over || quiet > 60000000000u) { pthread_cond_wait(&S.wake, &S.lock); continue; }
            struct timespec until;                                       // look from time to time
            clock_gettime(CLOCK_REALTIME, &until);
            until.tv_nsec += 3000000;
            if (until.tv_nsec >= 1000000000) { until.tv_nsec -= 1000000000; ++until.tv_sec; }
            pthread_cond_timedwait(&S.wake, &S.lock, &until);
            for (uint32_t k = 0; k < SLOTS; ++k)
                if (atomic_load_explicit(INPUT(k, 0, 0), memory_order_acquire) != seen[k]) atomic_store_explicit(&S.stirred, now(), memory_order_relaxed);
        }
        pthread_mutex_unlock(&S.lock);
        at(IDLE, last, 0);
        idle = 0;
    }
    free(my.t);
    free(my.sums);
    return 0;
}

void share_stop(void)
{
    pthread_mutex_lock(&S.lock);
    S.stop = 1;
    pthread_cond_broadcast(&S.wake);
    pthread_mutex_unlock(&S.lock);
    for (int i = 0; i < S.threads; ++i) pthread_join(S.id[i], 0);
    S.threads = 0;
}

void share_tune(uint32_t ahead, uint32_t soon, uint32_t pause) { S.ahead = ahead; S.soon = soon; S.pause = pause; }

// post, box: memory the GPU sees too. x, y: for every slot. products [count]: in the order they come in a step. Again with others: only while nothing runs
int share_start(uint32_t *post, float16_t *box, const uint32_t *x, const uint32_t *y, const Product *products, uint32_t count, int threads)
{
    if (!count || count > FLAGS || threads < 1) return 1;
    share_stop();
    S.post = (_Atomic uint32_t *)post;
    S.box = box;
    memcpy(S.x, x, sizeof S.x);
    memcpy(S.y, y, sizeof S.y);
    memcpy(S.products, products, count * sizeof *products);
    S.count = count;
    if (!S.t && posix_memalign((void **)&S.t, 16384, (size_t)CHUNKS * ROWS * TABLES)) return 2;
    if (!S.sums && posix_memalign((void **)&S.sums, 16384, (size_t)PARTS * WIDTH * 512)) return 2;
    memset(S.turns, 0, sizeof S.turns);
    memset((void *)S.ready, 0, sizeof S.ready);
    atomic_store(&S.left, 0);
    atomic_store(&S.tables, 0);
    atomic_store(&S.units, 0);
    atomic_store(&S.current, 0);
    for (int k = 0; k < 16; ++k) atomic_store(&S.list[k].next, 0);
    atomic_store(&S.finished, atomic_load(&S.newest));
    atomic_store(&S.caught, 0);
    for (int g = 0; g < GROUPS; ++g) { atomic_flag_clear(&S.group[g].busy); S.group[g].done = 0; }
    for (int g = 0; g < PARTS; ++g) for (int k = 0; k < STRIPES; ++k) { atomic_flag_clear(&S.stripe[g][k].busy); S.stripe[g][k].done = 0; }
    S.stop = 0;
    S.asleep = 1;
    if (!S.ahead) { S.ahead = 4; S.soon = 4; }                           // measured on an M1 Pro: 63 ms a step instead of 64.5
    S.wanted = threads > 16 ? 16 : threads;
    atomic_store(&S.touched, 0);
    for (long i = 0; i < threads && i < 16; ++i) { if (pthread_create(&S.id[i], 0, work, (void *)i)) return 3; S.threads = (int)i + 1; }
    while (atomic_load(&S.touched) < S.threads) { struct timespec t = {0, 1000000}; nanosleep(&t, 0); }
    return 0;
}

// a step will come: how many rows it has and what is ours. The threads wake up
void share_turn(uint32_t base, uint32_t rows, const uint32_t *take)
{
    Turn *t = &S.turns[(base / FLAGS) % 64];
    t->rows = rows;
    memcpy(t->take, take, sizeof t->take);
    for (t->last = S.count; t->last && !take[S.products[t->last - 1].kind];) --t->last;
    if (!t->last--) return;                                              // nothing for us
    t->base = base;
    atomic_store_explicit(&S.stirred, now(), memory_order_relaxed);
    atomic_store_explicit(&S.newest, base, memory_order_release);
    pthread_mutex_lock(&S.lock);
    if (S.asleep) { S.asleep = 0; pthread_cond_broadcast(&S.wake); }
    pthread_mutex_unlock(&S.lock);
}

// the last products: when their input was there, when we were done (ns), number, rows. Returns how many
uint32_t share_notes(Note *to, uint32_t most)
{
    const uint32_t n = atomic_load(&S.noted), k = n < most ? n : most, c = k < LOG ? k : LOG;
    for (uint32_t i = 0; i < c; ++i) to[i] = S.notes[(n - c + i) % LOG];
    return c;
}

// how it is now (picture() says what is where), or how it was when something took far too long; then it is forgotten. Returns whether that was so
int share_state(uint32_t *to)
{
    if (!atomic_load(&S.caught)) { picture(to); return 0; }
    memcpy(to, S.snap, sizeof S.snap);
    atomic_store(&S.caught, 0);
    return 1;
}

// for tests: one product without the GPU. x [rows][K], y [rows][N]: the last `take` blocks of outputs
void share_once(const Product *p, const float16_t *x, float *y, uint32_t rows, uint32_t take)
{
    int8_t *t = malloc((size_t)rows * TABLES);
    float step[ROWS];
    uint8_t lh[POS * 64];
    const uint32_t B = p->N / 32;
    for (uint32_t r = 0; r < rows; ++r) memset(y + (size_t)r * p->N + (B - take) * 32, 0, (size_t)take * 128);
    for (uint32_t c = 0; c < p->K / 256; ++c) {
        for (uint32_t r = 0; r < rows; ++r) step[r] = make_tables(x + (size_t)r * p->K + c * 256, t + (size_t)r * TABLES);
        for (uint32_t b = B - take; b < B; ++b) {
            trio_open(p->w + ((size_t)c * B + b) * BLOCK, lh);
            for (uint32_t r = 0; r < rows; ++r) trio_row(lh, t + (size_t)r * TABLES, p->s + ((size_t)c * B + b) * p->apart, step[r], y + (size_t)r * p->N + b * 32, p->s + ((size_t)c * B + b) * p->apart + p->apart - 32);
        }
    }
    free(t);
}
