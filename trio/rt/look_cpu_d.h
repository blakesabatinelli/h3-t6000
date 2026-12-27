// The part of look_cpu.c that depends on how wide a head is: included once for every width, with D and FN(name) set
// one row of a head: to 32 bits, normalized and turned if asked
static inline void FN(row_in)(const uint16_t *x, int bf16, const __fp16 *norm, float eps, const float *cs, const float *sn, uint32_t turned, float *y)
{
    float32x4_t ss = vdupq_n_f32(0.0f), s2 = ss;
    for (uint32_t d = 0; d < D; d += 8u) {
        float32x4_t a, b;
        load8(x + d, bf16, &a, &b);
        ss = vfmaq_f32(ss, a, a);
        s2 = vfmaq_f32(s2, b, b);
        vst1q_f32(y + d, a);
        vst1q_f32(y + d + 4u, b);
    }
    if (norm) {
        const float r = 1.0f / sqrtf(vaddvq_f32(vaddq_f32(ss, s2)) / (float)D + eps);
        for (uint32_t d = 0; d < D; d += 4u) vst1q_f32(y + d, vmulq_f32(vmulq_n_f32(vld1q_f32(y + d), r), vcvt_f32_f16(vld1_f16(norm + d))));
    }
    if (cs) {
        const uint32_t half = turned / 2u;
        for (uint32_t d = 0; d < half; d += 4u) {
            const float32x4_t a = vld1q_f32(y + d), b = vld1q_f32(y + half + d), c = vld1q_f32(cs + d), s = vld1q_f32(sn + d);
            vst1q_f32(y + d,        vfmsq_f32(vmulq_f32(a, c), b, s));
            vst1q_f32(y + half + d, vfmaq_f32(vmulq_f32(b, c), a, s));
        }
    }
}

static inline void FN(key_row)(const TrioLook *a, uint32_t kv, uint32_t s, float *y)
{
    const int turn = a->cos && !a->keys_ready;
    FN(row_in)(a->K + (size_t)kv * a->k_head + (size_t)s * a->k_row, a->bf16, a->keys_ready ? NULL : a->k_norm, a->eps, turn ? a->cos + (size_t)s * a->angle_row : NULL,
           turn ? a->sin + (size_t)s * a->angle_row : NULL, a->turned, y);
}

// blocks of 64 keys in the matrix unit's order
static void *FN(look_pack)(void *arg)
{
    const LookJob *j = (const LookJob *)arg;
    const TrioLook *a = j->a;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    __attribute__((aligned(128))) __fp16 tk[64 * D];
    for (uint32_t kt = j->begin; kt < j->end; ++kt) {
        const uint32_t k0 = kt * 64u, n = a->S - k0 < 64u ? a->S - k0 : 64u;
        __fp16 *kd = j->Kp + (size_t)kt * D * 64u, *vd = j->Vp + (size_t)kt * D * 64u;
        float32x4_t top = vdupq_n_f32(0.0f);
        for (uint32_t c = 0; c < n; ++c) {
            float y[D];
            FN(key_row)(a, j->kv, k0 + c, y);
            for (uint32_t d = 0; d < D; d += 8u)
                vst1q_f16(tk + c * D + d, vcombine_f16(vcvt_f16_f32(vsubq_f32(vld1q_f32(y + d),      vld1q_f32(j->ck + d))),
                                                          vcvt_f16_f32(vsubq_f32(vld1q_f32(y + d + 4u), vld1q_f32(j->ck + d + 4u)))));
            const uint16_t *v = a->V + (size_t)j->kv * a->v_head + (size_t)(k0 + c) * a->v_row;
            for (uint32_t d = 0; d < D; d += 8u) {
                float32x4_t x, z;
                load8(v + d, a->bf16, &x, &z);
                x = vsubq_f32(x, vld1q_f32(j->cv + d));
                z = vsubq_f32(z, vld1q_f32(j->cv + d + 4u));
                top = vmaxq_f32(top, vmaxq_f32(vabsq_f32(x), vabsq_f32(z)));
                vst1q_f16(vd + (d >> 6u) * 4096u + c * 64u + (d & 63u), vcombine_f16(vcvt_f16_f32(x), vcvt_f16_f32(z)));
            }
        }
        if (n < 64u) {
            memset(tk + n * D, 0, (size_t)(64u - n) * D * 2u);
            for (uint32_t h = 0; h < D / 64u; ++h) memset(vd + h * 4096u + n * 64u, 0, (64u - n) * 128u);
        }
        for (uint32_t c = 0; c < 64u; c += 8u)
            for (uint32_t d = 0; d < D; d += 8u)
                neon_transpose_8x8_f16(tk + c * D + d, D, kd + d * 64u + c, 64u);
        j->vmax[kt] = vmaxvq_f32(top);
    }
    return NULL;
}

// St[32][64]: scores of 64 keys (key j at [j][0..31], key j + 32 at [j][32..63]) for 32 queries. Qp [D][32], Kp [D][64].
static inline void FN(look_scores)(const __fp16 *Qp, const __fp16 *Kp, __fp16 *St)
{
    for (uint32_t d = 0; d < D; d += 4u) {
        const __fp16 *q = Qp + (size_t)d * 32u, *k = Kp + (size_t)d * 64u;
        const int first = d == 0u;
        AMX_LDX(amx_ldst_op(0, q,        1));
        AMX_LDY(amx_ldst_op(0, k,        1));
        AMX_LDY(amx_ldst_op(2, k + 64u,  1));
        AMX_FMA16(amx_fma16_op(0, 0, 0, first, 0));
        AMX_FMA16(amx_fma16_op(0, 1, 1, first, 0));
        AMX_LDX(amx_ldst_op(2, q + 64u,  1));
        AMX_LDY(amx_ldst_op(4, k + 128u, 1));
        AMX_FMA16(amx_fma16_op(1, 2, 0, 0, 0));
        AMX_FMA16(amx_fma16_op(1, 3, 1, 0, 0));
        AMX_LDY(amx_ldst_op(6, k + 192u, 1));
        AMX_FMA16(amx_fma16_op(2, 4, 0, 0, 0));
        AMX_FMA16(amx_fma16_op(2, 5, 1, 0, 0));
        AMX_FMA16(amx_fma16_op(3, 6, 0, 0, 0));
        AMX_FMA16(amx_fma16_op(3, 7, 1, 0, 0));
    }
    for (uint32_t j = 0; j < 32u; ++j) AMX_STZ(amx_ldst_op(2u * j, St + j * 64u, 1));
}

static void *FN(look_tiles)(void *arg)
{
    const LookJob *job = (const LookJob *)arg;
    const TrioLook *a = job->a;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    const uint32_t nblk = (a->S + 63u) / 64u;
    const float scale = a->scale * 1.4426950408889634f;            // scores come out as powers of two
    const uint16x8_t lanes = { 0, 1, 2, 3, 4, 5, 6, 7 };

    __attribute__((aligned(128))) __fp16 Qs[32 * D], Qp[D * 32], P[LOOK_STEP][32 * 64], dO[32 * 64];
    __attribute__((aligned(128))) float  O[32 * D];

    AMX_SET();
    for (uint32_t tile = job->begin; tile < job->end; tile += job->step) {
        const uint32_t q0 = a->t0 + tile * 32u, n = a->t1 - q0 < 32u ? a->t1 - q0 : 32u;
        for (uint32_t r = 0; r < n; ++r) {
            float y[D];
            const uint32_t s = a->causal ? a->S - a->T + q0 + r : q0 + r;                 // its place among the keys, for the angles
            FN(row_in)(a->Q + (size_t)job->head * a->q_head + (size_t)(q0 + r) * a->q_row, a->bf16, a->q_norm, a->eps,
                   a->cos ? a->cos + (size_t)s * a->angle_row : NULL, a->sin ? a->sin + (size_t)s * a->angle_row : NULL, a->turned, y);
            for (uint32_t d = 0; d < D; d += 8u)
                vst1q_f16(Qs + r * D + d, vcombine_f16(vcvt_f16_f32(vmulq_n_f32(vld1q_f32(y + d), scale)), vcvt_f16_f32(vmulq_n_f32(vld1q_f32(y + d + 4u), scale))));
        }
        if (n < 32u) memset(Qs + n * D, 0, (size_t)(32u - n) * D * 2u);
        for (uint32_t r = 0; r < 32u; r += 8u)
            for (uint32_t d = 0; d < D; d += 8u)
                neon_transpose_8x8_f16(Qs + r * D + d, D, Qp + d * 32u + r, 32u);

        // query r sees the keys below lim + r (causal) or below S
        const int64_t lim = a->causal ? (int64_t)a->S - a->T + q0 + 1 : (int64_t)a->S;
        const uint32_t last = a->causal ? (uint32_t)((lim + n - 2) / 64) : nblk - 1u;
        float16x8_t m[4]; float l[32];
        for (int i = 0; i < 4; ++i) m[i] = vdupq_n_f16(-65504.0f);
        memset(l, 0, sizeof(l));
        memset(O, 0, sizeof(O));

        for (uint32_t kt = 0; kt <= last; kt += LOOK_STEP) {
            const uint32_t nb = last + 1u - kt < LOOK_STEP ? last + 1u - kt : LOOK_STEP;
            int edge[LOOK_STEP];
            float16x8_t top[4] = { vdupq_n_f16(-65504.0f), vdupq_n_f16(-65504.0f), vdupq_n_f16(-65504.0f), vdupq_n_f16(-65504.0f) };
            float vmax = 0.0f;
            for (uint32_t t = 0; t < nb; ++t) {
                FN(look_scores)(Qp, job->Kp + (size_t)(kt + t) * D * 64u, P[t]);
                if (job->vmax[kt + t] > vmax) vmax = job->vmax[kt + t];
                edge[t] = (int64_t)(kt + t + 1u) * 64 > lim;                              // some query may not see some key of this block
                if (!edge[t]) {
                    float16x8_t t0 = top[0], t1 = top[1], t2 = top[2], t3 = top[3];
                    for (uint32_t j = 0; j < 32u; ++j) {
                        const __fp16 *s = P[t] + j * 64u;
                        t0 = vmaxq_f16(t0, vmaxq_f16(vld1q_f16(s),       vld1q_f16(s + 32u)));
                        t1 = vmaxq_f16(t1, vmaxq_f16(vld1q_f16(s + 8u),  vld1q_f16(s + 40u)));
                        t2 = vmaxq_f16(t2, vmaxq_f16(vld1q_f16(s + 16u), vld1q_f16(s + 48u)));
                        t3 = vmaxq_f16(t3, vmaxq_f16(vld1q_f16(s + 24u), vld1q_f16(s + 56u)));
                    }
                    top[0] = t0; top[1] = t1; top[2] = t2; top[3] = t3;
                } else {
                    for (uint32_t c = 0; c < 64u; ++c) {                                  // key c is hidden from the first `hide` queries
                        __fp16 *s = P[t] + (c & 31u) * 64u + (c >> 5u) * 32u;
                        const int64_t key = (int64_t)(kt + t) * 64 + c, h = a->causal ? key - lim + 1 : key < lim ? 0 : 32;
                        const uint16_t hide = (uint16_t)(h < 0 ? 0 : h > 32 ? 32 : h);
                        for (uint32_t i = 0; i < 4u; ++i) {
                            const uint16x8_t ok = vcgeq_u16(vaddq_u16(lanes, vdupq_n_u16((uint16_t)(8u * i))), vdupq_n_u16(hide));
                            const float16x8_t x = vbslq_f16(ok, vld1q_f16(s + 8u * i), vdupq_n_f16(-65504.0f));
                            vst1q_f16(s + 8u * i, x);
                            top[i] = vmaxq_f16(top[i], x);
                        }
                    }
                }
            }
            // a new best score: what was summed so far counts for less
            int any = 0;
            for (uint32_t i = 0; i < 4u; ++i) {
                if (vmaxvq_u16(vcgtq_f16(top[i], vsubq_f16(m[i], vdupq_n_f16(24.0f))))) any = 1;
                if (vmaxvq_u16(vcgtq_f16(top[i], m[i]))) {
                    __fp16 was[8], now[8];
                    const float16x8_t mm = vmaxq_f16(m[i], top[i]);
                    vst1q_f16(was, m[i]); vst1q_f16(now, mm);
                    m[i] = mm;
                    if (kt) for (uint32_t r = 0; r < 8u; ++r) if (now[r] > was[r]) {
                        const float al = exp2f((float)was[r] - (float)now[r]);
                        float *o = O + (8u * i + r) * D;
                        l[8u * i + r] *= al;
                        for (uint32_t d = 0; d < D; d += 4u) vst1q_f32(o + d, vmulq_n_f32(vld1q_f32(o + d), al));
                    }
                }
            }
            if (!any) continue;                                    // nothing here that 16 bits could show

            const float16x8_t one = vdupq_n_f16(1.0f), m0 = m[0], m1 = m[1], m2 = m[2], m3 = m[3];
            float32x4_t s0 = vdupq_n_f32(0.0f), s1 = s0, s2 = s0, s3 = s0, s4 = s0, s5 = s0, s6 = s0, s7 = s0;
            for (uint32_t t = 0; t < nb; ++t) {
                __fp16 *p = P[t];
                for (uint32_t c = 0; c < 64u; ++c, p += 32u) {
                    const float16x8_t x0 = vld1q_f16(p), x1 = vld1q_f16(p + 8u), x2 = vld1q_f16(p + 16u), x3 = vld1q_f16(p + 24u);
                    float16x8_t p0 = exp2_f16(vsubq_f16(x0, m0)), p1 = exp2_f16(vsubq_f16(x1, m1)), p2 = exp2_f16(vsubq_f16(x2, m2)), p3 = exp2_f16(vsubq_f16(x3, m3));
                    if (__builtin_expect(edge[t], 0)) {
                        const float16x8_t no = vdupq_n_f16(-65504.0f);
                        p0 = vreinterpretq_f16_u16(vbicq_u16(vreinterpretq_u16_f16(p0), vceqq_f16(x0, no)));
                        p1 = vreinterpretq_f16_u16(vbicq_u16(vreinterpretq_u16_f16(p1), vceqq_f16(x1, no)));
                        p2 = vreinterpretq_f16_u16(vbicq_u16(vreinterpretq_u16_f16(p2), vceqq_f16(x2, no)));
                        p3 = vreinterpretq_f16_u16(vbicq_u16(vreinterpretq_u16_f16(p3), vceqq_f16(x3, no)));
                    }
                    vst1q_f16(p, p0); vst1q_f16(p + 8u, p1); vst1q_f16(p + 16u, p2); vst1q_f16(p + 24u, p3);
                    s0 = vfmlalq_low_f16(s0, p0, one); s1 = vfmlalq_high_f16(s1, p0, one);
                    s2 = vfmlalq_low_f16(s2, p1, one); s3 = vfmlalq_high_f16(s3, p1, one);
                    s4 = vfmlalq_low_f16(s4, p2, one); s5 = vfmlalq_high_f16(s5, p2, one);
                    s6 = vfmlalq_low_f16(s6, p3, one); s7 = vfmlalq_high_f16(s7, p3, one);
                }
            }
            const float32x4_t sum[8] = { s0, s1, s2, s3, s4, s5, s6, s7 };
            float most = 0.0f;
            for (uint32_t i = 0; i < 8u; ++i) {
                vst1q_f32(l + 4u * i, vaddq_f32(vld1q_f32(l + 4u * i), sum[i]));
                const float x = vmaxvq_f32(sum[i]);
                if (x > most) most = x;
            }
            // 16-bit sums cannot pass 65504: if they might, count everything for 2^-k and multiply back afterwards
            float up = 1.0f;
            if (most * vmax > 32000.0f) {
                while (most * vmax > 32000.0f * up) up *= 2.0f;
                const float16x8_t down = vdupq_n_f16((__fp16)(1.0f / up));
                for (uint32_t t = 0; t < nb; ++t) for (uint32_t i = 0; i < 2048u; i += 8u) vst1q_f16(P[t] + i, vmulq_f16(vld1q_f16(P[t] + i), down));
            }
            for (uint32_t half = 0; half < D / 64u; ++half) {
                for (uint32_t t = 0; t < nb; ++t) look_values(P[t], job->Vp + ((size_t)(kt + t) * (D / 64u) + half) * 4096u, t == 0u);
                for (uint32_t r = 0; r < 32u; ++r) AMX_STZ(amx_ldst_op(2u * r, dO + r * 64u, 1));
                for (uint32_t r = 0; r < n; ++r) {
                    const __fp16 *s = dO + r * 64u;
                    float *o = O + r * D + half * 64u;
                    if (up == 1.0f) {
                        for (uint32_t d = 0; d < 64u; d += 8u) {
                            const float16x8_t x = vld1q_f16(s + d);
                            vst1q_f32(o + d,      vaddq_f32(vld1q_f32(o + d),      vcvt_f32_f16(vget_low_f16(x))));
                            vst1q_f32(o + d + 4u, vaddq_f32(vld1q_f32(o + d + 4u), vcvt_high_f32_f16(x)));
                        }
                    } else {
                        for (uint32_t d = 0; d < 64u; d += 8u) {
                            const float16x8_t x = vld1q_f16(s + d);
                            vst1q_f32(o + d,      vfmaq_n_f32(vld1q_f32(o + d),      vcvt_f32_f16(vget_low_f16(x)), up));
                            vst1q_f32(o + d + 4u, vfmaq_n_f32(vld1q_f32(o + d + 4u), vcvt_high_f32_f16(x),          up));
                        }
                    }
                }
            }
        }

        for (uint32_t r = 0; r < n; ++r) {
            const float inv = a->out_scale / l[r];
            const float *o = O + r * D;
            __fp16 *dst = a->O + (size_t)(job->head - a->h0) * a->o_head + (size_t)(q0 + r) * a->o_row;
            for (uint32_t d = 0; d < D; d += 8u)
                vst1q_f16(dst + d, vcombine_f16(vcvt_f16_f32(vfmaq_n_f32(vmulq_n_f32(vld1q_f32(job->cv + d),      a->out_scale), vld1q_f32(o + d),      inv)),
                                                vcvt_f16_f32(vfmaq_n_f32(vmulq_n_f32(vld1q_f32(job->cv + d + 4u), a->out_scale), vld1q_f32(o + d + 4u), inv))));
        }
    }
    AMX_CLR();
    return NULL;
}

// the mean of up to 256 keys and values. Any constant is allowed as the center
static void FN(look_center)(const TrioLook *a, uint32_t kv, float *ck, float *cv)
{
    const uint32_t step = a->S / 256u + 1u, count = (a->S + step - 1u) / step;
    for (uint32_t s = 0; s < a->S; s += step) {
        float y[D];
        FN(key_row)(a, kv, s, y);
        for (uint32_t d = 0; d < D; d += 4u) vst1q_f32(ck + d, vaddq_f32(vld1q_f32(ck + d), vld1q_f32(y + d)));
        FN(row_in)(a->V + (size_t)kv * a->v_head + (size_t)s * a->v_row, a->bf16, NULL, 0.0f, NULL, NULL, 0u, y);
        for (uint32_t d = 0; d < D; d += 4u) vst1q_f32(cv + d, vaddq_f32(vld1q_f32(cv + d), vld1q_f32(y + d)));
    }
    for (uint32_t d = 0; d < D; ++d) { ck[d] /= (float)count; cv[d] /= (float)count; }
}
