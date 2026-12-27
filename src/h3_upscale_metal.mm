#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <fcntl.h>
#include <unistd.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <mach/mach_time.h>

#include <vector>

// ============================================================================
// h3_upscale — Bare-Metal Apple7 Metal SPAN2x Broadcast Super-Resolution CLI
//   Replaces PyTorch MPS tools/h3_upscale.py with zero-im2col TG-tiled
//   simdgroup_matrix 3x3 convolutions + fused SPAB + fused 4-branch concat 1x1
//   + fused PixelShuffle(2x) + antialiased bicubic resize + temporal anti-shimmer!
//
//   Usage:
//     ./build/h3_upscale <span.safetensors> <h3_kernels.metallib>
//       --in-rgb <raw> --out-rgb <raw> --width <W> --height <H> --frames <F>
//       --mode 2x|1080p|4k [--temporal 0.15]
// ============================================================================

struct SpanParamsHost {
    uint32_t H, W, act_mode, is_norm;
};

struct SpanResizeParamsHost {
    uint32_t in_H, in_W, out_H, out_W;
    float    temporal_stab;
    uint32_t has_prev;
};

// ============================================================================
// Tone restore + light sharpen (CPU, a few ms a frame)
//   SPAN darkens what it is given: a flat 20% gray comes back 18.5%, and shadows lose proportionally more. On
//   real clips one pass cost 8% of the brightness and two passes 16-21%. This keeps SPAN's detail and takes the
//   broad brightness and color (16 px cells of the output) from the input frame, then adds a mild unsharp mask.
// ============================================================================
#ifndef H3_PARALLEL_ROWS
#define H3_PARALLEL_ROWS(n, ...) dispatch_apply((size_t)(n), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t r_) { const int r = (int)r_; __VA_ARGS__ })
#endif

struct AreaSpan { int first; std::vector<float> w; };

static std::vector<AreaSpan> area_spans(int src, int dst) { // exact area average, src samples -> dst cells
    std::vector<AreaSpan> v((size_t)dst);
    for (int i = 0; i < dst; ++i) {
        const double a = (double)i * src / dst, b = (double)(i + 1) * src / dst;
        const int j0 = (int)floor(a), j1 = (int)fmin(ceil(b), (double)src);
        v[(size_t)i].first = j0;
        for (int j = j0; j < j1; ++j) v[(size_t)i].w.push_back((float)((fmin(b, j + 1.0) - fmax(a, (double)j)) / (b - a)));
    }
    return v;
}

static void cell_means(const uint8_t *img, int w, const std::vector<AreaSpan> &sx, const std::vector<AreaSpan> &sy, float *out) {
    const int gw = (int)sx.size(), gh = (int)sy.size();
    const AreaSpan *px = sx.data(), *py = sy.data();
    H3_PARALLEL_ROWS(gh, {
        float *o = out + (size_t)r * gw * 3;
        memset(o, 0, (size_t)gw * 3 * sizeof(float));
        for (size_t j = 0; j < py[r].w.size(); ++j) {
            const uint8_t *row = img + ((size_t)py[r].first + j) * w * 3;
            for (int gx = 0; gx < gw; ++gx)
                for (size_t i = 0; i < px[gx].w.size(); ++i) {
                    const float wt = py[r].w[j] * px[gx].w[i];
                    const uint8_t *p = row + ((size_t)px[gx].first + i) * 3;
                    o[gx * 3] += wt * p[0]; o[gx * 3 + 1] += wt * p[1]; o[gx * 3 + 2] += wt * p[2];
                }
        }
    });
}

struct ToneFix {
    int iw, ih, ow, oh, gw, gh;
    float sharp;
    std::vector<AreaSpan> inX, inY, outX, outY;
    std::vector<float> gIn, gOut, blur;
    ToneFix(int iw_, int ih_, int ow_, int oh_, float sharp_)
        : iw(iw_), ih(ih_), ow(ow_), oh(oh_), gw(ow_ / 16), gh(oh_ / 16), sharp(sharp_),
          inX(area_spans(iw_, gw)), inY(area_spans(ih_, gh)), outX(area_spans(ow_, gw)), outY(area_spans(oh_, gh)),
          gIn((size_t)gw * gh * 3), gOut((size_t)gw * gh * 3), blur((size_t)ow_ * oh_ * 3) {}

    void apply(const uint8_t *in, uint8_t *out) {
        cell_means(in, iw, inX, inY, gIn.data());
        cell_means(out, ow, outX, outY, gOut.data());
        for (size_t i = 0; i < gIn.size(); ++i) gIn[i] -= gOut[i]; // what SPAN took away, per cell
        static const float k[4] = { 0.3990503f, 0.2420362f, 0.0540056f, 0.0044330f }; // gaussian, sigma 1
        const int W = ow, H = oh, GW = gw, GH = gh;
        const float amt = sharp;
        float *bl = blur.data();
        const float *d = gIn.data();
        H3_PARALLEL_ROWS(H, { // horizontal blur
            const uint8_t *s = out + (size_t)r * W * 3;
            float *t = bl + (size_t)r * W * 3;
            for (int x = 0; x < W; ++x)
                for (int c = 0; c < 3; ++c) {
                    float a = k[0] * s[x * 3 + c];
                    for (int j = 1; j < 4; ++j) a += k[j] * (s[(x - j < 0 ? 0 : x - j) * 3 + c] + s[(x + j >= W ? W - 1 : x + j) * 3 + c]);
                    t[x * 3 + c] = a;
                }
        });
        H3_PARALLEL_ROWS(H, { // vertical blur, tone, sharpen
            uint8_t *s = out + (size_t)r * W * 3;
            const float gy = ((float)r + 0.5f) * GH / H - 0.5f;
            const int y0 = (int)floorf(gy);
            const float fy = gy - (float)y0;
            const float *d0 = d + (size_t)(y0 < 0 ? 0 : y0) * GW * 3;
            const float *d1 = d + (size_t)(y0 + 1 >= GH ? GH - 1 : y0 + 1) * GW * 3;
            for (int x = 0; x < W; ++x) {
                const float gx = ((float)x + 0.5f) * GW / W - 0.5f;
                const int x0 = (int)floorf(gx);
                const float fx = gx - (float)x0;
                const int a0 = (x0 < 0 ? 0 : x0) * 3, a1 = (x0 + 1 >= GW ? GW - 1 : x0 + 1) * 3;
                for (int c = 0; c < 3; ++c) {
                    const size_t o = (size_t)x * 3 + c;
                    float b = k[0] * bl[(size_t)r * W * 3 + o];
                    for (int j = 1; j < 4; ++j)
                        b += k[j] * (bl[(size_t)(r - j < 0 ? 0 : r - j) * W * 3 + o] + bl[(size_t)(r + j >= H ? H - 1 : r + j) * W * 3 + o]);
                    const float dt = (1.0f - fy) * ((1.0f - fx) * d0[a0 + c] + fx * d0[a1 + c]) + fy * ((1.0f - fx) * d1[a0 + c] + fx * d1[a1 + c]);
                    float v = (float)s[o] + dt + amt * ((float)s[o] - b);
                    s[o] = (uint8_t)(v <= 0.0f ? 0.0f : (v >= 255.0f ? 255.0f : v + 0.5f));
                }
            }
        });
    }
};

static double now_sec(void) {
    static mach_timebase_info_data_t tb = {0, 0};
    if (!tb.denom) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * (double)tb.numer / ((double)tb.denom * 1e9);
}

static void pread_all(int fd, void *dst, size_t len, uint64_t off) {
    uint8_t *p = (uint8_t *)dst;
    size_t done = 0;
    while (done < len) {
        ssize_t r = pread(fd, p + done, len - done, (off_t)(off + done));
        if (r <= 0) { fprintf(stderr, "FATAL [h3_upscale]: short pread\n"); exit(1); }
        done += (size_t)r;
    }
}

static id<MTLComputePipelineState> load_pso(id<MTLDevice> dev, id<MTLLibrary> lib, const char *name) {
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (!fn) { fprintf(stderr, "FATAL [h3_upscale]: missing Metal kernel '%s'\n", name); exit(1); }
    NSError *err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) { fprintf(stderr, "FATAL [h3_upscale]: PSO '%s': %s\n", name, [[err localizedDescription] UTF8String]); exit(1); }
    return pso;
}

static void target_dims(uint32_t in_h, uint32_t in_w, const char *mode, uint32_t *out_h, uint32_t *out_w) {
    BOOL portrait = (in_h > in_w);
    if (strcmp(mode, "2x") == 0) {
        *out_h = in_h * 2u; *out_w = in_w * 2u;
    } else if (strcmp(mode, "1080p") == 0) {
        if (portrait) { *out_w = 1080u; *out_h = (uint32_t)lrint(1080.0 * in_h / in_w / 2.0) * 2u; }
        else          { *out_h = 1080u; *out_w = (uint32_t)lrint(1080.0 * in_w / in_h / 2.0) * 2u; }
    } else if (strcmp(mode, "4k") == 0) {
        if (portrait) { *out_w = 2160u; *out_h = (uint32_t)lrint(2160.0 * in_h / in_w / 2.0) * 2u; }
        else          { *out_h = 2160u; *out_w = (uint32_t)lrint(2160.0 * in_w / in_h / 2.0) * 2u; }
    } else {
        *out_h = in_h; *out_w = in_w;
    }
}

typedef struct {
    id<MTLBuffer> w;
    id<MTLBuffer> b;
} SpanConv;

int main(int argc, const char **argv) {
    @autoreleasepool {
        if (argc < 3) {
            fprintf(stderr, "Usage: %s <span.safetensors> <h3_kernels.metallib> --in-rgb <in> --out-rgb <out> --width W --height H --frames F --mode 2x|1080p|4k [--temporal 0.15]\n", argv[0]);
            return 1;
        }
        const char *wt_path   = argv[1];
        const char *mlib_path = argv[2];
        const char *in_path   = NULL;
        const char *out_path  = NULL;
        const char *mode      = "1080p";
        uint32_t in_w = 0, in_h = 0, num_frames = 0;
        float temporal_stab = 0.15f;
        int   passes_opt = 0;       // 0 = auto
        float sharpen = 0.5f;       // unsharp amount after the tone restore
        int   tone_fix = 1;         // --no-tone-fix restores the old output

        for (int i = 3; i < argc; ++i) {
            if      (strcmp(argv[i], "--in-rgb") == 0   && i + 1 < argc) in_path    = argv[++i];
            else if (strcmp(argv[i], "--out-rgb") == 0  && i + 1 < argc) out_path   = argv[++i];
            else if (strcmp(argv[i], "--width") == 0    && i + 1 < argc) in_w       = (uint32_t)atoi(argv[++i]);
            else if (strcmp(argv[i], "--height") == 0   && i + 1 < argc) in_h       = (uint32_t)atoi(argv[++i]);
            else if (strcmp(argv[i], "--frames") == 0   && i + 1 < argc) num_frames = (uint32_t)atoi(argv[++i]);
            else if (strcmp(argv[i], "--mode") == 0     && i + 1 < argc) mode       = argv[++i];
            else if (strcmp(argv[i], "--temporal") == 0 && i + 1 < argc) temporal_stab = (float)atof(argv[++i]);
            else if (strcmp(argv[i], "--passes") == 0  && i + 1 < argc) passes_opt = atoi(argv[++i]);
            else if (strcmp(argv[i], "--sharpen") == 0 && i + 1 < argc) sharpen    = (float)atof(argv[++i]);
            else if (strcmp(argv[i], "--no-tone-fix") == 0)             tone_fix   = 0;
        }
        if (!in_path || !out_path || !in_w || !in_h || !num_frames) {
            fprintf(stderr, "FATAL [h3_upscale]: missing required --in-rgb/--out-rgb/--width/--height/--frames\n");
            return 1;
        }

        uint32_t out_h = in_h, out_w = in_w;
        target_dims(in_h, in_w, mode, &out_h, &out_w);
        // One 2x pass up to 3x total. 384p -> 1080p is 2.81x: a second pass is 80% of the work, and on six film
        // keyframes with known 1672 px originals it landed further from the original than one pass plus a resize.
        const uint32_t passes = (passes_opt == 1 || passes_opt == 2) ? (uint32_t)passes_opt
                              : ((fmax((double)out_h / in_h, (double)out_w / in_w) > 3.0) ? 2u : 1u);
        ToneFix tone((int)in_w, (int)in_h, (int)out_w, (int)out_h, sharpen);
        const double t0 = now_sec();

        // 1. Parse safetensors header & load tensors in FP32
        int fd = open(wt_path, O_RDONLY);
        if (fd < 0) { fprintf(stderr, "FATAL [h3_upscale]: cannot open %s\n", wt_path); return 1; }
        uint64_t hdr_len = 0;
        pread_all(fd, &hdr_len, 8, 0);
        void *hdr_buf = malloc((size_t)hdr_len);
        pread_all(fd, hdr_buf, (size_t)hdr_len, 8);
        NSData *hdr_data = [NSData dataWithBytesNoCopy:hdr_buf length:(NSUInteger)hdr_len freeWhenDone:YES];
        NSDictionary *st_hdr = [NSJSONSerialization JSONObjectWithData:hdr_data options:0 error:nil];
        const uint64_t data_base = 8ULL + hdr_len;
        const uint32_t is_norm = (st_hdr[@"no_norm"] == nil) ? 1u : 0u;

        auto read_f32 = [&](NSString *key, std::vector<uint32_t> *shape_out) -> std::vector<float> {
            NSDictionary *ent = st_hdr[key];
            if (!ent) { fprintf(stderr, "FATAL [h3_upscale]: missing key %s\n", [key UTF8String]); exit(1); }
            NSString *dt = ent[@"dtype"];
            NSArray *sh = ent[@"shape"];
            NSArray *offs = ent[@"data_offsets"];
            uint64_t o0 = [offs[0] unsignedLongLongValue], o1 = [offs[1] unsignedLongLongValue];
            size_t bytes = (size_t)(o1 - o0);
            if (shape_out) {
                shape_out->clear();
                for (NSNumber *n in sh) shape_out->push_back([n unsignedIntValue]);
            }
            std::vector<uint8_t> raw(bytes);
            pread_all(fd, raw.data(), bytes, data_base + o0);
            if ([dt isEqualToString:@"F16"]) {
                size_t cnt = bytes / 2u;
                std::vector<float> out(cnt);
                const __fp16 *src = (const __fp16 *)raw.data();
                for (size_t i = 0; i < cnt; ++i) out[i] = (float)src[i];
                return out;
            } else {
                size_t cnt = bytes / 4u;
                std::vector<float> out(cnt);
                memcpy(out.data(), raw.data(), bytes);
                return out;
            }
        };

        // 2. Init Metal device & kernels
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:mlib_path]] error:&err];
        if (!lib) { fprintf(stderr, "FATAL [h3_upscale]: metallib load failed\n"); return 1; }
        id<MTLCommandQueue> q = [dev newCommandQueue];

        id<MTLComputePipelineState> psoU8ToF16 = load_pso(dev, lib, "span_u8_to_f16");
        id<MTLComputePipelineState> psoIn3     = load_pso(dev, lib, "span_conv3x3_in3_c48");
        id<MTLComputePipelineState> psoC48     = load_pso(dev, lib, "span_conv3x3_c48_mma");
        id<MTLComputePipelineState> psoCat192  = load_pso(dev, lib, "span_conv1x1_cat192_c48");
        id<MTLComputePipelineState> psoPS2x    = load_pso(dev, lib, "span_conv3x3_ps2x");
        id<MTLComputePipelineState> psoResize  = load_pso(dev, lib, "span_bicubic_temporal_u8");

        // Exact one-shot Conv3XC weight folding -> [9, Cin, Cout] FP16 + bias [Cout] FP16!
        auto fold_conv3xc = [&](NSString *prefix) -> SpanConv {
            std::vector<uint32_t> s1, s2, s3;
            auto w1  = read_f32([prefix stringByAppendingString:@".conv.0.weight"], &s1); // [M0, Cin, 1, 1]
            auto b1  = read_f32([prefix stringByAppendingString:@".conv.0.bias"],   NULL);
            auto w2  = read_f32([prefix stringByAppendingString:@".conv.1.weight"], &s2); // [M1, M0, 3, 3]
            auto b2  = read_f32([prefix stringByAppendingString:@".conv.1.bias"],   NULL);
            auto w3  = read_f32([prefix stringByAppendingString:@".conv.2.weight"], &s3); // [Cout, M1, 1, 1]
            auto b3  = read_f32([prefix stringByAppendingString:@".conv.2.bias"],   NULL);
            auto skw = read_f32([prefix stringByAppendingString:@".sk.weight"],     NULL); // [Cout, Cin, 1, 1]
            auto skb = read_f32([prefix stringByAppendingString:@".sk.bias"],       NULL);

            uint32_t M0 = s1[0], Cin = s1[1], M1 = s2[0], Cout = s3[0];
            std::vector<double> w_mid((size_t)M1 * Cin * 9u, 0.0);
            std::vector<double> b_mid(M1, 0.0);
            for (uint32_t m1 = 0; m1 < M1; ++m1) {
                double bm = (double)b2[m1];
                for (uint32_t m0 = 0; m0 < M0; ++m0) {
                    double b1v = (double)b1[m0];
                    for (uint32_t k = 0; k < 9u; ++k) {
                        double w2v = (double)w2[((size_t)m1 * M0 + m0) * 9u + k];
                        bm += w2v * b1v;
                        for (uint32_t ci = 0; ci < Cin; ++ci) {
                            w_mid[((size_t)m1 * Cin + ci) * 9u + k] += w2v * (double)w1[(size_t)m0 * Cin + ci];
                        }
                    }
                }
                b_mid[m1] = bm;
            }
            // Output layout: W_out[9, Cin, Cout] fp16!
            id<MTLBuffer> bufW = [dev newBufferWithLength:(size_t)9u * Cin * Cout * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufB = [dev newBufferWithLength:(size_t)Cout * 2u           options:MTLResourceStorageModeShared];
            __fp16 *wd = (__fp16 *)bufW.contents;
            __fp16 *bd = (__fp16 *)bufB.contents;
            for (uint32_t co = 0; co < Cout; ++co) {
                double bc = (double)b3[co] + (double)skb[co];
                for (uint32_t m1 = 0; m1 < M1; ++m1) bc += (double)w3[(size_t)co * M1 + m1] * b_mid[m1];
                bd[co] = (__fp16)bc;
                for (uint32_t ci = 0; ci < Cin; ++ci) {
                    for (uint32_t k = 0; k < 9u; ++k) {
                        double acc = (k == 4u) ? (double)skw[(size_t)co * Cin + ci] : 0.0;
                        for (uint32_t m1 = 0; m1 < M1; ++m1) {
                            acc += (double)w3[(size_t)co * M1 + m1] * w_mid[((size_t)m1 * Cin + ci) * 9u + k];
                        }
                        wd[(k * Cin + ci) * Cout + co] = (__fp16)acc;
                    }
                }
            }
            return (SpanConv){ bufW, bufB };
        };

        SpanConv conv1 = fold_conv3xc(@"conv_1");
        SpanConv blk[6][3];
        for (int i = 0; i < 6; ++i) {
            blk[i][0] = fold_conv3xc([NSString stringWithFormat:@"block_%d.c1_r", i + 1]);
            blk[i][1] = fold_conv3xc([NSString stringWithFormat:@"block_%d.c2_r", i + 1]);
            blk[i][2] = fold_conv3xc([NSString stringWithFormat:@"block_%d.c3_r", i + 1]);
        }
        SpanConv conv2 = fold_conv3xc(@"conv_2");

        // conv_cat: [48, 192, 1, 1] -> [192, 48] fp16
        SpanConv convCat = {};
        {
            auto cw = read_f32(@"conv_cat.weight", NULL);
            auto cb = read_f32(@"conv_cat.bias",   NULL);
            convCat.w = [dev newBufferWithLength:192u * 48u * 2u options:MTLResourceStorageModeShared];
            convCat.b = [dev newBufferWithLength:48u * 2u        options:MTLResourceStorageModeShared];
            __fp16 *wd = (__fp16 *)convCat.w.contents, *bd = (__fp16 *)convCat.b.contents;
            for (uint32_t co = 0; co < 48u; ++co) {
                bd[co] = (__fp16)cb[co];
                for (uint32_t ci = 0; ci < 192u; ++ci) wd[ci * 48u + co] = (__fp16)cw[(size_t)co * 192u + ci];
            }
        }
        // upsampler.0: [12, 48, 3, 3] -> [9, 48, 16] fp16 (zero-padded 12->16 for simdgroup_matrix!)
        SpanConv convUp = {};
        {
            auto uw = read_f32(@"upsampler.0.weight", NULL);
            auto ub = read_f32(@"upsampler.0.bias",   NULL);
            convUp.w = [dev newBufferWithLength:9u * 48u * 16u * 2u options:MTLResourceStorageModeShared];
            convUp.b = [dev newBufferWithLength:16u * 2u            options:MTLResourceStorageModeShared];
            memset(convUp.w.contents, 0, convUp.w.length);
            memset(convUp.b.contents, 0, convUp.b.length);
            __fp16 *wd = (__fp16 *)convUp.w.contents, *bd = (__fp16 *)convUp.b.contents;
            for (uint32_t co = 0; co < 12u; ++co) {
                bd[co] = (__fp16)ub[co];
                for (uint32_t ci = 0; ci < 48u; ++ci)
                    for (uint32_t k = 0; k < 9u; ++k)
                        wd[(k * 48u + ci) * 16u + co] = (__fp16)uw[((size_t)co * 48u + ci) * 9u + k];
            }
        }
        close(fd);

        // 3. Allocate max-pass reusable Metal buffers (single frame at a time -> tiny < 250 MiB RAM!)
        const uint32_t max_h = (passes == 2u) ? (in_h * 2u) : in_h;
        const uint32_t max_w = (passes == 2u) ? (in_w * 2u) : in_w;
        const size_t max_feat_bytes = (size_t)max_h * max_w * 48u * 2u;

        id<MTLBuffer> bufInU8   = [dev newBufferWithLength:(size_t)in_h * in_w * 3u             options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufRgb0   = [dev newBufferWithLength:(size_t)in_h * in_w * 3u * 2u        options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufRgb1   = [dev newBufferWithLength:(size_t)(in_h*2u) * (in_w*2u) * 3u*2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufRgb2   = (passes == 2u)
                                ? [dev newBufferWithLength:(size_t)(in_h*4u) * (in_w*4u) * 3u*2u options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> bufF0     = [dev newBufferWithLength:max_feat_bytes options:MTLResourceStorageModePrivate];
        id<MTLBuffer> bufB1     = [dev newBufferWithLength:max_feat_bytes options:MTLResourceStorageModePrivate];
        id<MTLBuffer> bufB5_2   = [dev newBufferWithLength:max_feat_bytes options:MTLResourceStorageModePrivate];
        id<MTLBuffer> bufCur    = [dev newBufferWithLength:max_feat_bytes options:MTLResourceStorageModePrivate];
        id<MTLBuffer> bufTmp0   = [dev newBufferWithLength:max_feat_bytes options:MTLResourceStorageModePrivate];
        id<MTLBuffer> bufTmp1   = [dev newBufferWithLength:max_feat_bytes options:MTLResourceStorageModePrivate];
        id<MTLBuffer> bufPrevF  = [dev newBufferWithLength:(size_t)out_h * out_w * 3u * 4u options:MTLResourceStorageModePrivate];
        id<MTLBuffer> bufOutU8  = [dev newBufferWithLength:(size_t)out_h * out_w * 3u      options:MTLResourceStorageModeShared];

        auto encode_span_pass = [&](id<MTLComputeCommandEncoder> enc, id<MTLBuffer> rgbIn, id<MTLBuffer> rgbOut, uint32_t H, uint32_t W) {
            MTLSize g16 = MTLSizeMake((W + 15u) / 16u, (H + 15u) / 16u, 1);
            MTLSize t16 = MTLSizeMake(16, 16, 1);
            MTLSize g8  = MTLSizeMake((W + 7u) / 8u, (H + 7u) / 8u, 1);
            MTLSize t8  = MTLSizeMake(128, 1, 1);

            // conv_1: rgbIn -> bufF0
            {
                SpanParamsHost p = { H, W, 0u, is_norm };
                [enc setComputePipelineState:psoIn3];
                [enc setBuffer:rgbIn offset:0 atIndex:0]; [enc setBuffer:conv1.w offset:0 atIndex:1];
                [enc setBuffer:conv1.b offset:0 atIndex:2]; [enc setBuffer:bufF0 offset:0 atIndex:3];
                [enc setBytes:&p length:sizeof(p) atIndex:4];
                [enc dispatchThreadgroups:g16 threadsPerThreadgroup:t16];
            }
            auto run_c48 = [&](id<MTLBuffer> X, SpanConv &cv, id<MTLBuffer> Skip, id<MTLBuffer> Y, uint32_t act) {
                SpanParamsHost p = { H, W, act, 0u };
                [enc setComputePipelineState:psoC48];
                [enc setBuffer:X offset:0 atIndex:0]; [enc setBuffer:cv.w offset:0 atIndex:1];
                [enc setBuffer:cv.b offset:0 atIndex:2]; [enc setBuffer:Skip offset:0 atIndex:3];
                [enc setBuffer:Y offset:0 atIndex:4]; [enc setBytes:&p length:sizeof(p) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((W + 63u) / 64u, H, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            };

            id<MTLBuffer> xIn = bufF0;
            for (int b = 0; b < 6; ++b) {
                if (b == 0) {
                    run_c48(bufF0,   blk[0][0], bufF0,   bufTmp0, 1u); // out1 = silu(c1(f0))
                    run_c48(bufTmp0, blk[0][1], bufF0,   bufTmp1, 1u); // out2 = silu(c2(out1))
                    run_c48(bufTmp1, blk[0][2], bufF0,   bufB1,   2u); // b1   = spab(c3(out2), f0)
                    xIn = bufB1;
                } else if (b < 5) {
                    // b=1: xIn=bufB1 -> bOut=bufCur; b=2: xIn=bufCur -> bOut=bufB5_2 (free until b=5!);
                    // b=3: xIn=bufB5_2 -> bOut=bufCur; b=4: xIn=bufCur -> bOut=bufB5_2! (0 aliasing!)
                    id<MTLBuffer> bOut = (b & 1) ? bufCur : bufB5_2;
                    run_c48(xIn,     blk[b][0], xIn,     bufTmp0, 1u);
                    run_c48(bufTmp0, blk[b][1], xIn,     bufTmp1, 1u);
                    run_c48(bufTmp1, blk[b][2], xIn,     bOut,    2u);
                    xIn = bOut;
                } else {
                    // b == 5: xIn = bufB5_2 (b5!), we MUST NOT overwrite xIn before c3 reads skip=xIn!
                    //   out1 -> bufTmp0 (will become b5_2!), out2 -> bufTmp1, b6 -> bufCur!
                    run_c48(xIn,     blk[5][0], xIn,     bufTmp0, 1u); // bufTmp0 = b5_2 (post-SiLU!)
                    run_c48(bufTmp0, blk[5][1], xIn,     bufTmp1, 1u);
                    run_c48(bufTmp1, blk[5][2], xIn,     bufCur,  2u); // bufCur = b6
                    // conv_2(b6) -> bufB5_2 (b5 no longer needed!)
                    run_c48(bufCur,  conv2,     bufCur,  bufB5_2, 0u); // bufB5_2 = conv_2(b6)
                }
            }
            // conv_cat([f0, conv2(b6)=bufB5_2, b1=bufB1, b5_2=bufTmp0]) -> bufCur!
            {
                SpanParamsHost p = { H, W, 0u, 0u };
                uint32_t npix = H * W;
                [enc setComputePipelineState:psoCat192];
                [enc setBuffer:bufF0    offset:0 atIndex:0];
                [enc setBuffer:bufB5_2  offset:0 atIndex:1];
                [enc setBuffer:bufB1    offset:0 atIndex:2];
                [enc setBuffer:bufTmp0  offset:0 atIndex:3];
                [enc setBuffer:convCat.w offset:0 atIndex:4];
                [enc setBuffer:convCat.b offset:0 atIndex:5];
                [enc setBuffer:bufCur   offset:0 atIndex:6];
                [enc setBytes:&p length:sizeof(p) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((npix + 63u) / 64u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            // upsampler.0 + PixelShuffle(2x): bufCur -> rgbOut (TG-tiled simdgroup_matrix 8x8!)
            {
                SpanParamsHost p = { H, W, 0u, 0u };
                [enc setComputePipelineState:psoPS2x];
                [enc setBuffer:bufCur   offset:0 atIndex:0];
                [enc setBuffer:convUp.w offset:0 atIndex:1];
                [enc setBuffer:convUp.b offset:0 atIndex:2];
                [enc setBuffer:rgbOut   offset:0 atIndex:3];
                [enc setBytes:&p length:sizeof(p) atIndex:4];
                [enc dispatchThreadgroups:g8 threadsPerThreadgroup:t8];
            }
        };

        // 4. Stream frames through Metal SPAN2x + Bicubic + Motion-Gated Temporal Stabilization!
        FILE *fin  = fopen(in_path, "rb");
        FILE *fout = fopen(out_path, "wb");
        if (!fin || !fout) { fprintf(stderr, "FATAL [h3_upscale]: cannot open I/O files\n"); return 1; }
        const size_t in_frame_bytes  = (size_t)in_h * in_w * 3u;
        const size_t out_frame_bytes = (size_t)out_h * out_w * 3u;

        for (uint32_t f = 0; f < num_frames; ++f) {
            if (fread(bufInU8.contents, 1, in_frame_bytes, fin) != in_frame_bytes) {
                fprintf(stderr, "FATAL [h3_upscale]: short read at frame %u\n", f);
                return 1;
            }
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            uint32_t in_cnt = (uint32_t)in_frame_bytes;
            [enc setComputePipelineState:psoU8ToF16];
            [enc setBuffer:bufInU8 offset:0 atIndex:0];
            [enc setBuffer:bufRgb0 offset:0 atIndex:1];
            [enc setBytes:&in_cnt length:sizeof(in_cnt) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(in_cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            encode_span_pass(enc, bufRgb0, bufRgb1, in_h, in_w);
            id<MTLBuffer> finalRgb = bufRgb1;
            uint32_t fh = in_h * 2u, fw = in_w * 2u;
            if (passes == 2u) {
                encode_span_pass(enc, bufRgb1, bufRgb2, in_h * 2u, in_w * 2u);
                finalRgb = bufRgb2;
                fh = in_h * 4u; fw = in_w * 4u;
            }

            SpanResizeParamsHost rp = { fh, fw, out_h, out_w, temporal_stab, (f > 0u) ? 1u : 0u };
            [enc setComputePipelineState:psoResize];
            [enc setBuffer:finalRgb offset:0 atIndex:0];
            [enc setBuffer:bufPrevF offset:0 atIndex:1];
            [enc setBuffer:bufOutU8 offset:0 atIndex:2];
            [enc setBytes:&rp length:sizeof(rp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((out_w + 15u) / 16u, (out_h + 15u) / 16u, 1)
                threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            if (tone_fix) tone.apply((const uint8_t *)bufInU8.contents, (uint8_t *)bufOutU8.contents);
            if (fwrite(bufOutU8.contents, 1, out_frame_bytes, fout) != out_frame_bytes) {
                fprintf(stderr, "FATAL [h3_upscale]: short write at frame %u\n", f);
                return 1;
            }
        }
        fclose(fin);
        fclose(fout);

        double dt = now_sec() - t0;
        printf("[h3_upscale] Bare-Metal SPAN2x (%ux) %ux%u -> %ux%u (%u frames, stab=%.2f) in %.2f s (%.1f FPS)\n",
               passes, in_w, in_h, out_w, out_h, num_frames, temporal_stab, dt, (double)num_frames / dt);
    }
    return 0;
}
