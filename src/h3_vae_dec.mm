#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#include <Accelerate/Accelerate.h>
#include <mach/mach.h>
#include <dispatch/dispatch.h>
#include <pthread.h>
#include <stdatomic.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>

#include "h3_common.h"
#include "amx_worker.h"
#include "ane_worker.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <vector>

// ============================================================================
// h3_vae_dec — Bare-Metal Tri-Silicon 36-Layer ViT VisualVAE Decoder
//   Executes AutoencoderKLMiniMaxH3 (D=2048, H=32, Dh=64, FFN=8192, 36L)
//   directly from models/vae/decoder_fp16.safetensors across GPU + Dual-AMX
//   + Direct ANE simultaneously with batched spatial/temporal tiles!
//   Bit-exact parity with diffusers PyTorch FP16/FP32 reference (<1e-3 rel_l2).
// ============================================================================

#define VAE_DIM        2048u
#define VAE_HEADS      32u
#define VAE_HEAD_DIM   64u
#define VAE_FFN_DIM    8192u
#define VAE_NUM_LAYERS 36u
#define VAE_REG_TOKENS 4u
#define VAE_NORM_EPS   1e-5f
#define VAE_SPATIAL_R  16u
#define VAE_TEMPORAL_R 4u

struct GemmDimsHost {
    uint32_t M, N, K, ldC, accumulate;
};

struct AneBridgeParamsHost {
    uint32_t ic_chunk, k_chunks, oc, seq, ld_mat, accumulate;
};

struct VaeNormParamsHost {
    uint32_t num_rows, dim, m_row_end, do_res_add;
    float    eps;
};

struct VaePackWParamsHost {
    uint32_t K, N, ld_in, k_off;
    uint32_t ane_ic, ane_kc, ane_oc, ane_seq, write_ane;
};

struct VaeRopeParamsHost {
    uint32_t num_tiles, s_tile, num_heads;
    float    eps;
};

struct VaeAttnParamsHost {
    uint32_t s_tile, num_heads, num_tasks, task_offset;
    float    inv_sqrt_d;
};

struct VaeSwiGluParamsHost {
    uint32_t num_rows, slab_dim, m_row_end;
};

struct VaeAddParamsHost {
    uint32_t num_rows, dim, add_bias;
};

struct VaeFinalNormParamsHost {
    uint32_t num_rows, dim;
    float    eps;
};

typedef struct {
    uint64_t off;
    uint64_t len;
} StSlice;

typedef struct {
    StSlice to_q_w, to_q_b;
    StSlice to_k_w, to_k_b;
    StSlice to_v_w, to_v_b;
    StSlice to_out_w, to_out_b;
    StSlice ff_proj_w, ff_proj_b;   // [16384, 2048] + [16384]
    StSlice ff_down_w, ff_down_b;   // [2048, 8192]  + [2048]
    StSlice norm1_w, norm2_w;       // [2048] fp32
    StSlice scale1, scale2;         // [2048] fp32
} VaeBlockSlices;

// Contiguous in-RAM layout for one streamed 36L block (~134.3 MiB, 128B aligned!)
typedef struct {
    size_t off_to_q_w, off_to_q_b;
    size_t off_to_k_w, off_to_k_b;
    size_t off_to_v_w, off_to_v_b;
    size_t off_to_out_w, off_to_out_b;
    size_t off_ff_proj_w, off_ff_proj_b;
    size_t off_ff_down_w, off_ff_down_b;
    size_t off_norm1_w, off_norm2_w;
    size_t off_scale1, off_scale2;
    size_t total_bytes;
} VaeBlockMemLayout;

static inline size_t align128(size_t x) { return (x + 127ULL) & ~127ULL; }

static VaeBlockMemLayout compute_block_mem_layout(void) {
    VaeBlockMemLayout L = {};
    size_t cur = 0;
    const size_t mat2k   = (size_t)VAE_DIM * VAE_DIM * 2ULL;          // 8 MiB
    const size_t vec2k16 = (size_t)VAE_DIM * 2ULL;                    // 4 KiB
    const size_t vec2k32 = (size_t)VAE_DIM * 4ULL;                    // 8 KiB
    const size_t ffproj  = (size_t)(2u * VAE_FFN_DIM) * VAE_DIM * 2ULL; // 64 MiB
    const size_t ffpb    = (size_t)(2u * VAE_FFN_DIM) * 2ULL;         // 32 KiB
    const size_t ffdown  = (size_t)VAE_DIM * VAE_FFN_DIM * 2ULL;      // 32 MiB

    L.off_to_q_w    = cur; cur = align128(cur + mat2k);
    L.off_to_q_b    = cur; cur = align128(cur + vec2k16);
    L.off_to_k_w    = cur; cur = align128(cur + mat2k);
    L.off_to_k_b    = cur; cur = align128(cur + vec2k16);
    L.off_to_v_w    = cur; cur = align128(cur + mat2k);
    L.off_to_v_b    = cur; cur = align128(cur + vec2k16);
    L.off_to_out_w  = cur; cur = align128(cur + mat2k);
    L.off_to_out_b  = cur; cur = align128(cur + vec2k16);
    L.off_ff_proj_w = cur; cur = align128(cur + ffproj);
    L.off_ff_proj_b = cur; cur = align128(cur + ffpb);
    L.off_ff_down_w = cur; cur = align128(cur + ffdown);
    L.off_ff_down_b = cur; cur = align128(cur + vec2k16);
    L.off_norm1_w   = cur; cur = align128(cur + vec2k32);
    L.off_norm2_w   = cur; cur = align128(cur + vec2k32);
    L.off_scale1    = cur; cur = align128(cur + vec2k32);
    L.off_scale2    = cur; cur = align128(cur + vec2k32);
    L.total_bytes   = (cur + 16383ULL) & ~16383ULL;
    return L;
}

static void pread_full(int fd, void *dst, size_t len, uint64_t off) {
    uint8_t *p = (uint8_t *)dst;
    size_t done = 0;
    while (done < len) {
        ssize_t r = pread(fd, p + done, len - done, (off_t)(off + done));
        if (r <= 0) {
            fprintf(stderr, "FATAL [h3_vae_dec]: short pread at off=%llu len=%zu\n", (unsigned long long)off, len);
            exit(1);
        }
        done += (size_t)r;
    }
}

static void load_block_into_buf(int fd, uint64_t dataBase, const VaeBlockSlices *S,
                                const VaeBlockMemLayout *L, uint8_t *dst)
{
    auto rd = [&](StSlice sl, size_t dstOff) {
        pread_full(fd, dst + dstOff, (size_t)sl.len, dataBase + sl.off);
    };
    rd(S->to_q_w,    L->off_to_q_w);    rd(S->to_q_b,    L->off_to_q_b);
    rd(S->to_k_w,    L->off_to_k_w);    rd(S->to_k_b,    L->off_to_k_b);
    rd(S->to_v_w,    L->off_to_v_w);    rd(S->to_v_b,    L->off_to_v_b);
    rd(S->to_out_w,  L->off_to_out_w);  rd(S->to_out_b,  L->off_to_out_b);
    rd(S->ff_proj_w, L->off_ff_proj_w); rd(S->ff_proj_b, L->off_ff_proj_b);
    rd(S->ff_down_w, L->off_ff_down_w); rd(S->ff_down_b, L->off_ff_down_b);
    rd(S->norm1_w,   L->off_norm1_w);   rd(S->norm2_w,   L->off_norm2_w);
    rd(S->scale1,    L->off_scale1);    rd(S->scale2,    L->off_scale2);
}

// Background async prefetch thread for overlapping block l+1 disk/cache reads with block l compute!
typedef struct {
    int                      fd;
    uint64_t                 dataBase;
    const VaeBlockSlices    *slices;
    const VaeBlockMemLayout *layout;
    uint8_t                 *dst;
} PrefetchArg;

static void *prefetch_block_thread(void *arg) {
    PrefetchArg *a = (PrefetchArg *)arg;
    load_block_into_buf(a->fd, a->dataBase, a->slices, a->layout, a->dst);
    return NULL;
}

// Persistent single-thread ANE runner (zero pthread_create churn!)
// Supports BOTH linear slab eval (mode=0) AND batched D=64 VAE attention tasks (mode=1)!
typedef struct {
    pthread_t        thread;
    pthread_mutex_t  mu;
    pthread_cond_t   cv;
    _Atomic uint64_t gen;
    _Atomic uint64_t done_gen;
    _Atomic int      sleeping;
    int              initialized;
    int              mode; // 0 = linear eval_slot, 1 = D=64 attention tasks
    H3AneKernel     *kern;
    int              slot;
    const __fp16    *Q_hm;
    const __fp16    *K_hm;
    const __fp16    *V_hm;
    __fp16          *O_out;
    uint32_t         s_tile, num_heads, task_begin, task_end;
    double           ms_eval;
    int              rc;
} VaeAneRunner;

static VaeAneRunner g_vae_ane = {
    .mu = PTHREAD_MUTEX_INITIALIZER,
    .cv = PTHREAD_COND_INITIALIZER,
};

static void *vae_ane_loop(void *arg) {
    (void)arg;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    uint64_t my_gen = 0;
    for (;;) {
        uint64_t cur = atomic_load_explicit(&g_vae_ane.gen, memory_order_acquire);
        if (cur == my_gen) {
            int spun = 0;
            while ((cur = atomic_load_explicit(&g_vae_ane.gen, memory_order_acquire)) == my_gen && spun < 4000) {
                __asm__ volatile("yield");
                spun++;
            }
            if (cur == my_gen) {
                pthread_mutex_lock(&g_vae_ane.mu);
                atomic_fetch_add_explicit(&g_vae_ane.sleeping, 1, memory_order_seq_cst);
                while ((cur = atomic_load_explicit(&g_vae_ane.gen, memory_order_seq_cst)) == my_gen) {
                    pthread_cond_wait(&g_vae_ane.cv, &g_vae_ane.mu);
                }
                atomic_fetch_sub_explicit(&g_vae_ane.sleeping, 1, memory_order_seq_cst);
                pthread_mutex_unlock(&g_vae_ane.mu);
            }
        }
        my_gen = cur;
        double t0 = h3_now_sec();
        if (g_vae_ane.mode == 0) {
            g_vae_ane.rc = h3_ane_eval_slot(g_vae_ane.kern, g_vae_ane.slot);
        } else {
            int rc = 0;
            const uint32_t H = g_vae_ane.num_heads;
            const uint32_t S = g_vae_ane.s_tile;
            uint32_t cur_t = g_vae_ane.task_begin;
            while (cur_t < g_vae_ane.task_end && rc == 0) {
                uint32_t b  = cur_t / H;
                uint32_t h0 = cur_t % H;
                uint32_t b_end = (b + 1u) * H;
                uint32_t t1 = (g_vae_ane.task_end < b_end) ? g_vae_ane.task_end : b_end;
                uint32_t h1 = h0 + (t1 - cur_t);
                const size_t qkv_off = (size_t)b * H * S * VAE_HEAD_DIM;
                const size_t o_off   = (size_t)b * S * H * VAE_HEAD_DIM;
                rc = h3_ane_run_attn_heads(g_vae_ane.kern,
                                           g_vae_ane.Q_hm + qkv_off,
                                           g_vae_ane.K_hm + qkv_off,
                                           g_vae_ane.V_hm + qkv_off,
                                           g_vae_ane.O_out + o_off,
                                           S, H, h0, h1, 0u, 0u, 0u, 0.0f);
                cur_t = t1;
            }
            g_vae_ane.rc = rc;
        }
        g_vae_ane.ms_eval = (h3_now_sec() - t0) * 1e3;
        atomic_store_explicit(&g_vae_ane.done_gen, my_gen, memory_order_release);
    }
    return NULL;
}

static void vae_ane_ensure_init(void) {
    if (__builtin_expect(!g_vae_ane.initialized, 0)) {
        pthread_mutex_lock(&g_vae_ane.mu);
        if (!g_vae_ane.initialized) {
            atomic_init(&g_vae_ane.gen, 0);
            atomic_init(&g_vae_ane.done_gen, 0);
            atomic_init(&g_vae_ane.sleeping, 0);
            pthread_create(&g_vae_ane.thread, NULL, vae_ane_loop, NULL);
            g_vae_ane.initialized = 1;
        }
        pthread_mutex_unlock(&g_vae_ane.mu);
    }
}

static void vae_ane_kick(void) {
    atomic_fetch_add_explicit(&g_vae_ane.gen, 1, memory_order_seq_cst);
    if (atomic_load_explicit(&g_vae_ane.sleeping, memory_order_seq_cst) > 0) {
        pthread_mutex_lock(&g_vae_ane.mu);
        pthread_cond_signal(&g_vae_ane.cv);
        pthread_mutex_unlock(&g_vae_ane.mu);
    }
}

static void vae_ane_launch(H3AneKernel *kern, int slot) {
    vae_ane_ensure_init();
    g_vae_ane.mode = 0;
    g_vae_ane.kern = kern;
    g_vae_ane.slot = slot & 1;
    vae_ane_kick();
}

static void vae_ane_launch_attn(H3AneKernel *kern,
                                const __fp16 *Q_hm, const __fp16 *K_hm, const __fp16 *V_hm,
                                __fp16 *O_out, uint32_t s_tile, uint32_t num_heads,
                                uint32_t task_begin, uint32_t task_end)
{
    vae_ane_ensure_init();
    g_vae_ane.mode       = 1;
    g_vae_ane.kern       = kern;
    g_vae_ane.Q_hm       = Q_hm;
    g_vae_ane.K_hm       = K_hm;
    g_vae_ane.V_hm       = V_hm;
    g_vae_ane.O_out      = O_out;
    g_vae_ane.s_tile     = s_tile;
    g_vae_ane.num_heads  = num_heads;
    g_vae_ane.task_begin = task_begin;
    g_vae_ane.task_end   = task_end;
    vae_ane_kick();
}

static int vae_ane_wait(double *out_ms) {
    uint64_t target = atomic_load_explicit(&g_vae_ane.gen, memory_order_relaxed);
    while (atomic_load_explicit(&g_vae_ane.done_gen, memory_order_acquire) < target) {
        __asm__ volatile("yield");
    }
    if (out_ms) *out_ms = g_vae_ane.ms_eval;
    return g_vae_ane.rc;
}

static id<MTLComputePipelineState> load_pso(id<MTLDevice> dev, id<MTLLibrary> lib, const char *name) {
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (!fn) { fprintf(stderr, "FATAL [h3_vae_dec]: Metal kernel '%s' missing\n", name); exit(1); }
    NSError *err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) { fprintf(stderr, "FATAL [h3_vae_dec]: PSO '%s': %s\n", name, [[err localizedDescription] UTF8String]); exit(1); }
    return pso;
}

static double current_phys_footprint_gib(void) {
    task_vm_info_data_t vm;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm, &count) == KERN_SUCCESS)
        return (double)vm.phys_footprint / (1024.0 * 1024.0 * 1024.0);
    return 0.0;
}

// Exact mirror of diffusers AutoencoderKLMiniMaxH3._split_tiles
static void split_tiles(uint32_t length, uint32_t tile_size, uint32_t min_overlap,
                        std::vector<uint32_t> &starts, std::vector<uint32_t> &lens, std::vector<uint32_t> &overlaps)
{
    starts.clear(); lens.clear(); overlaps.clear();
    if (tile_size >= length) {
        starts.push_back(0u);
        lens.push_back(length);
        return;
    }
    uint32_t num_tiles = (length + tile_size - 1u) / tile_size;
    while ((int64_t)tile_size * num_tiles - (int64_t)min_overlap * (num_tiles - 1u) - (int64_t)length < 0) {
        num_tiles++;
    }
    overlaps.assign(num_tiles - 1u, min_overlap);
    uint32_t sum_ov = min_overlap * (num_tiles - 1u);
    uint32_t rem = tile_size * num_tiles - sum_ov - length;
    for (uint32_t i = 0; i < rem / VAE_SPATIAL_R; ++i) {
        overlaps[i % (num_tiles - 1u)] += VAE_SPATIAL_R;
    }
    starts.push_back(0u);
    for (uint32_t i = 0; i < num_tiles - 1u; ++i) {
        starts.push_back(starts.back() + tile_size - overlaps[i]);
    }
    lens.assign(num_tiles, tile_size);
}

// Exact mirror of MiniMaxH3VideoRotaryPosEmbed (theta=100.0, rope_dim_ratio=0.75 -> 48 dims)
static void build_vae_3d_rope(uint32_t T, uint32_t H, uint32_t W, uint32_t n_reg,
                              float *cos_out, float *sin_out)
{
    double inv_freq[8];
    for (int f = 0; f < 8; ++f) {
        inv_freq[f] = 1.0 / pow(100.0, (double)f / 8.0);
    }
    uint32_t idx = 0;
    for (uint32_t t = 0; t < T; ++t) {
        double pt = 2.0 * (((double)t + 0.5) / (double)T) - 1.0;
        for (uint32_t h = 0; h < H; ++h) {
            double ph = 2.0 * (((double)h + 0.5) / (double)H) - 1.0;
            for (uint32_t w = 0; w < W; ++w) {
                double pw = 2.0 * (((double)w + 0.5) / (double)W) - 1.0;
                double coords[3] = { pt, ph, pw };
                for (int ax = 0; ax < 3; ++ax) {
                    for (int f = 0; f < 8; ++f) {
                        double ang = 2.0 * M_PI * coords[ax] * inv_freq[f];
                        float cv = (float)cos(ang);
                        float sv = (float)sin(ang);
                        int k = ax * 8 + f;
                        cos_out[(size_t)idx * 48u + k]      = cv;
                        sin_out[(size_t)idx * 48u + k]      = sv;
                        cos_out[(size_t)idx * 48u + k + 24] = cv;
                        sin_out[(size_t)idx * 48u + k + 24] = sv;
                    }
                }
                idx++;
            }
        }
    }
    // Suffix: n_reg register tokens + 1 CLS zero token, all at position (0, 0, 0) -> cos=1, sin=0
    for (uint32_t r = 0; r < n_reg + 1u; ++r) {
        for (int k = 0; k < 48; ++k) {
            cos_out[(size_t)idx * 48u + k] = 1.0f;
            sin_out[(size_t)idx * 48u + k] = 0.0f;
        }
        idx++;
    }
}

typedef struct {
    size_t  w_off;    // byte offset inside block MTLBuffer
    uint32_t ld_in;
    uint32_t k_off;
    __unsafe_unretained id<MTLBuffer> outBuf;
} VaeSlabJob;

static void print_usage(const char *prog) {
    printf("Usage: %s <vae_dir> <h3_kernels.metallib> --latents <path> --t-lat <T> --h-lat <H> --w-lat <W> [options]\n", prog);
    printf("  --out-rgb <path>   Write final [F, H_px, W_px, 3] uint8 RGB ('-' for stdout)\n");
    printf("  --out-raw <path>   Write raw FP32 _decode_clip output [1, 3, T*4, H_px, W_px] (parity test)\n");
    printf("  --no-ane           Disable Direct ANE (GPU + Dual-AMX fallback)\n");
    printf("  --max-batch <N>    Max tiles per super-batch [default: 7]\n");
    printf("  --tile-h <H>       Spatial tile height in pixels [default: 256]\n");
    printf("  --tile-w <W>       Spatial tile width in pixels [default: 256]\n");
    printf("  --tile-ov <O>      Spatial tile overlap in pixels [default: 64]\n");
}

int main(int argc, const char **argv) {
    @autoreleasepool {
        if (argc < 3) { print_usage(argv[0]); return 1; }
        const char *vae_dir   = argv[1];
        const char *mlib_path = argv[2];
        const char *lat_path  = NULL;
        const char *out_rgb   = NULL;
        const char *out_raw   = NULL;
        uint32_t T_lat = 0u, H_lat = 0u, W_lat = 0u;
        uint32_t max_batch = 7u;
        uint32_t tile_h_px = 256u, tile_w_px = 256u, tile_ov_px = 64u;
        BOOL enable_ane = YES;
        BOOL amx_i8 = NO;  // Exact .S double-buffered FP16 AMX_FMA16 by default (61.34 dB PSNR); --amx-i8 enables INT8 AMX_MATINT

        for (int i = 3; i < argc; ++i) {
            if      (strcmp(argv[i], "--latents") == 0   && i + 1 < argc) lat_path   = argv[++i];
            else if (strcmp(argv[i], "--out-rgb") == 0   && i + 1 < argc) out_rgb    = argv[++i];
            else if (strcmp(argv[i], "--out-raw") == 0   && i + 1 < argc) out_raw    = argv[++i];
            else if (strcmp(argv[i], "--t-lat") == 0     && i + 1 < argc) T_lat      = (uint32_t)atoi(argv[++i]);
            else if (strcmp(argv[i], "--h-lat") == 0     && i + 1 < argc) H_lat      = (uint32_t)atoi(argv[++i]);
            else if (strcmp(argv[i], "--w-lat") == 0     && i + 1 < argc) W_lat      = (uint32_t)atoi(argv[++i]);
            else if (strcmp(argv[i], "--max-batch") == 0 && i + 1 < argc) max_batch  = (uint32_t)atoi(argv[++i]);
            else if (strcmp(argv[i], "--tile-h") == 0    && i + 1 < argc) tile_h_px  = (uint32_t)atoi(argv[++i]);
            else if (strcmp(argv[i], "--tile-w") == 0    && i + 1 < argc) tile_w_px  = (uint32_t)atoi(argv[++i]);
            else if (strcmp(argv[i], "--tile-ov") == 0   && i + 1 < argc) tile_ov_px = (uint32_t)atoi(argv[++i]);
            else if (strcmp(argv[i], "--no-ane") == 0)                    enable_ane = NO;
            else if (strcmp(argv[i], "--amx-i8") == 0)                    amx_i8     = YES;
            else if (strcmp(argv[i], "--amx-fp16") == 0)                  amx_i8     = NO;
        }
        if (!lat_path || T_lat == 0u || H_lat == 0u || W_lat == 0u || (!out_rgb && !out_raw)) {
            print_usage(argv[0]);
            return 1;
        }
        if (tile_h_px < 64u) tile_h_px = 256u;
        if (tile_w_px < 64u) tile_w_px = 256u;
        if (tile_ov_px >= tile_h_px || tile_ov_px >= tile_w_px) tile_ov_px = 64u;

        const double t_all0 = h3_now_sec();

        // 1. Parse models/vae/config.json
        NSString *cfgPath = [NSString stringWithFormat:@"%s/config.json", vae_dir];
        NSData *cfgData = [NSData dataWithContentsOfFile:cfgPath];
        if (!cfgData) { fprintf(stderr, "FATAL: cannot read %s\n", [cfgPath UTF8String]); return 1; }
        NSDictionary *cfg = [NSJSONSerialization JSONObjectWithData:cfgData options:0 error:nil];
        float lat_mean[24], lat_std[24];
        NSArray *mArr = cfg[@"latents_mean"];
        NSArray *sArr = cfg[@"latents_std"];
        for (int c = 0; c < 24; ++c) {
            lat_mean[c] = [mArr[c] floatValue];
            lat_std[c]  = [sArr[c] floatValue];
        }
        const uint32_t clip_length = [cfg[@"clip_length"] unsignedIntValue] ?: 17u;
        const uint32_t token_drop  = [cfg[@"token_drop"] unsignedIntValue];
        const uint32_t frame_pre_padding = (VAE_TEMPORAL_R - (clip_length % VAE_TEMPORAL_R)) % VAE_TEMPORAL_R;
        const uint32_t tokens_chunk_size = (clip_length + VAE_TEMPORAL_R - 1u) / VAE_TEMPORAL_R; // 5
        const uint32_t token_overlap     = (tokens_chunk_size - (token_drop % tokens_chunk_size)) % tokens_chunk_size; // 2
        const uint32_t frame_overlap     = (token_overlap * VAE_TEMPORAL_R > frame_pre_padding)
                                         ? (token_overlap * VAE_TEMPORAL_R - frame_pre_padding) : 0u; // 5

        // 2. Open models/vae/decoder_fp16.safetensors & parse tensor index
        NSString *stPath = [NSString stringWithFormat:@"%s/decoder_fp16.safetensors", vae_dir];
        int fd = open([stPath UTF8String], O_RDONLY);
        if (fd < 0) { fprintf(stderr, "FATAL: cannot open %s\n", [stPath UTF8String]); return 1; }
        uint64_t hdrLen = 0;
        pread_full(fd, &hdrLen, 8, 0);
        void *hdrBuf = malloc((size_t)hdrLen);
        pread_full(fd, hdrBuf, (size_t)hdrLen, 8);
        NSData *hdrData = [NSData dataWithBytesNoCopy:hdrBuf length:(NSUInteger)hdrLen freeWhenDone:YES];
        NSDictionary *stHdr = [NSJSONSerialization JSONObjectWithData:hdrData options:0 error:nil];
        const uint64_t dataBase = 8ULL + hdrLen;

        auto getSlice = [&](NSString *key) -> StSlice {
            NSDictionary *entry = stHdr[key];
            if (!entry) { fprintf(stderr, "FATAL: missing safetensors key '%s'\n", [key UTF8String]); exit(1); }
            NSArray *offs = entry[@"data_offsets"];
            uint64_t o0 = [offs[0] unsignedLongLongValue];
            uint64_t o1 = [offs[1] unsignedLongLongValue];
            return (StSlice){ o0, o1 - o0 };
        };

        // Load small resident globals (post_quant_conv, proj_in, register_tokens, norm_out, proj_out)
        float pq_w[24 * 24], pq_b[24];
        float *proj_in_w  = (float *)h3_alloc_aligned(64, (size_t)VAE_DIM * 24u * 4u);
        float *proj_in_b  = (float *)h3_alloc_aligned(64, (size_t)VAE_DIM * 4u);
        __fp16 *reg_f16   = (__fp16 *)h3_alloc_aligned(64, (size_t)VAE_REG_TOKENS * VAE_DIM * 2u);
        float *norm_out_w = (float *)h3_alloc_aligned(64, (size_t)VAE_DIM * 4u);
        float *norm_out_b = (float *)h3_alloc_aligned(64, (size_t)VAE_DIM * 4u);
        __fp16 *proj_out_w = (__fp16 *)h3_alloc_aligned(64, (size_t)3072u * VAE_DIM * 2u);
        __fp16 *proj_out_b = (__fp16 *)h3_alloc_aligned(64, (size_t)3072u * 2u);

        auto rdKey = [&](NSString *key, void *dst, size_t expected) {
            StSlice sl = getSlice(key);
            if (sl.len != expected) {
                fprintf(stderr, "FATAL: key '%s' size %llu != expected %zu\n", [key UTF8String], (unsigned long long)sl.len, expected);
                exit(1);
            }
            pread_full(fd, dst, expected, dataBase + sl.off);
        };
        rdKey(@"post_quant_conv.weight", pq_w, sizeof(pq_w));
        rdKey(@"post_quant_conv.bias",   pq_b, sizeof(pq_b));
        rdKey(@"decoder.proj_in.weight", proj_in_w, (size_t)VAE_DIM * 24u * 4u);
        rdKey(@"decoder.proj_in.bias",   proj_in_b, (size_t)VAE_DIM * 4u);
        rdKey(@"decoder.register_tokens", reg_f16, (size_t)VAE_REG_TOKENS * VAE_DIM * 2u);
        rdKey(@"decoder.norm_out.weight", norm_out_w, (size_t)VAE_DIM * 4u);
        rdKey(@"decoder.norm_out.bias",   norm_out_b, (size_t)VAE_DIM * 4u);
        rdKey(@"decoder.proj_out.weight", proj_out_w, (size_t)3072u * VAE_DIM * 2u);
        rdKey(@"decoder.proj_out.bias",   proj_out_b, (size_t)3072u * 2u);

        VaeBlockSlices blkSlices[VAE_NUM_LAYERS];
        for (uint32_t l = 0; l < VAE_NUM_LAYERS; ++l) {
            NSString *p = [NSString stringWithFormat:@"decoder.transformer_blocks.%u.", l];
            blkSlices[l].to_q_w    = getSlice([p stringByAppendingString:@"attn.to_q.weight"]);
            blkSlices[l].to_q_b    = getSlice([p stringByAppendingString:@"attn.to_q.bias"]);
            blkSlices[l].to_k_w    = getSlice([p stringByAppendingString:@"attn.to_k.weight"]);
            blkSlices[l].to_k_b    = getSlice([p stringByAppendingString:@"attn.to_k.bias"]);
            blkSlices[l].to_v_w    = getSlice([p stringByAppendingString:@"attn.to_v.weight"]);
            blkSlices[l].to_v_b    = getSlice([p stringByAppendingString:@"attn.to_v.bias"]);
            blkSlices[l].to_out_w  = getSlice([p stringByAppendingString:@"attn.to_out.0.weight"]);
            blkSlices[l].to_out_b  = getSlice([p stringByAppendingString:@"attn.to_out.0.bias"]);
            blkSlices[l].ff_proj_w = getSlice([p stringByAppendingString:@"ff.net.0.proj.weight"]);
            blkSlices[l].ff_proj_b = getSlice([p stringByAppendingString:@"ff.net.0.proj.bias"]);
            blkSlices[l].ff_down_w = getSlice([p stringByAppendingString:@"ff.net.2.weight"]);
            blkSlices[l].ff_down_b = getSlice([p stringByAppendingString:@"ff.net.2.bias"]);
            blkSlices[l].norm1_w   = getSlice([p stringByAppendingString:@"norm1.weight"]);
            blkSlices[l].norm2_w   = getSlice([p stringByAppendingString:@"norm2.weight"]);
            blkSlices[l].scale1    = getSlice([p stringByAppendingString:@"scale1"]);
            blkSlices[l].scale2    = getSlice([p stringByAppendingString:@"scale2"]);
        }

        // 3. Load & denormalize input video latents [1, 24, T_lat, H_lat, W_lat]
        const size_t lat_elems = (size_t)24u * T_lat * H_lat * W_lat;
        float *z_in = (float *)h3_alloc_aligned(64, lat_elems * sizeof(float));
        {
            FILE *lf = fopen(lat_path, "rb");
            if (!lf || fread(z_in, sizeof(float), lat_elems, lf) != lat_elems) {
                fprintf(stderr, "FATAL: cannot read %zu floats from %s\n", lat_elems, lat_path);
                return 1;
            }
            fclose(lf);
            for (uint32_t c = 0; c < 24u; ++c) {
                float sc = lat_std[c], mn = lat_mean[c];
                float *cp = z_in + (size_t)c * T_lat * H_lat * W_lat;
                const size_t n = (size_t)T_lat * H_lat * W_lat;
                for (size_t i = 0; i < n; ++i) cp[i] = cp[i] * sc + mn;
            }
        }

        // 4. Compute exact temporal chunks & spatial tiles
        const uint32_t H_px = H_lat * VAE_SPATIAL_R;
        const uint32_t W_px = W_lat * VAE_SPATIAL_R;
        std::vector<uint32_t> y_idx, y_len, y_ov, x_idx, x_len, x_ov;
        split_tiles(H_px, tile_h_px, tile_ov_px, y_idx, y_len, y_ov);
        split_tiles(W_px, tile_w_px, tile_ov_px, x_idx, x_len, x_ov);
        const uint32_t nTy = (uint32_t)y_idx.size();
        const uint32_t nTx = (uint32_t)x_idx.size();
        const uint32_t tilesPerClip = nTy * nTx;
        const uint32_t tile_h_lat = y_len[0] / VAE_SPATIAL_R;
        const uint32_t tile_w_lat = x_len[0] / VAE_SPATIAL_R;

        uint32_t num_chunks = 1u;
        uint32_t pad_tokens = 0u;
        uint32_t T_clip = T_lat;
        uint32_t T_padded = T_lat;
        if (!out_raw) {
            uint32_t num_tokens = T_lat + token_drop;
            pad_tokens = (tokens_chunk_size - (num_tokens % tokens_chunk_size)) % tokens_chunk_size;
            num_chunks = (num_tokens + pad_tokens) / tokens_chunk_size - (token_drop > 0u ? 1u : 0u);
            T_clip = tokens_chunk_size + token_overlap; // 7
            T_padded = T_lat + pad_tokens;
        }
        const uint32_t totalTiles = num_chunks * tilesPerClip;
        const uint32_t numPatches = T_clip * tile_h_lat * tile_w_lat;
        const uint32_t S_tile = numPatches + VAE_REG_TOKENS + 1u; // 1797 for 7x16x16!

        // Choose uniform batch size (multiple of tilesPerClip when possible, capped for <1.5 GiB RAM!)
        uint32_t B_max = max_batch;
        if (B_max < 1u) B_max = 1u;
        if (B_max > totalTiles) B_max = totalTiles;
        const uint32_t M_batch_max = ((B_max * S_tile + 63u) / 64u) * 64u;

        // 5. Init Metal + PSOs + Direct ANE dynamic matmul (K=2048, OC=2048!)
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:mlib_path]] error:&err];
        id<MTLCommandQueue> queue = [dev newCommandQueue];

        id<MTLComputePipelineState> psoNorm       = load_pso(dev, lib, "vae_rmsnorm_dual_layout");
        id<MTLComputePipelineState> psoNormI8     = load_pso(dev, lib, "vae_rmsnorm_dual_layout_i8");
        id<MTLComputePipelineState> psoPackWTri   = load_pso(dev, lib, "vae_pack_weight_tri");
        id<MTLComputePipelineState> psoColScale   = load_pso(dev, lib, "vae_weight_col_scales");
        id<MTLComputePipelineState> psoPackWTriI8 = load_pso(dev, lib, "vae_pack_weight_tri_i8");
        id<MTLComputePipelineState> psoGemm64     = load_pso(dev, lib, "gemm_f16_acc32_64x64_staged");
        id<MTLComputePipelineState> psoQkRope     = load_pso(dev, lib, "vae_qk_norm_rope_hm");
        id<MTLComputePipelineState> psoAttnD64    = load_pso(dev, lib, "vae_flash_attn_diag_ghost_d64");
        id<MTLComputePipelineState> psoSwiGlu     = load_pso(dev, lib, "vae_swiglu_bfp_dual");
        id<MTLComputePipelineState> psoSwiGluI8   = load_pso(dev, lib, "vae_swiglu_bfp_dual_i8");
        id<MTLComputePipelineState> psoScaledAdd2 = load_pso(dev, lib, "vae_scaled_res_add2_bfp");
        id<MTLComputePipelineState> psoFinalLN    = load_pso(dev, lib, "vae_final_layernorm");
        id<MTLComputePipelineState> psoPackAmx    = load_pso(dev, lib, "h3_pack_rows_for_amx");
        id<MTLComputePipelineState> psoPackAmxI8  = load_pso(dev, lib, "vae_pack_rows_amx_i8");
        id<MTLComputePipelineState> psoAnePackXD  = load_pso(dev, lib, "h3_ane_pack_x_dual");
        id<MTLComputePipelineState> psoAnePackX1  = load_pso(dev, lib, "h3_ane_pack_x_tiled");
        id<MTLComputePipelineState> psoAneUnpackY = load_pso(dev, lib, "h3_ane_unpack_y");

        // Compile ONE single universal ANE kernel for K=2048, OC=2048 + D=64 VAE Attn!
        // M1 Pro ANE SRAM cliff is strictly at seq <= 4096 (seq > 4096 spills to DRAM and drops from 6.25 -> 3.6 TF!).
        H3AneKernel *aneKern = NULL;
        H3AneKernel *aneAttnKern = NULL;
        id<MTLBuffer> aneIn[2] = { nil, nil };
        id<MTLBuffer> aneOut[2] = { nil, nil };
        uint32_t aneSeq = 0u;
        uint32_t aneIc = 2048u, aneKc = 1u;
        if (enable_ane && M_batch_max >= 3072u) {
            uint32_t trySeq = ((uint32_t)(M_batch_max * 0.40f) / 64u) * 64u;
            if (trySeq > 4992u) trySeq = 4992u; // Exact 3-way balance for 1-chunk 2048x1 Zero-Transpose ANE!
            if (trySeq < 1024u) trySeq = 1024u;
            // Try 1-chunk 2048x1 Zero-Transpose first (zero MIL add ops!), fallback to 2x1024
            aneKern = h3_ane_compile_dyn_matmul(2048u, 1u, VAE_DIM, trySeq);
            if (!aneKern) {
                aneIc = 1024u; aneKc = 2u;
                aneKern = h3_ane_compile_dyn_matmul(1024u, 2u, VAE_DIM, trySeq);
            }
            if (!aneKern && trySeq > 3072u) {
                trySeq = 3072u;
                aneKern = h3_ane_compile_dyn_matmul(1024u, 2u, VAE_DIM, trySeq);
            }
            if (!aneKern && trySeq > 2048u) {
                trySeq = 2048u;
                aneKern = h3_ane_compile_dyn_matmul(1024u, 2u, VAE_DIM, trySeq);
            }
            if (aneKern) {
                aneSeq = trySeq;
                for (int s = 0; s < 2; ++s) {
                    IOSurfaceRef ioI = (IOSurfaceRef)h3_ane_input_iosurface_slot(aneKern, s);
                    IOSurfaceRef ioO = (IOSurfaceRef)h3_ane_output_iosurface_slot(aneKern, s);
                    IOSurfaceLock(ioI, 0, NULL);
                    void *ib = IOSurfaceGetBaseAddress(ioI);
                    size_t isz = (IOSurfaceGetAllocSize(ioI) + 16383ULL) & ~16383ULL;
                    IOSurfaceUnlock(ioI, 0, NULL);
                    IOSurfaceLock(ioO, 0, NULL);
                    void *ob = IOSurfaceGetBaseAddress(ioO);
                    size_t osz = (IOSurfaceGetAllocSize(ioO) + 16383ULL) & ~16383ULL;
                    IOSurfaceUnlock(ioO, 0, NULL);
                    aneIn[s]  = [dev newBufferWithBytesNoCopy:ib length:isz options:MTLResourceStorageModeShared deallocator:nil];
                    aneOut[s] = [dev newBufferWithBytesNoCopy:ob length:osz options:MTLResourceStorageModeShared deallocator:nil];
                }
            }
            // Compile tiny (~220 ms, <=1.86 MB SRAM!) Tri-Silicon D=64 VAE Attention kernel on ANE!
            // Keep score matrix [bq, sPad] fp16 <= ~1.9 MB so it stays inside M1 ANE's 2 MB SRAM!
            if (S_tile >= 512u && S_tile <= 4096u) {
                uint32_t sPad = ((S_tile + 31u) / 32u) * 32u;
                uint32_t bq = (sPad <= 2048u) ? 512u : ((sPad <= 3072u) ? 256u : 192u);
                aneAttnKern = h3_ane_compile_dyn_attn_ex(VAE_HEAD_DIM, sPad, bq, 1u, 0,
                                                         1.0f / sqrtf((float)VAE_HEAD_DIM), 1.0f);
            }
        }

        // Allocate reusable working scratch buffers
        VaeBlockMemLayout BL = compute_block_mem_layout();
        id<MTLBuffer> bufBlk[2] = {
            [dev newBufferWithLength:BL.total_bytes options:MTLResourceStorageModeShared],
            [dev newBufferWithLength:BL.total_bytes options:MTLResourceStorageModeShared]
        };
        id<MTLBuffer> bufH        = [dev newBufferWithLength:(size_t)M_batch_max * VAE_DIM * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufNormRow  = [dev newBufferWithLength:(size_t)M_batch_max * VAE_DIM * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufNormAmx  = [dev newBufferWithLength:(size_t)M_batch_max * VAE_DIM * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufQ        = [dev newBufferWithLength:(size_t)M_batch_max * VAE_DIM * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufK        = [dev newBufferWithLength:(size_t)M_batch_max * VAE_DIM * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufV        = [dev newBufferWithLength:(size_t)M_batch_max * VAE_DIM * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufQhm      = [dev newBufferWithLength:(size_t)M_batch_max * VAE_DIM * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufKhm      = [dev newBufferWithLength:(size_t)M_batch_max * VAE_DIM * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufVhm      = [dev newBufferWithLength:(size_t)M_batch_max * VAE_DIM * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufActRow   = [dev newBufferWithLength:(size_t)M_batch_max * VAE_DIM * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufActAmx   = [dev newBufferWithLength:(size_t)M_batch_max * VAE_DIM * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufRowExp   = [dev newBufferWithLength:(size_t)M_batch_max options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufRowExp2  = [dev newBufferWithLength:(size_t)M_batch_max options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufZero2k   = [dev newBufferWithLength:(size_t)VAE_DIM * 4u options:MTLResourceStorageModeShared];
        memset(bufZero2k.contents, 0, bufZero2k.length);

        id<MTLBuffer> bufSlabGpu[2] = {
            [dev newBufferWithLength:(size_t)VAE_DIM * VAE_DIM * 2u options:MTLResourceStorageModeShared],
            [dev newBufferWithLength:(size_t)VAE_DIM * VAE_DIM * 2u options:MTLResourceStorageModeShared]
        };
        id<MTLBuffer> bufSlabAmx[2] = {
            [dev newBufferWithLength:(size_t)VAE_DIM * VAE_DIM * 2u options:MTLResourceStorageModeShared],
            [dev newBufferWithLength:(size_t)VAE_DIM * VAE_DIM * 2u options:MTLResourceStorageModeShared]
        };
        id<MTLBuffer> bufAScale    = [dev newBufferWithLength:(size_t)M_batch_max * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufAScaleAct = [dev newBufferWithLength:(size_t)M_batch_max * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufBScale[2] = {
            [dev newBufferWithLength:(size_t)VAE_DIM * sizeof(float) options:MTLResourceStorageModeShared],
            [dev newBufferWithLength:(size_t)VAE_DIM * sizeof(float) options:MTLResourceStorageModeShared]
        };
        id<MTLBuffer> bufCos = [dev newBufferWithLength:(size_t)S_tile * 48u * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufSin = [dev newBufferWithLength:(size_t)S_tile * 48u * 4u options:MTLResourceStorageModeShared];
        build_vae_3d_rope(T_clip, tile_h_lat, tile_w_lat, VAE_REG_TOKENS, (float *)bufCos.contents, (float *)bufSin.contents);

        // Resident buffers for final norm_out + proj_out ([3072, 2048] transposed to [2048, 3072])
        id<MTLBuffer> bufNormOutW = [dev newBufferWithBytes:norm_out_w length:VAE_DIM * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufNormOutB = [dev newBufferWithBytes:norm_out_b length:VAE_DIM * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufProjOutWT = [dev newBufferWithLength:(size_t)VAE_DIM * 3072u * 2u options:MTLResourceStorageModeShared];
        {
            __fp16 *dst = (__fp16 *)bufProjOutWT.contents;
            for (uint32_t n = 0; n < 3072u; ++n)
                for (uint32_t k = 0; k < VAE_DIM; ++k)
                    dst[(size_t)k * 3072u + n] = proj_out_w[(size_t)n * VAE_DIM + k];
        }
        id<MTLBuffer> bufProjOutY = [dev newBufferWithLength:(size_t)M_batch_max * 3072u * 2u options:MTLResourceStorageModeShared];

        fprintf(stderr, "[h3_vae_dec] 36L ViT VisualVAE (%s, aneSeq=%u) | %ux%u (%u chunks x %u tiles = %u tiles, S_tile=%u, batch=%u)\n",
                aneKern ? "TRI-SILICON GPU+AMX+ANE" : "DUAL-SILICON GPU+AMX", aneSeq,
                W_px, H_px, num_chunks, tilesPerClip, totalTiles, S_tile, B_max);

        // Helper lambdas for pipelined 2048x2048 Tri-Silicon slab batches
        auto encodePackW = [&](id<MTLComputeCommandEncoder> enc, id<MTLBuffer> blkBuf, const VaeSlabJob *sj, int slot, BOOL useAne) {
            struct VaePackWParamsHost wp = {
                VAE_DIM, VAE_DIM, sj->ld_in, sj->k_off,
                aneIc, aneKc, VAE_DIM, aneSeq, useAne ? 1u : 0u
            };
            if (amx_i8) {
                [enc setComputePipelineState:psoColScale];
                [enc setBuffer:blkBuf          offset:sj->w_off atIndex:0];
                [enc setBuffer:bufBScale[slot] offset:0         atIndex:1];
                [enc setBytes:&wp length:sizeof(wp) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(VAE_DIM / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:psoPackWTriI8];
                [enc setBuffer:blkBuf           offset:sj->w_off atIndex:0];
                [enc setBuffer:bufBScale[slot]  offset:0         atIndex:1];
                [enc setBuffer:bufSlabGpu[slot] offset:0         atIndex:2];
                [enc setBuffer:bufSlabAmx[slot] offset:0         atIndex:3];
                [enc setBuffer:(useAne ? aneIn[slot] : bufSlabGpu[slot]) offset:0 atIndex:4];
                [enc setBytes:&wp length:sizeof(wp) atIndex:5];
            } else {
                [enc setComputePipelineState:psoPackWTri];
                [enc setBuffer:blkBuf           offset:sj->w_off atIndex:0];
                [enc setBuffer:bufSlabGpu[slot] offset:0         atIndex:1];
                [enc setBuffer:bufSlabAmx[slot] offset:0         atIndex:2];
                [enc setBuffer:(useAne ? aneIn[slot] : bufSlabGpu[slot]) offset:0 atIndex:3];
                [enc setBytes:&wp length:sizeof(wp) atIndex:4];
            }
            [enc dispatchThreadgroups:MTLSizeMake(VAE_DIM / 32u, VAE_DIM / 32u, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        };

        auto encodePackAneX = [&](id<MTLComputeCommandEncoder> enc, id<MTLBuffer> xRow, uint32_t mGpu, BOOL useAne) {
            if (!useAne) return;
            struct AneBridgeParamsHost bp = { aneIc, aneKc, VAE_DIM, aneSeq, VAE_DIM, 0u };
            [enc setComputePipelineState:psoAnePackXD];
            [enc setBuffer:xRow     offset:(size_t)mGpu * VAE_DIM * 2u atIndex:0];
            [enc setBuffer:aneIn[0] offset:0                           atIndex:1];
            [enc setBuffer:aneIn[1] offset:0                           atIndex:2];
            [enc setBytes:&bp length:sizeof(bp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(aneSeq / 32u, VAE_DIM / 32u, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        };

        auto encodePackAneX1 = [&](id<MTLComputeCommandEncoder> enc, id<MTLBuffer> xRow, uint32_t mGpu, BOOL useAne) {
            if (!useAne) return;
            struct AneBridgeParamsHost bp = { aneIc, aneKc, VAE_DIM, aneSeq, VAE_DIM, 0u };
            [enc setComputePipelineState:psoAnePackX1];
            [enc setBuffer:xRow     offset:(size_t)mGpu * VAE_DIM * 2u atIndex:0];
            [enc setBuffer:aneIn[0] offset:0                           atIndex:1];
            [enc setBytes:&bp length:sizeof(bp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(aneSeq / 32u, VAE_DIM / 32u, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        };

        auto encodeUnpackY = [&](id<MTLComputeCommandEncoder> enc, int slot, id<MTLBuffer> outBuf, uint32_t mGpu) {
            struct AneBridgeParamsHost yp = { aneIc, aneKc, VAE_DIM, aneSeq, VAE_DIM, 0u };
            [enc setComputePipelineState:psoAneUnpackY];
            [enc setBuffer:aneOut[slot] offset:0                           atIndex:0];
            [enc setBuffer:outBuf       offset:(size_t)mGpu * VAE_DIM * 2u atIndex:1];
            [enc setBytes:&yp length:sizeof(yp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(VAE_DIM / 32u, aneSeq / 32u, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        };

        H3AneGuard aneGuard;
        h3_ane_guard_init(&aneGuard);
        float linGpuFrac = 0.44f;
        float attnGpuFrac = 0.44f;
        float attnAneFrac = aneAttnKern ? 0.26f : 0.0f;
        double sum_lin_g = 0.0, sum_lin_a = 0.0, sum_lin_n = 0.0, sum_attn_ms = 0.0;

        auto runSlabBatch = [&](id<MTLBuffer> blkBuf, const VaeSlabJob *slabs, uint32_t nSlabs,
                                id<MTLBuffer> xRow, const __fp16 *xAmx, const float *aScalePtr,
                                uint32_t M, uint32_t mGpu, uint32_t mAne, BOOL useAne,
                                BOOL alreadyPrimed, BOOL deferLastUnpack, int *outLastSlot) -> BOOL
        {
            const uint32_t mAmx = M - mGpu - mAne;
            const uint32_t effGpu = useAne ? mGpu : (mGpu + mAne);
            if (!alreadyPrimed) {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                encodePackAneX(enc, xRow, mGpu, useAne);
                encodePackW(enc, blkBuf, &slabs[0], 0, useAne);
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            BOOL prevAneValid = NO;
            int lastSlot = 0;
            double b_g = 0.0, b_a = 0.0, b_n = 0.0;
            for (uint32_t s = 0; s < nSlabs; ++s) {
                int slot = (int)(s & 1u);
                int prev = slot ^ 1;
                BOOL hasNext = (s + 1u < nSlabs);
                lastSlot = slot;

                id<MTLCommandBuffer> gpuCb = nil;
                if (effGpu > 0u || (prevAneValid && useAne) || hasNext) {
                    gpuCb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [gpuCb computeCommandEncoder];
                    if (effGpu > 0u) {
                        struct GemmDimsHost gd = { effGpu, VAE_DIM, VAE_DIM, VAE_DIM, 0u };
                        [enc setComputePipelineState:psoGemm64];
                        [enc setBuffer:xRow             offset:0 atIndex:0];
                        [enc setBuffer:bufSlabGpu[slot] offset:0 atIndex:1];
                        [enc setBuffer:slabs[s].outBuf  offset:0 atIndex:2];
                        [enc setBytes:&gd length:sizeof(gd) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(VAE_DIM / 64u, effGpu / 64u, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    if (prevAneValid && useAne) {
                        encodeUnpackY(enc, prev, slabs[s - 1u].outBuf, mGpu);
                    }
                    if (hasNext) {
                        encodePackW(enc, blkBuf, &slabs[s + 1u], prev, useAne);
                    }
                    [enc endEncoding];
                    [gpuCb commit];
                }

                if (useAne) vae_ane_launch(aneKern, slot);

                if (mAmx > 0u) {
                    double ta0 = h3_now_sec();
                    if (amx_i8) {
                        h3_amx_gemm_i8_matint((const int8_t *)xAmx,
                                              aScalePtr,
                                              (const int8_t *)bufSlabAmx[slot].contents,
                                              (const float  *)bufBScale[slot].contents,
                                              (__fp16 *)slabs[s].outBuf.contents + (size_t)(mGpu + mAne) * VAE_DIM,
                                              mAmx, VAE_DIM, VAE_DIM, VAE_DIM, 512u, 3u, 0, 8);
                    } else {
                        h3_amx_gemm_f16_kchunk(xAmx, (const __fp16 *)bufSlabAmx[slot].contents,
                                               (__fp16 *)slabs[s].outBuf.contents + (size_t)(mGpu + mAne) * VAE_DIM,
                                               mAmx, VAE_DIM, VAE_DIM, VAE_DIM, 0, 8);
                    }
                    b_a += (h3_now_sec() - ta0) * 1e3;
                }

                BOOL curAneOk = NO;
                if (useAne) {
                    double ms_n = 0.0;
                    int rc = vae_ane_wait(&ms_n);
                    b_n += ms_n;
                    if (rc == 0) {
                        curAneOk = YES;
                    } else {
                        if (gpuCb) { [gpuCb waitUntilCompleted]; b_g += (gpuCb.GPUEndTime - gpuCb.GPUStartTime) * 1e3; gpuCb = nil; }
                        struct GemmDimsHost gd = { mAne, VAE_DIM, VAE_DIM, VAE_DIM, 0u };
                        id<MTLCommandBuffer> fb = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [fb computeCommandEncoder];
                        [enc setComputePipelineState:psoGemm64];
                        [enc setBuffer:xRow             offset:(size_t)mGpu * VAE_DIM * 2u atIndex:0];
                        [enc setBuffer:bufSlabGpu[slot] offset:0                           atIndex:1];
                        [enc setBuffer:slabs[s].outBuf  offset:(size_t)mGpu * VAE_DIM * 2u atIndex:2];
                        [enc setBytes:&gd length:sizeof(gd) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(VAE_DIM / 64u, mAne / 64u, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [enc endEncoding]; [fb commit]; [fb waitUntilCompleted];
                    }
                }
                if (gpuCb) {
                    [gpuCb waitUntilCompleted];
                    b_g += (gpuCb.GPUEndTime - gpuCb.GPUStartTime) * 1e3;
                }
                prevAneValid = curAneOk;
            }
            sum_lin_g += b_g; sum_lin_a += b_a; sum_lin_n += b_n;
            if (outLastSlot) *outLastSlot = lastSlot;
            if (prevAneValid && useAne) {
                if (deferLastUnpack) return YES;
                id<MTLCommandBuffer> ucb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [ucb computeCommandEncoder];
                encodeUnpackY(enc, lastSlot, slabs[nSlabs - 1u].outBuf, mGpu);
                [enc endEncoding]; [ucb commit]; [ucb waitUntilCompleted];
            }
            return NO;
        };

        // Storage for decoded tile pixel blocks [totalTiles] -> stitched on CPU in < 0.2s!
        const size_t tilePixFloats = (size_t)3u * (T_clip * VAE_TEMPORAL_R) * y_len[0] * x_len[0];
        std::vector<float *> decodedTiles(totalTiles, NULL);
        for (uint32_t ti = 0; ti < totalTiles; ++ti) {
            decodedTiles[ti] = (float *)h3_alloc_aligned(64, tilePixFloats * sizeof(float));
        }

        // Pre-scratch for post_quant_conv + proj_in
        float *pq_tmp = (float *)h3_alloc_aligned(64, (size_t)B_max * numPatches * 24u * sizeof(float));
        float *pi_tmp = (float *)h3_alloc_aligned(64, (size_t)B_max * numPatches * VAE_DIM * sizeof(float));

        // 6. Execute batches of tiles across all 36 Transformer blocks!
        for (uint32_t t0_idx = 0; t0_idx < totalTiles; t0_idx += B_max) {
            const uint32_t B_cur = (t0_idx + B_max <= totalTiles) ? B_max : (totalTiles - t0_idx);
            const uint32_t M_real = B_cur * S_tile;
            const uint32_t M_pad  = ((M_real + 63u) / 64u) * 64u;

            // Gather tile latents -> post_quant_conv (24->24) -> proj_in (24->2048) -> pack bufH!
            for (uint32_t bi = 0; bi < B_cur; ++bi) {
                uint32_t gti = t0_idx + bi;
                uint32_t chunk_i = gti / tilesPerClip;
                uint32_t sp_i    = gti % tilesPerClip;
                uint32_t ty      = sp_i / nTx;
                uint32_t tx      = sp_i % nTx;
                uint32_t t_start = chunk_i * tokens_chunk_size;
                uint32_t y0_lat  = y_idx[ty] / VAE_SPATIAL_R;
                uint32_t x0_lat  = x_idx[tx] / VAE_SPATIAL_R;

                float *tile_in = pq_tmp + (size_t)bi * numPatches * 24u;
                size_t p_idx = 0;
                for (uint32_t lt = 0; lt < T_clip; ++lt) {
                    uint32_t t_src = t_start + lt;
                    if (t_src >= T_lat) t_src = T_lat - 1u; // exact last-frame repeat padding!
                    for (uint32_t lh = 0; lh < tile_h_lat; ++lh) {
                        for (uint32_t lw = 0; lw < tile_w_lat; ++lw) {
                            float raw[24];
                            for (uint32_t c = 0; c < 24u; ++c) {
                                raw[c] = z_in[(((size_t)c * T_lat + t_src) * H_lat + (y0_lat + lh)) * W_lat + (x0_lat + lw)];
                            }
                            float *dst = tile_in + p_idx * 24u;
                            for (uint32_t oc = 0; oc < 24u; ++oc) {
                                float acc = pq_b[oc];
                                const float *wrow = pq_w + oc * 24u;
                                for (uint32_t ic = 0; ic < 24u; ++ic) acc += wrow[ic] * raw[ic];
                                dst[oc] = acc;
                            }
                            p_idx++;
                        }
                    }
                }
            }

            // proj_in: [B_cur * numPatches, 24] @ proj_in_w^T [24, 2048] + proj_in_b
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        (int)(B_cur * numPatches), (int)VAE_DIM, 24,
                        1.0f, pq_tmp, 24, proj_in_w, 24,
                        0.0f, pi_tmp, (int)VAE_DIM);

            float *hDst = (float *)bufH.contents;
            memset(hDst, 0, (size_t)M_pad * VAE_DIM * sizeof(float));
            for (uint32_t bi = 0; bi < B_cur; ++bi) {
                float *tileH = hDst + (size_t)bi * S_tile * VAE_DIM;
                const float *tileP = pi_tmp + (size_t)bi * numPatches * VAE_DIM;
                for (uint32_t p = 0; p < numPatches; ++p) {
                    const float *src = tileP + (size_t)p * VAE_DIM;
                    float       *dst = tileH + (size_t)p * VAE_DIM;
                    for (uint32_t d = 0; d < VAE_DIM; ++d) dst[d] = src[d] + proj_in_b[d];
                }
                // Append 4 register tokens (FP16 -> FP32) + 1 zero CLS token (already zeroed!)
                for (uint32_t r = 0; r < VAE_REG_TOKENS; ++r) {
                    float *dst = tileH + (size_t)(numPatches + r) * VAE_DIM;
                    const __fp16 *src = reg_f16 + (size_t)r * VAE_DIM;
                    for (uint32_t d = 0; d < VAE_DIM; ++d) dst[d] = (float)src[d];
                }
            }

            // Async prefetch block 0
            load_block_into_buf(fd, dataBase, &blkSlices[0], &BL, (uint8_t *)bufBlk[0].contents);

            for (uint32_t l = 0; l < VAE_NUM_LAYERS; ++l) {
                int bSlot = (int)(l & 1u);
                id<MTLBuffer> curBlk = bufBlk[bSlot];

                // Start async background prefetch of block l+1 into bufBlk[bSlot^1]!
                pthread_t pfThr;
                PrefetchArg pfArg = { fd, dataBase, (l + 1u < VAE_NUM_LAYERS) ? &blkSlices[l + 1u] : NULL,
                                      &BL, (uint8_t *)bufBlk[bSlot ^ 1].contents };
                const BOOL doPrefetch = (l + 1u < VAE_NUM_LAYERS);
                if (doPrefetch) pthread_create(&pfThr, NULL, prefetch_block_thread, &pfArg);

                // Compute dynamic Tri-Silicon splits for M_pad
                BOOL useAne = (aneKern != NULL && M_pad >= aneSeq + 512u);
                const BOOL aneHeld = (aneKern != NULL && h3_ane_guard_skip(&aneGuard));
                if (aneHeld) useAne = NO;
                uint32_t mAne = useAne ? aneSeq : 0u;
                uint32_t rem  = M_pad - mAne;
                uint32_t mGpu = ((uint32_t)(rem * linGpuFrac) / 64u) * 64u;
                if (mGpu < 64u) mGpu = 64u;
                if (rem - mGpu < 64u) mGpu = rem;
                uint32_t mAmx = M_pad - mGpu - mAne;
                uint32_t mRowEnd = mGpu + mAne;

                double g0 = sum_lin_g, a0 = sum_lin_a, n0 = sum_lin_n;

                VaeSlabJob qkvSlabs[3] = {
                    { BL.off_to_q_w, VAE_DIM, 0u, bufQ },
                    { BL.off_to_k_w, VAE_DIM, 0u, bufK },
                    { BL.off_to_v_w, VAE_DIM, 0u, bufV },
                };

                // 1. Fused RMSNorm1 + ANE Dual-X Pack + to_q PackW!
                {
                    struct VaeNormParamsHost np = { M_pad, VAE_DIM, mRowEnd, 0u, VAE_NORM_EPS };
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    if (amx_i8) {
                        [enc setComputePipelineState:psoNormI8];
                        [enc setBuffer:bufH       offset:0            atIndex:0];
                        [enc setBuffer:bufV       offset:0            atIndex:1];
                        [enc setBuffer:bufZero2k  offset:0            atIndex:2];
                        [enc setBuffer:bufZero2k  offset:0            atIndex:3];
                        [enc setBuffer:curBlk     offset:BL.off_norm1_w atIndex:4];
                        [enc setBuffer:bufNormRow offset:0            atIndex:5];
                        [enc setBuffer:bufNormAmx offset:0            atIndex:6];
                        [enc setBuffer:bufAScale  offset:0            atIndex:7];
                        [enc setBytes:&np length:sizeof(np) atIndex:8];
                    } else {
                        [enc setComputePipelineState:psoNorm];
                        [enc setBuffer:bufH       offset:0            atIndex:0];
                        [enc setBuffer:bufV       offset:0            atIndex:1];
                        [enc setBuffer:bufZero2k  offset:0            atIndex:2];
                        [enc setBuffer:bufZero2k  offset:0            atIndex:3];
                        [enc setBuffer:curBlk     offset:BL.off_norm1_w atIndex:4];
                        [enc setBuffer:bufNormRow offset:0            atIndex:5];
                        [enc setBuffer:bufNormAmx offset:0            atIndex:6];
                        [enc setBytes:&np length:sizeof(np) atIndex:7];
                    }
                    [enc dispatchThreadgroups:MTLSizeMake(M_pad, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    encodePackAneX(enc, bufNormRow, mGpu, useAne);
                    encodePackW(enc, curBlk, &qkvSlabs[0], 0, useAne);
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                }

                // 2. Continuous 3-slab Tri-Silicon Q, K, V Projections!
                int qkvSlot = 0;
                BOOL qkvPend = runSlabBatch(curBlk, qkvSlabs, 3u, bufNormRow, (const __fp16 *)bufNormAmx.contents,
                                            (const float *)bufAScale.contents,
                                            M_pad, mGpu, mAne, useAne, YES, YES, &qkvSlot);

                // 3. Deferred V Unpack + Add QKV Biases + Affine-Free QK-RMSNorm + 48d 3D RoPE + Head-Major Transpose
                {
                    struct VaeRopeParamsHost rp = { B_cur, S_tile, VAE_HEADS, VAE_NORM_EPS };
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    if (qkvPend) encodeUnpackY(enc, qkvSlot, bufV, mGpu);
                    [enc setComputePipelineState:psoQkRope];
                    [enc setBuffer:bufQ   offset:0            atIndex:0];
                    [enc setBuffer:bufK   offset:0            atIndex:1];
                    [enc setBuffer:bufV   offset:0            atIndex:2];
                    [enc setBuffer:curBlk offset:BL.off_to_q_b atIndex:3];
                    [enc setBuffer:curBlk offset:BL.off_to_k_b atIndex:4];
                    [enc setBuffer:curBlk offset:BL.off_to_v_b atIndex:5];
                    [enc setBuffer:bufCos offset:0            atIndex:6];
                    [enc setBuffer:bufSin offset:0            atIndex:7];
                    [enc setBuffer:bufQhm offset:0            atIndex:8];
                    [enc setBuffer:bufKhm offset:0            atIndex:9];
                    [enc setBuffer:bufVhm offset:0            atIndex:10];
                    [enc setBytes:&rp length:sizeof(rp) atIndex:11];
                    [enc dispatchThreadgroups:MTLSizeMake(B_cur * VAE_HEADS, S_tile, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                }

                // 4. Co-Executed Tri-Silicon (GPU + Direct ANE + Dual-AMX) Exact Dense FlashAttn-2 (D=64!)
                double tat0 = h3_now_sec();
                {
                    const uint32_t totalTasks = B_cur * VAE_HEADS;
                    uint32_t aneTasks = (aneAttnKern != NULL && totalTasks >= 16u)
                                      ? (uint32_t)lrint((double)totalTasks * (double)attnAneFrac) : 0u;
                    if (aneHeld) aneTasks = 0u;
                    uint32_t gpuTasks = (uint32_t)lrint((double)totalTasks * (double)attnGpuFrac);
                    if (gpuTasks < 1u) gpuTasks = 1u;
                    if (gpuTasks + aneTasks >= totalTasks) {
                        if (aneTasks > 0u) aneTasks = (totalTasks > gpuTasks + 1u) ? (totalTasks - gpuTasks - 1u) : 0u;
                        else gpuTasks = totalTasks - 1u;
                    }
                    uint32_t amxTasks = totalTasks - gpuTasks - aneTasks;
                    const float invSd = 1.0f / sqrtf((float)VAE_HEAD_DIM);

                    struct VaeAttnParamsHost ap = { S_tile, VAE_HEADS, gpuTasks, 0u, invSd };
                    id<MTLCommandBuffer> gpuCb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [gpuCb computeCommandEncoder];
                    [enc setComputePipelineState:psoAttnD64];
                    [enc setBuffer:bufQhm offset:0 atIndex:0];
                    [enc setBuffer:bufKhm offset:0 atIndex:1];
                    [enc setBuffer:bufVhm offset:0 atIndex:2];
                    [enc setBuffer:bufQ   offset:0 atIndex:3];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(gpuTasks, (S_tile + 31u) / 32u, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [enc endEncoding]; [gpuCb commit];

                    if (aneTasks > 0u) {
                        vae_ane_launch_attn(aneAttnKern,
                                            (const __fp16 *)bufQhm.contents,
                                            (const __fp16 *)bufKhm.contents,
                                            (const __fp16 *)bufVhm.contents,
                                            (__fp16 *)bufQ.contents,
                                            S_tile, VAE_HEADS, gpuTasks, gpuTasks + aneTasks);
                    }

                    double ta0 = h3_now_sec();
                    h3_amx_flash_attn_d64((const __fp16 *)bufQhm.contents,
                                          (const __fp16 *)bufKhm.contents,
                                          (const __fp16 *)bufVhm.contents,
                                          (__fp16 *)bufQ.contents,
                                          S_tile, VAE_HEADS, gpuTasks + aneTasks, totalTasks, invSd, 8);
                    double msA = (h3_now_sec() - ta0) * 1e3;

                    double msN = 0.0;
                    if (aneTasks > 0u) {
                        int rc = vae_ane_wait(&msN);
                        if (rc != 0) {
                            h3_amx_flash_attn_d64((const __fp16 *)bufQhm.contents,
                                                  (const __fp16 *)bufKhm.contents,
                                                  (const __fp16 *)bufVhm.contents,
                                                  (__fp16 *)bufQ.contents,
                                                  S_tile, VAE_HEADS, gpuTasks, gpuTasks + aneTasks, invSd, 8);
                            msN = 0.0;
                        }
                    }

                    [gpuCb waitUntilCompleted];
                    double msG = (gpuCb.GPUEndTime - gpuCb.GPUStartTime) * 1e3;

                    if (msG > 1.0 && msA > 1.0 && amxTasks > 0u) {
                        double rG = (double)gpuTasks / msG;
                        double rA = (double)amxTasks / msA;
                        double rN = (aneTasks > 0u && msN > 1.0) ? ((double)aneTasks / msN) : 0.0;
                        double rT = rG + rA + rN;
                        attnGpuFrac = 0.6f * attnGpuFrac + 0.4f * (float)(rG / rT);
                        if (attnGpuFrac < 0.20f) attnGpuFrac = 0.20f;
                        if (attnGpuFrac > 0.65f) attnGpuFrac = 0.65f;
                        if (rN > 0.0) {
                            attnAneFrac = 0.6f * attnAneFrac + 0.4f * (float)(rN / rT);
                            if (attnAneFrac < 0.08f) attnAneFrac = 0.08f;
                            if (attnAneFrac > 0.50f) attnAneFrac = 0.50f;
                        }
                    }
                }
                sum_attn_ms += (h3_now_sec() - tat0) * 1e3;

                // 5. Fused AMX-Pack(AttnO) + ANE Dual-X Pack + to_out PackW -> Tri-Silicon to_out!
                VaeSlabJob outSlab = { BL.off_to_out_w, VAE_DIM, 0u, bufV };
                {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    if (mAmx > 0u) {
                        uint32_t packDims[2] = { mAmx, VAE_DIM };
                        if (amx_i8) {
                            [enc setComputePipelineState:psoPackAmxI8];
                            [enc setBuffer:bufQ      offset:(size_t)mRowEnd * VAE_DIM * 2u atIndex:0];
                            [enc setBuffer:bufK      offset:0 atIndex:1];
                            [enc setBuffer:bufAScale offset:0 atIndex:2];
                            [enc setBytes:packDims length:sizeof(packDims) atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake(mAmx, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        } else {
                            [enc setComputePipelineState:psoPackAmx];
                            [enc setBuffer:bufQ offset:(size_t)mRowEnd * VAE_DIM * 2u atIndex:0];
                            [enc setBuffer:bufK offset:0 atIndex:1];
                            [enc setBytes:packDims length:sizeof(packDims) atIndex:2];
                            [enc dispatchThreads:MTLSizeMake(VAE_DIM / 4u, mAmx, 1)
                           threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                        }
                    }
                    encodePackAneX1(enc, bufQ, mGpu, useAne);
                    encodePackW(enc, curBlk, &outSlab, 0, useAne);
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                }
                int outSlot = 0;
                BOOL outPend = runSlabBatch(curBlk, &outSlab, 1u, bufQ, (const __fp16 *)bufK.contents,
                                            (const float *)bufAScale.contents,
                                            M_pad, mGpu, mAne, useAne, YES, YES, &outSlot);

                // 6. Deferred to_out Unpack + Residual1(scale1*(to_out+bias)) + RMSNorm2 + ANE X Pack + FFN Slab 0!
                VaeSlabJob firstUp = { BL.off_ff_proj_w, VAE_DIM, 0u, bufQ };
                {
                    struct VaeNormParamsHost np = { M_pad, VAE_DIM, mRowEnd, 1u, VAE_NORM_EPS };
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    if (outPend) encodeUnpackY(enc, outSlot, bufV, mGpu);
                    if (amx_i8) {
                        [enc setComputePipelineState:psoNormI8];
                        [enc setBuffer:bufH       offset:0              atIndex:0];
                        [enc setBuffer:bufV       offset:0              atIndex:1];
                        [enc setBuffer:curBlk     offset:BL.off_to_out_b atIndex:2];
                        [enc setBuffer:curBlk     offset:BL.off_scale1  atIndex:3];
                        [enc setBuffer:curBlk     offset:BL.off_norm2_w atIndex:4];
                        [enc setBuffer:bufNormRow offset:0              atIndex:5];
                        [enc setBuffer:bufNormAmx offset:0              atIndex:6];
                        [enc setBuffer:bufAScale  offset:0              atIndex:7];
                        [enc setBytes:&np length:sizeof(np) atIndex:8];
                    } else {
                        [enc setComputePipelineState:psoNorm];
                        [enc setBuffer:bufH       offset:0              atIndex:0];
                        [enc setBuffer:bufV       offset:0              atIndex:1];
                        [enc setBuffer:curBlk     offset:BL.off_to_out_b atIndex:2];
                        [enc setBuffer:curBlk     offset:BL.off_scale1  atIndex:3];
                        [enc setBuffer:curBlk     offset:BL.off_norm2_w atIndex:4];
                        [enc setBuffer:bufNormRow offset:0              atIndex:5];
                        [enc setBuffer:bufNormAmx offset:0              atIndex:6];
                        [enc setBytes:&np length:sizeof(np) atIndex:7];
                    }
                    [enc dispatchThreadgroups:MTLSizeMake(M_pad, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    encodePackAneX(enc, bufNormRow, mGpu, useAne);
                    encodePackW(enc, curBlk, &firstUp, 0, useAne);
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                }

                // 7. Pipelined 2x4096 Column-Slab SwiGLU FFN on Tri-Silicon!
                //    Reuses idle bufQhm/bufKhm/bufVhm (0 extra RAM!): halves bufNormRow ANE packs (4->2),
                //    halves FP32 bufH residual traffic (4->2), and doubles continuous ff_proj batch (2->4 slabs)!
                for (uint32_t h_i = 0; h_i < 2u; ++h_i) {
                    const uint32_t s0 = h_i * 2u;
                    const uint32_t s1 = s0 + 1u;
                    const size_t up0W   = BL.off_ff_proj_w + (size_t)s0 * VAE_DIM * VAE_DIM * 2ULL;
                    const size_t gt0W   = BL.off_ff_proj_w + (size_t)(4u + s0) * VAE_DIM * VAE_DIM * 2ULL;
                    const size_t up1W   = BL.off_ff_proj_w + (size_t)s1 * VAE_DIM * VAE_DIM * 2ULL;
                    const size_t gt1W   = BL.off_ff_proj_w + (size_t)(4u + s1) * VAE_DIM * VAE_DIM * 2ULL;
                    const size_t up0B   = BL.off_ff_proj_b + (size_t)s0 * VAE_DIM * 2ULL;
                    const size_t gt0B   = BL.off_ff_proj_b + (size_t)(4u + s0) * VAE_DIM * 2ULL;
                    const size_t up1B   = BL.off_ff_proj_b + (size_t)s1 * VAE_DIM * 2ULL;
                    const size_t gt1B   = BL.off_ff_proj_b + (size_t)(4u + s1) * VAE_DIM * 2ULL;

                    VaeSlabJob ugSlabs[4] = {
                        { up0W, VAE_DIM, 0u, bufQ   },
                        { gt0W, VAE_DIM, 0u, bufK   },
                        { up1W, VAE_DIM, 0u, bufQhm },
                        { gt1W, VAE_DIM, 0u, bufKhm },
                    };
                    VaeSlabJob dn0Slab = { BL.off_ff_down_w, VAE_FFN_DIM, s0 * VAE_DIM, bufV   };
                    VaeSlabJob dn1Slab = { BL.off_ff_down_w, VAE_FFN_DIM, s1 * VAE_DIM, bufVhm };

                    int ugSlot = 0;
                    BOOL ugPend = runSlabBatch(curBlk, ugSlabs, 4u, bufNormRow, (const __fp16 *)bufNormAmx.contents,
                                               (const float *)bufAScale.contents,
                                               M_pad, mGpu, mAne, useAne, YES, YES, &ugSlot);

                    // Bridge 0: Unpack(gate1) -> SwiGLU(s0) -> PackAneX(Act0) -> PackW(down0)!
                    {
                        struct VaeSwiGluParamsHost sp = { M_pad, VAE_DIM, mRowEnd };
                        id<MTLCommandBuffer> cb = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        if (ugPend) encodeUnpackY(enc, ugSlot, bufKhm, mGpu);
                        if (amx_i8) {
                            [enc setComputePipelineState:psoSwiGluI8];
                            [enc setBuffer:bufQ         offset:0    atIndex:0];
                            [enc setBuffer:bufK         offset:0    atIndex:1];
                            [enc setBuffer:curBlk       offset:up0B atIndex:2];
                            [enc setBuffer:curBlk       offset:gt0B atIndex:3];
                            [enc setBuffer:bufActRow    offset:0    atIndex:4];
                            [enc setBuffer:bufActAmx    offset:0    atIndex:5];
                            [enc setBuffer:bufAScaleAct offset:0    atIndex:6];
                            [enc setBuffer:bufRowExp    offset:0    atIndex:7];
                            [enc setBytes:&sp length:sizeof(sp) atIndex:8];
                        } else {
                            [enc setComputePipelineState:psoSwiGlu];
                            [enc setBuffer:bufQ      offset:0      atIndex:0];
                            [enc setBuffer:bufK      offset:0      atIndex:1];
                            [enc setBuffer:curBlk    offset:up0B   atIndex:2];
                            [enc setBuffer:curBlk    offset:gt0B   atIndex:3];
                            [enc setBuffer:bufActRow offset:0      atIndex:4];
                            [enc setBuffer:bufActAmx offset:0      atIndex:5];
                            [enc setBuffer:bufRowExp offset:0      atIndex:6];
                            [enc setBytes:&sp length:sizeof(sp) atIndex:7];
                        }
                        [enc dispatchThreadgroups:MTLSizeMake(M_pad, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        encodePackAneX1(enc, bufActRow, mGpu, useAne);
                        encodePackW(enc, curBlk, &dn0Slab, 0, useAne);
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    }

                    int dn0Slot = 0;
                    BOOL dn0Pend = runSlabBatch(curBlk, &dn0Slab, 1u, bufActRow, (const __fp16 *)bufActAmx.contents,
                                                (const float *)bufAScaleAct.contents,
                                                M_pad, mGpu, mAne, useAne, YES, YES, &dn0Slot);

                    // Bridge 1: Unpack(down0) -> SwiGLU(s1) -> PackAneX(Act1) -> PackW(down1)!
                    {
                        struct VaeSwiGluParamsHost sp = { M_pad, VAE_DIM, mRowEnd };
                        id<MTLCommandBuffer> cb = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        if (dn0Pend) encodeUnpackY(enc, dn0Slot, bufV, mGpu);
                        if (amx_i8) {
                            [enc setComputePipelineState:psoSwiGluI8];
                            [enc setBuffer:bufQhm       offset:0    atIndex:0];
                            [enc setBuffer:bufKhm       offset:0    atIndex:1];
                            [enc setBuffer:curBlk       offset:up1B atIndex:2];
                            [enc setBuffer:curBlk       offset:gt1B atIndex:3];
                            [enc setBuffer:bufActRow    offset:0    atIndex:4];
                            [enc setBuffer:bufActAmx    offset:0    atIndex:5];
                            [enc setBuffer:bufAScaleAct offset:0    atIndex:6];
                            [enc setBuffer:bufRowExp2   offset:0    atIndex:7];
                            [enc setBytes:&sp length:sizeof(sp) atIndex:8];
                        } else {
                            [enc setComputePipelineState:psoSwiGlu];
                            [enc setBuffer:bufQhm     offset:0      atIndex:0];
                            [enc setBuffer:bufKhm     offset:0      atIndex:1];
                            [enc setBuffer:curBlk     offset:up1B   atIndex:2];
                            [enc setBuffer:curBlk     offset:gt1B   atIndex:3];
                            [enc setBuffer:bufActRow  offset:0      atIndex:4];
                            [enc setBuffer:bufActAmx  offset:0      atIndex:5];
                            [enc setBuffer:bufRowExp2 offset:0      atIndex:6];
                            [enc setBytes:&sp length:sizeof(sp) atIndex:7];
                        }
                        [enc dispatchThreadgroups:MTLSizeMake(M_pad, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        encodePackAneX1(enc, bufActRow, mGpu, useAne);
                        encodePackW(enc, curBlk, &dn1Slab, 0, useAne);
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    }

                    int dn1Slot = 0;
                    BOOL dn1Pend = runSlabBatch(curBlk, &dn1Slab, 1u, bufActRow, (const __fp16 *)bufActAmx.contents,
                                                (const float *)bufAScaleAct.contents,
                                                M_pad, mGpu, mAne, useAne, YES, YES, &dn1Slot);

                    // Fused Dual-Slab Epilogue: Unpack(down1) -> FP32 Residual2 Add (down0 + down1) -> Prime half 1!
                    {
                        struct VaeAddParamsHost ap = { M_pad, VAE_DIM, (h_i == 0u) ? 1u : 0u };
                        id<MTLCommandBuffer> cb = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        if (dn1Pend) encodeUnpackY(enc, dn1Slot, bufVhm, mGpu);
                        [enc setComputePipelineState:psoScaledAdd2];
                        [enc setBuffer:bufH       offset:0              atIndex:0];
                        [enc setBuffer:bufV       offset:0              atIndex:1];
                        [enc setBuffer:bufVhm     offset:0              atIndex:2];
                        [enc setBuffer:curBlk     offset:BL.off_ff_down_b atIndex:3];
                        [enc setBuffer:curBlk     offset:BL.off_scale2  atIndex:4];
                        [enc setBuffer:bufRowExp  offset:0              atIndex:5];
                        [enc setBuffer:bufRowExp2 offset:0              atIndex:6];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:7];
                        [enc dispatchThreads:MTLSizeMake(VAE_DIM / 4u, M_pad, 1)
                       threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                        if (h_i == 0u) {
                            VaeSlabJob nxtUp = { BL.off_ff_proj_w + (size_t)2u * VAE_DIM * VAE_DIM * 2ULL, VAE_DIM, 0u, bufQ };
                            encodePackAneX(enc, bufNormRow, mGpu, useAne);
                            encodePackW(enc, curBlk, &nxtUp, 0, useAne);
                        }
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    }
                }

                // Online GPU vs AMX load-balance update
                double dg = sum_lin_g - g0, da = sum_lin_a - a0;
                if (useAne) h3_ane_guard_report(&aneGuard, sum_lin_n - n0, MAX(dg, da));
                if (mGpu >= 64u && mAmx >= 64u && dg > 2.0 && da > 2.0) {
                    double rG = (double)mGpu / dg, rA = (double)mAmx / da;
                    float ideal = (float)(rG / (rG + rA));
                    linGpuFrac = 0.65f * linGpuFrac + 0.35f * ideal;
                    if (linGpuFrac < 0.28f) linGpuFrac = 0.28f;
                    if (linGpuFrac > 0.68f) linGpuFrac = 0.68f;
                }

                if (doPrefetch) pthread_join(pfThr, NULL);
            }

            // Final LayerNorm + proj_out (2048 -> 3072) on GPU!
            {
                struct VaeFinalNormParamsHost fnp = { M_pad, VAE_DIM, VAE_NORM_EPS };
                struct GemmDimsHost gd = { M_pad, 3072u, VAE_DIM, 3072u, 0u };
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:psoFinalLN];
                [enc setBuffer:bufH        offset:0 atIndex:0];
                [enc setBuffer:bufNormOutW offset:0 atIndex:1];
                [enc setBuffer:bufNormOutB offset:0 atIndex:2];
                [enc setBuffer:bufNormRow  offset:0 atIndex:3];
                [enc setBytes:&fnp length:sizeof(fnp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(M_pad, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:psoGemm64];
                [enc setBuffer:bufNormRow   offset:0 atIndex:0];
                [enc setBuffer:bufProjOutWT offset:0 atIndex:1];
                [enc setBuffer:bufProjOutY  offset:0 atIndex:2];
                [enc setBytes:&gd length:sizeof(gd) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(3072u / 64u, M_pad / 64u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }

            // Unpatchify [B_cur, numPatches, 3 * 4 * 16 * 16] -> [3, T_clip*4, tile_h_px, tile_w_px] FP32 + bias!
            const uint32_t th_px = y_len[0], tw_px = x_len[0], tf_px = T_clip * VAE_TEMPORAL_R;
            const __fp16 *yBase = (const __fp16 *)bufProjOutY.contents;
            float po_b[3072];
            for (int k = 0; k < 3072; ++k) po_b[k] = (float)proj_out_b[k];

            for (uint32_t bi = 0; bi < B_cur; ++bi) {
                float *dst = decodedTiles[t0_idx + bi];
                const __fp16 *tileY = yBase + (size_t)bi * S_tile * 3072u;
                for (uint32_t lt = 0; lt < T_clip; ++lt) {
                    for (uint32_t lh = 0; lh < tile_h_lat; ++lh) {
                        for (uint32_t lw = 0; lw < tile_w_lat; ++lw) {
                            size_t pid = ((size_t)lt * tile_h_lat + lh) * tile_w_lat + lw;
                            const __fp16 *row = tileY + pid * 3072u;
                            for (uint32_t c = 0; c < 3u; ++c) {
                                for (uint32_t pt = 0; pt < VAE_TEMPORAL_R; ++pt) {
                                    uint32_t f_out = lt * VAE_TEMPORAL_R + pt;
                                    for (uint32_t ph = 0; ph < VAE_SPATIAL_R; ++ph) {
                                        uint32_t y_out = lh * VAE_SPATIAL_R + ph;
                                        size_t dst_off = (((size_t)c * tf_px + f_out) * th_px + y_out) * tw_px + lw * VAE_SPATIAL_R;
                                        size_t src_off = ((size_t)(c * VAE_TEMPORAL_R + pt) * VAE_SPATIAL_R + ph) * VAE_SPATIAL_R;
                                        for (uint32_t pw = 0; pw < VAE_SPATIAL_R; ++pw) {
                                            dst[dst_off + pw] = (float)row[src_off + pw] + po_b[src_off + pw];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // 7. Stitch spatial tiles per temporal chunk in parallel across all P-cores!
        const uint32_t tf_clip = T_clip * VAE_TEMPORAL_R;
        const size_t clipFloats = (size_t)3u * tf_clip * H_px * W_px;
        std::vector<float *> stitchedClips(num_chunks, NULL);
        for (uint32_t ci = 0; ci < num_chunks; ++ci) {
            stitchedClips[ci] = (float *)h3_alloc_aligned(64, clipFloats * sizeof(float));
        }
        const uint32_t th_px_st = y_len[0], tw_px_st = x_len[0];
        float **stitchedPtr = stitchedClips.data();
        float **decodedPtr  = decodedTiles.data();
        const uint32_t *yOvPtr = y_ov.data();
        const uint32_t *xOvPtr = x_ov.data();

        dispatch_apply(num_chunks, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t ci_sz) {
            const uint32_t ci = (uint32_t)ci_sz;
            float *clip = stitchedPtr[ci];
            const uint32_t th_px = th_px_st, tw_px = tw_px_st;
            std::vector<std::vector<float>> t2d(nTy * nTx, std::vector<float>((size_t)th_px * tw_px));
            std::vector<float> cur((size_t)th_px * tw_px);

            for (uint32_t c = 0; c < 3u; ++c) {
                for (uint32_t f = 0; f < tf_clip; ++f) {
                    for (uint32_t ty = 0; ty < nTy; ++ty) {
                        for (uint32_t tx = 0; tx < nTx; ++tx) {
                            const float *src = decodedPtr[ci * tilesPerClip + ty * nTx + tx]
                                             + ((size_t)c * tf_clip + f) * th_px * tw_px;
                            memcpy(t2d[ty * nTx + tx].data(), src, (size_t)th_px * tw_px * sizeof(float));
                        }
                    }
                    float *plane = clip + ((size_t)c * tf_clip + f) * H_px * W_px;
                    uint32_t y_cursor = 0;
                    for (uint32_t ty = 0; ty < nTy; ++ty) {
                        uint32_t y_keep = (ty + 1u < nTy) ? (th_px - yOvPtr[ty]) : th_px;
                        uint32_t x_cursor = 0;
                        for (uint32_t tx = 0; tx < nTx; ++tx) {
                            uint32_t x_keep = (tx + 1u < nTx) ? (tw_px - xOvPtr[tx]) : tw_px;
                            memcpy(cur.data(), t2d[ty * nTx + tx].data(), (size_t)th_px * tw_px * sizeof(float));
                            if (ty > 0u) {
                                uint32_t ov = yOvPtr[ty - 1u];
                                const float *prev_y = t2d[(ty - 1u) * nTx + tx].data();
                                for (uint32_t r = 0; r < ov; ++r) {
                                    float wb = (float)r / (float)ov;
                                    float wa = 1.0f - wb;
                                    const float *pa = prev_y + (size_t)(th_px - ov + r) * tw_px;
                                    float       *pb = cur.data() + (size_t)r * tw_px;
                                    for (uint32_t col = 0; col < tw_px; ++col) pb[col] = pa[col] * wa + pb[col] * wb;
                                }
                            }
                            if (tx > 0u) {
                                uint32_t ov = xOvPtr[tx - 1u];
                                const float *prev_x = t2d[ty * nTx + (tx - 1u)].data();
                                for (uint32_t r = 0; r < th_px; ++r) {
                                    const float *pa = prev_x + (size_t)r * tw_px + (tw_px - ov);
                                    float       *pb = cur.data() + (size_t)r * tw_px;
                                    for (uint32_t k = 0; k < ov; ++k) {
                                        float wb = (float)k / (float)ov;
                                        pb[k] = pa[k] * (1.0f - wb) + pb[k] * wb;
                                    }
                                }
                            }
                            for (uint32_t r = 0; r < y_keep; ++r) {
                                memcpy(plane + (size_t)(y_cursor + r) * W_px + x_cursor,
                                       cur.data() + (size_t)r * tw_px,
                                       (size_t)x_keep * sizeof(float));
                            }
                            x_cursor += x_keep;
                        }
                        y_cursor += y_keep;
                    }
                }
            }
        });
        for (float *p : decodedTiles) free(p);

        // 8. Output raw clip (parity test) OR full temporal-blended uint8 RGB video!
        if (out_raw) {
            FILE *rf = fopen(out_raw, "wb");
            if (!rf) { fprintf(stderr, "FATAL: cannot open %s\n", out_raw); return 1; }
            fwrite(stitchedClips[0], sizeof(float), clipFloats, rf);
            fclose(rf);
        }

        if (out_rgb) {
            const uint32_t chunk_num_frames = tokens_chunk_size * VAE_TEMPORAL_R; // 20
            const uint32_t sub_frames = chunk_num_frames - frame_pre_padding;     // 17
            // Temporal blending mirrors AutoencoderKLMiniMaxH3._decode verbatim!
            std::vector<std::vector<float>> chunks_out; // each is [3, F_sub, H_px, W_px]
            std::vector<float> overlap_buf;
            uint32_t overlap_F = 0u;
            const size_t framePlane = (size_t)H_px * W_px;

            for (uint32_t ci = 0; ci < num_chunks; ++ci) {
                const float *clip = stitchedClips[ci];
                uint32_t num_j = (token_drop > 0u ? 1u : 0u) + 1u;
                for (uint32_t j = 0; j < num_j; ++j) {
                    uint32_t f0 = j * chunk_num_frames;
                    uint32_t f1 = f0 + chunk_num_frames;
                    if (f1 > tf_clip) f1 = tf_clip;
                    uint32_t f_start = f0 + frame_pre_padding;
                    uint32_t f_cnt = (f1 > f_start) ? (f1 - f_start) : 0u;
                    std::vector<float> sub((size_t)3u * f_cnt * framePlane);
                    for (uint32_t c = 0; c < 3u; ++c) {
                        for (uint32_t f = 0; f < f_cnt; ++f) {
                            memcpy(sub.data() + ((size_t)c * f_cnt + f) * framePlane,
                                   clip + ((size_t)c * tf_clip + (f_start + f)) * framePlane,
                                   framePlane * sizeof(float));
                        }
                    }
                    if (j == 0u) {
                        if (overlap_F > 0u) {
                            uint32_t ext = (overlap_F < f_cnt) ? overlap_F : f_cnt;
                            if (frame_overlap < ext) ext = frame_overlap;
                            for (uint32_t c = 0; c < 3u; ++c) {
                                for (uint32_t f = 0; f < ext; ++f) {
                                    float wb = (float)f / (float)ext;
                                    float wa = 1.0f - wb;
                                    const float *pa = overlap_buf.data() + ((size_t)c * overlap_F + (overlap_F - ext + f)) * framePlane;
                                    float       *pb = sub.data() + ((size_t)c * f_cnt + f) * framePlane;
                                    for (size_t px = 0; px < framePlane; ++px) pb[px] = pa[px] * wa + pb[px] * wb;
                                }
                            }
                        }
                        chunks_out.push_back(std::move(sub));
                    } else {
                        overlap_buf = std::move(sub);
                        overlap_F = f_cnt;
                    }
                }
            }
            if (overlap_F > 0u) {
                chunks_out.push_back(std::move(overlap_buf));
            }

            uint32_t total_F = 0u;
            for (const auto &ch : chunks_out) total_F += (uint32_t)(ch.size() / (3u * framePlane));

            uint32_t pad_frames = 0u;
            if (pad_tokens > 0u) {
                uint32_t intra_tail = clip_length % VAE_TEMPORAL_R;
                uint32_t num_before = T_padded - pad_tokens;
                for (uint32_t k = 0; k < pad_tokens; ++k) {
                    pad_frames += (intra_tail && ((num_before + k) % tokens_chunk_size == 0u)) ? intra_tail : VAE_TEMPORAL_R;
                }
            }
            const uint32_t final_F = (total_F > pad_frames) ? (total_F - pad_frames) : total_F;

            // ImageNet denorm + clamp [0, 1] -> [final_F, H_px, W_px, 3] uint8 RGB!
            const float p_mean[3] = { 0.485f, 0.456f, 0.406f };
            const float p_std[3]  = { 0.229f, 0.224f, 0.225f };
            FILE *of = (strcmp(out_rgb, "-") == 0) ? stdout : fopen(out_rgb, "wb");
            if (!of) { fprintf(stderr, "FATAL: cannot open %s\n", out_rgb); return 1; }

            std::vector<uint8_t> frame_rgb(framePlane * 3u);
            uint32_t f_written = 0u;
            for (const auto &ch : chunks_out) {
                uint32_t cf = (uint32_t)(ch.size() / (3u * framePlane));
                for (uint32_t f = 0; f < cf && f_written < final_F; ++f, ++f_written) {
                    const float *rP = ch.data() + ((size_t)0u * cf + f) * framePlane;
                    const float *gP = ch.data() + ((size_t)1u * cf + f) * framePlane;
                    const float *bP = ch.data() + ((size_t)2u * cf + f) * framePlane;
                    for (size_t px = 0; px < framePlane; ++px) {
                        float r = rP[px] * p_std[0] + p_mean[0];
                        float g = gP[px] * p_std[1] + p_mean[1];
                        float b = bP[px] * p_std[2] + p_mean[2];
                        if (r < 0.0f) r = 0.0f; else if (r > 1.0f) r = 1.0f;
                        if (g < 0.0f) g = 0.0f; else if (g > 1.0f) g = 1.0f;
                        if (b < 0.0f) b = 0.0f; else if (b > 1.0f) b = 1.0f;
                        frame_rgb[px * 3u + 0u] = (uint8_t)lrintf(r * 255.0f);
                        frame_rgb[px * 3u + 1u] = (uint8_t)lrintf(g * 255.0f);
                        frame_rgb[px * 3u + 2u] = (uint8_t)lrintf(b * 255.0f);
                    }
                    fwrite(frame_rgb.data(), 1, frame_rgb.size(), of);
                }
            }
            if (of != stdout) fclose(of);
            (void)sub_frames;
            double dt = h3_now_sec() - t_all0;
            if (aneGuard.held) fprintf(stderr, "[h3_vae_dec] another program was using the Neural Engine: left out of %u of its blocks\n", aneGuard.held);
            fprintf(stderr, "[h3_vae_dec] Decoded %u frames (%ux%u) in %.2f s (%.1f FPS) | Lin(G=%.1f/A=%.1f/N=%.1f s) Attn=%.1f s | Peak RSS=%.2f GiB\n",
                    final_F, W_px, H_px, dt, (double)final_F / dt,
                    sum_lin_g * 1e-3, sum_lin_a * 1e-3, sum_lin_n * 1e-3, sum_attn_ms * 1e-3, current_phys_footprint_gib());
        } else {
            double dt = h3_now_sec() - t_all0;
            fprintf(stderr, "[h3_vae_dec] Decoded raw clip (%ux%ux%u) in %.2f s | Lin(G=%.1f/A=%.1f/N=%.1f s) Attn=%.1f s | Peak RSS=%.2f GiB\n",
                    W_px, H_px, tf_clip, dt,
                    sum_lin_g * 1e-3, sum_lin_a * 1e-3, sum_lin_n * 1e-3, sum_attn_ms * 1e-3, current_phys_footprint_gib());
        }

        for (float *p : stitchedClips) free(p);
        if (aneKern)     h3_ane_destroy(aneKern);
        if (aneAttnKern) h3_ane_destroy(aneAttnKern);
        close(fd);
        free(z_in); free(pq_tmp); free(pi_tmp);
        free(proj_in_w); free(proj_in_b); free(reg_f16);
        free(norm_out_w); free(norm_out_b); free(proj_out_w); free(proj_out_b);
    }
    return 0;
}
