#pragma once

// ============================================================================
// Parity dump hook, read by tools/parity/parity_real_block.py.
//
// Writes the exact inputs and the output of one MiniMax-H3 transformer block
// as it ran inside h3_t6000, so an offline reference can recompute that block
// from the original BF16 weights and say how far the engine is from it.
//
// Active only when --parity-dir is passed. Files per dumped block:
//   s<step>_b<block>_h_in.f32      [seq_len, hidden] float32, residual stream before the block
//   s<step>_b<block>_h_out.f32     [seq_len, hidden] float32, residual stream after the block
//   s<step>_b<block>_mod.f16       [6, mod_slots, hidden] float16, the AdaLN table the engine used
//   s<step>_b<block>_tags.u8       [seq_len] uint8 modality tag per row
//   s<step>_b<block>_rope_cos.f32  [seq_len, 96] float32
//   s<step>_b<block>_rope_sin.f32  [seq_len, 96] float32
//   s<step>_b<block>_meta.json     written last, so its presence means the dump is complete
// ============================================================================

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint32_t step, block, num_steps;
    uint32_t seq_len, valid_seq, num_video, num_audio, num_text;
    uint32_t mod_slots, quant_type, adaln_rank, apply_hadamard, sparse_topk, ane_active;
    uint32_t width, height, num_frames, hidden;
    float    t_video, t_audio, t_bg, sigma_v, sigma_a, shift_v, shift_a;
} H3ParityMeta;

// "0,24,49" -> bitmask of block indices (blocks >= 64 are ignored)
static inline uint64_t h3_parity_parse_blocks(const char *spec) {
    uint64_t mask = 0ULL;
    const char *p = spec;
    while (p && *p) {
        char *end = NULL;
        long v = strtol(p, &end, 10);
        if (end == p) break;
        if (v >= 0 && v < 64) mask |= (1ULL << (uint64_t)v);
        if (*end != ',') break;
        p = end + 1;
    }
    return mask;
}

static inline int h3_parity_write(const char *dir, uint32_t step, uint32_t block, const char *suffix,
                                  const void *data, size_t nbytes)
{
    char path[2048];
    snprintf(path, sizeof(path), "%s/s%u_b%02u_%s", dir, step, block, suffix);
    FILE *f = fopen(path, "wb");
    if (!f) {
        fprintf(stderr, "[parity] ERROR: cannot open %s for writing\n", path);
        return -1;
    }
    size_t w = fwrite(data, 1, nbytes, f);
    fclose(f);
    if (w != nbytes) {
        fprintf(stderr, "[parity] ERROR: short write on %s\n", path);
        return -1;
    }
    return 0;
}

// Call after the AdaLN table for this block is in `mod`, before the block runs.
static inline void h3_parity_dump_pre(const char *dir, const H3ParityMeta *m,
                                      const void *h, const void *mod, const void *tags,
                                      const void *rope_cos, const void *rope_sin)
{
    const size_t rows = (size_t)m->seq_len;
    h3_parity_write(dir, m->step, m->block, "h_in.f32", h, rows * m->hidden * sizeof(float));
    h3_parity_write(dir, m->step, m->block, "mod.f16", mod, (size_t)6u * m->mod_slots * m->hidden * 2u);
    h3_parity_write(dir, m->step, m->block, "tags.u8", tags, rows);
    h3_parity_write(dir, m->step, m->block, "rope_cos.f32", rope_cos, rows * 96u * sizeof(float));
    h3_parity_write(dir, m->step, m->block, "rope_sin.f32", rope_sin, rows * 96u * sizeof(float));
}

// Call right after the block ran in place on `h`.
static inline void h3_parity_dump_post(const char *dir, const H3ParityMeta *m, const void *h) {
    if (h3_parity_write(dir, m->step, m->block, "h_out.f32", h,
                        (size_t)m->seq_len * m->hidden * sizeof(float)) != 0) return;

    char path[2048];
    snprintf(path, sizeof(path), "%s/s%u_b%02u_meta.json", dir, m->step, m->block);
    FILE *f = fopen(path, "w");
    if (!f) {
        fprintf(stderr, "[parity] ERROR: cannot open %s for writing\n", path);
        return;
    }
    fprintf(f,
            "{\n"
            "  \"step\": %u, \"block\": %u, \"num_steps\": %u,\n"
            "  \"seq_len\": %u, \"valid_seq\": %u, \"num_video\": %u, \"num_audio\": %u, \"num_text\": %u,\n"
            "  \"mod_slots\": %u, \"quant_type\": %u, \"adaln_rank\": %u, \"apply_hadamard\": %u,\n"
            "  \"sparse_topk\": %u, \"ane_active\": %u,\n"
            "  \"width\": %u, \"height\": %u, \"num_frames\": %u, \"hidden\": %u,\n"
            "  \"t_video\": %.9g, \"t_audio\": %.9g, \"t_bg\": %.9g,\n"
            "  \"sigma_v\": %.9g, \"sigma_a\": %.9g, \"shift_v\": %.9g, \"shift_a\": %.9g\n"
            "}\n",
            m->step, m->block, m->num_steps,
            m->seq_len, m->valid_seq, m->num_video, m->num_audio, m->num_text,
            m->mod_slots, m->quant_type, m->adaln_rank, m->apply_hadamard,
            m->sparse_topk, m->ane_active,
            m->width, m->height, m->num_frames, m->hidden,
            (double)m->t_video, (double)m->t_audio, (double)m->t_bg,
            (double)m->sigma_v, (double)m->sigma_a, (double)m->shift_v, (double)m->shift_a);
    fclose(f);
    printf("[parity] dumped step=%u block=%u (S=%u valid=%u, %s) -> %s\n",
           m->step, m->block, m->seq_len, m->valid_seq,
           m->ane_active ? "tri-silicon" : "dual-silicon", dir);
    fflush(stdout);
}
