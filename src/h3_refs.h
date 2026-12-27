#pragma once

// managed-by: claude
// Reference images (MiniMax-H3 `ref2va`) for the keyframe engine: two small side files, both optional.
//
//   --refs  <refs.bin>    the encoded pictures. Each becomes a block of conditioning rows after the keyframe rows.
//   --graft <file.h3rg>   the Ref2VA checkpoint's modulation tables for some blocks, in this engine's own
//                         rank-16 INT8 form. The FL2VA and Ref2VA checkpoints share nearly every weight; the
//                         modulation tables are where they differ. Written by tools/h3_ref_graft.py.
//
// Plain C with no Apple headers, so tools/parity can compile and check it anywhere.

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "dit_scheduler.h"

#define H3RF_MAGIC 0x46523348u // "H3RF"
#define H3RG_MAGIC 0x47523348u // "H3RG"

typedef struct {
    uint32_t count;
    uint32_t h[H3_MAX_REFS], w[H3_MAX_REFS]; // patch grid of each picture (pixels / 32)
    uint32_t rows;                           // sum of h * w
    float   *lat[H3_MAX_REFS];               // [24, 2h, 2w] normalized VAE latents
} H3Refs;

typedef struct {
    uint32_t magic, version, rank, out_dim;
    uint32_t first_block, num_blocks;
    uint32_t reserved0[2];
    uint64_t basis_hash;   // of the container's V_r: the tables only mean something on this basis
    uint64_t table_hash;   // of the container's own adaln_scale in first_block: ties the file to one container
    char     label[64];
    uint8_t  pad[16];
} H3GraftHeader; // 128 bytes, then num_blocks x [q8: out_dim * rank | scale: out_dim * 2 | bias: out_dim * 2]

typedef struct {
    H3GraftHeader hdr;
    uint32_t lo, hi;       // blocks in use, inclusive
    int      refs_only;    // 1 = only the conditioning rows read the grafted tables
    uint8_t *data;         // tables of blocks lo..hi
    size_t   block_bytes;
} H3Graft;

static inline uint64_t h3_fnv1a(const void *p, size_t n) {
    const uint8_t *b = (const uint8_t *)p;
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ULL; }
    return h;
}

static inline void h3_refs_free(H3Refs *R) {
    for (uint32_t i = 0; i < H3_MAX_REFS; ++i) free(R->lat[i]);
    memset(R, 0, sizeof(*R));
}

// refs.bin: u32 magic, u32 version = 1, u32 count, u32 0, count x (u32 h, u32 w), then each picture's latents in fp32
static inline int h3_refs_load(const char *path, H3Refs *R) {
    memset(R, 0, sizeof(*R));
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "FATAL: cannot open references %s\n", path); return -1; }
    uint32_t head[4] = {0}, hw[2 * H3_MAX_REFS] = {0};
    if (fread(head, 4u, 4u, f) != 4u || head[0] != H3RF_MAGIC || head[1] != 1u || head[2] == 0u || head[2] > H3_MAX_REFS ||
        fread(hw, 8u, head[2], f) != head[2]) {
        fprintf(stderr, "FATAL: %s is not a reference file with 1 to %u pictures\n", path, H3_MAX_REFS);
        fclose(f); return -1;
    }
    R->count = head[2];
    for (uint32_t i = 0; i < R->count; ++i) {
        R->h[i] = hw[2u * i]; R->w[i] = hw[2u * i + 1u];
        if (R->h[i] == 0u || R->w[i] == 0u || R->h[i] > 256u || R->w[i] > 256u) {
            fprintf(stderr, "FATAL: %s: picture %u has a bad size\n", path, i + 1u);
            fclose(f); h3_refs_free(R); return -1;
        }
        const size_t n = (size_t)24u * (R->h[i] * 2u) * (R->w[i] * 2u);
        R->lat[i] = (float *)malloc(n * sizeof(float));
        if (!R->lat[i] || fread(R->lat[i], sizeof(float), n, f) != n) {
            fprintf(stderr, "FATAL: short read on picture %u of %s\n", i + 1u, path);
            fclose(f); h3_refs_free(R); return -1;
        }
        R->rows += R->h[i] * R->w[i];
    }
    const int extra = (fgetc(f) != EOF);
    fclose(f);
    if (extra) { fprintf(stderr, "FATAL: %s is longer than its header says\n", path); h3_refs_free(R); return -1; }
    return 0;
}

static inline void h3_graft_free(H3Graft *G) { free(G->data); memset(G, 0, sizeof(*G)); }

// lo / hi: blocks to use, inclusive. Every one of them has to be in the file.
static inline int h3_graft_load(const char *path, uint32_t rank, uint32_t out_dim, uint32_t lo, uint32_t hi,
                                int refs_only, H3Graft *G) {
    memset(G, 0, sizeof(*G));
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "FATAL: cannot open graft %s\n", path); return -1; }
    if (fread(&G->hdr, sizeof(G->hdr), 1u, f) != 1u || G->hdr.magic != H3RG_MAGIC || G->hdr.version != 1u ||
        G->hdr.rank != rank || G->hdr.out_dim != out_dim) {
        fprintf(stderr, "FATAL: %s is not a graft for this model (rank %u, %u outputs)\n", path, rank, out_dim);
        fclose(f); return -1;
    }
    const uint32_t first = G->hdr.first_block, last = first + G->hdr.num_blocks - 1u;
    if (lo > hi || lo < first || hi > last) {
        fprintf(stderr, "FATAL: %s holds blocks %u-%u, asked for %u-%u\n", path, first, last, lo, hi);
        fclose(f); return -1;
    }
    G->block_bytes = (size_t)out_dim * rank + (size_t)out_dim * 4u;
    const size_t want = (size_t)(hi - lo + 1u) * G->block_bytes;
    G->data = (uint8_t *)malloc(want);
    if (!G->data || fseek(f, (long)(sizeof(G->hdr) + (size_t)(lo - first) * G->block_bytes), SEEK_SET) != 0 ||
        fread(G->data, 1u, want, f) != want) {
        fprintf(stderr, "FATAL: short read on graft %s\n", path);
        fclose(f); h3_graft_free(G); return -1;
    }
    fclose(f);
    G->lo = lo; G->hi = hi; G->refs_only = refs_only;
    return 0;
}

// Tables of block l, or 0 when the block keeps its own
static inline int h3_graft_tables(const H3Graft *G, uint32_t l, uint8_t **q8, uint8_t **scale, uint8_t **bias) {
    if (!G->data || l < G->lo || l > G->hi) return 0;
    uint8_t *b = G->data + (size_t)(l - G->lo) * G->block_bytes;
    *q8    = b;
    *scale = b + (size_t)G->hdr.out_dim * G->hdr.rank;
    *bias  = *scale + (size_t)G->hdr.out_dim * 2u;
    return 1;
}

// Copy one slot (row type) of a [6 params][slots][hidden] fp16 modulation table
static inline void h3_copy_mod_slot(void *dst, const void *src, uint32_t slots, uint32_t slot, uint32_t hidden) {
    for (uint32_t p = 0; p < 6u; ++p) {
        const size_t off = ((size_t)p * slots + slot) * hidden * 2u;
        memcpy((uint8_t *)dst + off, (const uint8_t *)src + off, (size_t)hidden * 2u);
    }
}
