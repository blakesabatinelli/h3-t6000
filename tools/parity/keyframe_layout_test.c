#include <stdio.h>
#include <stdlib.h>
#include "dit_scheduler.h"
static void dump(const char *p, const void *d, size_t n) { FILE *f = fopen(p, "wb"); fwrite(d, 1, n, f); fclose(f); }
int main(int argc, char **argv) {
    // argv: T_lat H_patch W_patch num_audio num_text nkf a0 a1 outprefix
    uint32_t T = atoi(argv[1]), Hp = atoi(argv[2]), Wp = atoi(argv[3]), NA = atoi(argv[4]), NT = atoi(argv[5]), K = atoi(argv[6]);
    uint8_t anchors[2] = { (uint8_t)atoi(argv[7]), (uint8_t)atoi(argv[8]) };
    char path[512]; const char *pre = argv[9];
    H3PackedLayout L, L0;
    h3_layout_build_kf(&L, T, Hp, Wp, NA, NT, 0, K, anchors, 3);
    h3_layout_build(&L0, T, Hp, Wp, NA, NT, 0);
    printf("%u %u %u %u %u %u %u\n", L.seq_len, L.num_video, L.num_keyframes, L.num_keyframe_rows, L.keyframe_row_start, L.pad_tokens, L0.seq_len);
    snprintf(path, 512, "%s_tags.u8", pre);  dump(path, L.token_tags, L.seq_len);
    snprintf(path, 512, "%s_cos.f32", pre);  dump(path, L.rope_cos, (size_t)L.seq_len * 96 * 4);
    snprintf(path, 512, "%s_sin.f32", pre);  dump(path, L.rope_sin, (size_t)L.seq_len * 96 * 4);
    snprintf(path, 512, "%s_m2r.u32", pre);  dump(path, L.morton_to_raster, (size_t)L.num_video * 4);
    snprintf(path, 512, "%s_tags0.u8", pre); dump(path, L0.token_tags, L0.seq_len);
    snprintf(path, 512, "%s_cos0.f32", pre); dump(path, L0.rope_cos, (size_t)L0.seq_len * 96 * 4);
    // keyframe row packing
    if (K) {
        size_t n = (size_t)K * 24 * Hp * 2 * Wp * 2;
        float *lat = malloc(n * 4), *eps = malloc(n * 4), *rows = malloc((size_t)K * Hp * Wp * 96 * 4);
        snprintf(path, 512, "%s_lat.f32", pre); FILE *f = fopen(path, "rb"); if (fread(lat, 4, n, f) != n) return 2; fclose(f);
        snprintf(path, 512, "%s_eps.f32", pre); f = fopen(path, "rb"); if (fread(eps, 4, n, f) != n) return 2; fclose(f);
        h3_keyframe_pack_rows(lat, eps, 0.999f, K, Hp, Wp, rows);
        snprintf(path, 512, "%s_rows.f32", pre); dump(path, rows, (size_t)K * Hp * Wp * 96 * 4);
    }
    h3_layout_free(&L); h3_layout_free(&L0);
    return 0;
}
