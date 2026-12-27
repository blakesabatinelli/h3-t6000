// ============================================================================
// src/amx_kernels.S — Pure Hand-Scheduled AArch64 + Apple AMX v2 + NEON Assembly
//   Target: Apple Silicon M1 Pro (Apple7 / Firestorm+Icestorm, macOS arm64 Mach-O)
//
//   1. _h3_amx_f16_kchunk_tile_asm:
//      True modulo-scheduled double-buffered Bank A (Y0..1, X0..3) / Bank B
//      (Y2..3, X4..7) AMX_FMA16 K-chunked (K_CHUNK=512) 32x64 micro-kernel +
//      fused 4x-unrolled NEON fcvtl/fadd FP32 accumulator + prfm prefetching.
//      Zero compiler "memory" barriers, zero in-loop descriptor construction!
//
//   2. _h3_amx_matint_i8_kchunk_tile_asm:
//      Pure undocumented AMX_MATINT (op=20, bit 50) 32x64 INT8xINT8->INT16
//      micro-kernel (2,048 MACs = 4,096 ops per SINGLE instruction — 2x FMA16!)
//      with 2-cycle FMA16 Z-clear, true 8-K-step double-buffering, and fused
//      NEON zip1/zip2 + sxtl + scvtf + fmla FP32 dequantized accumulation!
//
//   3. _h3_neon_bt1_2row_dot_asm:
//      Pure AArch64 NEON Balanced-Ternary BT-1 (eor+and+cnt+uaddlv) 2-row dot
//      kernel for harvesting idle P+E CPU cores as a true 4th compute fabric!
//
//   Darwin ARM64 ABI note: NEVER touch x18 (reserved by macOS).
// ============================================================================

.text

// ---- Undocumented Apple M1 (AMX v2) Raw AArch64 Instruction Macros ----
.macro AMX_LDX reg
    .word (0x00201000 + \reg)
.endm
.macro AMX_LDY reg
    .word (0x00201020 + \reg)
.endm
.macro AMX_STZ reg
    .word (0x002010A0 + \reg)
.endm
.macro AMX_FMA16 reg
    .word (0x002011E0 + \reg)
.endm
.macro AMX_MATINT reg
    .word (0x00201280 + \reg)
.endm

// ============================================================================
// 1. void h3_amx_f16_kchunk_tile_asm(
//        const __fp16 *a_tile,   // x0: [K, 32] fp16 (64 B/step), 128B-aligned
//        const __fp16 *b_panel,  // x1: [K, 64] fp16 (128 B/step), 128B-aligned
//        float        *acc_f32,  // x2: [32, 64] fp32 (8 KB), 128B-aligned
//        uint32_t      K,        // w3: total K (multiple of 4, >= 4)
//        __fp16       *tmp_f16)  // x4: [32, 64] fp16 (4 KB L1D scratch), 128B-aligned
//    Caller holds AMX_SET() / AMX_CLR(). Runs K_CHUNK=512 chunks into acc_f32!
// ============================================================================
.globl _h3_amx_f16_kchunk_tile_asm
.p2align 4
_h3_amx_f16_kchunk_tile_asm:
    stp     x19, x20, [sp, #-96]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    stp     x29, x30, [sp, #80]

    // Pre-build ALL 8 AMX_FMA16 accumulate descriptors in callee-saved regs (0 in-loop ALU!):
    //   Bank A: x19=(x0,y0,z0), x20=(x1,y0,z1), x21=(x2,y1,z0), x22=(x3,y1,z1)
    //   Bank B: x23=(x4,y2,z0), x24=(x5,y2,z1), x25=(x6,y3,z0), x26=(x7,y3,z1)
    mov     x19, #0x0000
    movz    x20, #0x0011, lsl #16
    movz    x21, #0x0040
    movk    x21, #0x0002, lsl #16
    movz    x22, #0x0040
    movk    x22, #0x0013, lsl #16
    movz    x23, #0x0080
    movk    x23, #0x0004, lsl #16
    movz    x24, #0x0080
    movk    x24, #0x0015, lsl #16
    movz    x25, #0x00C0
    movk    x25, #0x0006, lsl #16
    movz    x26, #0x00C0
    movk    x26, #0x0017, lsl #16

    // Pre-build LDX/LDY register-tag high bits (pair=1 << 62 | reg << 56):
    //   x5  = 0x4000... (reg 0, pair)
    //   x6  = 0x4200... (reg 2, pair)
    //   x7  = 0x4400... (reg 4, pair)
    //   x8  = 0x4600... (reg 6, pair)
    movz    x5,  #0x4000, lsl #48
    movz    x6,  #0x4200, lsl #48
    movz    x7,  #0x4400, lsl #48
    movz    x8,  #0x4600, lsl #48

    // x27 = remaining K, w28 = is_first_chunk (1 on kc==0, 0 thereafter)
    mov     w27, w3
    mov     w28, #1

.Lf16_chunk_loop:
    cbz     w27, .Lf16_done
    // w9 = chunk_k = min(512, rem_K)
    mov     w9, #512
    cmp     w27, w9
    csel    w9, w27, w9, lo
    sub     w27, w27, w9

    // ---- Prologue: load Bank A (k=0..1) + Bank B (k=2..3) ----
    // Bank A loads: Y0..1 = a[0..1], X0..1 = b[0], X2..3 = b[1]
    orr     x10, x0, x5
    AMX_LDY 10
    orr     x11, x1, x5
    AMX_LDX 11
    add     x12, x1, #128
    orr     x12, x12, x6
    AMX_LDX 12

    // Fire Bank A k=0 with skip_z=1 (bit 27 = 0x08000000) + k=1 accumulate,
    // interleaved with Bank B loads (if chunk_k >= 4, always true since K % 4 == 0)!
    orr     x13, x19, #0x08000000
    orr     x14, x20, #0x08000000
    add     x15, x0, #128
    orr     x15, x15, x6
    AMX_LDY 15                      // Bank B Y2..3 = a[2..3]
    AMX_FMA16 13                    // Bank A k=0 col 0..31 (skip_z=1)
    AMX_FMA16 14                    // Bank A k=0 col 32..63 (skip_z=1)
    add     x10, x1, #256
    orr     x10, x10, x7
    AMX_LDX 10                      // Bank B X4..5 = b[2]
    AMX_FMA16 21                    // Bank A k=1 col 0..31
    add     x11, x1, #384
    orr     x11, x11, x8
    AMX_LDX 11                      // Bank B X6..7 = b[3]
    AMX_FMA16 22                    // Bank A k=1 col 32..63

    add     x0, x0, #256            // advance a_tile by 4 K-steps (256 B)
    add     x1, x1, #512            // advance b_panel by 4 K-steps (512 B)
    subs    w9, w9, #4
    b.eq    .Lf16_epilogue

    // ---- Modulo-Scheduled Double-Buffered Inner Loop (4 K-steps / iter!) ----
    // On entry: Bank B (Y2..3, X4..7) is loaded and ready to compute!
    //           Bank A (Y0..1, X0..3) is FREE to load the next 2 K-steps!
.p2align 4
.Lf16_k_loop:
    prfm    pldl1keep, [x0, #512]
    prfm    pldl1keep, [x1, #1024]

    // Overlap: Load NEXT Bank A (Y0..1, X0..3) WHILE Computing CURRENT Bank B (Y2..3, X4..7)!
    orr     x10, x0, x5
    AMX_LDY 10                      // Next Bank A Y0..1
    AMX_FMA16 23                    // Cur  Bank B k+0 col 0..31
    orr     x11, x1, x5
    AMX_LDX 11                      // Next Bank A X0..1
    AMX_FMA16 24                    // Cur  Bank B k+0 col 32..63
    add     x12, x1, #128
    orr     x12, x12, x6
    AMX_LDX 12                      // Next Bank A X2..3
    AMX_FMA16 25                    // Cur  Bank B k+1 col 0..31
    AMX_FMA16 26                    // Cur  Bank B k+1 col 32..63

    // Overlap: Load NEXT Bank B (Y2..3, X4..7) WHILE Computing NEXT Bank A (Y0..1, X0..3)!
    add     x13, x0, #128
    orr     x13, x13, x6
    AMX_LDY 13                      // Next Bank B Y2..3
    AMX_FMA16 19                    // Next Bank A k+0 col 0..31
    add     x14, x1, #256
    orr     x14, x14, x7
    AMX_LDX 14                      // Next Bank B X4..5
    AMX_FMA16 20                    // Next Bank A k+0 col 32..63
    add     x15, x1, #384
    orr     x15, x15, x8
    AMX_LDX 15                      // Next Bank B X6..7
    AMX_FMA16 21                    // Next Bank A k+1 col 0..31
    AMX_FMA16 22                    // Next Bank A k+1 col 32..63

    add     x0, x0, #256
    add     x1, x1, #512
    subs    w9, w9, #4
    b.ne    .Lf16_k_loop

.Lf16_epilogue:
    // Drain final Bank B!
    AMX_FMA16 23
    AMX_FMA16 24
    AMX_FMA16 25
    AMX_FMA16 26

    // ---- Store 32x64 FP16 Z -> tmp_f16 (x4) via 32 pair-STZ ops (Z[0,2..62]) ----
    mov     x10, x4                 // dst ptr
    mov     x11, x5                 // 0x4000_0000_0000_0000 (pair=1, z=0)
    movz    x12, #0x0200, lsl #48   // stride = +2 Z rows per pair-store
    mov     w13, #32
.Lf16_stz_loop:
    orr     x14, x10, x11
    AMX_STZ 14
    add     x10, x10, #128
    add     x11, x11, x12
    subs    w13, w13, #1
    b.ne    .Lf16_stz_loop

    // ---- Fused 4x-Unrolled NEON FP16 -> FP32 Accumulate (2,048 elems -> 128 iters x 16!) ----
    mov     x10, x4                 // src = tmp_f16
    mov     x11, x2                 // dst = acc_f32
    mov     w13, #128               // 128 * 16 = 2048 elements
    cbnz    w28, .Lf16_neon_first

.p2align 4
.Lf16_neon_add:
    ldp     q0, q1, [x10], #32      // 16 fp16s
    ldp     q2, q3, [x11]           // 8 fp32s
    ldp     q4, q5, [x11, #32]      // 8 fp32s
    fcvtl   v6.4s,  v0.4h
    fcvtl2  v7.4s,  v0.8h
    fcvtl   v16.4s, v1.4h
    fcvtl2  v17.4s, v1.8h
    fadd    v2.4s,  v2.4s, v6.4s
    fadd    v3.4s,  v3.4s, v7.4s
    fadd    v4.4s,  v4.4s, v16.4s
    fadd    v5.4s,  v5.4s, v17.4s
    stp     q2, q3, [x11], #32
    stp     q4, q5, [x11], #32
    subs    w13, w13, #1
    b.ne    .Lf16_neon_add
    b       .Lf16_chunk_loop

.p2align 4
.Lf16_neon_first:
    mov     w28, #0
.Lf16_neon_first_loop:
    ldp     q0, q1, [x10], #32
    fcvtl   v6.4s,  v0.4h
    fcvtl2  v7.4s,  v0.8h
    fcvtl   v16.4s, v1.4h
    fcvtl2  v17.4s, v1.8h
    stp     q6,  q7,  [x11], #32
    stp     q16, q17, [x11], #32
    subs    w13, w13, #1
    b.ne    .Lf16_neon_first_loop
    b       .Lf16_chunk_loop

.Lf16_done:
    ldp     x29, x30, [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #96
    ret


// ============================================================================
// 2. void h3_amx_matint_i8_kchunk_tile_asm(
//        const int8_t *a_tile,   // x0: [K, 32] int8 (32 B/step), 128B-aligned
//        const int8_t *b_panel,  // x1: [K, 64] int8 (64 B/step), 128B-aligned
//        float        *acc_f32,  // x2: [32, 64] fp32 (8 KB), 128B-aligned
//        uint32_t      K,        // w3: total K (multiple of 8, >= 8)
//        uint32_t      k_chunk,  // w4: chunk K (multiple of 8, e.g. 256/512)
//        int16_t      *tmp_i16,  // x5: [64, 32] int16 (4 KB L1D scratch), 128B-aligned
//        uint32_t      rshift)   // w6: hardware product right-shift 0..7 (bits 58..60; sh=3 -> 0 overflow @ kc=512!)
//    Uses undocumented AMX_MATINT (op=20, bit 63|50|27|26) = 2,048 signed INT8 MACs/inst!
//    Caller holds AMX_SET() / AMX_CLR().
// ============================================================================
.globl _h3_amx_matint_i8_kchunk_tile_asm
.p2align 4
_h3_amx_matint_i8_kchunk_tile_asm:
    stp     x19, x20, [sp, #-96]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    stp     x29, x30, [sp, #80]

    // Pre-build ALL 8 AMX_MATINT(signed i8 x i8 -> i16: bit63|bit50|bit27|bit26 | (rshift<<58)):
    and     x10, x6, #7
    lsl     x10, x10, #58

    movz    x19, #0x0C00, lsl #16
    movk    x19, #0x8004, lsl #48
    orr     x19, x19, x10

    movz    x20, #0x0020
    movk    x20, #0x0C01, lsl #16
    movk    x20, #0x8004, lsl #48
    orr     x20, x20, x10

    movz    x21, #0x0040
    movk    x21, #0x0C02, lsl #16
    movk    x21, #0x8004, lsl #48
    orr     x21, x21, x10

    movz    x22, #0x0060
    movk    x22, #0x0C03, lsl #16
    movk    x22, #0x8004, lsl #48
    orr     x22, x22, x10

    movz    x23, #0x0080
    movk    x23, #0x0C04, lsl #16
    movk    x23, #0x8004, lsl #48
    orr     x23, x23, x10

    movz    x24, #0x00A0
    movk    x24, #0x0C05, lsl #16
    movk    x24, #0x8004, lsl #48
    orr     x24, x24, x10

    movz    x25, #0x00C0
    movk    x25, #0x0C06, lsl #16
    movk    x25, #0x8004, lsl #48
    orr     x25, x25, x10

    movz    x26, #0x00E0
    movk    x26, #0x0C07, lsl #16
    movk    x26, #0x8004, lsl #48
    orr     x26, x26, x10

    // x6 = reg 0 pair, x7 = reg 2 pair, x8 = reg 4 pair, x9 = reg 6 pair
    movz    x6,  #0x4000, lsl #48
    movz    x7,  #0x4200, lsl #48
    movz    x8,  #0x4400, lsl #48
    movz    x9,  #0x4600, lsl #48

    // w27 = rem_K, w28 = is_first_chunk (bit 0) | k_chunk (bits 1..31 -> keep separate? use w4 directly!)
    mov     w27, w3
    mov     w28, #1

.Li8_chunk_loop:
    cbz     w27, .Li8_done
    cmp     w27, w4
    csel    w10, w27, w4, lo        // w10 = chunk_k (multiple of 8, >= 8)
    sub     w27, w27, w10

    // 2-cycle exact Z clear using AMX_FMA16(skip_z|skip_y|skip_x = 7<<27, z=0 and z=1)!
    movz    x11, #0x3800, lsl #16   // 7 << 27 = 0x3800_0000
    movz    x12, #0x3810, lsl #16   // 7 << 27 | 1 << 20
    AMX_FMA16 11
    AMX_FMA16 12

    // Prologue: Load Bank A (k=0..3: 1 LDY pair + 2 LDX pairs = 128B A + 256B B)
    orr     x11, x0, x6
    AMX_LDY 11                      // Y0..1 = a[0..3]
    orr     x12, x1, x6
    AMX_LDX 12                      // X0..1 = b[0..1]
    add     x13, x1, #128
    orr     x13, x13, x7
    AMX_LDX 13                      // X2..3 = b[2..3]

    // Overlap: Load Bank B (k=4..7) WHILE computing Bank A (k=0..3)!
    add     x14, x0, #128
    orr     x14, x14, x7
    AMX_LDY 14                      // Y2..3 = a[4..7]
    AMX_MATINT 19                   // k=0
    add     x15, x1, #256
    orr     x15, x15, x8
    AMX_LDX 15                      // X4..5 = b[4..5]
    AMX_MATINT 20                   // k=1
    add     x11, x1, #384
    orr     x11, x11, x9
    AMX_LDX 11                      // X6..7 = b[6..7]
    AMX_MATINT 21                   // k=2
    AMX_MATINT 22                   // k=3

    add     x0, x0, #256            // advance a_tile by 8 K-steps (256 B)
    add     x1, x1, #512            // advance b_panel by 8 K-steps (512 B)
    subs    w10, w10, #8
    b.eq    .Li8_epilogue

    // ---- Modulo-Scheduled 8-K-Step Double-Buffered Loop (32,768 OPS / iter!!) ----
.p2align 4
.Li8_k_loop:
    prfm    pldl1keep, [x0, #512]
    prfm    pldl1keep, [x1, #1024]

    // Load NEXT Bank A WHILE Computing CURRENT Bank B!
    orr     x11, x0, x6
    AMX_LDY 11
    AMX_MATINT 23
    orr     x12, x1, x6
    AMX_LDX 12
    AMX_MATINT 24
    add     x13, x1, #128
    orr     x13, x13, x7
    AMX_LDX 13
    AMX_MATINT 25
    AMX_MATINT 26

    // Load NEXT Bank B WHILE Computing NEXT Bank A!
    add     x14, x0, #128
    orr     x14, x14, x7
    AMX_LDY 14
    AMX_MATINT 19
    add     x15, x1, #256
    orr     x15, x15, x8
    AMX_LDX 15
    AMX_MATINT 20
    add     x11, x1, #384
    orr     x11, x11, x9
    AMX_LDX 11
    AMX_MATINT 21
    AMX_MATINT 22

    add     x0, x0, #256
    add     x1, x1, #512
    subs    w10, w10, #8
    b.ne    .Li8_k_loop

.Li8_epilogue:
    AMX_MATINT 23
    AMX_MATINT 24
    AMX_MATINT 25
    AMX_MATINT 26

    // Store all 64 Z rows -> tmp_i16 (x5) via 32 pair-STZ ops
    mov     x11, x5
    mov     x12, x6                 // pair=1, z=0
    movz    x13, #0x0200, lsl #48
    mov     w14, #32
.Li8_stz_loop:
    orr     x15, x11, x12
    AMX_STZ 15
    add     x11, x11, #128
    add     x12, x12, x13
    subs    w14, w14, #1
    b.ne    .Li8_stz_loop

    // ---- Fused NEON De-Interleave (zip1/zip2) + sxtl + scvtf -> FP32 acc_f32! ----
    // tmp_i16 layout: 32 rows, each row is [64B even cols 0,2..62] followed by [64B odd cols 1,3..63]!
    mov     x11, x5                 // src = tmp_i16
    mov     x12, x2                 // dst = acc_f32
    mov     w14, #32                // 32 rows
    cbnz    w28, .Li8_neon_first

.p2align 4
.Li8_neon_add_row:
    // 4 blocks of 16 output cols (= 8 even + 8 odd) per row
    mov     w15, #4
    add     x13, x11, #64           // odd row pointer = even + 64
.Li8_neon_add_blk:
    ldr     q0, [x11], #16          // 8 even int16
    ldr     q1, [x13], #16          // 8 odd  int16
    zip1    v2.8h, v0.8h, v1.8h     // cols 0..7
    zip2    v3.8h, v0.8h, v1.8h     // cols 8..15
    sxtl    v4.4s, v2.4h
    sxtl2   v5.4s, v2.8h
    sxtl    v6.4s, v3.4h
    sxtl2   v7.4s, v3.8h
    scvtf   v4.4s, v4.4s
    scvtf   v5.4s, v5.4s
    scvtf   v6.4s, v6.4s
    scvtf   v7.4s, v7.4s
    ldp     q16, q17, [x12]
    ldp     q18, q19, [x12, #32]
    fadd    v16.4s, v16.4s, v4.4s
    fadd    v17.4s, v17.4s, v5.4s
    fadd    v18.4s, v18.4s, v6.4s
    fadd    v19.4s, v19.4s, v7.4s
    stp     q16, q17, [x12], #32
    stp     q18, q19, [x12], #32
    subs    w15, w15, #1
    b.ne    .Li8_neon_add_blk
    add     x11, x11, #64           // skip odd row just consumed
    subs    w14, w14, #1
    b.ne    .Li8_neon_add_row
    b       .Li8_chunk_loop

.p2align 4
.Li8_neon_first:
    mov     w28, #0
.Li8_neon_first_row:
    mov     w15, #4
    add     x13, x11, #64
.Li8_neon_first_blk:
    ldr     q0, [x11], #16
    ldr     q1, [x13], #16
    zip1    v2.8h, v0.8h, v1.8h
    zip2    v3.8h, v0.8h, v1.8h
    sxtl    v4.4s, v2.4h
    sxtl2   v5.4s, v2.8h
    sxtl    v6.4s, v3.4h
    sxtl2   v7.4s, v3.8h
    scvtf   v4.4s, v4.4s
    scvtf   v5.4s, v5.4s
    scvtf   v6.4s, v6.4s
    scvtf   v7.4s, v7.4s
    stp     q4, q5, [x12], #32
    stp     q6, q7, [x12], #32
    subs    w15, w15, #1
    b.ne    .Li8_neon_first_blk
    add     x11, x11, #64
    subs    w14, w14, #1
    b.ne    .Li8_neon_first_row
    b       .Li8_chunk_loop

.Li8_done:
    ldp     x29, x30, [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #96
    ret


// ============================================================================
// 3. void h3_neon_bt1_2row_dot_asm(
//        const uint8_t *a0,      // x0: [NG * 32] bytes (row 0, 1b bipolar)
//        const uint8_t *a1,      // x1: [NG * 32] bytes (row 1, 1b bipolar)
//        const __fp16  *sa0,     // x2: [NG] fp16
//        const __fp16  *sa1,     // x3: [NG] fp16
//        const uint8_t *ws,      // x4: [NG * 32] bytes (weight sign)
//        const uint8_t *wm,      // x5: [NG * 32] bytes (weight mask)
//        const __fp16  *sw,      // x6: [NG] fp16
//        const float   *cw,      // x7: [NG] fp32 (= pop(wm) per 256-bit group)
//        uint32_t       NG,      // [sp, #0] (on stack: 9th arg -> wait, pass in struct or 8 args!)
//    Clean 8-register ABI: pass packed struct NeonBt1Args *args in x0 -> returns float2 in d0!
// ============================================================================
// struct NeonBt1ColArgs {
//   const uint8_t *a0;   // +0
//   const uint8_t *a1;   // +8
//   const __fp16  *sa0;  // +16
//   const __fp16  *sa1;  // +24
//   const uint8_t *ws;   // +32
//   const uint8_t *wm;   // +40
//   const __fp16  *sw;   // +48
//   const float   *cw;   // +56
//   uint32_t       NG;   // +64
// };
// Writes float out[2] = {dot0, dot1} to x1!
.globl _h3_neon_bt1_2row_dot_asm
.p2align 4
_h3_neon_bt1_2row_dot_asm:
    ldp     x2,  x3,  [x0, #0]      // a0, a1
    ldp     x4,  x5,  [x0, #16]     // sa0, sa1
    ldp     x6,  x7,  [x0, #32]     // ws, wm
    ldp     x8,  x9,  [x0, #48]     // sw, cw
    ldr     w10,      [x0, #64]     // NG (21 for K=5376)

    movi    v20.4s, #0              // acc0 (s20)
    movi    v21.4s, #0              // acc1 (s21)
    fmov    s22, #-2.0

.p2align 4
.Lbt1_g_loop:
    ldp     q0, q1, [x2], #32       // a0 (256 bits)
    ldp     q2, q3, [x3], #32       // a1 (256 bits)
    ldp     q4, q5, [x6], #32       // ws (256 bits)
    ldp     q6, q7, [x7], #32       // wm (256 bits)

    // Row 0: popcount(wm & (a0 ^ ws)) across 32 bytes
    eor     v16.16b, v0.16b, v4.16b
    eor     v17.16b, v1.16b, v5.16b
    and     v16.16b, v16.16b, v6.16b
    and     v17.16b, v17.16b, v7.16b
    cnt     v16.16b, v16.16b
    cnt     v17.16b, v17.16b
    add     v16.16b, v16.16b, v17.16b
    uaddlv  h16, v16.16b

    // Row 1: popcount(wm & (a1 ^ ws)) across 32 bytes
    eor     v18.16b, v2.16b, v4.16b
    eor     v19.16b, v3.16b, v5.16b
    and     v18.16b, v18.16b, v6.16b
    and     v19.16b, v19.16b, v7.16b
    cnt     v18.16b, v18.16b
    cnt     v19.16b, v19.16b
    add     v18.16b, v18.16b, v19.16b
    uaddlv  h18, v18.16b

    // Load scales sa0, sa1, sw (fp16 -> fp32) & cw (fp32)
    ldr     h24, [x4], #2
    ldr     h25, [x5], #2
    ldr     h26, [x8], #2
    ldr     s27, [x9], #4
    fcvt    s24, h24                // sa0
    fcvt    s25, h25                // sa1
    fcvt    s26, h26                // sw

    // Convert popcounts h16/h18 -> float s16/s18
    umov    w11, v16.h[0]
    umov    w12, v18.h[0]
    ucvtf   s16, w11
    ucvtf   s18, w12

    // acc0 += (sa0 * sw) * (cw - 2 * p0)
    fmul    s24, s24, s26
    fmul    s25, s25, s26
    fmadd   s16, s16, s22, s27      // cw + (-2)*p0
    fmadd   s18, s18, s22, s27      // cw + (-2)*p1
    fmadd   s20, s24, s16, s20
    fmadd   s21, s25, s18, s21

    subs    w10, w10, #1
    b.ne    .Lbt1_g_loop

    stp     s20, s21, [x1]
    ret
