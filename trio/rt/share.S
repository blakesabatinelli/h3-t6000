// written by make_share.py
#ifdef __APPLE__
#define SYMBOL(x) _##x
#else
#define SYMBOL(x) x
#endif
    .text

    .p2align 6
    .globl SYMBOL(trio_open)
SYMBOL(trio_open):
    movi v30.16b, #19
    movi v31.16b, #27
    ld4 {v0.16b-v3.16b}, [x0], #64
    ld4 {v4.16b-v7.16b}, [x0], #64
    umull v16.8h, v0.8b, v30.8b
    umull2 v17.8h, v0.16b, v30.16b
    umull v18.8h, v4.8b, v30.8b
    umull2 v19.8h, v4.16b, v30.16b
    uzp2 v20.16b, v16.16b, v17.16b
    uzp2 v21.16b, v18.16b, v19.16b
    ushr v20.16b, v20.16b, #1
    ushr v21.16b, v21.16b, #1
    mls v0.16b, v20.16b, v31.16b
    mls v4.16b, v21.16b, v31.16b
    stp q0, q4, [x1], #32
    stp q20, q21, [x1], #32
    umull v16.8h, v1.8b, v30.8b
    umull2 v17.8h, v1.16b, v30.16b
    umull v18.8h, v5.8b, v30.8b
    umull2 v19.8h, v5.16b, v30.16b
    uzp2 v20.16b, v16.16b, v17.16b
    uzp2 v21.16b, v18.16b, v19.16b
    ushr v20.16b, v20.16b, #1
    ushr v21.16b, v21.16b, #1
    mls v1.16b, v20.16b, v31.16b
    mls v5.16b, v21.16b, v31.16b
    stp q1, q5, [x1], #32
    stp q20, q21, [x1], #32
    umull v16.8h, v2.8b, v30.8b
    umull2 v17.8h, v2.16b, v30.16b
    umull v18.8h, v6.8b, v30.8b
    umull2 v19.8h, v6.16b, v30.16b
    uzp2 v20.16b, v16.16b, v17.16b
    uzp2 v21.16b, v18.16b, v19.16b
    ushr v20.16b, v20.16b, #1
    ushr v21.16b, v21.16b, #1
    mls v2.16b, v20.16b, v31.16b
    mls v6.16b, v21.16b, v31.16b
    stp q2, q6, [x1], #32
    stp q20, q21, [x1], #32
    umull v16.8h, v3.8b, v30.8b
    umull2 v17.8h, v3.16b, v30.16b
    umull v18.8h, v7.8b, v30.8b
    umull2 v19.8h, v7.16b, v30.16b
    uzp2 v20.16b, v16.16b, v17.16b
    uzp2 v21.16b, v18.16b, v19.16b
    ushr v20.16b, v20.16b, #1
    ushr v21.16b, v21.16b, #1
    mls v3.16b, v20.16b, v31.16b
    mls v7.16b, v21.16b, v31.16b
    stp q3, q7, [x1], #32
    stp q20, q21, [x1], #32
    ld4 {v0.16b-v3.16b}, [x0], #64
    ld4 {v4.16b-v7.16b}, [x0], #64
    umull v16.8h, v0.8b, v30.8b
    umull2 v17.8h, v0.16b, v30.16b
    umull v18.8h, v4.8b, v30.8b
    umull2 v19.8h, v4.16b, v30.16b
    uzp2 v20.16b, v16.16b, v17.16b
    uzp2 v21.16b, v18.16b, v19.16b
    ushr v20.16b, v20.16b, #1
    ushr v21.16b, v21.16b, #1
    mls v0.16b, v20.16b, v31.16b
    mls v4.16b, v21.16b, v31.16b
    stp q0, q4, [x1], #32
    stp q20, q21, [x1], #32
    umull v16.8h, v1.8b, v30.8b
    umull2 v17.8h, v1.16b, v30.16b
    umull v18.8h, v5.8b, v30.8b
    umull2 v19.8h, v5.16b, v30.16b
    uzp2 v20.16b, v16.16b, v17.16b
    uzp2 v21.16b, v18.16b, v19.16b
    ushr v20.16b, v20.16b, #1
    ushr v21.16b, v21.16b, #1
    mls v1.16b, v20.16b, v31.16b
    mls v5.16b, v21.16b, v31.16b
    stp q1, q5, [x1], #32
    stp q20, q21, [x1], #32
    umull v16.8h, v2.8b, v30.8b
    umull2 v17.8h, v2.16b, v30.16b
    umull v18.8h, v6.8b, v30.8b
    umull2 v19.8h, v6.16b, v30.16b
    uzp2 v20.16b, v16.16b, v17.16b
    uzp2 v21.16b, v18.16b, v19.16b
    ushr v20.16b, v20.16b, #1
    ushr v21.16b, v21.16b, #1
    mls v2.16b, v20.16b, v31.16b
    mls v6.16b, v21.16b, v31.16b
    stp q2, q6, [x1], #32
    stp q20, q21, [x1], #32
    umull v16.8h, v3.8b, v30.8b
    umull2 v17.8h, v3.16b, v30.16b
    umull v18.8h, v7.8b, v30.8b
    umull2 v19.8h, v7.16b, v30.16b
    uzp2 v20.16b, v16.16b, v17.16b
    uzp2 v21.16b, v18.16b, v19.16b
    ushr v20.16b, v20.16b, #1
    ushr v21.16b, v21.16b, #1
    mls v3.16b, v20.16b, v31.16b
    mls v7.16b, v21.16b, v31.16b
    stp q3, q7, [x1], #32
    stp q20, q21, [x1], #32
    ld4 {v0.16b-v3.16b}, [x0], #64
    ld4 {v4.16b-v7.16b}, [x0], #64
    umull v16.8h, v0.8b, v30.8b
    umull2 v17.8h, v0.16b, v30.16b
    umull v18.8h, v4.8b, v30.8b
    umull2 v19.8h, v4.16b, v30.16b
    uzp2 v20.16b, v16.16b, v17.16b
    uzp2 v21.16b, v18.16b, v19.16b
    ushr v20.16b, v20.16b, #1
    ushr v21.16b, v21.16b, #1
    mls v0.16b, v20.16b, v31.16b
    mls v4.16b, v21.16b, v31.16b
    stp q0, q4, [x1], #32
    stp q20, q21, [x1], #32
    umull v16.8h, v1.8b, v30.8b
    umull2 v17.8h, v1.16b, v30.16b
    umull v18.8h, v5.8b, v30.8b
    umull2 v19.8h, v5.16b, v30.16b
    uzp2 v20.16b, v16.16b, v17.16b
    uzp2 v21.16b, v18.16b, v19.16b
    ushr v20.16b, v20.16b, #1
    ushr v21.16b, v21.16b, #1
    mls v1.16b, v20.16b, v31.16b
    mls v5.16b, v21.16b, v31.16b
    stp q1, q5, [x1], #32
    stp q20, q21, [x1], #32
    umull v16.8h, v2.8b, v30.8b
    umull2 v17.8h, v2.16b, v30.16b
    umull v18.8h, v6.8b, v30.8b
    umull2 v19.8h, v6.16b, v30.16b
    uzp2 v20.16b, v16.16b, v17.16b
    uzp2 v21.16b, v18.16b, v19.16b
    ushr v20.16b, v20.16b, #1
    ushr v21.16b, v21.16b, #1
    mls v2.16b, v20.16b, v31.16b
    mls v6.16b, v21.16b, v31.16b
    stp q2, q6, [x1], #32
    stp q20, q21, [x1], #32
    umull v16.8h, v3.8b, v30.8b
    umull2 v17.8h, v3.16b, v30.16b
    umull v18.8h, v7.8b, v30.8b
    umull2 v19.8h, v7.16b, v30.16b
    uzp2 v20.16b, v16.16b, v17.16b
    uzp2 v21.16b, v18.16b, v19.16b
    ushr v20.16b, v20.16b, #1
    ushr v21.16b, v21.16b, #1
    mls v3.16b, v20.16b, v31.16b
    mls v7.16b, v21.16b, v31.16b
    stp q3, q7, [x1], #32
    stp q20, q21, [x1], #32
    ld4 {v0.16b-v3.16b}, [x0], #64
    ld4 {v4.16b-v7.16b}, [x0], #64
    umull v16.8h, v0.8b, v30.8b
    umull2 v17.8h, v0.16b, v30.16b
    umull v18.8h, v4.8b, v30.8b
    umull2 v19.8h, v4.16b, v30.16b
    uzp2 v20.16b, v16.16b, v17.16b
    uzp2 v21.16b, v18.16b, v19.16b
    ushr v20.16b, v20.16b, #1
    ushr v21.16b, v21.16b, #1
    mls v0.16b, v20.16b, v31.16b
    mls v4.16b, v21.16b, v31.16b
    stp q0, q4, [x1], #32
    stp q20, q21, [x1], #32
    umull v16.8h, v1.8b, v30.8b
    umull2 v17.8h, v1.16b, v30.16b
    umull v18.8h, v5.8b, v30.8b
    umull2 v19.8h, v5.16b, v30.16b
    uzp2 v20.16b, v16.16b, v17.16b
    uzp2 v21.16b, v18.16b, v19.16b
    ushr v20.16b, v20.16b, #1
    ushr v21.16b, v21.16b, #1
    mls v1.16b, v20.16b, v31.16b
    mls v5.16b, v21.16b, v31.16b
    stp q1, q5, [x1], #32
    stp q20, q21, [x1], #32
    umull v16.8h, v2.8b, v30.8b
    umull2 v17.8h, v2.16b, v30.16b
    umull v18.8h, v6.8b, v30.8b
    umull2 v19.8h, v6.16b, v30.16b
    uzp2 v20.16b, v16.16b, v17.16b
    uzp2 v21.16b, v18.16b, v19.16b
    ushr v20.16b, v20.16b, #1
    ushr v21.16b, v21.16b, #1
    mls v2.16b, v20.16b, v31.16b
    mls v6.16b, v21.16b, v31.16b
    stp q2, q6, [x1], #32
    stp q20, q21, [x1], #32
    umull v16.8h, v3.8b, v30.8b
    umull2 v17.8h, v3.16b, v30.16b
    umull v18.8h, v7.8b, v30.8b
    umull2 v19.8h, v7.16b, v30.16b
    uzp2 v20.16b, v16.16b, v17.16b
    uzp2 v21.16b, v18.16b, v19.16b
    ushr v20.16b, v20.16b, #1
    ushr v21.16b, v21.16b, #1
    mls v3.16b, v20.16b, v31.16b
    mls v7.16b, v21.16b, v31.16b
    stp q3, q7, [x1], #32
    stp q20, q21, [x1], #32
    ld4 {v0.16b-v3.16b}, [x0], #64
    ld4 {v4.16b-v7.16b}, [x0], #64
    umull v16.8h, v0.8b, v30.8b
    umull2 v17.8h, v0.16b, v30.16b
    umull v18.8h, v4.8b, v30.8b
    umull2 v19.8h, v4.16b, v30.16b
    uzp2 v20.16b, v16.16b, v17.16b
    uzp2 v21.16b, v18.16b, v19.16b
    ushr v20.16b, v20.16b, #1
    ushr v21.16b, v21.16b, #1
    mls v0.16b, v20.16b, v31.16b
    mls v4.16b, v21.16b, v31.16b
    stp q0, q4, [x1], #32
    stp q20, q21, [x1], #32
    umull v16.8h, v1.8b, v30.8b
    umull2 v17.8h, v1.16b, v30.16b
    umull v18.8h, v5.8b, v30.8b
    umull2 v19.8h, v5.16b, v30.16b
    uzp2 v20.16b, v16.16b, v17.16b
    uzp2 v21.16b, v18.16b, v19.16b
    ushr v20.16b, v20.16b, #1
    ushr v21.16b, v21.16b, #1
    mls v1.16b, v20.16b, v31.16b
    mls v5.16b, v21.16b, v31.16b
    stp q1, q5, [x1], #32
    stp q20, q21, [x1], #32
    umull v16.8h, v2.8b, v30.8b
    umull2 v17.8h, v2.16b, v30.16b
    umull v18.8h, v6.8b, v30.8b
    umull2 v19.8h, v6.16b, v30.16b
    uzp2 v20.16b, v16.16b, v17.16b
    uzp2 v21.16b, v18.16b, v19.16b
    ushr v20.16b, v20.16b, #1
    ushr v21.16b, v21.16b, #1
    mls v2.16b, v20.16b, v31.16b
    mls v6.16b, v21.16b, v31.16b
    stp q2, q6, [x1], #32
    stp q20, q21, [x1], #32
    umull v16.8h, v3.8b, v30.8b
    umull2 v17.8h, v3.16b, v30.16b
    umull v18.8h, v7.8b, v30.8b
    umull2 v19.8h, v7.16b, v30.16b
    uzp2 v20.16b, v16.16b, v17.16b
    uzp2 v21.16b, v18.16b, v19.16b
    ushr v20.16b, v20.16b, #1
    ushr v21.16b, v21.16b, #1
    mls v3.16b, v20.16b, v31.16b
    mls v7.16b, v21.16b, v31.16b
    stp q3, q7, [x1], #32
    stp q20, q21, [x1], #32
    ld4 {v0.16b-v3.16b}, [x0], #64
    ld4 {v4.16b-v7.16b}, [x0], #64
    umull v16.8h, v0.8b, v30.8b
    umull2 v17.8h, v0.16b, v30.16b
    umull v18.8h, v4.8b, v30.8b
    umull2 v19.8h, v4.16b, v30.16b
    uzp2 v20.16b, v16.16b, v17.16b
    uzp2 v21.16b, v18.16b, v19.16b
    ushr v20.16b, v20.16b, #1
    ushr v21.16b, v21.16b, #1
    mls v0.16b, v20.16b, v31.16b
    mls v4.16b, v21.16b, v31.16b
    stp q0, q4, [x1], #32
    stp q20, q21, [x1], #32
    umull v16.8h, v1.8b, v30.8b
    umull2 v17.8h, v1.16b, v30.16b
    umull v18.8h, v5.8b, v30.8b
    umull2 v19.8h, v5.16b, v30.16b
    uzp2 v20.16b, v16.16b, v17.16b
    uzp2 v21.16b, v18.16b, v19.16b
    ushr v20.16b, v20.16b, #1
    ushr v21.16b, v21.16b, #1
    mls v1.16b, v20.16b, v31.16b
    mls v5.16b, v21.16b, v31.16b
    stp q1, q5, [x1], #32
    stp q20, q21, [x1], #32
    umull v16.8h, v2.8b, v30.8b
    umull2 v17.8h, v2.16b, v30.16b
    umull v18.8h, v6.8b, v30.8b
    umull2 v19.8h, v6.16b, v30.16b
    uzp2 v20.16b, v16.16b, v17.16b
    uzp2 v21.16b, v18.16b, v19.16b
    ushr v20.16b, v20.16b, #1
    ushr v21.16b, v21.16b, #1
    mls v2.16b, v20.16b, v31.16b
    mls v6.16b, v21.16b, v31.16b
    stp q2, q6, [x1], #32
    stp q20, q21, [x1], #32
    umull v16.8h, v3.8b, v30.8b
    umull2 v17.8h, v3.16b, v30.16b
    umull v18.8h, v7.8b, v30.8b
    umull2 v19.8h, v7.16b, v30.16b
    uzp2 v20.16b, v16.16b, v17.16b
    uzp2 v21.16b, v18.16b, v19.16b
    ushr v20.16b, v20.16b, #1
    ushr v21.16b, v21.16b, #1
    mls v3.16b, v20.16b, v31.16b
    mls v7.16b, v21.16b, v31.16b
    stp q3, q7, [x1], #32
    stp q20, q21, [x1], #32
    ld4 {v0.16b-v3.16b}, [x0], #64
    ld4 {v4.16b-v7.16b}, [x0], #64
    umull v16.8h, v0.8b, v30.8b
    umull2 v17.8h, v0.16b, v30.16b
    umull v18.8h, v4.8b, v30.8b
    umull2 v19.8h, v4.16b, v30.16b
    uzp2 v20.16b, v16.16b, v17.16b
    uzp2 v21.16b, v18.16b, v19.16b
    ushr v20.16b, v20.16b, #1
    ushr v21.16b, v21.16b, #1
    mls v0.16b, v20.16b, v31.16b
    mls v4.16b, v21.16b, v31.16b
    stp q0, q4, [x1], #32
    stp q20, q21, [x1], #32
    umull v16.8h, v1.8b, v30.8b
    umull2 v17.8h, v1.16b, v30.16b
    umull v18.8h, v5.8b, v30.8b
    umull2 v19.8h, v5.16b, v30.16b
    uzp2 v20.16b, v16.16b, v17.16b
    uzp2 v21.16b, v18.16b, v19.16b
    ushr v20.16b, v20.16b, #1
    ushr v21.16b, v21.16b, #1
    mls v1.16b, v20.16b, v31.16b
    mls v5.16b, v21.16b, v31.16b
    stp q1, q5, [x1], #32
    stp q20, q21, [x1], #32
    umull v16.8h, v2.8b, v30.8b
    umull2 v17.8h, v2.16b, v30.16b
    umull v18.8h, v6.8b, v30.8b
    umull2 v19.8h, v6.16b, v30.16b
    uzp2 v20.16b, v16.16b, v17.16b
    uzp2 v21.16b, v18.16b, v19.16b
    ushr v20.16b, v20.16b, #1
    ushr v21.16b, v21.16b, #1
    mls v2.16b, v20.16b, v31.16b
    mls v6.16b, v21.16b, v31.16b
    stp q2, q6, [x1], #32
    stp q20, q21, [x1], #32
    umull v16.8h, v3.8b, v30.8b
    umull2 v17.8h, v3.16b, v30.16b
    umull v18.8h, v7.8b, v30.8b
    umull2 v19.8h, v7.16b, v30.16b
    uzp2 v20.16b, v16.16b, v17.16b
    uzp2 v21.16b, v18.16b, v19.16b
    ushr v20.16b, v20.16b, #1
    ushr v21.16b, v21.16b, #1
    mls v3.16b, v20.16b, v31.16b
    mls v7.16b, v21.16b, v31.16b
    stp q3, q7, [x1], #32
    stp q20, q21, [x1], #32
    ld4 {v0.16b-v3.16b}, [x0], #64
    ld4 {v4.16b-v7.16b}, [x0], #64
    umull v16.8h, v0.8b, v30.8b
    umull2 v17.8h, v0.16b, v30.16b
    umull v18.8h, v4.8b, v30.8b
    umull2 v19.8h, v4.16b, v30.16b
    uzp2 v20.16b, v16.16b, v17.16b
    uzp2 v21.16b, v18.16b, v19.16b
    ushr v20.16b, v20.16b, #1
    ushr v21.16b, v21.16b, #1
    mls v0.16b, v20.16b, v31.16b
    mls v4.16b, v21.16b, v31.16b
    stp q0, q4, [x1], #32
    stp q20, q21, [x1], #32
    umull v16.8h, v1.8b, v30.8b
    umull2 v17.8h, v1.16b, v30.16b
    umull v18.8h, v5.8b, v30.8b
    umull2 v19.8h, v5.16b, v30.16b
    uzp2 v20.16b, v16.16b, v17.16b
    uzp2 v21.16b, v18.16b, v19.16b
    ushr v20.16b, v20.16b, #1
    ushr v21.16b, v21.16b, #1
    mls v1.16b, v20.16b, v31.16b
    mls v5.16b, v21.16b, v31.16b
    stp q1, q5, [x1], #32
    stp q20, q21, [x1], #32
    umull v16.8h, v2.8b, v30.8b
    umull2 v17.8h, v2.16b, v30.16b
    umull v18.8h, v6.8b, v30.8b
    umull2 v19.8h, v6.16b, v30.16b
    uzp2 v20.16b, v16.16b, v17.16b
    uzp2 v21.16b, v18.16b, v19.16b
    ushr v20.16b, v20.16b, #1
    ushr v21.16b, v21.16b, #1
    mls v2.16b, v20.16b, v31.16b
    mls v6.16b, v21.16b, v31.16b
    stp q2, q6, [x1], #32
    stp q20, q21, [x1], #32
    umull v16.8h, v3.8b, v30.8b
    umull2 v17.8h, v3.16b, v30.16b
    umull v18.8h, v7.8b, v30.8b
    umull2 v19.8h, v7.16b, v30.16b
    uzp2 v20.16b, v16.16b, v17.16b
    uzp2 v21.16b, v18.16b, v19.16b
    ushr v20.16b, v20.16b, #1
    ushr v21.16b, v21.16b, #1
    mls v3.16b, v20.16b, v31.16b
    mls v7.16b, v21.16b, v31.16b
    stp q3, q7, [x1], #32
    stp q20, q21, [x1], #32
    ld4 {v0.16b-v3.16b}, [x0], #64
    ld4 {v4.16b-v7.16b}, [x0], #64
    umull v16.8h, v0.8b, v30.8b
    umull2 v17.8h, v0.16b, v30.16b
    umull v18.8h, v4.8b, v30.8b
    umull2 v19.8h, v4.16b, v30.16b
    uzp2 v20.16b, v16.16b, v17.16b
    uzp2 v21.16b, v18.16b, v19.16b
    ushr v20.16b, v20.16b, #1
    ushr v21.16b, v21.16b, #1
    mls v0.16b, v20.16b, v31.16b
    mls v4.16b, v21.16b, v31.16b
    stp q0, q4, [x1], #32
    stp q20, q21, [x1], #32
    umull v16.8h, v1.8b, v30.8b
    umull2 v17.8h, v1.16b, v30.16b
    umull v18.8h, v5.8b, v30.8b
    umull2 v19.8h, v5.16b, v30.16b
    uzp2 v20.16b, v16.16b, v17.16b
    uzp2 v21.16b, v18.16b, v19.16b
    ushr v20.16b, v20.16b, #1
    ushr v21.16b, v21.16b, #1
    mls v1.16b, v20.16b, v31.16b
    mls v5.16b, v21.16b, v31.16b
    stp q1, q5, [x1], #32
    stp q20, q21, [x1], #32
    umull v16.8h, v2.8b, v30.8b
    umull2 v17.8h, v2.16b, v30.16b
    umull v18.8h, v6.8b, v30.8b
    umull2 v19.8h, v6.16b, v30.16b
    uzp2 v20.16b, v16.16b, v17.16b
    uzp2 v21.16b, v18.16b, v19.16b
    ushr v20.16b, v20.16b, #1
    ushr v21.16b, v21.16b, #1
    mls v2.16b, v20.16b, v31.16b
    mls v6.16b, v21.16b, v31.16b
    stp q2, q6, [x1], #32
    stp q20, q21, [x1], #32
    umull v16.8h, v3.8b, v30.8b
    umull2 v17.8h, v3.16b, v30.16b
    umull v18.8h, v7.8b, v30.8b
    umull2 v19.8h, v7.16b, v30.16b
    uzp2 v20.16b, v16.16b, v17.16b
    uzp2 v21.16b, v18.16b, v19.16b
    ushr v20.16b, v20.16b, #1
    ushr v21.16b, v21.16b, #1
    mls v3.16b, v20.16b, v31.16b
    mls v7.16b, v21.16b, v31.16b
    stp q3, q7, [x1], #32
    stp q20, q21, [x1], #32
    ld4 {v0.16b-v3.16b}, [x0], #64
    ld4 {v4.16b-v7.16b}, [x0], #64
    umull v16.8h, v0.8b, v30.8b
    umull2 v17.8h, v0.16b, v30.16b
    umull v18.8h, v4.8b, v30.8b
    umull2 v19.8h, v4.16b, v30.16b
    uzp2 v20.16b, v16.16b, v17.16b
    uzp2 v21.16b, v18.16b, v19.16b
    ushr v20.16b, v20.16b, #1
    ushr v21.16b, v21.16b, #1
    mls v0.16b, v20.16b, v31.16b
    mls v4.16b, v21.16b, v31.16b
    stp q0, q4, [x1], #32
    stp q20, q21, [x1], #32
    umull v16.8h, v1.8b, v30.8b
    umull2 v17.8h, v1.16b, v30.16b
    umull v18.8h, v5.8b, v30.8b
    umull2 v19.8h, v5.16b, v30.16b
    uzp2 v20.16b, v16.16b, v17.16b
    uzp2 v21.16b, v18.16b, v19.16b
    ushr v20.16b, v20.16b, #1
    ushr v21.16b, v21.16b, #1
    mls v1.16b, v20.16b, v31.16b
    mls v5.16b, v21.16b, v31.16b
    stp q1, q5, [x1], #32
    stp q20, q21, [x1], #32
    umull v16.8h, v2.8b, v30.8b
    umull2 v17.8h, v2.16b, v30.16b
    umull v18.8h, v6.8b, v30.8b
    umull2 v19.8h, v6.16b, v30.16b
    uzp2 v20.16b, v16.16b, v17.16b
    uzp2 v21.16b, v18.16b, v19.16b
    ushr v20.16b, v20.16b, #1
    ushr v21.16b, v21.16b, #1
    mls v2.16b, v20.16b, v31.16b
    mls v6.16b, v21.16b, v31.16b
    stp q2, q6, [x1], #32
    stp q20, q21, [x1], #32
    umull v16.8h, v3.8b, v30.8b
    umull2 v17.8h, v3.16b, v30.16b
    umull v18.8h, v7.8b, v30.8b
    umull2 v19.8h, v7.16b, v30.16b
    uzp2 v20.16b, v16.16b, v17.16b
    uzp2 v21.16b, v18.16b, v19.16b
    ushr v20.16b, v20.16b, #1
    ushr v21.16b, v21.16b, #1
    mls v3.16b, v20.16b, v31.16b
    mls v7.16b, v21.16b, v31.16b
    stp q3, q7, [x1], #32
    stp q20, q21, [x1], #32
    ld4 {v0.16b-v3.16b}, [x0], #64
    ld4 {v4.16b-v7.16b}, [x0], #64
    umull v16.8h, v0.8b, v30.8b
    umull2 v17.8h, v0.16b, v30.16b
    umull v18.8h, v4.8b, v30.8b
    umull2 v19.8h, v4.16b, v30.16b
    uzp2 v20.16b, v16.16b, v17.16b
    uzp2 v21.16b, v18.16b, v19.16b
    ushr v20.16b, v20.16b, #1
    ushr v21.16b, v21.16b, #1
    mls v0.16b, v20.16b, v31.16b
    mls v4.16b, v21.16b, v31.16b
    stp q0, q4, [x1], #32
    stp q20, q21, [x1], #32
    umull v16.8h, v1.8b, v30.8b
    umull2 v17.8h, v1.16b, v30.16b
    umull v18.8h, v5.8b, v30.8b
    umull2 v19.8h, v5.16b, v30.16b
    uzp2 v20.16b, v16.16b, v17.16b
    uzp2 v21.16b, v18.16b, v19.16b
    ushr v20.16b, v20.16b, #1
    ushr v21.16b, v21.16b, #1
    mls v1.16b, v20.16b, v31.16b
    mls v5.16b, v21.16b, v31.16b
    stp q1, q5, [x1], #32
    stp q20, q21, [x1], #32
    umull v16.8h, v2.8b, v30.8b
    umull2 v17.8h, v2.16b, v30.16b
    umull v18.8h, v6.8b, v30.8b
    umull2 v19.8h, v6.16b, v30.16b
    uzp2 v20.16b, v16.16b, v17.16b
    uzp2 v21.16b, v18.16b, v19.16b
    ushr v20.16b, v20.16b, #1
    ushr v21.16b, v21.16b, #1
    mls v2.16b, v20.16b, v31.16b
    mls v6.16b, v21.16b, v31.16b
    stp q2, q6, [x1], #32
    stp q20, q21, [x1], #32
    umull v16.8h, v3.8b, v30.8b
    umull2 v17.8h, v3.16b, v30.16b
    umull v18.8h, v7.8b, v30.8b
    umull2 v19.8h, v7.16b, v30.16b
    uzp2 v20.16b, v16.16b, v17.16b
    uzp2 v21.16b, v18.16b, v19.16b
    ushr v20.16b, v20.16b, #1
    ushr v21.16b, v21.16b, #1
    mls v3.16b, v20.16b, v31.16b
    mls v7.16b, v21.16b, v31.16b
    stp q3, q7, [x1], #32
    stp q20, q21, [x1], #32
    ld4 {v0.16b-v3.16b}, [x0], #64
    ld4 {v4.16b-v7.16b}, [x0], #64
    umull v16.8h, v0.8b, v30.8b
    umull2 v17.8h, v0.16b, v30.16b
    umull v18.8h, v4.8b, v30.8b
    umull2 v19.8h, v4.16b, v30.16b
    uzp2 v20.16b, v16.16b, v17.16b
    uzp2 v21.16b, v18.16b, v19.16b
    ushr v20.16b, v20.16b, #1
    ushr v21.16b, v21.16b, #1
    mls v0.16b, v20.16b, v31.16b
    mls v4.16b, v21.16b, v31.16b
    stp q0, q4, [x1], #32
    stp q20, q21, [x1], #32
    umull v16.8h, v1.8b, v30.8b
    umull2 v17.8h, v1.16b, v30.16b
    umull v18.8h, v5.8b, v30.8b
    umull2 v19.8h, v5.16b, v30.16b
    uzp2 v20.16b, v16.16b, v17.16b
    uzp2 v21.16b, v18.16b, v19.16b
    ushr v20.16b, v20.16b, #1
    ushr v21.16b, v21.16b, #1
    mls v1.16b, v20.16b, v31.16b
    mls v5.16b, v21.16b, v31.16b
    stp q1, q5, [x1], #32
    stp q20, q21, [x1], #32
    umull v16.8h, v2.8b, v30.8b
    umull2 v17.8h, v2.16b, v30.16b
    umull v18.8h, v6.8b, v30.8b
    umull2 v19.8h, v6.16b, v30.16b
    uzp2 v20.16b, v16.16b, v17.16b
    uzp2 v21.16b, v18.16b, v19.16b
    ushr v20.16b, v20.16b, #1
    ushr v21.16b, v21.16b, #1
    mls v2.16b, v20.16b, v31.16b
    mls v6.16b, v21.16b, v31.16b
    stp q2, q6, [x1], #32
    stp q20, q21, [x1], #32
    umull v16.8h, v3.8b, v30.8b
    umull2 v17.8h, v3.16b, v30.16b
    umull v18.8h, v7.8b, v30.8b
    umull2 v19.8h, v7.16b, v30.16b
    uzp2 v20.16b, v16.16b, v17.16b
    uzp2 v21.16b, v18.16b, v19.16b
    ushr v20.16b, v20.16b, #1
    ushr v21.16b, v21.16b, #1
    mls v3.16b, v20.16b, v31.16b
    mls v7.16b, v21.16b, v31.16b
    stp q3, q7, [x1], #32
    stp q20, q21, [x1], #32
    ld4 {v0.16b-v3.16b}, [x0], #64
    ld4 {v4.16b-v7.16b}, [x0], #64
    umull v16.8h, v0.8b, v30.8b
    umull2 v17.8h, v0.16b, v30.16b
    umull v18.8h, v4.8b, v30.8b
    umull2 v19.8h, v4.16b, v30.16b
    uzp2 v20.16b, v16.16b, v17.16b
    uzp2 v21.16b, v18.16b, v19.16b
    ushr v20.16b, v20.16b, #1
    ushr v21.16b, v21.16b, #1
    mls v0.16b, v20.16b, v31.16b
    mls v4.16b, v21.16b, v31.16b
    stp q0, q4, [x1], #32
    stp q20, q21, [x1], #32
    umull v16.8h, v1.8b, v30.8b
    umull2 v17.8h, v1.16b, v30.16b
    umull v18.8h, v5.8b, v30.8b
    umull2 v19.8h, v5.16b, v30.16b
    uzp2 v20.16b, v16.16b, v17.16b
    uzp2 v21.16b, v18.16b, v19.16b
    ushr v20.16b, v20.16b, #1
    ushr v21.16b, v21.16b, #1
    mls v1.16b, v20.16b, v31.16b
    mls v5.16b, v21.16b, v31.16b
    stp q1, q5, [x1], #32
    stp q20, q21, [x1], #32
    umull v16.8h, v2.8b, v30.8b
    umull2 v17.8h, v2.16b, v30.16b
    umull v18.8h, v6.8b, v30.8b
    umull2 v19.8h, v6.16b, v30.16b
    uzp2 v20.16b, v16.16b, v17.16b
    uzp2 v21.16b, v18.16b, v19.16b
    ushr v20.16b, v20.16b, #1
    ushr v21.16b, v21.16b, #1
    mls v2.16b, v20.16b, v31.16b
    mls v6.16b, v21.16b, v31.16b
    stp q2, q6, [x1], #32
    stp q20, q21, [x1], #32
    umull v16.8h, v3.8b, v30.8b
    umull2 v17.8h, v3.16b, v30.16b
    umull v18.8h, v7.8b, v30.8b
    umull2 v19.8h, v7.16b, v30.16b
    uzp2 v20.16b, v16.16b, v17.16b
    uzp2 v21.16b, v18.16b, v19.16b
    ushr v20.16b, v20.16b, #1
    ushr v21.16b, v21.16b, #1
    mls v3.16b, v20.16b, v31.16b
    mls v7.16b, v21.16b, v31.16b
    stp q3, q7, [x1], #32
    stp q20, q21, [x1], #32
    ret

    .p2align 6
    .globl SYMBOL(trio_row)
SYMBOL(trio_row):
    stp d8, d9, [sp, #-64]!
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
    dup v15.4s, v0.s[0]
    movi v16.2d, #0
    movi v17.2d, #0
    movi v18.2d, #0
    movi v19.2d, #0
    movi v20.2d, #0
    movi v21.2d, #0
    movi v22.2d, #0
    movi v23.2d, #0
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q6, q7, [x0], #32
    ldp q8, q9, [x0], #32
    tbl v24.16b, {v0.16b, v1.16b}, v6.16b
    tbl v25.16b, {v0.16b, v1.16b}, v7.16b
    tbl v12.16b, {v2.16b}, v8.16b
    tbl v13.16b, {v2.16b}, v9.16b
    add v24.16b, v24.16b, v12.16b
    add v25.16b, v25.16b, v13.16b
    tbl v26.16b, {v4.16b, v5.16b}, v6.16b
    tbl v27.16b, {v4.16b, v5.16b}, v7.16b
    tbl v12.16b, {v3.16b}, v8.16b
    tbl v13.16b, {v3.16b}, v9.16b
    add v26.16b, v26.16b, v12.16b
    add v27.16b, v27.16b, v13.16b
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q6, q7, [x0], #32
    ldp q8, q9, [x0], #32
    tbl v10.16b, {v0.16b, v1.16b}, v6.16b
    tbl v11.16b, {v0.16b, v1.16b}, v7.16b
    tbl v12.16b, {v2.16b}, v8.16b
    tbl v13.16b, {v2.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v24.16b, v24.16b, v10.16b
    add v25.16b, v25.16b, v11.16b
    tbl v10.16b, {v4.16b, v5.16b}, v6.16b
    tbl v11.16b, {v4.16b, v5.16b}, v7.16b
    tbl v12.16b, {v3.16b}, v8.16b
    tbl v13.16b, {v3.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v26.16b, v26.16b, v10.16b
    add v27.16b, v27.16b, v11.16b
    uaddw v20.8h, v20.8h, v26.8b
    uaddw2 v21.8h, v21.8h, v26.16b
    uaddw v22.8h, v22.8h, v27.8b
    uaddw2 v23.8h, v23.8h, v27.16b
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q6, q7, [x0], #32
    ldp q8, q9, [x0], #32
    tbl v10.16b, {v0.16b, v1.16b}, v6.16b
    tbl v11.16b, {v0.16b, v1.16b}, v7.16b
    tbl v12.16b, {v2.16b}, v8.16b
    tbl v13.16b, {v2.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v24.16b, v24.16b, v10.16b
    add v25.16b, v25.16b, v11.16b
    tbl v26.16b, {v4.16b, v5.16b}, v6.16b
    tbl v27.16b, {v4.16b, v5.16b}, v7.16b
    tbl v12.16b, {v3.16b}, v8.16b
    tbl v13.16b, {v3.16b}, v9.16b
    add v26.16b, v26.16b, v12.16b
    add v27.16b, v27.16b, v13.16b
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q6, q7, [x0], #32
    ldp q8, q9, [x0], #32
    tbl v10.16b, {v0.16b, v1.16b}, v6.16b
    tbl v11.16b, {v0.16b, v1.16b}, v7.16b
    tbl v12.16b, {v2.16b}, v8.16b
    tbl v13.16b, {v2.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v24.16b, v24.16b, v10.16b
    add v25.16b, v25.16b, v11.16b
    tbl v10.16b, {v4.16b, v5.16b}, v6.16b
    tbl v11.16b, {v4.16b, v5.16b}, v7.16b
    tbl v12.16b, {v3.16b}, v8.16b
    tbl v13.16b, {v3.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v26.16b, v26.16b, v10.16b
    add v27.16b, v27.16b, v11.16b
    saddw v16.8h, v16.8h, v24.8b
    saddw2 v17.8h, v17.8h, v24.16b
    saddw v18.8h, v18.8h, v25.8b
    saddw2 v19.8h, v19.8h, v25.16b
    uaddw v20.8h, v20.8h, v26.8b
    uaddw2 v21.8h, v21.8h, v26.16b
    uaddw v22.8h, v22.8h, v27.8b
    uaddw2 v23.8h, v23.8h, v27.16b
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q6, q7, [x0], #32
    ldp q8, q9, [x0], #32
    tbl v24.16b, {v0.16b, v1.16b}, v6.16b
    tbl v25.16b, {v0.16b, v1.16b}, v7.16b
    tbl v12.16b, {v2.16b}, v8.16b
    tbl v13.16b, {v2.16b}, v9.16b
    add v24.16b, v24.16b, v12.16b
    add v25.16b, v25.16b, v13.16b
    tbl v26.16b, {v4.16b, v5.16b}, v6.16b
    tbl v27.16b, {v4.16b, v5.16b}, v7.16b
    tbl v12.16b, {v3.16b}, v8.16b
    tbl v13.16b, {v3.16b}, v9.16b
    add v26.16b, v26.16b, v12.16b
    add v27.16b, v27.16b, v13.16b
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q6, q7, [x0], #32
    ldp q8, q9, [x0], #32
    tbl v10.16b, {v0.16b, v1.16b}, v6.16b
    tbl v11.16b, {v0.16b, v1.16b}, v7.16b
    tbl v12.16b, {v2.16b}, v8.16b
    tbl v13.16b, {v2.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v24.16b, v24.16b, v10.16b
    add v25.16b, v25.16b, v11.16b
    tbl v10.16b, {v4.16b, v5.16b}, v6.16b
    tbl v11.16b, {v4.16b, v5.16b}, v7.16b
    tbl v12.16b, {v3.16b}, v8.16b
    tbl v13.16b, {v3.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v26.16b, v26.16b, v10.16b
    add v27.16b, v27.16b, v11.16b
    uaddw v20.8h, v20.8h, v26.8b
    uaddw2 v21.8h, v21.8h, v26.16b
    uaddw v22.8h, v22.8h, v27.8b
    uaddw2 v23.8h, v23.8h, v27.16b
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q6, q7, [x0], #32
    ldp q8, q9, [x0], #32
    tbl v10.16b, {v0.16b, v1.16b}, v6.16b
    tbl v11.16b, {v0.16b, v1.16b}, v7.16b
    tbl v12.16b, {v2.16b}, v8.16b
    tbl v13.16b, {v2.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v24.16b, v24.16b, v10.16b
    add v25.16b, v25.16b, v11.16b
    tbl v26.16b, {v4.16b, v5.16b}, v6.16b
    tbl v27.16b, {v4.16b, v5.16b}, v7.16b
    tbl v12.16b, {v3.16b}, v8.16b
    tbl v13.16b, {v3.16b}, v9.16b
    add v26.16b, v26.16b, v12.16b
    add v27.16b, v27.16b, v13.16b
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q6, q7, [x0], #32
    ldp q8, q9, [x0], #32
    tbl v10.16b, {v0.16b, v1.16b}, v6.16b
    tbl v11.16b, {v0.16b, v1.16b}, v7.16b
    tbl v12.16b, {v2.16b}, v8.16b
    tbl v13.16b, {v2.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v24.16b, v24.16b, v10.16b
    add v25.16b, v25.16b, v11.16b
    tbl v10.16b, {v4.16b, v5.16b}, v6.16b
    tbl v11.16b, {v4.16b, v5.16b}, v7.16b
    tbl v12.16b, {v3.16b}, v8.16b
    tbl v13.16b, {v3.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v26.16b, v26.16b, v10.16b
    add v27.16b, v27.16b, v11.16b
    saddw v16.8h, v16.8h, v24.8b
    saddw2 v17.8h, v17.8h, v24.16b
    saddw v18.8h, v18.8h, v25.8b
    saddw2 v19.8h, v19.8h, v25.16b
    uaddw v20.8h, v20.8h, v26.8b
    uaddw2 v21.8h, v21.8h, v26.16b
    uaddw v22.8h, v22.8h, v27.8b
    uaddw2 v23.8h, v23.8h, v27.16b
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q6, q7, [x0], #32
    ldp q8, q9, [x0], #32
    tbl v24.16b, {v0.16b, v1.16b}, v6.16b
    tbl v25.16b, {v0.16b, v1.16b}, v7.16b
    tbl v12.16b, {v2.16b}, v8.16b
    tbl v13.16b, {v2.16b}, v9.16b
    add v24.16b, v24.16b, v12.16b
    add v25.16b, v25.16b, v13.16b
    tbl v26.16b, {v4.16b, v5.16b}, v6.16b
    tbl v27.16b, {v4.16b, v5.16b}, v7.16b
    tbl v12.16b, {v3.16b}, v8.16b
    tbl v13.16b, {v3.16b}, v9.16b
    add v26.16b, v26.16b, v12.16b
    add v27.16b, v27.16b, v13.16b
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q6, q7, [x0], #32
    ldp q8, q9, [x0], #32
    tbl v10.16b, {v0.16b, v1.16b}, v6.16b
    tbl v11.16b, {v0.16b, v1.16b}, v7.16b
    tbl v12.16b, {v2.16b}, v8.16b
    tbl v13.16b, {v2.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v24.16b, v24.16b, v10.16b
    add v25.16b, v25.16b, v11.16b
    tbl v10.16b, {v4.16b, v5.16b}, v6.16b
    tbl v11.16b, {v4.16b, v5.16b}, v7.16b
    tbl v12.16b, {v3.16b}, v8.16b
    tbl v13.16b, {v3.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v26.16b, v26.16b, v10.16b
    add v27.16b, v27.16b, v11.16b
    uaddw v20.8h, v20.8h, v26.8b
    uaddw2 v21.8h, v21.8h, v26.16b
    uaddw v22.8h, v22.8h, v27.8b
    uaddw2 v23.8h, v23.8h, v27.16b
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q6, q7, [x0], #32
    ldp q8, q9, [x0], #32
    tbl v10.16b, {v0.16b, v1.16b}, v6.16b
    tbl v11.16b, {v0.16b, v1.16b}, v7.16b
    tbl v12.16b, {v2.16b}, v8.16b
    tbl v13.16b, {v2.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v24.16b, v24.16b, v10.16b
    add v25.16b, v25.16b, v11.16b
    tbl v26.16b, {v4.16b, v5.16b}, v6.16b
    tbl v27.16b, {v4.16b, v5.16b}, v7.16b
    tbl v12.16b, {v3.16b}, v8.16b
    tbl v13.16b, {v3.16b}, v9.16b
    add v26.16b, v26.16b, v12.16b
    add v27.16b, v27.16b, v13.16b
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q6, q7, [x0], #32
    ldp q8, q9, [x0], #32
    tbl v10.16b, {v0.16b, v1.16b}, v6.16b
    tbl v11.16b, {v0.16b, v1.16b}, v7.16b
    tbl v12.16b, {v2.16b}, v8.16b
    tbl v13.16b, {v2.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v24.16b, v24.16b, v10.16b
    add v25.16b, v25.16b, v11.16b
    tbl v10.16b, {v4.16b, v5.16b}, v6.16b
    tbl v11.16b, {v4.16b, v5.16b}, v7.16b
    tbl v12.16b, {v3.16b}, v8.16b
    tbl v13.16b, {v3.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v26.16b, v26.16b, v10.16b
    add v27.16b, v27.16b, v11.16b
    saddw v16.8h, v16.8h, v24.8b
    saddw2 v17.8h, v17.8h, v24.16b
    saddw v18.8h, v18.8h, v25.8b
    saddw2 v19.8h, v19.8h, v25.16b
    uaddw v20.8h, v20.8h, v26.8b
    uaddw2 v21.8h, v21.8h, v26.16b
    uaddw v22.8h, v22.8h, v27.8b
    uaddw2 v23.8h, v23.8h, v27.16b
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q6, q7, [x0], #32
    ldp q8, q9, [x0], #32
    tbl v24.16b, {v0.16b, v1.16b}, v6.16b
    tbl v25.16b, {v0.16b, v1.16b}, v7.16b
    tbl v12.16b, {v2.16b}, v8.16b
    tbl v13.16b, {v2.16b}, v9.16b
    add v24.16b, v24.16b, v12.16b
    add v25.16b, v25.16b, v13.16b
    tbl v26.16b, {v4.16b, v5.16b}, v6.16b
    tbl v27.16b, {v4.16b, v5.16b}, v7.16b
    tbl v12.16b, {v3.16b}, v8.16b
    tbl v13.16b, {v3.16b}, v9.16b
    add v26.16b, v26.16b, v12.16b
    add v27.16b, v27.16b, v13.16b
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q6, q7, [x0], #32
    ldp q8, q9, [x0], #32
    tbl v10.16b, {v0.16b, v1.16b}, v6.16b
    tbl v11.16b, {v0.16b, v1.16b}, v7.16b
    tbl v12.16b, {v2.16b}, v8.16b
    tbl v13.16b, {v2.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v24.16b, v24.16b, v10.16b
    add v25.16b, v25.16b, v11.16b
    tbl v10.16b, {v4.16b, v5.16b}, v6.16b
    tbl v11.16b, {v4.16b, v5.16b}, v7.16b
    tbl v12.16b, {v3.16b}, v8.16b
    tbl v13.16b, {v3.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v26.16b, v26.16b, v10.16b
    add v27.16b, v27.16b, v11.16b
    uaddw v20.8h, v20.8h, v26.8b
    uaddw2 v21.8h, v21.8h, v26.16b
    uaddw v22.8h, v22.8h, v27.8b
    uaddw2 v23.8h, v23.8h, v27.16b
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q6, q7, [x0], #32
    ldp q8, q9, [x0], #32
    tbl v10.16b, {v0.16b, v1.16b}, v6.16b
    tbl v11.16b, {v0.16b, v1.16b}, v7.16b
    tbl v12.16b, {v2.16b}, v8.16b
    tbl v13.16b, {v2.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v24.16b, v24.16b, v10.16b
    add v25.16b, v25.16b, v11.16b
    tbl v26.16b, {v4.16b, v5.16b}, v6.16b
    tbl v27.16b, {v4.16b, v5.16b}, v7.16b
    tbl v12.16b, {v3.16b}, v8.16b
    tbl v13.16b, {v3.16b}, v9.16b
    add v26.16b, v26.16b, v12.16b
    add v27.16b, v27.16b, v13.16b
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q6, q7, [x0], #32
    ldp q8, q9, [x0], #32
    tbl v10.16b, {v0.16b, v1.16b}, v6.16b
    tbl v11.16b, {v0.16b, v1.16b}, v7.16b
    tbl v12.16b, {v2.16b}, v8.16b
    tbl v13.16b, {v2.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v24.16b, v24.16b, v10.16b
    add v25.16b, v25.16b, v11.16b
    tbl v10.16b, {v4.16b, v5.16b}, v6.16b
    tbl v11.16b, {v4.16b, v5.16b}, v7.16b
    tbl v12.16b, {v3.16b}, v8.16b
    tbl v13.16b, {v3.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v26.16b, v26.16b, v10.16b
    add v27.16b, v27.16b, v11.16b
    saddw v16.8h, v16.8h, v24.8b
    saddw2 v17.8h, v17.8h, v24.16b
    saddw v18.8h, v18.8h, v25.8b
    saddw2 v19.8h, v19.8h, v25.16b
    uaddw v20.8h, v20.8h, v26.8b
    uaddw2 v21.8h, v21.8h, v26.16b
    uaddw v22.8h, v22.8h, v27.8b
    uaddw2 v23.8h, v23.8h, v27.16b
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q6, q7, [x0], #32
    ldp q8, q9, [x0], #32
    tbl v24.16b, {v0.16b, v1.16b}, v6.16b
    tbl v25.16b, {v0.16b, v1.16b}, v7.16b
    tbl v12.16b, {v2.16b}, v8.16b
    tbl v13.16b, {v2.16b}, v9.16b
    add v24.16b, v24.16b, v12.16b
    add v25.16b, v25.16b, v13.16b
    tbl v26.16b, {v4.16b, v5.16b}, v6.16b
    tbl v27.16b, {v4.16b, v5.16b}, v7.16b
    tbl v12.16b, {v3.16b}, v8.16b
    tbl v13.16b, {v3.16b}, v9.16b
    add v26.16b, v26.16b, v12.16b
    add v27.16b, v27.16b, v13.16b
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q6, q7, [x0], #32
    ldp q8, q9, [x0], #32
    tbl v10.16b, {v0.16b, v1.16b}, v6.16b
    tbl v11.16b, {v0.16b, v1.16b}, v7.16b
    tbl v12.16b, {v2.16b}, v8.16b
    tbl v13.16b, {v2.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v24.16b, v24.16b, v10.16b
    add v25.16b, v25.16b, v11.16b
    tbl v10.16b, {v4.16b, v5.16b}, v6.16b
    tbl v11.16b, {v4.16b, v5.16b}, v7.16b
    tbl v12.16b, {v3.16b}, v8.16b
    tbl v13.16b, {v3.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v26.16b, v26.16b, v10.16b
    add v27.16b, v27.16b, v11.16b
    uaddw v20.8h, v20.8h, v26.8b
    uaddw2 v21.8h, v21.8h, v26.16b
    uaddw v22.8h, v22.8h, v27.8b
    uaddw2 v23.8h, v23.8h, v27.16b
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q6, q7, [x0], #32
    ldp q8, q9, [x0], #32
    tbl v10.16b, {v0.16b, v1.16b}, v6.16b
    tbl v11.16b, {v0.16b, v1.16b}, v7.16b
    tbl v12.16b, {v2.16b}, v8.16b
    tbl v13.16b, {v2.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v24.16b, v24.16b, v10.16b
    add v25.16b, v25.16b, v11.16b
    tbl v26.16b, {v4.16b, v5.16b}, v6.16b
    tbl v27.16b, {v4.16b, v5.16b}, v7.16b
    tbl v12.16b, {v3.16b}, v8.16b
    tbl v13.16b, {v3.16b}, v9.16b
    add v26.16b, v26.16b, v12.16b
    add v27.16b, v27.16b, v13.16b
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q6, q7, [x0], #32
    ldp q8, q9, [x0], #32
    tbl v10.16b, {v0.16b, v1.16b}, v6.16b
    tbl v11.16b, {v0.16b, v1.16b}, v7.16b
    tbl v12.16b, {v2.16b}, v8.16b
    tbl v13.16b, {v2.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v24.16b, v24.16b, v10.16b
    add v25.16b, v25.16b, v11.16b
    tbl v10.16b, {v4.16b, v5.16b}, v6.16b
    tbl v11.16b, {v4.16b, v5.16b}, v7.16b
    tbl v12.16b, {v3.16b}, v8.16b
    tbl v13.16b, {v3.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v26.16b, v26.16b, v10.16b
    add v27.16b, v27.16b, v11.16b
    saddw v16.8h, v16.8h, v24.8b
    saddw2 v17.8h, v17.8h, v24.16b
    saddw v18.8h, v18.8h, v25.8b
    saddw2 v19.8h, v19.8h, v25.16b
    uaddw v20.8h, v20.8h, v26.8b
    uaddw2 v21.8h, v21.8h, v26.16b
    uaddw v22.8h, v22.8h, v27.8b
    uaddw2 v23.8h, v23.8h, v27.16b
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q6, q7, [x0], #32
    ldp q8, q9, [x0], #32
    tbl v24.16b, {v0.16b, v1.16b}, v6.16b
    tbl v25.16b, {v0.16b, v1.16b}, v7.16b
    tbl v12.16b, {v2.16b}, v8.16b
    tbl v13.16b, {v2.16b}, v9.16b
    add v24.16b, v24.16b, v12.16b
    add v25.16b, v25.16b, v13.16b
    tbl v26.16b, {v4.16b, v5.16b}, v6.16b
    tbl v27.16b, {v4.16b, v5.16b}, v7.16b
    tbl v12.16b, {v3.16b}, v8.16b
    tbl v13.16b, {v3.16b}, v9.16b
    add v26.16b, v26.16b, v12.16b
    add v27.16b, v27.16b, v13.16b
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q6, q7, [x0], #32
    ldp q8, q9, [x0], #32
    tbl v10.16b, {v0.16b, v1.16b}, v6.16b
    tbl v11.16b, {v0.16b, v1.16b}, v7.16b
    tbl v12.16b, {v2.16b}, v8.16b
    tbl v13.16b, {v2.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v24.16b, v24.16b, v10.16b
    add v25.16b, v25.16b, v11.16b
    tbl v10.16b, {v4.16b, v5.16b}, v6.16b
    tbl v11.16b, {v4.16b, v5.16b}, v7.16b
    tbl v12.16b, {v3.16b}, v8.16b
    tbl v13.16b, {v3.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v26.16b, v26.16b, v10.16b
    add v27.16b, v27.16b, v11.16b
    uaddw v20.8h, v20.8h, v26.8b
    uaddw2 v21.8h, v21.8h, v26.16b
    uaddw v22.8h, v22.8h, v27.8b
    uaddw2 v23.8h, v23.8h, v27.16b
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q6, q7, [x0], #32
    ldp q8, q9, [x0], #32
    tbl v10.16b, {v0.16b, v1.16b}, v6.16b
    tbl v11.16b, {v0.16b, v1.16b}, v7.16b
    tbl v12.16b, {v2.16b}, v8.16b
    tbl v13.16b, {v2.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v24.16b, v24.16b, v10.16b
    add v25.16b, v25.16b, v11.16b
    tbl v26.16b, {v4.16b, v5.16b}, v6.16b
    tbl v27.16b, {v4.16b, v5.16b}, v7.16b
    tbl v12.16b, {v3.16b}, v8.16b
    tbl v13.16b, {v3.16b}, v9.16b
    add v26.16b, v26.16b, v12.16b
    add v27.16b, v27.16b, v13.16b
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q6, q7, [x0], #32
    ldp q8, q9, [x0], #32
    tbl v10.16b, {v0.16b, v1.16b}, v6.16b
    tbl v11.16b, {v0.16b, v1.16b}, v7.16b
    tbl v12.16b, {v2.16b}, v8.16b
    tbl v13.16b, {v2.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v24.16b, v24.16b, v10.16b
    add v25.16b, v25.16b, v11.16b
    tbl v10.16b, {v4.16b, v5.16b}, v6.16b
    tbl v11.16b, {v4.16b, v5.16b}, v7.16b
    tbl v12.16b, {v3.16b}, v8.16b
    tbl v13.16b, {v3.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v26.16b, v26.16b, v10.16b
    add v27.16b, v27.16b, v11.16b
    saddw v16.8h, v16.8h, v24.8b
    saddw2 v17.8h, v17.8h, v24.16b
    saddw v18.8h, v18.8h, v25.8b
    saddw2 v19.8h, v19.8h, v25.16b
    uaddw v20.8h, v20.8h, v26.8b
    uaddw2 v21.8h, v21.8h, v26.16b
    uaddw v22.8h, v22.8h, v27.8b
    uaddw2 v23.8h, v23.8h, v27.16b
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q6, q7, [x0], #32
    ldp q8, q9, [x0], #32
    tbl v24.16b, {v0.16b, v1.16b}, v6.16b
    tbl v25.16b, {v0.16b, v1.16b}, v7.16b
    tbl v12.16b, {v2.16b}, v8.16b
    tbl v13.16b, {v2.16b}, v9.16b
    add v24.16b, v24.16b, v12.16b
    add v25.16b, v25.16b, v13.16b
    tbl v26.16b, {v4.16b, v5.16b}, v6.16b
    tbl v27.16b, {v4.16b, v5.16b}, v7.16b
    tbl v12.16b, {v3.16b}, v8.16b
    tbl v13.16b, {v3.16b}, v9.16b
    add v26.16b, v26.16b, v12.16b
    add v27.16b, v27.16b, v13.16b
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q6, q7, [x0], #32
    ldp q8, q9, [x0], #32
    tbl v10.16b, {v0.16b, v1.16b}, v6.16b
    tbl v11.16b, {v0.16b, v1.16b}, v7.16b
    tbl v12.16b, {v2.16b}, v8.16b
    tbl v13.16b, {v2.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v24.16b, v24.16b, v10.16b
    add v25.16b, v25.16b, v11.16b
    tbl v10.16b, {v4.16b, v5.16b}, v6.16b
    tbl v11.16b, {v4.16b, v5.16b}, v7.16b
    tbl v12.16b, {v3.16b}, v8.16b
    tbl v13.16b, {v3.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v26.16b, v26.16b, v10.16b
    add v27.16b, v27.16b, v11.16b
    saddw v16.8h, v16.8h, v24.8b
    saddw2 v17.8h, v17.8h, v24.16b
    saddw v18.8h, v18.8h, v25.8b
    saddw2 v19.8h, v19.8h, v25.16b
    uaddw v20.8h, v20.8h, v26.8b
    uaddw2 v21.8h, v21.8h, v26.16b
    uaddw v22.8h, v22.8h, v27.8b
    uaddw2 v23.8h, v23.8h, v27.16b
    mov w9, #0x5400
    dup v14.8h, w9
    scvtf v16.8h, v16.8h
    ucvtf v20.8h, v20.8h
    scvtf v17.8h, v17.8h
    ucvtf v21.8h, v21.8h
    scvtf v18.8h, v18.8h
    ucvtf v22.8h, v22.8h
    scvtf v19.8h, v19.8h
    ucvtf v23.8h, v23.8h
    fmla v20.8h, v16.8h, v14.8h
    fmla v21.8h, v17.8h, v14.8h
    fmla v22.8h, v18.8h, v14.8h
    fmla v23.8h, v19.8h, v14.8h
    ldp q0, q1, [x2]
    ldp q2, q3, [x2, #32]
    fmul v28.8h, v20.8h, v0.8h
    fmul v29.8h, v21.8h, v1.8h
    fmul v30.8h, v22.8h, v2.8h
    fmul v31.8h, v23.8h, v3.8h
    movi v16.2d, #0
    movi v17.2d, #0
    movi v18.2d, #0
    movi v19.2d, #0
    movi v20.2d, #0
    movi v21.2d, #0
    movi v22.2d, #0
    movi v23.2d, #0
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q6, q7, [x0], #32
    ldp q8, q9, [x0], #32
    tbl v24.16b, {v0.16b, v1.16b}, v6.16b
    tbl v25.16b, {v0.16b, v1.16b}, v7.16b
    tbl v12.16b, {v2.16b}, v8.16b
    tbl v13.16b, {v2.16b}, v9.16b
    add v24.16b, v24.16b, v12.16b
    add v25.16b, v25.16b, v13.16b
    tbl v26.16b, {v4.16b, v5.16b}, v6.16b
    tbl v27.16b, {v4.16b, v5.16b}, v7.16b
    tbl v12.16b, {v3.16b}, v8.16b
    tbl v13.16b, {v3.16b}, v9.16b
    add v26.16b, v26.16b, v12.16b
    add v27.16b, v27.16b, v13.16b
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q6, q7, [x0], #32
    ldp q8, q9, [x0], #32
    tbl v10.16b, {v0.16b, v1.16b}, v6.16b
    tbl v11.16b, {v0.16b, v1.16b}, v7.16b
    tbl v12.16b, {v2.16b}, v8.16b
    tbl v13.16b, {v2.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v24.16b, v24.16b, v10.16b
    add v25.16b, v25.16b, v11.16b
    tbl v10.16b, {v4.16b, v5.16b}, v6.16b
    tbl v11.16b, {v4.16b, v5.16b}, v7.16b
    tbl v12.16b, {v3.16b}, v8.16b
    tbl v13.16b, {v3.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v26.16b, v26.16b, v10.16b
    add v27.16b, v27.16b, v11.16b
    uaddw v20.8h, v20.8h, v26.8b
    uaddw2 v21.8h, v21.8h, v26.16b
    uaddw v22.8h, v22.8h, v27.8b
    uaddw2 v23.8h, v23.8h, v27.16b
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q6, q7, [x0], #32
    ldp q8, q9, [x0], #32
    tbl v10.16b, {v0.16b, v1.16b}, v6.16b
    tbl v11.16b, {v0.16b, v1.16b}, v7.16b
    tbl v12.16b, {v2.16b}, v8.16b
    tbl v13.16b, {v2.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v24.16b, v24.16b, v10.16b
    add v25.16b, v25.16b, v11.16b
    tbl v26.16b, {v4.16b, v5.16b}, v6.16b
    tbl v27.16b, {v4.16b, v5.16b}, v7.16b
    tbl v12.16b, {v3.16b}, v8.16b
    tbl v13.16b, {v3.16b}, v9.16b
    add v26.16b, v26.16b, v12.16b
    add v27.16b, v27.16b, v13.16b
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q6, q7, [x0], #32
    ldp q8, q9, [x0], #32
    tbl v10.16b, {v0.16b, v1.16b}, v6.16b
    tbl v11.16b, {v0.16b, v1.16b}, v7.16b
    tbl v12.16b, {v2.16b}, v8.16b
    tbl v13.16b, {v2.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v24.16b, v24.16b, v10.16b
    add v25.16b, v25.16b, v11.16b
    tbl v10.16b, {v4.16b, v5.16b}, v6.16b
    tbl v11.16b, {v4.16b, v5.16b}, v7.16b
    tbl v12.16b, {v3.16b}, v8.16b
    tbl v13.16b, {v3.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v26.16b, v26.16b, v10.16b
    add v27.16b, v27.16b, v11.16b
    saddw v16.8h, v16.8h, v24.8b
    saddw2 v17.8h, v17.8h, v24.16b
    saddw v18.8h, v18.8h, v25.8b
    saddw2 v19.8h, v19.8h, v25.16b
    uaddw v20.8h, v20.8h, v26.8b
    uaddw2 v21.8h, v21.8h, v26.16b
    uaddw v22.8h, v22.8h, v27.8b
    uaddw2 v23.8h, v23.8h, v27.16b
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q6, q7, [x0], #32
    ldp q8, q9, [x0], #32
    tbl v24.16b, {v0.16b, v1.16b}, v6.16b
    tbl v25.16b, {v0.16b, v1.16b}, v7.16b
    tbl v12.16b, {v2.16b}, v8.16b
    tbl v13.16b, {v2.16b}, v9.16b
    add v24.16b, v24.16b, v12.16b
    add v25.16b, v25.16b, v13.16b
    tbl v26.16b, {v4.16b, v5.16b}, v6.16b
    tbl v27.16b, {v4.16b, v5.16b}, v7.16b
    tbl v12.16b, {v3.16b}, v8.16b
    tbl v13.16b, {v3.16b}, v9.16b
    add v26.16b, v26.16b, v12.16b
    add v27.16b, v27.16b, v13.16b
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q6, q7, [x0], #32
    ldp q8, q9, [x0], #32
    tbl v10.16b, {v0.16b, v1.16b}, v6.16b
    tbl v11.16b, {v0.16b, v1.16b}, v7.16b
    tbl v12.16b, {v2.16b}, v8.16b
    tbl v13.16b, {v2.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v24.16b, v24.16b, v10.16b
    add v25.16b, v25.16b, v11.16b
    tbl v10.16b, {v4.16b, v5.16b}, v6.16b
    tbl v11.16b, {v4.16b, v5.16b}, v7.16b
    tbl v12.16b, {v3.16b}, v8.16b
    tbl v13.16b, {v3.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v26.16b, v26.16b, v10.16b
    add v27.16b, v27.16b, v11.16b
    uaddw v20.8h, v20.8h, v26.8b
    uaddw2 v21.8h, v21.8h, v26.16b
    uaddw v22.8h, v22.8h, v27.8b
    uaddw2 v23.8h, v23.8h, v27.16b
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q6, q7, [x0], #32
    ldp q8, q9, [x0], #32
    tbl v10.16b, {v0.16b, v1.16b}, v6.16b
    tbl v11.16b, {v0.16b, v1.16b}, v7.16b
    tbl v12.16b, {v2.16b}, v8.16b
    tbl v13.16b, {v2.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v24.16b, v24.16b, v10.16b
    add v25.16b, v25.16b, v11.16b
    tbl v26.16b, {v4.16b, v5.16b}, v6.16b
    tbl v27.16b, {v4.16b, v5.16b}, v7.16b
    tbl v12.16b, {v3.16b}, v8.16b
    tbl v13.16b, {v3.16b}, v9.16b
    add v26.16b, v26.16b, v12.16b
    add v27.16b, v27.16b, v13.16b
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q6, q7, [x0], #32
    ldp q8, q9, [x0], #32
    tbl v10.16b, {v0.16b, v1.16b}, v6.16b
    tbl v11.16b, {v0.16b, v1.16b}, v7.16b
    tbl v12.16b, {v2.16b}, v8.16b
    tbl v13.16b, {v2.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v24.16b, v24.16b, v10.16b
    add v25.16b, v25.16b, v11.16b
    tbl v10.16b, {v4.16b, v5.16b}, v6.16b
    tbl v11.16b, {v4.16b, v5.16b}, v7.16b
    tbl v12.16b, {v3.16b}, v8.16b
    tbl v13.16b, {v3.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v26.16b, v26.16b, v10.16b
    add v27.16b, v27.16b, v11.16b
    saddw v16.8h, v16.8h, v24.8b
    saddw2 v17.8h, v17.8h, v24.16b
    saddw v18.8h, v18.8h, v25.8b
    saddw2 v19.8h, v19.8h, v25.16b
    uaddw v20.8h, v20.8h, v26.8b
    uaddw2 v21.8h, v21.8h, v26.16b
    uaddw v22.8h, v22.8h, v27.8b
    uaddw2 v23.8h, v23.8h, v27.16b
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q6, q7, [x0], #32
    ldp q8, q9, [x0], #32
    tbl v24.16b, {v0.16b, v1.16b}, v6.16b
    tbl v25.16b, {v0.16b, v1.16b}, v7.16b
    tbl v12.16b, {v2.16b}, v8.16b
    tbl v13.16b, {v2.16b}, v9.16b
    add v24.16b, v24.16b, v12.16b
    add v25.16b, v25.16b, v13.16b
    tbl v26.16b, {v4.16b, v5.16b}, v6.16b
    tbl v27.16b, {v4.16b, v5.16b}, v7.16b
    tbl v12.16b, {v3.16b}, v8.16b
    tbl v13.16b, {v3.16b}, v9.16b
    add v26.16b, v26.16b, v12.16b
    add v27.16b, v27.16b, v13.16b
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q6, q7, [x0], #32
    ldp q8, q9, [x0], #32
    tbl v10.16b, {v0.16b, v1.16b}, v6.16b
    tbl v11.16b, {v0.16b, v1.16b}, v7.16b
    tbl v12.16b, {v2.16b}, v8.16b
    tbl v13.16b, {v2.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v24.16b, v24.16b, v10.16b
    add v25.16b, v25.16b, v11.16b
    tbl v10.16b, {v4.16b, v5.16b}, v6.16b
    tbl v11.16b, {v4.16b, v5.16b}, v7.16b
    tbl v12.16b, {v3.16b}, v8.16b
    tbl v13.16b, {v3.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v26.16b, v26.16b, v10.16b
    add v27.16b, v27.16b, v11.16b
    uaddw v20.8h, v20.8h, v26.8b
    uaddw2 v21.8h, v21.8h, v26.16b
    uaddw v22.8h, v22.8h, v27.8b
    uaddw2 v23.8h, v23.8h, v27.16b
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q6, q7, [x0], #32
    ldp q8, q9, [x0], #32
    tbl v10.16b, {v0.16b, v1.16b}, v6.16b
    tbl v11.16b, {v0.16b, v1.16b}, v7.16b
    tbl v12.16b, {v2.16b}, v8.16b
    tbl v13.16b, {v2.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v24.16b, v24.16b, v10.16b
    add v25.16b, v25.16b, v11.16b
    tbl v26.16b, {v4.16b, v5.16b}, v6.16b
    tbl v27.16b, {v4.16b, v5.16b}, v7.16b
    tbl v12.16b, {v3.16b}, v8.16b
    tbl v13.16b, {v3.16b}, v9.16b
    add v26.16b, v26.16b, v12.16b
    add v27.16b, v27.16b, v13.16b
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q6, q7, [x0], #32
    ldp q8, q9, [x0], #32
    tbl v10.16b, {v0.16b, v1.16b}, v6.16b
    tbl v11.16b, {v0.16b, v1.16b}, v7.16b
    tbl v12.16b, {v2.16b}, v8.16b
    tbl v13.16b, {v2.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v24.16b, v24.16b, v10.16b
    add v25.16b, v25.16b, v11.16b
    tbl v10.16b, {v4.16b, v5.16b}, v6.16b
    tbl v11.16b, {v4.16b, v5.16b}, v7.16b
    tbl v12.16b, {v3.16b}, v8.16b
    tbl v13.16b, {v3.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v26.16b, v26.16b, v10.16b
    add v27.16b, v27.16b, v11.16b
    saddw v16.8h, v16.8h, v24.8b
    saddw2 v17.8h, v17.8h, v24.16b
    saddw v18.8h, v18.8h, v25.8b
    saddw2 v19.8h, v19.8h, v25.16b
    uaddw v20.8h, v20.8h, v26.8b
    uaddw2 v21.8h, v21.8h, v26.16b
    uaddw v22.8h, v22.8h, v27.8b
    uaddw2 v23.8h, v23.8h, v27.16b
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q6, q7, [x0], #32
    ldp q8, q9, [x0], #32
    tbl v24.16b, {v0.16b, v1.16b}, v6.16b
    tbl v25.16b, {v0.16b, v1.16b}, v7.16b
    tbl v12.16b, {v2.16b}, v8.16b
    tbl v13.16b, {v2.16b}, v9.16b
    add v24.16b, v24.16b, v12.16b
    add v25.16b, v25.16b, v13.16b
    tbl v26.16b, {v4.16b, v5.16b}, v6.16b
    tbl v27.16b, {v4.16b, v5.16b}, v7.16b
    tbl v12.16b, {v3.16b}, v8.16b
    tbl v13.16b, {v3.16b}, v9.16b
    add v26.16b, v26.16b, v12.16b
    add v27.16b, v27.16b, v13.16b
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q6, q7, [x0], #32
    ldp q8, q9, [x0], #32
    tbl v10.16b, {v0.16b, v1.16b}, v6.16b
    tbl v11.16b, {v0.16b, v1.16b}, v7.16b
    tbl v12.16b, {v2.16b}, v8.16b
    tbl v13.16b, {v2.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v24.16b, v24.16b, v10.16b
    add v25.16b, v25.16b, v11.16b
    tbl v10.16b, {v4.16b, v5.16b}, v6.16b
    tbl v11.16b, {v4.16b, v5.16b}, v7.16b
    tbl v12.16b, {v3.16b}, v8.16b
    tbl v13.16b, {v3.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v26.16b, v26.16b, v10.16b
    add v27.16b, v27.16b, v11.16b
    uaddw v20.8h, v20.8h, v26.8b
    uaddw2 v21.8h, v21.8h, v26.16b
    uaddw v22.8h, v22.8h, v27.8b
    uaddw2 v23.8h, v23.8h, v27.16b
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q6, q7, [x0], #32
    ldp q8, q9, [x0], #32
    tbl v10.16b, {v0.16b, v1.16b}, v6.16b
    tbl v11.16b, {v0.16b, v1.16b}, v7.16b
    tbl v12.16b, {v2.16b}, v8.16b
    tbl v13.16b, {v2.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v24.16b, v24.16b, v10.16b
    add v25.16b, v25.16b, v11.16b
    tbl v26.16b, {v4.16b, v5.16b}, v6.16b
    tbl v27.16b, {v4.16b, v5.16b}, v7.16b
    tbl v12.16b, {v3.16b}, v8.16b
    tbl v13.16b, {v3.16b}, v9.16b
    add v26.16b, v26.16b, v12.16b
    add v27.16b, v27.16b, v13.16b
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q6, q7, [x0], #32
    ldp q8, q9, [x0], #32
    tbl v10.16b, {v0.16b, v1.16b}, v6.16b
    tbl v11.16b, {v0.16b, v1.16b}, v7.16b
    tbl v12.16b, {v2.16b}, v8.16b
    tbl v13.16b, {v2.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v24.16b, v24.16b, v10.16b
    add v25.16b, v25.16b, v11.16b
    tbl v10.16b, {v4.16b, v5.16b}, v6.16b
    tbl v11.16b, {v4.16b, v5.16b}, v7.16b
    tbl v12.16b, {v3.16b}, v8.16b
    tbl v13.16b, {v3.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v26.16b, v26.16b, v10.16b
    add v27.16b, v27.16b, v11.16b
    saddw v16.8h, v16.8h, v24.8b
    saddw2 v17.8h, v17.8h, v24.16b
    saddw v18.8h, v18.8h, v25.8b
    saddw2 v19.8h, v19.8h, v25.16b
    uaddw v20.8h, v20.8h, v26.8b
    uaddw2 v21.8h, v21.8h, v26.16b
    uaddw v22.8h, v22.8h, v27.8b
    uaddw2 v23.8h, v23.8h, v27.16b
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q6, q7, [x0], #32
    ldp q8, q9, [x0], #32
    tbl v24.16b, {v0.16b, v1.16b}, v6.16b
    tbl v25.16b, {v0.16b, v1.16b}, v7.16b
    tbl v12.16b, {v2.16b}, v8.16b
    tbl v13.16b, {v2.16b}, v9.16b
    add v24.16b, v24.16b, v12.16b
    add v25.16b, v25.16b, v13.16b
    tbl v26.16b, {v4.16b, v5.16b}, v6.16b
    tbl v27.16b, {v4.16b, v5.16b}, v7.16b
    tbl v12.16b, {v3.16b}, v8.16b
    tbl v13.16b, {v3.16b}, v9.16b
    add v26.16b, v26.16b, v12.16b
    add v27.16b, v27.16b, v13.16b
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q6, q7, [x0], #32
    ldp q8, q9, [x0], #32
    tbl v10.16b, {v0.16b, v1.16b}, v6.16b
    tbl v11.16b, {v0.16b, v1.16b}, v7.16b
    tbl v12.16b, {v2.16b}, v8.16b
    tbl v13.16b, {v2.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v24.16b, v24.16b, v10.16b
    add v25.16b, v25.16b, v11.16b
    tbl v10.16b, {v4.16b, v5.16b}, v6.16b
    tbl v11.16b, {v4.16b, v5.16b}, v7.16b
    tbl v12.16b, {v3.16b}, v8.16b
    tbl v13.16b, {v3.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v26.16b, v26.16b, v10.16b
    add v27.16b, v27.16b, v11.16b
    uaddw v20.8h, v20.8h, v26.8b
    uaddw2 v21.8h, v21.8h, v26.16b
    uaddw v22.8h, v22.8h, v27.8b
    uaddw2 v23.8h, v23.8h, v27.16b
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q6, q7, [x0], #32
    ldp q8, q9, [x0], #32
    tbl v10.16b, {v0.16b, v1.16b}, v6.16b
    tbl v11.16b, {v0.16b, v1.16b}, v7.16b
    tbl v12.16b, {v2.16b}, v8.16b
    tbl v13.16b, {v2.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v24.16b, v24.16b, v10.16b
    add v25.16b, v25.16b, v11.16b
    tbl v26.16b, {v4.16b, v5.16b}, v6.16b
    tbl v27.16b, {v4.16b, v5.16b}, v7.16b
    tbl v12.16b, {v3.16b}, v8.16b
    tbl v13.16b, {v3.16b}, v9.16b
    add v26.16b, v26.16b, v12.16b
    add v27.16b, v27.16b, v13.16b
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q6, q7, [x0], #32
    ldp q8, q9, [x0], #32
    tbl v10.16b, {v0.16b, v1.16b}, v6.16b
    tbl v11.16b, {v0.16b, v1.16b}, v7.16b
    tbl v12.16b, {v2.16b}, v8.16b
    tbl v13.16b, {v2.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v24.16b, v24.16b, v10.16b
    add v25.16b, v25.16b, v11.16b
    tbl v10.16b, {v4.16b, v5.16b}, v6.16b
    tbl v11.16b, {v4.16b, v5.16b}, v7.16b
    tbl v12.16b, {v3.16b}, v8.16b
    tbl v13.16b, {v3.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v26.16b, v26.16b, v10.16b
    add v27.16b, v27.16b, v11.16b
    saddw v16.8h, v16.8h, v24.8b
    saddw2 v17.8h, v17.8h, v24.16b
    saddw v18.8h, v18.8h, v25.8b
    saddw2 v19.8h, v19.8h, v25.16b
    uaddw v20.8h, v20.8h, v26.8b
    uaddw2 v21.8h, v21.8h, v26.16b
    uaddw v22.8h, v22.8h, v27.8b
    uaddw2 v23.8h, v23.8h, v27.16b
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q6, q7, [x0], #32
    ldp q8, q9, [x0], #32
    tbl v24.16b, {v0.16b, v1.16b}, v6.16b
    tbl v25.16b, {v0.16b, v1.16b}, v7.16b
    tbl v12.16b, {v2.16b}, v8.16b
    tbl v13.16b, {v2.16b}, v9.16b
    add v24.16b, v24.16b, v12.16b
    add v25.16b, v25.16b, v13.16b
    tbl v26.16b, {v4.16b, v5.16b}, v6.16b
    tbl v27.16b, {v4.16b, v5.16b}, v7.16b
    tbl v12.16b, {v3.16b}, v8.16b
    tbl v13.16b, {v3.16b}, v9.16b
    add v26.16b, v26.16b, v12.16b
    add v27.16b, v27.16b, v13.16b
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q6, q7, [x0], #32
    ldp q8, q9, [x0], #32
    tbl v10.16b, {v0.16b, v1.16b}, v6.16b
    tbl v11.16b, {v0.16b, v1.16b}, v7.16b
    tbl v12.16b, {v2.16b}, v8.16b
    tbl v13.16b, {v2.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v24.16b, v24.16b, v10.16b
    add v25.16b, v25.16b, v11.16b
    tbl v10.16b, {v4.16b, v5.16b}, v6.16b
    tbl v11.16b, {v4.16b, v5.16b}, v7.16b
    tbl v12.16b, {v3.16b}, v8.16b
    tbl v13.16b, {v3.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v26.16b, v26.16b, v10.16b
    add v27.16b, v27.16b, v11.16b
    uaddw v20.8h, v20.8h, v26.8b
    uaddw2 v21.8h, v21.8h, v26.16b
    uaddw v22.8h, v22.8h, v27.8b
    uaddw2 v23.8h, v23.8h, v27.16b
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q6, q7, [x0], #32
    ldp q8, q9, [x0], #32
    tbl v10.16b, {v0.16b, v1.16b}, v6.16b
    tbl v11.16b, {v0.16b, v1.16b}, v7.16b
    tbl v12.16b, {v2.16b}, v8.16b
    tbl v13.16b, {v2.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v24.16b, v24.16b, v10.16b
    add v25.16b, v25.16b, v11.16b
    tbl v26.16b, {v4.16b, v5.16b}, v6.16b
    tbl v27.16b, {v4.16b, v5.16b}, v7.16b
    tbl v12.16b, {v3.16b}, v8.16b
    tbl v13.16b, {v3.16b}, v9.16b
    add v26.16b, v26.16b, v12.16b
    add v27.16b, v27.16b, v13.16b
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q6, q7, [x0], #32
    ldp q8, q9, [x0], #32
    tbl v10.16b, {v0.16b, v1.16b}, v6.16b
    tbl v11.16b, {v0.16b, v1.16b}, v7.16b
    tbl v12.16b, {v2.16b}, v8.16b
    tbl v13.16b, {v2.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v24.16b, v24.16b, v10.16b
    add v25.16b, v25.16b, v11.16b
    tbl v10.16b, {v4.16b, v5.16b}, v6.16b
    tbl v11.16b, {v4.16b, v5.16b}, v7.16b
    tbl v12.16b, {v3.16b}, v8.16b
    tbl v13.16b, {v3.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v26.16b, v26.16b, v10.16b
    add v27.16b, v27.16b, v11.16b
    saddw v16.8h, v16.8h, v24.8b
    saddw2 v17.8h, v17.8h, v24.16b
    saddw v18.8h, v18.8h, v25.8b
    saddw2 v19.8h, v19.8h, v25.16b
    uaddw v20.8h, v20.8h, v26.8b
    uaddw2 v21.8h, v21.8h, v26.16b
    uaddw v22.8h, v22.8h, v27.8b
    uaddw2 v23.8h, v23.8h, v27.16b
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q6, q7, [x0], #32
    ldp q8, q9, [x0], #32
    tbl v24.16b, {v0.16b, v1.16b}, v6.16b
    tbl v25.16b, {v0.16b, v1.16b}, v7.16b
    tbl v12.16b, {v2.16b}, v8.16b
    tbl v13.16b, {v2.16b}, v9.16b
    add v24.16b, v24.16b, v12.16b
    add v25.16b, v25.16b, v13.16b
    tbl v26.16b, {v4.16b, v5.16b}, v6.16b
    tbl v27.16b, {v4.16b, v5.16b}, v7.16b
    tbl v12.16b, {v3.16b}, v8.16b
    tbl v13.16b, {v3.16b}, v9.16b
    add v26.16b, v26.16b, v12.16b
    add v27.16b, v27.16b, v13.16b
    ldp q0, q1, [x1], #32
    ldp q4, q5, [x1], #32
    ldp q2, q3, [x1], #32
    ldp q6, q7, [x0], #32
    ldp q8, q9, [x0], #32
    tbl v10.16b, {v0.16b, v1.16b}, v6.16b
    tbl v11.16b, {v0.16b, v1.16b}, v7.16b
    tbl v12.16b, {v2.16b}, v8.16b
    tbl v13.16b, {v2.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v24.16b, v24.16b, v10.16b
    add v25.16b, v25.16b, v11.16b
    tbl v10.16b, {v4.16b, v5.16b}, v6.16b
    tbl v11.16b, {v4.16b, v5.16b}, v7.16b
    tbl v12.16b, {v3.16b}, v8.16b
    tbl v13.16b, {v3.16b}, v9.16b
    add v10.16b, v10.16b, v12.16b
    add v11.16b, v11.16b, v13.16b
    add v26.16b, v26.16b, v10.16b
    add v27.16b, v27.16b, v11.16b
    saddw v16.8h, v16.8h, v24.8b
    saddw2 v17.8h, v17.8h, v24.16b
    saddw v18.8h, v18.8h, v25.8b
    saddw2 v19.8h, v19.8h, v25.16b
    uaddw v20.8h, v20.8h, v26.8b
    uaddw2 v21.8h, v21.8h, v26.16b
    uaddw v22.8h, v22.8h, v27.8b
    uaddw2 v23.8h, v23.8h, v27.16b
    mov w9, #0x5400
    dup v14.8h, w9
    scvtf v16.8h, v16.8h
    ucvtf v20.8h, v20.8h
    scvtf v17.8h, v17.8h
    ucvtf v21.8h, v21.8h
    scvtf v18.8h, v18.8h
    ucvtf v22.8h, v22.8h
    scvtf v19.8h, v19.8h
    ucvtf v23.8h, v23.8h
    fmla v20.8h, v16.8h, v14.8h
    fmla v21.8h, v17.8h, v14.8h
    fmla v22.8h, v18.8h, v14.8h
    fmla v23.8h, v19.8h, v14.8h
    ldp q0, q1, [x4]
    ldp q2, q3, [x4, #32]
    fmla v28.8h, v20.8h, v0.8h
    fmla v29.8h, v21.8h, v1.8h
    fmla v30.8h, v22.8h, v2.8h
    fmla v31.8h, v23.8h, v3.8h
    ldp q0, q1, [x3, #0]
    fcvtl v2.4s, v28.4h
    fcvtl2 v3.4s, v28.8h
    fmla v0.4s, v2.4s, v15.4s
    fmla v1.4s, v3.4s, v15.4s
    stp q0, q1, [x3, #0]
    ldp q0, q1, [x3, #32]
    fcvtl v2.4s, v29.4h
    fcvtl2 v3.4s, v29.8h
    fmla v0.4s, v2.4s, v15.4s
    fmla v1.4s, v3.4s, v15.4s
    stp q0, q1, [x3, #32]
    ldp q0, q1, [x3, #64]
    fcvtl v2.4s, v30.4h
    fcvtl2 v3.4s, v30.8h
    fmla v0.4s, v2.4s, v15.4s
    fmla v1.4s, v3.4s, v15.4s
    stp q0, q1, [x3, #64]
    ldp q0, q1, [x3, #96]
    fcvtl v2.4s, v31.4h
    fcvtl2 v3.4s, v31.8h
    fmla v0.4s, v2.4s, v15.4s
    fmla v1.4s, v3.4s, v15.4s
    stp q0, q1, [x3, #96]
    ldp d10, d11, [sp, #16]
    ldp d12, d13, [sp, #32]
    ldp d14, d15, [sp, #48]
    ldp d8, d9, [sp], #64
    ret

    .p2align 6
    .globl SYMBOL(trio_wide0)
SYMBOL(trio_wide0):
    stp x19, x20, [sp, #-96]!
    stp x21, x22, [sp, #16]
    stp x23, x24, [sp, #32]
    stp x25, x26, [sp, #48]
    stp x27, x28, [sp, #64]
    str x30, [sp, #80]
    sub sp, sp, #480
    stp x6, x7, [sp, #464]
    ld1 {v31.4s}, [x3]
    mov x9, #1952
    mov x7, x1
    add x8, x7, x9
    stp x7, x8, [sp, #256]
    add x7, x8, x9
    add x8, x7, x9
    stp x7, x8, [sp, #272]
    add x7, x8, x9
    add x8, x7, x9
    stp x7, x8, [sp, #288]
    add x7, x8, x9
    add x8, x7, x9
    stp x7, x8, [sp, #304]
    add x7, x8, x9
    add x8, x7, x9
    stp x7, x8, [sp, #320]
    add x7, x8, x9
    add x8, x7, x9
    stp x7, x8, [sp, #336]
    add x7, x8, x9
    add x8, x7, x9
    stp x7, x8, [sp, #352]
    add x7, x8, x9
    add x8, x7, x9
    stp x7, x8, [sp, #368]
    add x7, x8, x9
    add x8, x7, x9
    stp x7, x8, [sp, #384]
    add x7, x8, x9
    add x8, x7, x9
    stp x7, x8, [sp, #400]
    add x7, x8, x9
    add x8, x7, x9
    stp x7, x8, [sp, #416]
    add x7, x8, x9
    add x8, x7, x9
    stp x7, x8, [sp, #432]
    add x7, x8, x9
    add x8, x7, x9
    stp x7, x8, [sp, #448]
    add x7, x8, x9
1:
    ldr x6, [sp, #464]
    cbz x6, 4f
    add x6, x6, x0
    prfm pldl1keep, [x6, #0]
    prfm pldl1keep, [x6, #128]
    prfm pldl1keep, [x6, #256]
    prfm pldl1keep, [x6, #384]
    prfm pldl1keep, [x6, #512]
    prfm pldl1keep, [x6, #640]
    prfm pldl1keep, [x6, #768]
4:
    ldp x1, x11, [sp, #256]
    ldp x12, x13, [sp, #272]
    ldp x14, x15, [sp, #288]
    ldp x16, x17, [sp, #304]
    ldp x19, x20, [sp, #320]
    ldp x21, x22, [sp, #336]
    mov x3, #16
    mov x30, sp
2:
    ldr x6, [x0, #0]
    and x7, x6, #255
    ldr d0, [x1, x7, lsl #3]
    ubfx x8, x6, #8, #8
    ldr d1, [x11, x8, lsl #3]
    ubfx x9, x6, #16, #8
    ldr d2, [x12, x9, lsl #3]
    ubfx x10, x6, #24, #8
    ldr d3, [x13, x10, lsl #3]
    add v0.4h, v0.4h, v1.4h
    add v2.4h, v2.4h, v3.4h
    add v0.4h, v0.4h, v2.4h
    mov v16.8b, v0.8b
    ubfx x25, x6, #32, #8
    ldr d4, [x1, x25, lsl #3]
    ubfx x26, x6, #40, #8
    ldr d5, [x11, x26, lsl #3]
    ubfx x27, x6, #48, #8
    ldr d6, [x12, x27, lsl #3]
    lsr x28, x6, #56
    ldr d7, [x13, x28, lsl #3]
    add v4.4h, v4.4h, v5.4h
    add v6.4h, v6.4h, v7.4h
    add v4.4h, v4.4h, v6.4h
    mov v17.8b, v4.8b
    ldr x6, [x0, #128]
    and x7, x6, #255
    ldr d0, [x14, x7, lsl #3]
    ubfx x8, x6, #8, #8
    ldr d1, [x15, x8, lsl #3]
    ubfx x9, x6, #16, #8
    ldr d2, [x16, x9, lsl #3]
    ubfx x10, x6, #24, #8
    ldr d3, [x17, x10, lsl #3]
    add v0.4h, v0.4h, v1.4h
    add v2.4h, v2.4h, v3.4h
    add v0.4h, v0.4h, v2.4h
    add v16.4h, v16.4h, v0.4h
    ubfx x25, x6, #32, #8
    ldr d4, [x14, x25, lsl #3]
    ubfx x26, x6, #40, #8
    ldr d5, [x15, x26, lsl #3]
    ubfx x27, x6, #48, #8
    ldr d6, [x16, x27, lsl #3]
    lsr x28, x6, #56
    ldr d7, [x17, x28, lsl #3]
    add v4.4h, v4.4h, v5.4h
    add v6.4h, v6.4h, v7.4h
    add v4.4h, v4.4h, v6.4h
    add v17.4h, v17.4h, v4.4h
    ldr x6, [x0, #256]
    and x7, x6, #255
    ldr d0, [x19, x7, lsl #3]
    ubfx x8, x6, #8, #8
    ldr d1, [x20, x8, lsl #3]
    ubfx x9, x6, #16, #8
    ldr d2, [x21, x9, lsl #3]
    ubfx x10, x6, #24, #8
    ldr d3, [x22, x10, lsl #3]
    add v0.4h, v0.4h, v1.4h
    add v2.4h, v2.4h, v3.4h
    add v0.4h, v0.4h, v2.4h
    add v16.4h, v16.4h, v0.4h
    ubfx x25, x6, #32, #8
    ldr d4, [x19, x25, lsl #3]
    ubfx x26, x6, #40, #8
    ldr d5, [x20, x26, lsl #3]
    ubfx x27, x6, #48, #8
    ldr d6, [x21, x27, lsl #3]
    lsr x28, x6, #56
    ldr d7, [x22, x28, lsl #3]
    add v4.4h, v4.4h, v5.4h
    add v6.4h, v6.4h, v7.4h
    add v4.4h, v4.4h, v6.4h
    add v17.4h, v17.4h, v4.4h
    stp d16, d17, [x30], #16
    add x0, x0, #8
    subs x3, x3, #1
    b.ne 2b
    sub x0, x0, #128
    ldp x1, x11, [sp, #352]
    ldp x12, x13, [sp, #368]
    ldp x14, x15, [sp, #384]
    ldp x16, x17, [sp, #400]
    ldp x19, x20, [sp, #416]
    ldp x21, x22, [sp, #432]
    ldp x23, x24, [sp, #448]
    mov x3, #16
    mov x30, sp
3:
    ldr x6, [x0, #384]
    and x7, x6, #255
    ldr d0, [x1, x7, lsl #3]
    ubfx x8, x6, #8, #8
    ldr d1, [x11, x8, lsl #3]
    ubfx x9, x6, #16, #8
    ldr d2, [x12, x9, lsl #3]
    ubfx x10, x6, #24, #8
    ldr d3, [x13, x10, lsl #3]
    add v0.4h, v0.4h, v1.4h
    add v2.4h, v2.4h, v3.4h
    add v0.4h, v0.4h, v2.4h
    mov v16.8b, v0.8b
    ubfx x25, x6, #32, #8
    ldr d4, [x1, x25, lsl #3]
    ubfx x26, x6, #40, #8
    ldr d5, [x11, x26, lsl #3]
    ubfx x27, x6, #48, #8
    ldr d6, [x12, x27, lsl #3]
    lsr x28, x6, #56
    ldr d7, [x13, x28, lsl #3]
    add v4.4h, v4.4h, v5.4h
    add v6.4h, v6.4h, v7.4h
    add v4.4h, v4.4h, v6.4h
    mov v17.8b, v4.8b
    ldr x6, [x0, #512]
    and x7, x6, #255
    ldr d0, [x14, x7, lsl #3]
    ubfx x8, x6, #8, #8
    ldr d1, [x15, x8, lsl #3]
    ubfx x9, x6, #16, #8
    ldr d2, [x16, x9, lsl #3]
    ubfx x10, x6, #24, #8
    ldr d3, [x17, x10, lsl #3]
    add v0.4h, v0.4h, v1.4h
    add v2.4h, v2.4h, v3.4h
    add v0.4h, v0.4h, v2.4h
    add v16.4h, v16.4h, v0.4h
    ubfx x25, x6, #32, #8
    ldr d4, [x14, x25, lsl #3]
    ubfx x26, x6, #40, #8
    ldr d5, [x15, x26, lsl #3]
    ubfx x27, x6, #48, #8
    ldr d6, [x16, x27, lsl #3]
    lsr x28, x6, #56
    ldr d7, [x17, x28, lsl #3]
    add v4.4h, v4.4h, v5.4h
    add v6.4h, v6.4h, v7.4h
    add v4.4h, v4.4h, v6.4h
    add v17.4h, v17.4h, v4.4h
    ldr x6, [x0, #640]
    and x7, x6, #255
    ldr d0, [x19, x7, lsl #3]
    ubfx x8, x6, #8, #8
    ldr d1, [x20, x8, lsl #3]
    ubfx x9, x6, #16, #8
    ldr d2, [x21, x9, lsl #3]
    ubfx x10, x6, #24, #8
    ldr d3, [x22, x10, lsl #3]
    add v0.4h, v0.4h, v1.4h
    add v2.4h, v2.4h, v3.4h
    add v0.4h, v0.4h, v2.4h
    add v16.4h, v16.4h, v0.4h
    ubfx x25, x6, #32, #8
    ldr d4, [x19, x25, lsl #3]
    ubfx x26, x6, #40, #8
    ldr d5, [x20, x26, lsl #3]
    ubfx x27, x6, #48, #8
    ldr d6, [x21, x27, lsl #3]
    lsr x28, x6, #56
    ldr d7, [x22, x28, lsl #3]
    add v4.4h, v4.4h, v5.4h
    add v6.4h, v6.4h, v7.4h
    add v4.4h, v4.4h, v6.4h
    add v17.4h, v17.4h, v4.4h
    ldr x6, [x0, #768]
    and x7, x6, #255
    ldr d0, [x23, x7, lsl #3]
    ubfx x8, x6, #8, #8
    ldr d1, [x24, x8, lsl #3]
    add v0.4h, v0.4h, v1.4h
    add v16.4h, v16.4h, v0.4h
    ubfx x9, x6, #32, #8
    ldr d4, [x23, x9, lsl #3]
    ubfx x10, x6, #40, #8
    ldr d5, [x24, x10, lsl #3]
    add v4.4h, v4.4h, v5.4h
    add v17.4h, v17.4h, v4.4h
    ldp d18, d19, [x30], #16
    ldr s20, [x2], #4
    saddl v16.4s, v16.4h, v18.4h
    saddl v17.4s, v17.4h, v19.4h
    fcvtl v20.4s, v20.4h
    scvtf v16.4s, v16.4s
    scvtf v17.4s, v17.4s
    fmul v21.4s, v31.4s, v20.s[0]
    fmul v22.4s, v31.4s, v20.s[1]
    ldp q23, q24, [x4]
    fmla v23.4s, v16.4s, v21.4s
    fmla v24.4s, v17.4s, v22.4s
    stp q23, q24, [x4], #32
    add x0, x0, #8
    subs x3, x3, #1
    b.ne 3b
    add x0, x0, #1536
    ldr x6, [sp, #472]
    add x2, x2, x6
    subs x5, x5, #1
    b.ne 1b
    add sp, sp, #480
    ldp x21, x22, [sp, #16]
    ldp x23, x24, [sp, #32]
    ldp x25, x26, [sp, #48]
    ldp x27, x28, [sp, #64]
    ldr x30, [sp, #80]
    ldp x19, x20, [sp], #96
    ret

    .p2align 6
    .globl SYMBOL(trio_wide1)
SYMBOL(trio_wide1):
    stp x19, x20, [sp, #-96]!
    stp x21, x22, [sp, #16]
    stp x23, x24, [sp, #32]
    stp x25, x26, [sp, #48]
    stp x27, x28, [sp, #64]
    str x30, [sp, #80]
    sub sp, sp, #480
    stp x6, x7, [sp, #464]
    ld1 {v31.4s}, [x3]
    mov x9, #1952
    mov x7, x1
    add x8, x7, x9
    stp x7, x8, [sp, #256]
    add x7, x8, x9
    add x8, x7, x9
    stp x7, x8, [sp, #272]
    add x7, x8, x9
    add x8, x7, x9
    stp x7, x8, [sp, #288]
    add x7, x8, x9
    add x8, x7, x9
    stp x7, x8, [sp, #304]
    add x7, x8, x9
    add x8, x7, x9
    stp x7, x8, [sp, #320]
    add x7, x8, x9
    add x8, x7, x9
    stp x7, x8, [sp, #336]
    add x7, x8, x9
    add x8, x7, x9
    stp x7, x8, [sp, #352]
    add x7, x8, x9
    add x8, x7, x9
    stp x7, x8, [sp, #368]
    add x7, x8, x9
    add x8, x7, x9
    stp x7, x8, [sp, #384]
    add x7, x8, x9
    add x8, x7, x9
    stp x7, x8, [sp, #400]
    add x7, x8, x9
    add x8, x7, x9
    stp x7, x8, [sp, #416]
    add x7, x8, x9
    add x8, x7, x9
    stp x7, x8, [sp, #432]
    add x7, x8, x9
    add x8, x7, x9
    stp x7, x8, [sp, #448]
    add x7, x8, x9
1:
    ldr x6, [sp, #464]
    cbz x6, 4f
    add x6, x6, x0
    prfm pldl1keep, [x6, #768]
    prfm pldl1keep, [x6, #896]
    prfm pldl1keep, [x6, #1024]
    prfm pldl1keep, [x6, #1152]
    prfm pldl1keep, [x6, #1280]
    prfm pldl1keep, [x6, #1408]
    prfm pldl1keep, [x6, #1536]
4:
    ldp x1, x11, [sp, #256]
    ldp x12, x13, [sp, #272]
    ldp x14, x15, [sp, #288]
    ldp x16, x17, [sp, #304]
    ldp x19, x20, [sp, #320]
    ldp x21, x22, [sp, #336]
    ldp x23, x24, [sp, #352]
    mov x3, #16
    mov x30, sp
2:
    ldr x6, [x0, #768]
    ubfx x7, x6, #16, #8
    ldr d0, [x1, x7, lsl #3]
    ubfx x8, x6, #24, #8
    ldr d1, [x11, x8, lsl #3]
    add v0.4h, v0.4h, v1.4h
    mov v16.8b, v0.8b
    ubfx x9, x6, #48, #8
    ldr d4, [x1, x9, lsl #3]
    lsr x10, x6, #56
    ldr d5, [x11, x10, lsl #3]
    add v4.4h, v4.4h, v5.4h
    mov v17.8b, v4.8b
    ldr x6, [x0, #896]
    and x7, x6, #255
    ldr d0, [x12, x7, lsl #3]
    ubfx x8, x6, #8, #8
    ldr d1, [x13, x8, lsl #3]
    ubfx x9, x6, #16, #8
    ldr d2, [x14, x9, lsl #3]
    ubfx x10, x6, #24, #8
    ldr d3, [x15, x10, lsl #3]
    add v0.4h, v0.4h, v1.4h
    add v2.4h, v2.4h, v3.4h
    add v0.4h, v0.4h, v2.4h
    add v16.4h, v16.4h, v0.4h
    ubfx x25, x6, #32, #8
    ldr d4, [x12, x25, lsl #3]
    ubfx x26, x6, #40, #8
    ldr d5, [x13, x26, lsl #3]
    ubfx x27, x6, #48, #8
    ldr d6, [x14, x27, lsl #3]
    lsr x28, x6, #56
    ldr d7, [x15, x28, lsl #3]
    add v4.4h, v4.4h, v5.4h
    add v6.4h, v6.4h, v7.4h
    add v4.4h, v4.4h, v6.4h
    add v17.4h, v17.4h, v4.4h
    ldr x6, [x0, #1024]
    and x7, x6, #255
    ldr d0, [x16, x7, lsl #3]
    ubfx x8, x6, #8, #8
    ldr d1, [x17, x8, lsl #3]
    ubfx x9, x6, #16, #8
    ldr d2, [x19, x9, lsl #3]
    ubfx x10, x6, #24, #8
    ldr d3, [x20, x10, lsl #3]
    add v0.4h, v0.4h, v1.4h
    add v2.4h, v2.4h, v3.4h
    add v0.4h, v0.4h, v2.4h
    add v16.4h, v16.4h, v0.4h
    ubfx x25, x6, #32, #8
    ldr d4, [x16, x25, lsl #3]
    ubfx x26, x6, #40, #8
    ldr d5, [x17, x26, lsl #3]
    ubfx x27, x6, #48, #8
    ldr d6, [x19, x27, lsl #3]
    lsr x28, x6, #56
    ldr d7, [x20, x28, lsl #3]
    add v4.4h, v4.4h, v5.4h
    add v6.4h, v6.4h, v7.4h
    add v4.4h, v4.4h, v6.4h
    add v17.4h, v17.4h, v4.4h
    ldr x6, [x0, #1152]
    and x7, x6, #255
    ldr d0, [x21, x7, lsl #3]
    ubfx x8, x6, #8, #8
    ldr d1, [x22, x8, lsl #3]
    ubfx x9, x6, #16, #8
    ldr d2, [x23, x9, lsl #3]
    ubfx x10, x6, #24, #8
    ldr d3, [x24, x10, lsl #3]
    add v0.4h, v0.4h, v1.4h
    add v2.4h, v2.4h, v3.4h
    add v0.4h, v0.4h, v2.4h
    add v16.4h, v16.4h, v0.4h
    ubfx x25, x6, #32, #8
    ldr d4, [x21, x25, lsl #3]
    ubfx x26, x6, #40, #8
    ldr d5, [x22, x26, lsl #3]
    ubfx x27, x6, #48, #8
    ldr d6, [x23, x27, lsl #3]
    lsr x28, x6, #56
    ldr d7, [x24, x28, lsl #3]
    add v4.4h, v4.4h, v5.4h
    add v6.4h, v6.4h, v7.4h
    add v4.4h, v4.4h, v6.4h
    add v17.4h, v17.4h, v4.4h
    stp d16, d17, [x30], #16
    add x0, x0, #8
    subs x3, x3, #1
    b.ne 2b
    sub x0, x0, #128
    ldp x1, x11, [sp, #368]
    ldp x12, x13, [sp, #384]
    ldp x14, x15, [sp, #400]
    ldp x16, x17, [sp, #416]
    ldp x19, x20, [sp, #432]
    ldp x21, x22, [sp, #448]
    mov x3, #16
    mov x30, sp
3:
    ldr x6, [x0, #1280]
    and x7, x6, #255
    ldr d0, [x1, x7, lsl #3]
    ubfx x8, x6, #8, #8
    ldr d1, [x11, x8, lsl #3]
    ubfx x9, x6, #16, #8
    ldr d2, [x12, x9, lsl #3]
    ubfx x10, x6, #24, #8
    ldr d3, [x13, x10, lsl #3]
    add v0.4h, v0.4h, v1.4h
    add v2.4h, v2.4h, v3.4h
    add v0.4h, v0.4h, v2.4h
    mov v16.8b, v0.8b
    ubfx x25, x6, #32, #8
    ldr d4, [x1, x25, lsl #3]
    ubfx x26, x6, #40, #8
    ldr d5, [x11, x26, lsl #3]
    ubfx x27, x6, #48, #8
    ldr d6, [x12, x27, lsl #3]
    lsr x28, x6, #56
    ldr d7, [x13, x28, lsl #3]
    add v4.4h, v4.4h, v5.4h
    add v6.4h, v6.4h, v7.4h
    add v4.4h, v4.4h, v6.4h
    mov v17.8b, v4.8b
    ldr x6, [x0, #1408]
    and x7, x6, #255
    ldr d0, [x14, x7, lsl #3]
    ubfx x8, x6, #8, #8
    ldr d1, [x15, x8, lsl #3]
    ubfx x9, x6, #16, #8
    ldr d2, [x16, x9, lsl #3]
    ubfx x10, x6, #24, #8
    ldr d3, [x17, x10, lsl #3]
    add v0.4h, v0.4h, v1.4h
    add v2.4h, v2.4h, v3.4h
    add v0.4h, v0.4h, v2.4h
    add v16.4h, v16.4h, v0.4h
    ubfx x25, x6, #32, #8
    ldr d4, [x14, x25, lsl #3]
    ubfx x26, x6, #40, #8
    ldr d5, [x15, x26, lsl #3]
    ubfx x27, x6, #48, #8
    ldr d6, [x16, x27, lsl #3]
    lsr x28, x6, #56
    ldr d7, [x17, x28, lsl #3]
    add v4.4h, v4.4h, v5.4h
    add v6.4h, v6.4h, v7.4h
    add v4.4h, v4.4h, v6.4h
    add v17.4h, v17.4h, v4.4h
    ldr x6, [x0, #1536]
    and x7, x6, #255
    ldr d0, [x19, x7, lsl #3]
    ubfx x8, x6, #8, #8
    ldr d1, [x20, x8, lsl #3]
    ubfx x9, x6, #16, #8
    ldr d2, [x21, x9, lsl #3]
    ubfx x10, x6, #24, #8
    ldr d3, [x22, x10, lsl #3]
    add v0.4h, v0.4h, v1.4h
    add v2.4h, v2.4h, v3.4h
    add v0.4h, v0.4h, v2.4h
    add v16.4h, v16.4h, v0.4h
    ubfx x25, x6, #32, #8
    ldr d4, [x19, x25, lsl #3]
    ubfx x26, x6, #40, #8
    ldr d5, [x20, x26, lsl #3]
    ubfx x27, x6, #48, #8
    ldr d6, [x21, x27, lsl #3]
    lsr x28, x6, #56
    ldr d7, [x22, x28, lsl #3]
    add v4.4h, v4.4h, v5.4h
    add v6.4h, v6.4h, v7.4h
    add v4.4h, v4.4h, v6.4h
    add v17.4h, v17.4h, v4.4h
    ldp d18, d19, [x30], #16
    ldr s20, [x2], #4
    saddl v16.4s, v16.4h, v18.4h
    saddl v17.4s, v17.4h, v19.4h
    fcvtl v20.4s, v20.4h
    scvtf v16.4s, v16.4s
    scvtf v17.4s, v17.4s
    fmul v21.4s, v31.4s, v20.s[0]
    fmul v22.4s, v31.4s, v20.s[1]
    ldp q23, q24, [x4]
    fmla v23.4s, v16.4s, v21.4s
    fmla v24.4s, v17.4s, v22.4s
    stp q23, q24, [x4], #32
    add x0, x0, #8
    subs x3, x3, #1
    b.ne 3b
    add x0, x0, #1536
    ldr x6, [sp, #472]
    add x2, x2, x6
    subs x5, x5, #1
    b.ne 1b
    add sp, sp, #480
    ldp x21, x22, [sp, #16]
    ldp x23, x24, [sp, #32]
    ldp x25, x26, [sp, #48]
    ldp x27, x28, [sp, #64]
    ldr x30, [sp, #80]
    ldp x19, x20, [sp], #96
    ret
