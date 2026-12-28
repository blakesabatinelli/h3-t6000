#!/usr/bin/env python3
# writes share.S: products with weights of -1, 0 and 1 on the CPU, everything unrolled
#   trio_open(q, lh)                          52 bytes x 32 outputs (as five.py packs them) -> for every byte its first three digits and its last two
#   trio_row(lh, tables, scales, step, out, others)     256 inputs of one row for 32 outputs: looked up, added to out. others: the scales of the second 128 inputs
#   trio_wide0, trio_wide1(w, T, scales, steps, sums, blocks, ahead, skip)    the first or second 128 of 256 inputs, four rows at once: a whole byte is looked up, and
#                                             an entry of a table has the sums of all four rows. The 26 tables (244 entries of 8 bytes) stay in the first cache.
#                                             ahead: the weights so many bytes further on are asked for already; skip: bytes from the end of 32 scales to the next ones
import os

HI, LO = 4, 2                                                             # so many positions fit into 8 bits before they are added to 16
o = []
def f(name): o.append(f"\n    .p2align 6\n    .globl SYMBOL({name})\nSYMBOL({name}):")
def i(*lines): o.extend("    " + l for l in lines)
o.append("""// written by make_share.py
#ifdef __APPLE__
#define SYMBOL(x) _##x
#else
#define SYMBOL(x) x
#endif
    .text""")
f("trio_open")
i("movi v30.16b, #19", "movi v31.16b, #27")
for w in range(13):
    i("ld4 {v0.16b-v3.16b}, [x0], #64", "ld4 {v4.16b-v7.16b}, [x0], #64")
    for z in range(4):
        a, b = z, 4 + z
        i(f"umull v16.8h, v{a}.8b, v30.8b", f"umull2 v17.8h, v{a}.16b, v30.16b", f"umull v18.8h, v{b}.8b, v30.8b", f"umull2 v19.8h, v{b}.16b, v30.16b",
          "uzp2 v20.16b, v16.16b, v17.16b", "uzp2 v21.16b, v18.16b, v19.16b", "ushr v20.16b, v20.16b, #1", "ushr v21.16b, v21.16b, #1",
          f"mls v{a}.16b, v20.16b, v31.16b", f"mls v{b}.16b, v21.16b, v31.16b", f"stp q{a}, q{b}, [x1], #32", "stp q20, q21, [x1], #32")
i("ret")
f("trio_row")
# x0 lh, x1 tables, x2 scales, s0 -> step, x3 out, x4 scales of the second half
i("stp d8, d9, [sp, #-64]!", "stp d10, d11, [sp, #16]", "stp d12, d13, [sp, #32]", "stp d14, d15, [sp, #48]")
# v16-v19: high parts, 16 bits; v20-v23: low parts; v24, v25: high parts, 8 bits; v26, v27: low; v28, v29: what the first half came to (four registers: v28-v31)
i("dup v15.4s, v0.s[0]")
for half in range(2):
    for r in range(16, 24): i(f"movi v{r}.2d, #0")
    for p in range(26):
        i("ldp q0, q1, [x1], #32", "ldp q4, q5, [x1], #32", "ldp q2, q3, [x1], #32", "ldp q6, q7, [x0], #32", "ldp q8, q9, [x0], #32")
        h0, h1 = ("v24", "v25") if p % HI == 0 else ("v10", "v11")
        l0, l1 = ("v26", "v27") if p % LO == 0 else ("v10", "v11")
        i(f"tbl {h0}.16b, {{v0.16b, v1.16b}}, v6.16b", f"tbl {h1}.16b, {{v0.16b, v1.16b}}, v7.16b", "tbl v12.16b, {v2.16b}, v8.16b", "tbl v13.16b, {v2.16b}, v9.16b")
        if p % HI == 0: i("add v24.16b, v24.16b, v12.16b", "add v25.16b, v25.16b, v13.16b")
        else: i("add v10.16b, v10.16b, v12.16b", "add v11.16b, v11.16b, v13.16b", "add v24.16b, v24.16b, v10.16b", "add v25.16b, v25.16b, v11.16b")
        i(f"tbl {l0}.16b, {{v4.16b, v5.16b}}, v6.16b", f"tbl {l1}.16b, {{v4.16b, v5.16b}}, v7.16b", "tbl v12.16b, {v3.16b}, v8.16b", "tbl v13.16b, {v3.16b}, v9.16b")
        if p % LO == 0: i("add v26.16b, v26.16b, v12.16b", "add v27.16b, v27.16b, v13.16b")
        else: i("add v10.16b, v10.16b, v12.16b", "add v11.16b, v11.16b, v13.16b", "add v26.16b, v26.16b, v10.16b", "add v27.16b, v27.16b, v11.16b")
        if p % HI == HI - 1 or p == 25: i("saddw v16.8h, v16.8h, v24.8b", "saddw2 v17.8h, v17.8h, v24.16b", "saddw v18.8h, v18.8h, v25.8b", "saddw2 v19.8h, v19.8h, v25.16b")
        if p % LO == LO - 1 or p == 25: i("uaddw v20.8h, v20.8h, v26.8b", "uaddw2 v21.8h, v21.8h, v26.16b", "uaddw v22.8h, v22.8h, v27.8b", "uaddw2 v23.8h, v23.8h, v27.16b")
    # high * 64 + low, times the scales of this half
    i("mov w9, #0x5400", "dup v14.8h, w9")                                # 64 in half precision
    for k in range(4): i(f"scvtf v{16 + k}.8h, v{16 + k}.8h", f"ucvtf v{20 + k}.8h, v{20 + k}.8h")
    for k in range(4): i(f"fmla v{20 + k}.8h, v{16 + k}.8h, v14.8h")
    i(f"ldp q0, q1, [{('x2', 'x4')[half]}]", f"ldp q2, q3, [{('x2', 'x4')[half]}, #32]")
    for k in range(4): i(f"fmul v{28 + k}.8h, v{20 + k}.8h, v{k}.8h" if half == 0 else f"fmla v{28 + k}.8h, v{20 + k}.8h, v{k}.8h")
for k in range(4):
    i(f"ldp q0, q1, [x3, #{32 * k}]", f"fcvtl v2.4s, v{28 + k}.4h", f"fcvtl2 v3.4s, v{28 + k}.8h", "fmla v0.4s, v2.4s, v15.4s", "fmla v1.4s, v3.4s, v15.4s", f"stp q0, q1, [x3, #{32 * k}]")
i("ldp d10, d11, [sp, #16]", "ldp d12, d13, [sp, #32]", "ldp d14, d15, [sp, #48]", "ldp d8, d9, [sp], #64", "ret")

# ---------------------------------------------------------------------------------------------------------------- four rows at once
BASES = ["x1", "x11", "x12", "x13", "x14", "x15", "x16", "x17", "x19", "x20", "x21", "x22", "x23", "x24"]      # where the tables of a turn begin
PLACES = ["x7", "x8", "x9", "x10", "x25", "x26", "x27", "x28"]


def looks(positions):
    """two outputs next to each other, v16 and v17. positions: [(word, byte in it, table)]"""
    words = {}
    for w, b, p in positions: words.setdefault(w, []).append((b, p - positions[0][2]))
    for k, (w, some) in enumerate(words.items()):
        i(f"ldr x6, [x0, #{w * 128}]")
        for n in range(2):
            d = []
            for j, (b, p) in enumerate(some):
                x, at, v = PLACES[n * len(some) + j], 8 * b + 32 * n, 4 * n + j
                i(f"and {x}, x6, #255" if at == 0 else f"lsr {x}, x6, #56" if at == 56 else f"ubfx {x}, x6, #{at}, #8", f"ldr d{v}, [{BASES[p]}, {x}, lsl #3]")
                d.append(v)
            while len(d) > 1:                                            # as a tree: a chain would have to wait for itself
                i(*(f"add v{a}.4h, v{a}.4h, v{b}.4h" for a, b in zip(d[::2], d[1::2])))
                d = d[::2]
            i(f"add v{16 + n}.4h, v{16 + n}.4h, v{d[0]}.4h" if k else f"mov v{16 + n}.8b, v{d[0]}.8b")


for half in range(2):
    f(f"trio_wide{half}")
    # x0 w, x1 tables, x2 scales of this half, x3 steps of the rows, x4 sums [32 blocks][4], x5 blocks, x6 ahead, x7 skip. On the stack: 256 bytes for the sums of the first turn, the 26 tables, ahead, skip
    i("stp x19, x20, [sp, #-96]!", "stp x21, x22, [sp, #16]", "stp x23, x24, [sp, #32]", "stp x25, x26, [sp, #48]", "stp x27, x28, [sp, #64]", "str x30, [sp, #80]", "sub sp, sp, #480", "stp x6, x7, [sp, #464]")
    i("ld1 {v31.4s}, [x3]", "mov x9, #1952", "mov x7, x1")
    for p in range(0, 26, 2): i("add x8, x7, x9", f"stp x7, x8, [sp, #{256 + p * 8}]", "add x7, x8, x9")
    all_ = [((26 * half + p) // 4, (26 * half + p) % 4, p) for p in range(26)]
    o.append("1:")
    i("ldr x6, [sp, #464]", "cbz x6, 4f", "add x6, x6, x0", *(f"prfm pldl1keep, [x6, #{w * 128}]" for w in (range(6, 13) if half else range(7))))
    o.append("4:")
    for turn, some in enumerate((all_[:14 if half else 12], all_[14 if half else 12:])):
        for k in range(0, len(some), 2): i(f"ldp {BASES[k]}, {BASES[k + 1]}, [sp, #{256 + some[k][2] * 8}]")
        i("mov x3, #16", "mov x30, sp")
        o.append(f"{2 + turn}:")
        looks(some)
        if turn == 0: i("stp d16, d17, [x30], #16")
        else:
            i("ldp d18, d19, [x30], #16", "ldr s20, [x2], #4", "saddl v16.4s, v16.4h, v18.4h", "saddl v17.4s, v17.4h, v19.4h", "fcvtl v20.4s, v20.4h", "scvtf v16.4s, v16.4s", "scvtf v17.4s, v17.4s",
              "fmul v21.4s, v31.4s, v20.s[0]", "fmul v22.4s, v31.4s, v20.s[1]", "ldp q23, q24, [x4]", "fmla v23.4s, v16.4s, v21.4s", "fmla v24.4s, v17.4s, v22.4s", "stp q23, q24, [x4], #32")
        i("add x0, x0, #8", "subs x3, x3, #1", f"b.ne {2 + turn}b")
        i("sub x0, x0, #128" if turn == 0 else "add x0, x0, #1536")
    i("ldr x6, [sp, #472]", "add x2, x2, x6", "subs x5, x5, #1", "b.ne 1b", "add sp, sp, #480")
    i("ldp x21, x22, [sp, #16]", "ldp x23, x24, [sp, #32]", "ldp x25, x26, [sp, #48]", "ldp x27, x28, [sp, #64]", "ldr x30, [sp, #80]", "ldp x19, x20, [sp], #96", "ret")
o.append("")
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "share.S"), "w").write("\n".join(o))
