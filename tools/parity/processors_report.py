#!/usr/bin/env python3
"""Tables for the paper from the logs of run_processors.sh: one block of the real model on 1, 2 or 3 processors."""
import csv, glob, os, random, re, sys

OUT = sys.argv[1]
SETS = ["gpu", "gpu+amx", "gpu+ane", "all"]
NAME = {"gpu": "GPU alone", "gpu+amx": "GPU + AMX", "gpu+ane": "GPU + ANE", "all": "all three"}
WEIGHTS = 4 * 5376 * 7168 + 3 * 5376 * 14336       # matrix weights in one block; a row costs 2 operations a weight
WARMUP = 2                                         # blocks per combination in which the shares still settle
rnd = random.Random(1)


def mean(v):
    v = sorted(v)
    c = len(v) // 10                               # without the slowest and fastest tenth
    v = v[c:len(v) - c] if c else v
    return sum(v) / len(v)


def ratio(base, new):
    """base / new with a 95% interval from 2000 resamples"""
    r = sorted(mean(rnd.choices(base, k=len(base))) / mean(rnd.choices(new, k=len(new))) for _ in range(2000))
    return mean(base) / mean(new), r[50], r[1949]


def read(path):
    rows, same = [], {}
    for line in open(path, errors="replace"):
        f = dict(p.split("=", 1) for p in line.split()[2:] if "=" in p) if line.startswith("PRC ") else None
        try:
            if line.startswith("PRC block"):
                g, n, a = (int(x) for x in f["rows"].split("/"))
                r = dict(step=int(f["step"]), blk=int(f["blk"]), set=f["set"], overlap=int(f["overlap"]), S=int(f["S"]), sparse=int(f["sparse"]),
                         rows_gpu=g, rows_ane=n, rows_amx=a, heads_gpu=int(f["heads"].split("/")[0]), heads_ane=int(f["heads"].split("/")[1]),
                         total=float(f["total"]), qkv=float(f["qkv"]), out=float(f["out"]), ffn=float(f["ffn"]), attn=float(f["attn"]))
                for k, v in zip(("lin_gpu", "lin_ane", "lin_amx"), f["lin"].split("/")):
                    r[k] = float(v)
                for k, v in zip(("att_gpu", "att_ane", "att_amx"), f["att"].split("/")):
                    r[k] = float(v)
                r["matrix"] = r["qkv"] + r["out"] + r["ffn"]
                rows.append(r)
            elif line.startswith("PRC same"):
                same.setdefault(f["set"], []).append(float(f["rel"]))
        except (KeyError, ValueError, IndexError):
            continue                               # a line cut off by a stop
    return rows, same


logs = sorted(glob.glob(os.path.join(OUT, "frames_*.txt")), key=lambda p: int(re.search(r"frames_(\d+)", p).group(1)))
if not logs:
    print("No finished run in", OUT)
    sys.exit(1)
every, summary = [], []
for path in logs:
    frames = int(re.search(r"frames_(\d+)", path).group(1))
    text = open(path, errors="replace").read()
    rows, same = read(path)
    for r in rows:
        r["frames"] = frames
    every += rows
    if not rows:
        print(f"{frames} frames: no timed blocks in the log")
        continue
    S = rows[0]["S"]
    kinds = {}
    for r in rows:
        kinds.setdefault(r["sparse"] > 0, []).append(r)
    use = kinds[max(kinds, key=lambda k: len(kinds[k]))]     # the first and last two blocks of a sparse step use full attention: leave them out
    held = [r for r in use if "ane" in r["set"].replace("all", "ane") and r["rows_ane"] == 0]
    cell = {}
    for r in use:
        if r not in held:
            cell.setdefault((r["set"], r["overlap"]), []).append(r)
    cell = {k: v[WARMUP:] for k, v in cell.items() if len(v) > WARMUP + 2}
    kind = "sparse attention" if use[0]["sparse"] else "full attention"
    print(f"\n{frames} frames ({frames / 24:.1f} s), {S} rows a layer, {kind}, ms a block")
    if held:
        print(f"  {len(held)} blocks left out: another program was using the Neural Engine")
    if "OVL failed" in text:
        print("  Overlapping failed in this run and was switched off: do not use the 'overlapped' lines.")
    if not any(k[0] == "gpu" for k in cell):
        print("  not enough GPU-only blocks to compare with")
        continue
    print(f"  {'':<11}{'schedule':<12}{'n':>3}{'matrix':>9}{'TFLOPS':>8}{'waiting':>9}{'attention':>11}{'block':>9}")
    for s in SETS:
        for o in (0, 1):
            v = cell.get((s, o))
            if not v:
                continue
            m = mean([r["matrix"] for r in v])
            idle = mean([r["matrix"] - max(r["lin_gpu"], r["lin_ane"], r["lin_amx"]) for r in v])
            print(f"  {NAME[s]:<11}{'overlapped' if o else 'in step':<12}{len(v):>3}{m:>9.0f}{2 * WEIGHTS * S / m / 1e9:>8.2f}{idle / m:>8.0%} "
                  f"{mean([r['attn'] for r in v]):>10.0f}{mean([r['total'] for r in v]):>9.0f}")
    best = {}
    for s in SETS:
        c = [(mean([r["matrix"] for r in cell[(s, o)]]), o) for o in (0, 1) if (s, o) in cell]
        if c:
            best[s] = cell[(s, min(c)[1])]
    print("  Speed compared with the GPU alone, each with its better schedule (2.00 = twice as fast, 95% interval in brackets)")
    print(f"  {'':<11}{'matrix':>22}{'attention':>22}{'whole block':>22}")
    for s in SETS[1:]:
        if s not in best:
            continue
        cols = []
        for key in ("matrix", "attn", "total"):
            q = ratio([r[key] for r in best["gpu"]], [r[key] for r in best[s]])
            cols.append(f"{q[0]:.2f} ({q[1]:.2f} to {q[2]:.2f})")
        print(f"  {NAME[s]:<11}" + "".join(f"{c:>22}" for c in cols))
    if "all" in best and len(best) > 2:
        two = min((s for s in ("gpu+amx", "gpu+ane") if s in best), key=lambda s: mean([r["total"] for r in best[s]]))
        q = ratio([r["total"] for r in best[two]], [r["total"] for r in best["all"]])
        print(f"  All three compared with the best two ({NAME[two]}), whole block: {q[0]:.2f} ({q[1]:.2f} to {q[2]:.2f})")
        summary.append((frames, S, q, ratio([r["total"] for r in best["gpu"]], [r["total"] for r in best["all"]])))
    if same:
        print("  Same input, result compared with the GPU alone (relative difference of what the block adds; largest of the blocks tried):")
        print("   " + ", ".join(f" {NAME[s]} {max(v):.1e} ({len(v)} blocks)" for s, v in same.items()))

if every:
    with open(os.path.join(OUT, "blocks.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(every[0]))
        w.writeheader()
        w.writerows(every)
if summary:
    print("\nFor the paper: whole block, all three processors")
    for frames, S, two, one in summary:
        print(f"  {S:>6} rows: {one[0]:.2f}x the speed of the GPU alone, {two[0]:.2f}x the best two" + ("" if two[1] > 1.0 else "   <- the third one is not a clear win here"))
    print(f"  Every timed block is in {os.path.join(OUT, 'blocks.csv')}")
