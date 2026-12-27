#!/usr/bin/env python3
"""Reads the log of run_overlap.sh and says whether overlapping the slabs, or a split per matrix shape, is worth keeping."""
import math, re, sys

WAYS = ["now", "overlap", "split", "both"]
KINDS = ["Q, K, V", "to_out", "gate+up", "down"]
LAYERS, STEPS = 50, 8          # one 5-second shot of the film: 8 steps of 50 blocks

log = open(sys.argv[1], errors="replace").read()
rows = []
for line in log.splitlines():
    if not line.startswith("OVL block"):
        continue
    f = dict(p.split("=", 1) for p in line.split()[2:] if "=" in p)
    try:
        r = {k: [float(x) for x in f[k].split(",")] for k in ("stage", "wall", "gpu", "amx", "ane")}
        r["step"], r["way"] = int(f["step"]), int(f["way"])
    except (KeyError, ValueError):
        continue                # a line cut off by a stop
    if len(r["stage"]) == 3 and all(len(r[k]) == 4 for k in ("wall", "gpu", "amx", "ane")):
        rows.append(r)

ok = None
m = re.search(r"OVL check batches=(\d+) differ=(\d+) self_differ=(\d+)", log)
if m:
    n, d, s = map(int, m.groups())
    if s:
        print(f"Same result?  CANNOT TELL: the engine's own way did not repeat itself bit for bit ({s} times), so {d} differences mean nothing.")
    else:
        ok = d == 0 and n > 0
        print(f"Same result?  {'YES, every bit, in all' if ok else 'NO, in ' + str(d) + ' places of'} {n} batches.")
else:
    print("Same result?  The check did not finish.")
if "OVL failed" in log:
    ok = False
    print("              Overlapping failed during the run and was switched off; the times below are not to be used.")
if "Neural Engine: left out" in log:
    print("              Another program was using the Neural Engine for part of the run. Close it and run this again.")

by = [[r for r in rows if r["way"] == w] for w in range(4)]
if min(map(len, by)) < 5:
    print(f"Not enough timed blocks ({'/'.join(str(len(b)) for b in by)}).")
    sys.exit(1)

# Each step has its own level (heat); compare every block with the average of its step.
level = {s: sum(sum(r["stage"]) for r in rows if r["step"] == s) / sum(r["step"] == s for r in rows) for s in {r["step"] for r in rows}}
grand = sum(level.values()) / len(level)
stat = []
for b in by:
    y = [sum(r["stage"]) - level[r["step"]] + grand for r in b]
    y.sort()
    cut = len(y) // 10          # drop the slowest and fastest tenth: one hiccup must not decide this
    y = y[cut:len(y) - cut]
    mean = sum(y) / len(y)
    stat.append((mean, math.sqrt(sum((v - mean) ** 2 for v in y) / (len(y) - 1) / len(y)), len(b)))

print(f"\nMatrix stages, ms a block (they are about 43 of the 62 seconds of a step)")
print(f"  {'way':<9}{'blocks':>6}{'ms':>9}{'saved':>16}{'a step':>10}{'a 5 s shot':>12}")
best, gain = 0, 0.0
for w, (mean, se, n) in enumerate(stat):
    if w == 0:
        print(f"  {WAYS[w]:<9}{n:>6}{mean:>9.1f}")
        continue
    save, err = stat[0][0] - mean, 2 * math.hypot(se, stat[0][1])
    print(f"  {WAYS[w]:<9}{n:>6}{mean:>9.1f}{save:>9.1f} ± {err:<4.1f}{save * LAYERS / 1e3:>8.2f} s{save * LAYERS * STEPS / 1e3:>10.1f} s")
    if save > err and save > gain:
        best, gain = w, save

now = by[0]
avg = lambda key, k: sum(r[key][k] for r in now) / len(now)
wall, G, A, N = ([avg(key, k) for k in range(4)] for key in ("wall", "gpu", "amx", "ane"))
print("\nThe engine as it is: ms a block, and how long each processor was busy")
print(f"  {'':<9}{'wall':>8}{'GPU':>8}{'CPU':>8}{'Neural':>8}{'waiting':>9}")
for k in range(4):
    print(f"  {KINDS[k]:<9}{wall[k]:>8.1f}{G[k]:>8.1f}{A[k]:>8.1f}{N[k]:>8.1f}{wall[k] - max(G[k], A[k], N[k]):>9.1f}")
stage = sum(sum(r["stage"]) for r in now) / len(now)
busy = max(sum(G), sum(A), sum(N))
between = stage - sum(wall)
inside = sum(wall[k] - max(G[k], A[k], N[k]) for k in range(4))
uneven = stage - busy - between - inside
s = LAYERS / 1e3
print(f"\nWhere the {(stage - busy) * s:.1f} s a step of 'slab wait' goes:")
print(f"  {between * s:5.1f} s  GPU-only work between batches (activation, residual, first weights): not touched by this test")
print(f"  {inside * s:5.1f} s  the three waiting for each other inside a batch: what 'overlap' is after")
print(f"  {uneven * s:5.1f} s  one split for all shapes: the slowest processor is not the same one everywhere: what 'split' is after")

print()
if ok and best:
    print(f"Verdict: keep '{WAYS[best]}'. It saves {gain * LAYERS * STEPS / 1e3:.0f} s on a 5-second shot. Set H3_OVERLAP={best} once it is in the engine.")
elif ok:
    print("Verdict: no way is faster by more than the noise. Leave the engine as it is.")
else:
    print("Verdict: do not use it until the check passes.")
