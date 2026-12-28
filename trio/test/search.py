#!/usr/bin/env python3
"""
search.py - the Mac looks for its fastest way to multiply a few rows with a matrix. With --keep the models use it from then on (build/ways.json)

    search.py ternary      weights of -1, 0 and 1, looked up (five.py). The ways differ in how many rows one look gives, how a byte is taken apart, how
                           many threads share the tables, when the weights are fetched, and how much is looked up at once. 5 minutes
    search.py quick        the same for 1, 2 and 4 rows. 2 minutes
    search.py once         weights with 4 bits, read once for all rows (once.py). The ways differ in how the work is shared. Half a minute
    search.py recall       a few words asked against a long memory (recall.py), against MLX. Half a minute

Made-up weights. Nothing given: ternary and once.
"""
import json, os, re, statistics, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..")]

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402

import five, once, recall  # noqa: E402

OUT = os.environ.get("TRIO_OUT") or os.path.normpath(os.path.join(HERE, "..", "results", "search"))
MODEL = 27.0e9                                                           # weights of the model
SHAPES = {(17408, 5120): 0.48, (5120, 17408): 0.24, (10240, 5120): 0.28}      # outputs, inputs: how much of the model looks like this
UP = next(iter(SHAPES))


def say(*a):
    print(*a, flush=True)


def make(rng, N, K):
    """weights of -1, 0 and 1 as digits, scales, and the format of five.py"""
    t, s = rng.integers(0, 3, (N, K), np.uint8), (0.01 * (1 + rng.random((N, K // 128)))).astype(np.float16)
    u = np.ones((N, K // 128, 130), np.uint8)
    u[..., :128] = t.reshape(N, K // 128, 128)
    c = (u.reshape(N, K // 256, 52, 5) * np.array([1, 3, 9, 27, 81], np.uint8)).sum(-1).astype(np.uint8)
    w = np.ascontiguousarray(c).view(np.uint32).reshape(N // 32, 32, -1, 13).transpose(2, 0, 3, 1)
    return t, s, (mx.array(np.ascontiguousarray(w).reshape(-1)), mx.array(np.ascontiguousarray(s.reshape(N // 32, 32, -1, 2).transpose(2, 0, 3, 1)).reshape(-1)))


def name(way):
    kind, wide, S, blocks, ahead, calm = way
    return f"{dict(full='whole bytes', half='half a table', three='three looks for two bytes', split='two looks for a byte')[kind]}, {wide} row{'s' * (wide > 1)} a look, {S} x {blocks}" + \
        ("", ", ahead", ", weights first")[ahead] + (f", {calm} word{'s' * (calm > 1)} at a time" if calm else "")


def keep(**what):
    """for the models on this Mac"""
    if "--keep" in sys.argv:
        os.makedirs(os.path.dirname(five.MEASURED), exist_ok=True)
        try:
            old = json.load(open(five.MEASURED))
        except (OSError, ValueError):
            old = {}
        with open(five.MEASURED, "w") as f:
            json.dump({**old, **what, "chip": mx.device_info().get("device_name", "") if hasattr(mx, "device_info") else ""}, f)
        say(f"  kept in {os.path.relpath(five.MEASURED, os.path.join(HERE, '..'))}")


def ternary(quick=False):
    rng, result, bad = np.random.default_rng(1), {}, 0

    def save():
        with open(os.path.join(OUT, "search4.json"), "w") as f:
            json.dump(result, f)

    # ------------------------------------------------------------------------------------------ right?
    N, K = 1280, 2560
    t, s, W = make(rng, N, K)
    x = rng.normal(0, 1, (7, K)).astype(np.float16)
    want = x.astype(np.float64) @ ((t.astype(np.float64) - 1) * np.repeat(s.astype(np.float64), 128, 1)).T
    for kind in five.KINDS if not quick else ("half", "three", "full"):
        for wide in (1, 2, 4):
            for S, blocks, ahead, calm in ((12, 9, 0, 0), (8, 3, 1, 2), (8, 5, 2, 1)):
                way = (kind, wide, S, blocks, ahead, calm)
                try:
                    got = np.array(five.look(five.Spinner.spin(mx.array(x), None, wide), *W, K, N, *way)[:7].astype(mx.float32), np.float64)
                except Exception as e:
                    say(f"  {name(way)}: {str(e)[:600]}")
                    continue
                off = float(np.linalg.norm(got - want) / np.linalg.norm(want))
                bad += not off < 2e-3
                if not off < 2e-3:
                    say(f"  {name(way):62} {100 * off:.3f}% from exact   NOT OK")
    say(f"  all ways to multiply are right" if not bad else "  something is wrong")
    if "--check" in sys.argv or bad:
        return bad
    # ------------------------------------------------------------------------------------------ how fast?
    M, big, tried, most = 6, {}, {}, {}

    def matrices(shape):
        if shape not in big:
            one = make(rng, *shape)[2]
            big[shape] = [tuple(a + 0 for a in one) for _ in range(M)], mx.array(rng.normal(0, 1, (64, shape[1])).astype(np.float16))      # M copies, each with memory of its own
            mx.eval(big[shape])
        return big[shape]

    def measure(way, rows, shape, turns=4, least=0.12):
        """ms for all weights of the model, one matrix after the other as in the model, each waits for the one before"""
        W, x = matrices(shape)
        a, times = five.Spinner.spin(x[:rows], None, way[1]), []
        mx.eval(a)
        while len(times) < 5 or sum(times[1:]) < least:
            q = time.perf_counter()
            b, last = a, None
            for v in W * turns:
                last = five.look(b, *v, shape[1], shape[0], *way)
                b = a + 0 * last[0, 0]
            mx.eval(last)
            times.append(time.perf_counter() - q)
        return 1000 * statistics.median(times[len(times) // 2:]) / (M * turns) * MODEL / (shape[0] * shape[1])

    def look(way, rows, shape=UP):
        """a program that needs too many registers for so many threads is skipped"""
        key, program = (way, rows, shape), (way[0], way[1], *way[4:])
        if way[2] > most.get(program, 99):
            return float("inf")
        if key not in tried:
            try:
                tried[key] = measure(way, rows, shape)
            except Exception as e:
                tried[key], m = float("inf"), re.search(r"threadgroup \((\d+)\)", str(e))
                if m:
                    most[program] = int(m[1]) // 32
                    result.setdefault("most", {})[" ".join(map(str, program))] = int(m[1])
                else:
                    say(f"    {name(way)}: {str(e)[:300]}")
        return tried[key]

    def whole(way, rows):
        return sum(share * look(way, rows, shape) for shape, share in SHAPES.items())

    ways = []
    for rows, until, kinds in ((4, 4, (("half", 4), ("three", 4))), (1, 1, (("full", 1), ("half", 1))), (2, 2, (("half", 2), ("full", 2))), (3, 3, (("half", 4), ("three", 4))),
                               (8, 11, (("three", 4), ("half", 4))), (16, 64, (("three", 4), ("half", 4), ("split", 4))))[:3 if quick else 6]:
        best, now = [], five.way(rows)
        for kind, wide in kinds:
            here = min(((kind, wide, S, 9, ahead, calm) for S in (16, 24) for ahead, calm in ((0, 0), (1, 0), (2, 1), (2, 2), (1, 1), (1, 2), (0, 2))), key=lambda w: look(w, rows))
            for _ in range(2):                                           # one thing after the other is changed for the better
                for i, values in ((2, (8, 12, 16, 20, 24, 28, 32)), (3, (3, 5, 9, 13, 17, 25)[:6 if rows > 4 or not quick else 5]), (5, (0, 1, 2, 4)), (4, (0, 1, 2))):
                    here = min((here[:i] + (v,) + here[i + 1:] for v in values), key=lambda w: look(w, rows))
            best.append((whole(here, rows), here))
        if now[0] in five.KINDS and now not in [w for _, w in best]:
            best.append((whole(now, rows), now))
        best.sort()
        ways.append([until, *best[0][1]])
        say(f"  {rows:2} row{'s' * (rows > 1)}: ms for all weights of the model")
        for ms, way in best:
            say(f"    {ms:6.1f}  {name(way)}   ({', '.join(f'{look(way, rows, z):.1f}' for z in SHAPES)})" + "   as now" * (way == now))
        result.setdefault("best", {})[str(rows)] = [[ms, list(way)] for ms, way in best]
        result["tried"] = [[list(k[0]), k[1], list(k[2]), v] for k, v in tried.items() if v < float("inf")]
        save()
    if quick:                                                            # what was not looked at stays as it is
        found = {w[0]: w for w in ways}
        ways = [found.get(w[0], w) for w in five.WAYS] + [w for n, w in found.items() if n not in {w[0] for w in five.WAYS}]
    keep(ways=sorted(ways))
    return bad


def four():
    """the matrix that chooses among the words of a big model has 4 bits a weight: 248,320 outputs, 5,120 inputs"""
    rng, G, WORDS = np.random.default_rng(1), 64, 248320
    N, K, bad, result = (65536, 5120, 0, {}) if "--check" not in sys.argv else (512, 1024, 0, {})
    w = mx.array(rng.integers(0, 2 ** 32, (N, K // 8), np.uint32))
    s, b = (mx.array((0.01 * (1 + rng.random((N, K // G)))).astype(np.float16)) for _ in range(2))
    x = mx.array(rng.normal(0, 1, (8, K)).astype(np.float16))
    b = -7.5 * b
    mx.eval(w, s, b, x)

    def mlx(rows):
        return mx.quantized_matmul(x[:rows], w, s, b, transpose=True, group_size=G, bits=4)

    def measure(f, least=0.1):
        times = []
        while len(times) < 5 or sum(times[1:]) < least:
            q, a = time.perf_counter(), None
            for _ in range(4):                                           # one after the other, as in the model
                a = f() if a is None else f() + 0 * a[0, 0]
                mx.async_eval(a)
            mx.eval(a)
            times.append(time.perf_counter() - q)
        return 1000 * statistics.median(times[len(times) // 2:]) / 4 * WORDS / N

    ways = []
    for rows, until in ((2, 2), (3, 3)):
        tried = {}

        def look(way):
            if way not in tried:
                try:
                    tried[way] = measure(lambda: once.multiply(x[:rows], w, s, b, K, N, 4, G, *way))
                except Exception as e:
                    say(f"    {way}: {str(e)[:300]}")
                    tried[way] = float("inf")
            return tried[way]
        here = min(((outs, each, 2) for outs in (2, 4, 8) for each in (8, 16)), key=look)
        for _ in range(2):
            for i, values in ((0, (1, 2, 4, 8, 16)), (1, (8, 16)), (2, (1, 2, 4, 8))):
                here = min((here[:i] + (v,) + here[i + 1:] for v in values), key=look)
        want, got = (np.array(a.astype(mx.float32), np.float64) for a in (mlx(rows), once.multiply(x[:rows], w, s, b, K, N, 4, G, *here)))
        off, theirs = float(np.linalg.norm(got - want) / np.linalg.norm(want)), measure(lambda: mlx(rows))
        bad += not off < 2e-3
        ways.append([until, *here])
        result[rows] = dict(best=here, ms=tried[here], mlx=theirs, off=off, tried=[[list(k), v] for k, v in tried.items() if v < float("inf")])
        say(f"  choosing among {WORDS} words for {rows} rows at once: MLX {theirs:.1f} ms, weights read once {tried[here]:.1f} ms ({here[0]} outputs a SIMD group, {here[1]} weights a thread, {here[2]} SIMD groups); {100 * off:.3f}% off{'' if off < 2e-3 else '   NOT OK'}")
    with open(os.path.join(OUT, "once.json"), "w") as f:
        json.dump(result, f)
    if not bad:
        keep(once=ways)
    return bad


def recalling():
    """a few words against a long memory: 24 heads, 4 of keys and values, 256 channels, as in a 27B Qwen"""
    H, G, D, scale, bad, found = 24, 4, 256, 256 ** -0.5, 0, []
    f16 = lambda *s: mx.random.normal(s).astype(mx.float16)
    mx.random.seed(2)
    if not recall.prepare():
        say("  recall.py does not work on this GPU: MLX looks back")
        keep(recall=[[4, 0, 0]])
        return 0
    say(f"  the numbers of a matrix are where they should be: {recall.TWO_OF[0]}")
    q, k, v, at = f16(1, H, 4, D) * 6, f16(1, G, 2048, D), f16(1, G, 2048, D), 1500
    exact = lambda rows: mx.fast.scaled_dot_product_attention(q[:, :, :rows].astype(mx.float32), k.astype(mx.float32), v.astype(mx.float32), scale=scale, mask=recall.sees(at, rows, 2048))
    for rows in (1, 3, 4):
        want = exact(rows)
        off = (mx.linalg.norm(recall.attend(q[:, :, :rows], k, v, mx.array(at), scale, n=5).astype(mx.float32) - want) / mx.linalg.norm(want)).item()
        bad += not off < 3e-3
        say(f"  {rows} row{'s' * (rows > 1)}: {100 * off:.3f}% from exact{'' if off < 3e-3 else '   NOT OK'}")
    if "--check" in sys.argv or bad:
        return bad
    for T in (2048, 6144, 12288, 25600):
        L = 4 if T > 10000 else 8
        keys, values = [f16(1, G, T, D) for _ in range(L)], [f16(1, G, T, D) for _ in range(L)]
        mx.eval(keys, values)
        for rows in (1, 2, 3, 4):
            q, at = f16(1, H, rows, D) * 6, mx.array(T - rows - 3)
            mx.eval(q)

            def measure(n):
                """ms for all 16 layers"""
                times = []
                while len(times) < 5 or sum(times[1:]) < 0.1:
                    t, a, last = time.perf_counter(), q, None
                    for k, v in zip(keys, values):
                        last = recall.attend(a, k, v, at, scale, T, n=n)
                        a = q + 0 * last[0, 0, 0, 0]
                    mx.eval(last)
                    times.append(time.perf_counter() - t)
                return 1000 * statistics.median(times[len(times) // 2:]) / L * 16
            ms = {n: measure(n) for n in (0, 8, 16, 24, 32, 48, 64) if n <= T // 256}
            best = min(ms, key=ms.get)
            found.append([rows, T, best if ms[best] < 0.97 * ms[0] else 0])
            say(f"  {rows} row{'s' * (rows > 1)} asked against {T:5} words, 16 layers: MLX {ms[0]:5.1f} ms, Trio {min(v for n, v in ms.items() if n):5.1f}   (" + ", ".join(f"{n or 'MLX'}: {v:.1f}" for n, v in ms.items()) + ")")
        del keys, values
        mx.clear_cache()
    with open(os.path.join(OUT, "recall.json"), "w") as f:
        json.dump(found, f)
    keep(recall=found)
    return bad


def main():
    os.makedirs(OUT, exist_ok=True)
    if hasattr(mx, "device_info"):
        say(f"  MLX {mx.__version__}, {mx.device_info().get('device_name', '')}")
    which = [a for a in sys.argv[1:] if not a.startswith("-")] or ["ternary", "once"]
    return sum(dict(ternary=ternary, quick=lambda: ternary(True), once=four, recall=recalling)[a]() for a in which)


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
