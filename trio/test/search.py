#!/usr/bin/env python3
"""
search.py - the Mac looks for its fastest way to multiply a few rows with a matrix. With --keep the models use it from then on (build/ways.json)

    search.py ternary      weights of -1, 0 and 1, looked up (five.py). The ways differ in how many rows one look gives, how a byte is taken apart, how
                           many threads share the tables, and when the weights are fetched. 3 minutes
    search.py once         weights with 4 bits, read once for all rows (once.py). The ways differ in how the work is shared. Half a minute
    search.py signed       weights of -1, 0 and 1 with half the tables (signed.py): is that faster than what the models use now? 3 minutes, nothing is kept

Made-up weights. Nothing given: ternary and once.
"""
import json, os, re, statistics, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..")]

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402

import five, once  # noqa: E402

OUT = os.environ.get("TRIO_OUT") or os.path.normpath(os.path.join(HERE, "..", "results", "search"))
MODEL = 27.0e9                                                           # weights of the model
SHAPES = {(17408, 5120): 0.48, (5120, 17408): 0.24, (10240, 5120): 0.28}      # outputs, inputs: how much of the model looks like this
UP = next(iter(SHAPES))


def say(*a):
    print(*a, flush=True)


def make(rng, N, K, sign=False):
    """weights of -1, 0 and 1 as digits, scales, and the format. sign: as signed.py wants it"""
    t, s = rng.integers(0, 3, (N, K), np.uint8), (0.01 * (1 + rng.random((N, K // 128)))).astype(np.float16)
    u = np.ones((N, K // 128, 130), np.uint8)
    u[..., :128] = t.reshape(N, K // 128, 128)
    c = (u.reshape(N, K // 256, 52, 5) * np.array([1, 3, 9, 27, 81], np.uint8)).sum(-1).astype(np.uint8)
    if sign:
        c = c.astype(np.int16) - 121
        c = (np.abs(c) | (c < 0) << 7).astype(np.uint8)
    w = np.ascontiguousarray(c).view(np.uint32).reshape(N // 32, 32, -1, 13).transpose(2, 0, 3, 1)
    return t, s, (mx.array(np.ascontiguousarray(w).reshape(-1)), mx.array(np.ascontiguousarray(s.reshape(N // 32, 32, -1, 2).transpose(2, 0, 3, 1)).reshape(-1)))


def name(way):
    kind, wide, S, blocks, ahead = way
    return f"{dict(full='whole bytes', three='three looks for two bytes', split='two looks for a byte')[kind]}, {wide} row{'s' * (wide > 1)} a look, {S} x {blocks}{', ahead' * ahead}"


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


def ternary():
    rng, result, bad = np.random.default_rng(1), {}, 0

    def save():
        with open(os.path.join(OUT, "search3.json"), "w") as f:
            json.dump(result, f)

    # ------------------------------------------------------------------------------------------ right?
    N, K = 1280, 2560
    t, s, W = make(rng, N, K)
    x = rng.normal(0, 1, (7, K)).astype(np.float16)
    want = x.astype(np.float64) @ ((t.astype(np.float64) - 1) * np.repeat(s.astype(np.float64), 128, 1)).T
    for kind in five.KINDS:
        for wide in (1, 2, 4):
            for S, blocks, ahead in ((12, 9, False), (8, 3, True)):
                way = (kind, wide, S, blocks, ahead)
                try:
                    got = np.array(five.look(five.Spinner.spin(mx.array(x), None, wide), *W, K, N, *way)[:7].astype(mx.float32), np.float64)
                except Exception as e:
                    say(f"  {name(way)}: {str(e)[:600]}")
                    continue
                off = float(np.linalg.norm(got - want) / np.linalg.norm(want))
                bad += not off < 2e-3
                say(f"  {name(way):62} {100 * off:.3f}% from exact{'' if off < 2e-3 else '   NOT OK'}")
    if "--check" in sys.argv or bad:
        return bad
    # ------------------------------------------------------------------------------------------ how fast?
    M, big, tried, most = 6, {}, {}, {}

    def matrices(shape):
        if shape not in big:
            one = make(rng, *shape)[2]
            big[shape] = [tuple(a + 0 for a in one) for _ in range(M)], mx.array(rng.normal(0, 1, (32, shape[1])).astype(np.float16))      # M copies, each with memory of its own
            mx.eval(big[shape])
        return big[shape]

    def measure(way, rows, shape, turns=4, least=0.15):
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
        """a program that needs too much memory for so many threads is skipped"""
        key = (way, rows, shape)
        if way[2] > most.get((way[0], way[1], way[4]), 99):
            return float("inf")
        if key not in tried:
            try:
                tried[key] = measure(way, rows, shape)
            except Exception as e:
                tried[key], m = float("inf"), re.search(r"threadgroup \((\d+)\)", str(e))
                if m:
                    most[way[0], way[1], way[4]] = int(m[1]) // 32
                    result.setdefault("most", {})[f"{way[0]} {way[1]} {way[4]}"] = int(m[1]) // 32
                else:
                    say(f"    {name(way)}: {str(e)[:300]}")
        return tried[key]

    def whole(way, rows):
        return sum(share * look(way, rows, shape) for shape, share in SHAPES.items())

    ways = []
    for rows, until, kinds in ((1, 1, (("full", 1), ("three", 1))), (2, 2, (("full", 2), ("three", 2), ("split", 2), ("full", 1))), (3, 3, (("three", 4), ("split", 4), ("full", 4), ("full", 2))),
                               (4, 4, (("three", 4), ("split", 4), ("full", 4), ("full", 2))), (8, 11, (("three", 4), ("split", 4), ("full", 4))), (16, 64, (("three", 4), ("split", 4), ("full", 4)))):
        best = []
        for kind, wide in kinds:
            here = min(((kind, wide, S, 9, ahead) for S in (16, 12, 8) for ahead in (False, True)), key=lambda w: look(w, rows))
            for _ in range(2):                                           # one thing after the other is changed for the better
                for i, values in ((3, (3, 5, 9, 13, 17, 25)), (2, (6, 8, 10, 12, 16, 20, 24)), (4, (False, True))):
                    here = min((here[:i] + (v,) + here[i + 1:] for v in values), key=lambda w: look(w, rows))
            best.append((whole(here, rows), here))
        best.sort()
        ways.append([until, *best[0][1]])
        say(f"  {rows:2} row{'s' * (rows > 1)}: ms for all weights of the model")
        for ms, way in best:
            say(f"    {ms:6.1f}  {name(way)}   ({', '.join(f'{look(way, rows, z):.1f}' for z in SHAPES)})")
        result.setdefault("best", {})[str(rows)] = [[ms, list(way)] for ms, way in best]
        result["tried"] = [[list(k[0]), k[1], list(k[2]), v] for k, v in tried.items() if v < float("inf")]
        save()
    keep(ways=ways)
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


def halved():
    """what the models use now against signed.py, one matrix after the other as in the model"""
    import signed
    rng, bad, result = np.random.default_rng(1), 0, {}
    N, K = 1280, 2560
    t, s, W = make(rng, N, K, True)
    x = rng.normal(0, 1, (7, K)).astype(np.float16)
    want = x.astype(np.float64) @ ((t.astype(np.float64) - 1) * np.repeat(s.astype(np.float64), 128, 1)).T
    for wide in (1, 2, 4):
        for way in ((0, 8, 9, False), (0, 8, 3, True), (2, 8, 2, False), (4, 8, 4, False)):
            try:
                got = np.array(signed.look(five, mx, five.Spinner.spin(mx.array(x), None, wide), *W, K, N, wide, *way)[:7].astype(mx.float32), np.float64)
            except Exception as e:
                say(f"  signed, {wide} rows a look, {way}: {str(e)[:300]}")
                continue
            off = float(np.linalg.norm(got - want) / np.linalg.norm(want))
            bad += not off < 2e-3
            say(f"  signed, {wide} rows a look, {way}: {100 * off:.3f}% from exact{'' if off < 2e-3 else '   NOT OK'}")
    if "--check" in sys.argv or bad:
        return bad
    M, turns, big, most = 6, 4, {}, {}

    def matrices(shape, sign):
        if (shape, sign) not in big:
            one = make(rng, *shape, sign)[2]
            big[shape, sign] = [tuple(a + 0 for a in one) for _ in range(M)], mx.array(rng.normal(0, 1, (32, shape[1])).astype(np.float16))
            mx.eval(big[shape, sign])
        return big[shape, sign]

    def measure(way, rows, shape, least=0.15):
        """ms for all weights of the model. way: (wide, hold, SIMD groups, blocks, ahead) or None for what the models use now"""
        W, x = matrices(shape, way is not None)
        old = next((w for w in five.WAYS if rows <= w[0]), five.WAYS[-1])[1:]
        a, times = five.Spinner.spin(x[:rows], None, way[0] if way else old[1]), []
        mx.eval(a)
        while len(times) < 5 or sum(times[1:]) < least:
            q = time.perf_counter()
            b, last = a, None
            for v in W * turns:
                last = signed.look(five, mx, b, *v, shape[1], shape[0], *way) if way else five.look(b, *v, shape[1], shape[0], *old)
                b = a + 0 * last[0, 0]
            mx.eval(last)
            times.append(time.perf_counter() - q)
        return 1000 * statistics.median(times[len(times) // 2:]) / (M * turns) * MODEL / (shape[0] * shape[1])

    for rows, wides in ((4, (4,)), (2, (2,)), (1, (1,)), (8, (4,))):
        tried = {}

        def look(way, shape=UP):
            key = (way, shape)
            if way[2] > most.get((way[0], way[1] > 0, way[3] if way[1] else way[4]), 99):
                return float("inf")
            if key not in tried:
                try:
                    tried[key] = measure(way, rows, shape)
                except Exception as e:
                    tried[key], m = float("inf"), re.search(r"threadgroup \((\d+)\)", str(e))
                    if m:
                        most[way[0], way[1] > 0, way[3] if way[1] else way[4]] = int(m[1]) // 32
                    else:
                        say(f"    {way}: {str(e)[:300]}")
            return tried[key]
        now = {shape: measure(None, rows, shape) for shape in SHAPES}
        say(f"  {rows} row{'s' * (rows > 1)}: now {sum(share * now[z] for z, share in SHAPES.items()):.1f} ms for all weights of the model ({', '.join(f'{v:.1f}' for v in now.values())})")
        result[rows] = dict(now=list(now.values()))
        for wide in wides:
            for hold in (0, 1):
                if hold:
                    here = min(((wide, h, S, B, False) for h, S, B in ((2, 16, 4), (2, 8, 4), (4, 16, 2), (2, 16, 9), (4, 8, 6))), key=look)
                    steps = ((1, (2, 4, 8, 20, 40)), (3, (1, 2, 3, 4, 6, 9)), (2, (6, 8, 12, 16)))
                else:
                    here = min(((wide, 0, S, 9, ahead) for S in (16, 8) for ahead in (False, True)), key=look)
                    steps = ((3, (3, 5, 9, 17)), (2, (6, 8, 12, 16, 24)), (4, (False, True)))
                for _ in range(2):
                    for i, values in steps:
                        here = min((here[:i] + (v,) + here[i + 1:] for v in values), key=look)
                ms = {z: look(here, z) for z in SHAPES}
                say(f"    {sum(share * ms[z] for z, share in SHAPES.items()):6.1f}  signed, {wide} rows a look, " + (f"{here[1]} pieces held, {here[2]} x {here[3]} blocks" if hold else f"{here[2]} x {here[3]} blocks{', ahead' * here[4]}") + f"   ({', '.join(f'{v:.1f}' for v in ms.values())})")
                result[rows][f"{wide} {'held' if hold else 'one'}"] = dict(way=list(here), ms=list(ms.values()))
        result[rows]["tried"] = [[list(k[0]), list(k[1]), v] for k, v in tried.items() if v < float("inf")]
        with open(os.path.join(OUT, "signed.json"), "w") as f:
            json.dump(result, f)
    return bad


def main():
    os.makedirs(OUT, exist_ok=True)
    if hasattr(mx, "device_info"):
        say(f"  MLX {mx.__version__}, {mx.device_info().get('device_name', '')}")
    which = [a for a in sys.argv[1:] if not a.startswith("-")] or ["ternary", "once"]
    return sum(dict(ternary=ternary, once=four, signed=halved)[a]() for a in which)


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
