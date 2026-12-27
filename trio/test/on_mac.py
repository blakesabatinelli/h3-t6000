#!/usr/bin/env python3
"""
on_mac.py - Trio on the real chip. run_trio.sh calls it; every part is a process of its own, so one that breaks does not stop the rest.

    numbers        how small a product may be before the Neural Engine loses it
    small          made-up layers on every set of engines, against the exact answer
    real           two real layers of the video model, fed with what went into them in a real clip, against the exact answer
    time ROWS ..   time per layer of the video model: every set of engines, then two shots at once
    tune           the same layers with other settings
    llm ROWS ..    the layers of an 8B language model reading a prompt, in MLX and in Trio
    report         everything together, next to the current engine
"""
import csv, json, math, os, statistics, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402

import engine, trio  # noqa: E402

ROOT = os.path.abspath(os.environ.get("H3_T6000") or os.path.join(HERE, "..", ".."))                      # h3-t6000, for the parts about the video model
OUT = os.environ.get("TRIO_OUT") or os.path.normpath(os.path.join(HERE, "..", "results", "video"))
H3, QWEN = (os.path.join(HERE, "..", "programs", n) for n in ("h3_layer.trio", "qwen3_layer.trio"))
SETS = ("gpu", "cpu", "gpu+cpu", "gpu+ane", "cpu+ane", "all")


def say(*a):
    print(*a, flush=True)


def save(part, data):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, part + ".json"), "w") as f:
        json.dump(data, f)


def off(got, want, start):
    return float(np.linalg.norm(np.asarray(got, np.float64) - want) / np.linalg.norm(np.asarray(want, np.float64) - start))


def small():
    import layers
    out, bad = [], 0
    for name, make, block, sets in layers.CASES:
        p, packed, real, opt = make()
        want = trio.Exact(p, eps=opt.get("eps", 1e-5)).run(real)["x"]
        e = engine.Engine(p, **opt)
        j = e.job(len(want), packed, block=block)
        for s in sets:
            try:
                for _ in range(2):
                    j.put("x", packed["x"])
                    for a in packed.get("keep", ()):
                        a[:] = 0
                    j.run(s)
                err, note = off(j.view("x"), want, packed["x"]), e.lib.trio_error(e.h).decode()
                who = " ".join(sorted({v[0] for v in j.events() if v[1] in ("mul", "head")}))
            except trio.TrioError as x:
                err, note, who = math.inf, str(x), ""
            ok = err < (0.007 if "cpu" in who else 0.002) and not note     # the matrix unit adds up in 16 bits: about 0.5%, as in the current engine
            bad += not ok
            out.append(dict(layer=name, engines=s, off=err, note=note, who=who, speeds=e.speeds()))
            say(f"  {name:34} {s:8} {'ok' if ok else 'NOT OK'}  {100 * err:.3f}% from exact, done by {who}" + (f"  ({note})" if note else ""))
    save("small", out)
    return bad


def numbers():
    """what the Neural Engine does with small products: every x with every w, 512 times the same product summed up"""
    e = engine.Engine(trio.Program.load(QWEN, chan=256, pair=2, head=4, unit=768), slab=256, units=256)
    K, n = 512, 64
    x, w = 2.0 ** -(np.arange(n) / 4), 2.0 ** -(np.arange(n) / 8)        # 1 .. 2^-15.8 and 1 .. 2^-7.9
    x, w = x.astype(np.float16).astype(np.float64), w.astype(np.float16).astype(np.float64)
    kept = e.ane(np.repeat(x[:, None], K, 1), np.repeat(w[None], K, 0)) / (K * np.outer(x, w))
    size = np.log2(np.outer(x, w))
    lost, whole = size[kept < 0.5], size[kept > 0.97]
    say(f"  sums of equal products: right for all products above 2^{size[kept < 0.97].max() if (kept < 0.97).any() else -99:.2f}, more than half lost below 2^{lost.max() if len(lost) else -99:.2f}, nothing lost down to 2^{whole.min():.2f}")
    X, W = np.repeat(x[:, None], K, 1), np.ones((K, n))
    X[:, 0] = 1                                                          # one large product among 511 small ones
    beside = (e.ane(X, W)[:, 0] - 1) / ((K - 1) * x)
    say("  next to a product of 1:  " + "  ".join(f"2^{-i // 4}: {100 * beside[i]:.0f}%" for i in range(16, 57, 4)))
    rng, rows = np.random.default_rng(2), []
    for sx, sw, what in ((1, .15, "like the video model"), (1, .01, "like a language model"), (1 / 64, .01, "heads' answers as they were scaled before"), (16, .01, "heads' answers as they are scaled now"), (1, .16, "language model, weights times 16")):
        X, W = (rng.normal(0, s, z).astype(np.float16).astype(np.float64) for s, z in ((sx, (1024, 2048)), (sw, (2048, 1024))))
        err = float(np.linalg.norm(e.ane(X, W) - X @ W) / np.linalg.norm(X @ W))
        rows.append((what, err))
        say(f"  numbers {what}: {100 * err:.3f}% off")
    # how fine are larger products? x w next to -y v, where y v is nearly the same and a whole multiple of 2^-16. What is left shows the
    # last bits; taking that away too shows even more of them
    rng, fine = np.random.default_rng(4), {}
    for size in range(-12, 9, 2):
        bits, ex = min((16 + size) // 2 + 1, 10), size // 2
        x, w = ((1 + rng.integers(0, 1024, n) / 1024) * 2.0 ** a for a in (ex, size - ex))
        y, v = (np.rint(a * 2.0 ** (bits - 1 - b)) / 2.0 ** (bits - 1 - b) for a, b in ((x, ex), (w, size - ex)))
        rest = np.zeros(n)
        for _ in range(3):
            X, W = np.zeros((n, K)), np.zeros((K, n))
            X[:, :128], X[:, 128:256], X[:, 256:384] = x[:, None], -y[:, None], -rest[:, None]
            W[:128], W[128:256], W[256:384] = w, v, 1
            seen = np.diagonal(e.ane(X, W)).astype(np.float64) / 128 + rest
            rest = np.float16(np.rint(seen * 65536) / 65536).astype(np.float64)
        units, true = (seen + y * v) * 65536, x * w * 65536              # the product as it was added up, in units of 2^-16
        fine[size] = dict(whole=float((np.abs(units - np.rint(units)) < 0.02).mean()), nearest=float((np.abs(units - np.floor(true + 0.5)) < 0.02).mean()), units=units.tolist(), true=true.tolist())
    say("  products are the nearest whole multiple of 2^-16:  " + "  ".join(f"2^{k}: {100 * v['nearest']:.0f}%" for k, v in fine.items()))
    # how large may a sum get?
    top = {}
    for name, a, b in (("30000", 30000 / 512, 0), ("40000", 40000 / 512, 0), ("65000", 65000 / 512, 0), ("80000", 80000 / 512, 0), ("100000 - 99999", 100000 / 256, -99999 / 256), ("1000000 - 999000", 1000000 / 256, -999000 / 256)):
        X, W = np.zeros((n, K)), np.ones((K, n))
        X[:, :256], X[:, 256:] = (a, a if b == 0 else b)
        top[name] = float(e.ane(X, W)[0, 0]), float(X[0].astype(np.float16).astype(np.float64).sum())
    say("  large sums:  " + "  ".join(f"{k}: {v[0]:g} (right: {v[1]:g})" for k, v in top.items()))
    X, W = (rng.normal(0, s, z).astype(np.float16) for s, z in ((1, (n, K)), (.01, (K, n))))
    Y = e.ane(X, W)
    np.savez(os.path.join(OUT, "numbers_random.npz"), X=X, W=W, Y=Y.astype(np.float16))      # to check a model of it bit by bit
    x, w = 2.0 ** -(np.arange(n) / 4), 2.0 ** -(np.arange(n) / 8)
    save("numbers", dict(kept=kept.tolist(), x=x.astype(np.float16).astype(float).tolist(), w=w.astype(np.float16).astype(float).tolist(), beside=beside.tolist(), sizes=rows, fine=fine, top=top))
    return 0


def real():
    import h3
    M, out, bad = h3.Model(), [], 0
    e = engine.Engine(trio.Program.load(H3))
    for i in (24, 46):
        path = os.path.join(OUT, f"exact_s0_b{i}.npy")                   # every 8th row, computed before with 32-bit numbers
        if not os.path.exists(path):
            say(f"  layer {i}: no exact answer to compare with")
            continue
        want = np.load(path)
        st, _ = M.state(0, i)
        x = st["x"][::8].astype(np.float64)
        j = e.job(len(st["x"]), {**st, **M.layer(i)})
        for s in ("all", "gpu", "cpu", "gpu+ane"):
            for _ in range(2 if s == "all" else 1):
                j.put("x", st["x"])
                j.run(s)
            err = off(j.view("x")[::8], want, x)
            bad += not err < 0.02
            out.append(dict(layer=i, rows=len(st["x"]), engines=s, off=err, note=e.lib.trio_error(e.h).decode()))
            say(f"  layer {i:2}, {len(st['x'])} rows, {s:8} {100 * err:.2f}% from exact")
    save("real", out)
    return bad


def measure(j, inputs, engines, times, layers, warm=1):
    """median seconds of a layer, and the share of the time every engine was busy with what"""
    t, best = [], None
    for k in range(warm + times):
        for i, x in enumerate(inputs):
            j.put("x", x, i)
        a = time.perf_counter()
        j.run(engines)
        a = time.perf_counter() - a
        if k >= warm:
            t.append(a / layers / len(inputs))
            if best is None or a <= best[0]:
                best = (a, j.report()[1], work(j), [v / a for v in j.e.cpu_times()])
    return dict(engines=engines, layer=statistics.median(t), all=t, busy={"/".join(k): v for k, v in best[1].items()}, tflops=best[2], cpu_parts=best[3])


def work(j):
    """what every engine did a second while it was busy, in TFLOPS: {gpu/mul: ..}"""
    flop, sec, seen = {}, {}, set()
    size = {s.name: (2 * s.data["K"] * s.data["oc"] if s.kind == "mul" else 0) for s in j.e.steps}
    block = lambda b: 128 * (j.blocks[b][1] - j.blocks[b][0]) * (sum(j.blocks[b]) / 2 if j.causal else j.rows)      # a quarter of a head's queries in this block
    for who, kind, name, units, a, b in j.events():
        k = f"{who}/{kind}"
        step, at = name.split(".", 2)[2].split("@")
        flop[k] = flop.get(k, 0) + (block(int(at)) if kind == "head" else size[step]) * units
        if (who, a, b) not in seen:
            seen.add((who, a, b))
            sec[k] = sec.get(k, 0) + b - a
    return {k: flop[k] / sec[k] / 1e12 for k in flop if sec.get(k) and flop[k]}


def line(r, now=None):
    who = {w: sum(v for k, v in r["busy"].items() if k.startswith(w)) for w in ("gpu", "cpu", "ane")}
    fast = "  ".join(f"{k} {v:.2f}" for k, v in sorted(r["tflops"].items()))
    return f"{1000 * r['layer']:6.0f} ms a layer" + (f" ({now / r['layer'] / 1000:.2f}x)" if now else "") + "   busy " + ", ".join(f"{w} {100 * v:.0f}%" for w, v in who.items() if v) + f"   TFLOPS {fast}"


def current():
    """ms a layer of the current engine, measured on this Mac by the processors test: {rows: ms}"""
    got = {}
    try:
        with open(os.path.join(ROOT, "models", "_parity", "processors", "blocks.csv")) as f:
            for r in csv.DictReader(f):
                if r["set"] == "all" and r["overlap"] == "1" and r["sparse"] == "0":
                    got.setdefault(int(r["S"]), []).append(float(r["total"]))
    except (OSError, KeyError, ValueError):
        pass
    return {s: statistics.median(v) for s, v in got.items()}


LAYERS = (12, 24, 36)


def timing(rows):
    import h3
    M, now = h3.Model(), current()
    W = [M.layer(i) for i in LAYERS]
    out = []
    for n, T in enumerate(rows):
        e = engine.Engine(trio.Program.load(H3))                         # new, so the Neural Engine's memory for other lengths is free again
        st, _ = M.state(0, 24, T)
        t = time.perf_counter()
        j = e.job(T, {**st, "weights": W}, layers=len(W))
        say(f"  {T} rows: planned in {time.perf_counter() - t:.1f} s; the current engine needs {now.get(T, 0):.0f} ms a layer")
        for s in ("all",) + (SETS[:-1] + ("all",) if n == 0 else ()):
            r = measure(j, [st["x"]], s, 3 if s == "all" else 1, len(W))
            out.append(dict(rows=T, shots=1, now=now.get(T), **r))
            say(f"    {s:8} {line(r, now.get(T) if s == 'all' else None)}")
        save(f"events_{T}", j.events())
        j = e.job(T, [{**st, "weights": W}, {**st, "x": st["x"] * np.float32(1.01), "weights": W}], layers=len(W))
        r = measure(j, [st["x"], st["x"]], "all", 2, len(W))
        out.append(dict(rows=T, shots=2, now=now.get(T), **r))
        say(f"    two shots at once: {line(r, now.get(T))}")
        save(f"events_{T}_two", j.events())
        out[-1]["speeds"] = e.speeds()
        save("time", out)
        del j
        e.close()
    return 0


def tune():
    import h3
    M, T = h3.Model(), 11072
    W, out = [M.layer(i) for i in LAYERS], []
    st, _ = M.state(0, 24, T)
    base = dict(bite_ms=5, reserve_ms=30, queue_ms=15, threads=8)
    variants = (                                                         # how to compile, how to plan, how to run
        ({}, {}, ({}, dict(bite_ms=2.5), dict(bite_ms=9), dict(reserve_ms=10), dict(reserve_ms=80), dict(queue_ms=30), dict(threads=7), dict(threads=6), {})),
        ({}, dict(block=3712), ({},)), ({}, dict(block=2816), ({},)), ({}, dict(block=1408), ({},)), ({}, dict(scratch=3), ({},)),
        (dict(units=7168), {}, ({},)), (dict(slab=1344), {}, ({},)))
    for compiled, planned, runs in variants:
        e = engine.Engine(trio.Program.load(H3), **compiled)
        j = e.job(T, {**st, "weights": W}, layers=len(W), **planned)
        for n, s in enumerate(runs):
            for k, v in {**base, **s}.items():
                e.set(k, v)
            r = measure(j, [st["x"]], "all", 2, len(W), 2 if n == 0 else 1)
            name = " ".join(f"{k}={v}" for k, v in {**compiled, **planned, **s}.items()) or "as it is"
            out.append(dict(settings=name, **r))
            say(f"    {name:14} {line(r)}")
            save("tune", out)
        del j
        e.close()
    return 0


def llm(rows):
    """a model shaped like Qwen3-8B with made-up weights and fewer layers: the time does not depend on the numbers, so nothing big has to be loaded"""
    import importlib.metadata, shutil
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.models import qwen3
    from mlx_lm.models.cache import make_prompt_cache
    import llm as ours
    toy = bool(os.environ.get("TRIO_TOY"))
    H, F, nq, nkv, L = (256, 768, 4, 2, 3) if toy else (4096, 12288, 32, 8, 8)
    mx.random.seed(5)
    m = qwen3.Model(qwen3.ModelArgs(model_type="qwen3", hidden_size=H, num_hidden_layers=L, intermediate_size=F, num_attention_heads=nq, rms_norm_eps=1e-6, vocab_size=1024,
                                    num_key_value_heads=nkv, max_position_embeddings=40960, head_dim=128, tie_word_embeddings=False, rope_theta=1.0e6))
    m.set_dtype(mx.float16)                                              # the faster one on M1
    nn.quantize(m, group_size=64, bits=4)
    for part in [m.model.embed_tokens, m.model.norm, m.lm_head] + list(m.model.layers):
        mx.eval(part.parameters())
        mx.clear_cache()
    say(f"  MLX {importlib.metadata.version('mlx')}; {L} layers shaped like Qwen3-8B (it has 36), 4 bits, made-up weights")
    folder = os.path.join(OUT, "kv")
    shutil.rmtree(folder, ignore_errors=True)
    r = ours.Reader(m, room=max(rows) + 64, rows=256 if toy else 2048, store=ours.Store(folder, "made-up"))
    say(f"  {r.engine.lib.trio_copied(r.engine.h) / 1e6:.0f} MB of weights had to be copied")
    text, out, bad = np.random.default_rng(3).integers(0, 1024, max(rows) + 1), [], 0

    def by_mlx(t, piece):
        """the prompt loop of mlx_lm"""
        cache, ids = make_prompt_cache(m), mx.array(t)[None]
        a = time.perf_counter()
        for at in range(0, len(t), piece):
            m(ids[:, at:at + piece], cache=cache)
            mx.eval([c.state[:2] for c in cache])
            mx.clear_cache()
        return time.perf_counter() - a, cache

    def scores(cache, t):
        return np.array(m(mx.array(t[-1:])[None], cache=cache)[0, -1].astype(mx.float32), np.float64)

    def layer_by_layer(cache, t, engines):
        """how far the kept keys and values of every layer are from MLX's"""
        r.tokens = r.tokens[:0]
        store, r.store = r.store, None
        r.read(t[:-1], engines)
        r.store = store
        out = []
        for i, c in enumerate(cache):
            k, v = (np.array(a[0, :, :len(t) - 1].astype(mx.float32)) for a in c.state[:2])
            out.append([float(np.linalg.norm(r.keep[i][n][:, :len(t) - 1].astype(np.float32) - a) / np.linalg.norm(a)) for n, a in enumerate((k, v))])
        return out

    for T in rows:
        t = text[:T + 1]
        by_mlx(t[:-1], min(T, 2048))
        mlx = statistics.median(by_mlx(t[:-1], min(T, 2048))[0] for _ in range(2 if T <= 2048 else 1))
        theirs = by_mlx(t[:-1], min(T, 2048))[1]
        want = scores(theirs, t)
        times = []
        for k in range(4):
            r.tokens = r.tokens[:0]
            store, r.store = r.store, None
            times.append(r.read(t[:-1])["read_s"])
            r.store = store
        s = statistics.median(times[1:])
        got = scores(r.cache(), t)
        same = float(np.linalg.norm(got - want) / np.linalg.norm(want))
        a = time.perf_counter()
        r.save()
        r.wait()
        a, r.tokens = time.perf_counter() - a, r.tokens[:0]
        for kept in r.keep:
            for x in kept:
                x[:, :T] = 7
        back = r.read(t[:-1])
        again = float(np.linalg.norm(scores(r.cache(), t) - got) / np.linalg.norm(got))
        gb = back["ssd"] * L * 2 * nkv * 256 / 1e9
        out.append(dict(rows=T, layers=L, mlx=mlx, ours=s, all=times, differs=same, saved_s=a, loaded_s=back["ssd_s"], loaded=back["ssd"], rest_s=back["read_s"], gb=gb, again=again,
                        busy={"/".join(k): v for k, v in r.job.report()[1].items()}, cpu_parts=r.engine.cpu_times(), speeds=r.engine.speeds()))
        full = 36 / L
        say(f"  {T:5} tokens, for all 36 layers: MLX {mlx * full:.1f} s ({T / mlx / full:.0f} tokens/s), Trio {s * full:.1f} s ({T / s / full:.0f} tokens/s) = {mlx / s:.2f}x; next word's scores differ by {100 * same:.2f}%")
        say(f"        a second time from the SSD: {back['ssd']} tokens in {back['ssd_s'] * full:.2f} s ({gb / max(back['ssd_s'], 1e-9):.1f} GB/s), the other {back['read']} read in {back['read_s'] * full:.2f} s; scores differ by {100 * again:.3f}%")
        save("events_llm_%d" % T, r.job.events())
        if T == rows[0]:                                                 # the last word was already added to theirs; it is not compared
            out[-1]["layers_off"] = {s: layer_by_layer(theirs, t, s) for s in (("gpu", "cpu", "gpu+ane", "all") if same > 0.03 else ("all",))}
            for s, d in out[-1]["layers_off"].items():
                say(f"        {s:8} keys and values of the layers differ from MLX's by " + " ".join(f"{100 * max(a):.1f}%" for a in d))
        bad += not (same < 0.03 and again < 0.03)
        save("llm", out)
    shutil.rmtree(folder, ignore_errors=True)
    return bad


def report():
    def load(n):
        try:
            with open(os.path.join(OUT, n + ".json")) as f:
                return json.load(f)
        except (OSError, ValueError):
            return []
    s, r, t, u, l = (load(n) for n in ("small", "real", "time", "tune", "llm"))
    say("== Trio on this Mac ==")
    if s:
        bad = [x for x in s if not x["off"] < (0.007 if "cpu" in x["who"] else 0.002) or x["note"]]
        say(f"  made-up layers: {len(s) - len(bad)} of {len(s)} combinations right" + "".join(f"\n    NOT OK: {x['layer']}, {x['engines']}: {100 * x['off']:.2f}% off {x['note']}" for x in bad))
    for x in r:
        say(f"  real layer {x['layer']}, {x['engines']:8} {100 * x['off']:.2f}% from the exact answer {x['note']}")
    for x in t:
        if x["engines"] == "all":
            say(f"  {x['rows']:5} rows, {x['shots']} shot{'s' if x['shots'] > 1 else ' '}: {1000 * x['layer']:.0f} ms a layer" + (f", the current engine {x['now']:.0f} ms: {x['now'] / x['layer'] / 1000:.2f}x" if x.get("now") else ""))
    for x in sorted(u, key=lambda x: x["layer"])[:3]:
        say(f"  setting {x['settings']}: {1000 * x['layer']:.0f} ms a layer")
    for x in l:
        full = 36 / x["layers"]
        say(f"  language model after {x['rows']} tokens: next word's scores {100 * x['differs']:.2f}% from MLX's" + ("" if x["differs"] < 0.03 else "   NOT OK"))
        say(f"    reading them with all 36 layers of an 8B model: MLX {x['mlx'] * full:.1f} s, Trio {x['ours'] * full:.1f} s: {x['mlx'] / x['ours']:.2f}x; the second time, from the SSD: {(x['loaded_s'] + x['rest_s']) * full:.2f} s")
    return 0


if __name__ == "__main__":
    part, rest = sys.argv[1], [int(a) for a in sys.argv[2:]]
    sys.exit(1 if {"numbers": numbers, "small": small, "real": real, "time": lambda: timing(rest), "tune": tune, "llm": lambda: llm(rest), "report": report}[part]() else 0)
