#!/usr/bin/env python3
"""
model.py - a real model on this Mac: does Trio remember the same as mlx_lm after reading, does it write the same words, and how fast are both?

    model.py MODEL [--tokens 2048]        a folder or a name on Hugging Face
"""
import argparse, importlib, json, os, statistics, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..")]
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402

import five, llm, trio  # noqa: E402

OUT = os.environ.get("TRIO_OUT") or os.path.normpath(os.path.join(HERE, "..", "results", "model"))


def say(*a):
    print(*a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--tokens", type=int, default=2048)
    ap.add_argument("--few", type=int, default=512)
    ap.add_argument("--rows", type=int, default=2048)
    ap.add_argument("--words", type=int, default=60)
    a = ap.parse_args()
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.utils import load
    g = llm.writing()
    os.makedirs(OUT, exist_ok=True)
    result, start, bad = dict(model=a.model), time.perf_counter(), 0

    def save():
        with open(os.path.join(OUT, "model.json"), "w") as f:
            json.dump(result, f)

    folder = a.model if os.path.isdir(a.model) else importlib.import_module("mlx_lm.utils")._download(a.model)
    model, tok = load(str(folder))
    say(f"  loaded in {time.perf_counter() - start:.0f} s, {mx.get_active_memory() / 1e9:.1f} GB")
    text = "\n\n".join(open(os.path.join(HERE, "..", f)).read() for f in ("trio.py", "engine.py"))
    t = np.array(tok.encode(text)[:a.tokens + 1], np.int64)
    few = t[:min(a.few, len(t) - 1) + 1]
    carries = [hasattr(c, "cache") for c in make_prompt_cache(model)]
    f = lambda x: np.array(x.astype(mx.float32), np.float64)

    def by_mlx(t, piece=2048):
        c, ids, s = make_prompt_cache(model), mx.array(t)[None], time.perf_counter()
        for at in range(0, len(t), piece):
            model(ids[:, at:at + piece], cache=c)
            mx.eval([x.state[:2] for x in c])
            mx.clear_cache()
        return c, time.perf_counter() - s

    def memory(c, n):
        """what the layers remember, as numbers"""
        return [[f(x) for x in y.state[0]] if carry else [f(x[:, :, :n]) for x in y.state[:2]] for y, carry in zip(c, carries)]

    def scores(c, t):
        return f(model(mx.array(t[-1:])[None], cache=c)[0, -1])

    def off(x, y):
        return float(np.linalg.norm(x - y) / max(np.linalg.norm(y), 1e-30))

    def layers(got, want):
        return [max(off(x, y) for x, y in zip(p, q)) for p, q in zip(got, want)]

    ask = tok.apply_chat_template([dict(role="user", content="Explain in three sentences what a compiler does, then write a short Python function that reverses a list.")], add_generation_prompt=True,
                                  **({"enable_thinking": False} if "enable_thinking" in (tok.chat_template or "") else {}))
    again = tok.apply_chat_template([dict(role="user", content="Write down the first 40 lines of this file again, exactly:\n\n" + tok.decode(t[:500].tolist()))], add_generation_prompt=True,
                                    **({"enable_thinking": False} if "enable_thinking" in (tok.chat_template or "") else {}))

    def write(prompt, ahead=False, cache=None):
        """words, words a second, seconds until the first one"""
        c = cache or by_mlx(np.array(prompt[:-1]))[0]
        words, count, first, s = [], {}, None, time.perf_counter()
        gen = llm.write(mx.array(prompt[-1:]), model, before=prompt[:-1], max_tokens=a.words, prompt_cache=c, count=count) if ahead else llm.PLAIN(mx.array(prompt[-1:]), model, max_tokens=a.words, prompt_cache=c)
        with g.wired_limit(model, [mx.default_stream(mx.default_device())]):
            for w, _ in gen:
                first = first or time.perf_counter()
                words.append(int(w))
        return words, (len(words) - 1) / (time.perf_counter() - first), first - s

    # -------------------------------------------------------------------------------------------------- the model as it is
    n = len(few) - 1
    c, _ = by_mlx(few[:-1])
    want, said = memory(c, n), scores(c, few)
    c, _ = by_mlx(few[:-1], max(n // 4, 1))
    each, noise = layers(memory(c, n), want), off(scores(c, few), said)
    say(f"  MLX against itself after {n} tokens, read in smaller pieces: scores {100 * noise:.2f}% off, layers {100 * statistics.median(each):.2f}% (the worst {100 * max(each):.2f}%)")
    c, theirs = by_mlx(t[:-1])
    said_all = scores(c, t)
    del c
    words, speed, _ = write(ask)
    result.update(noise=noise, noise_layers=each, mlx=theirs, writing=speed)
    say(f"  as it is: reading {len(t) - 1} tokens {(len(t) - 1) / theirs:.0f} tokens/s, writing {speed:.1f} tokens/s")
    save()
    # -------------------------------------------------------------------------------------------------- five weights in a byte
    s = time.perf_counter()
    k, saved = five.shrink(model)
    s = time.perf_counter() - s
    if k:
        c, few_s = by_mlx(few[:-1], 128)
        o, w = layers(memory(c, n), want), off(scores(c, few), said)
        new, speed2, _ = write(ask)
        same = next((i for i in range(min(len(words), len(new))) if words[i] != new[i]), min(len(words), len(new)))
        ok = w < max(0.05, 3 * noise)
        bad += not ok
        say(f"  {k} matrices with five weights in a byte: {saved / 1e9:.2f} GB less, {s:.1f} s; scores {100 * w:.2f}% off, layers {100 * statistics.median(o):.2f}% (the worst {100 * max(o):.2f}%) {'' if ok else '  NOT OK'}")
        say(f"  writing {speed2:.1f} tokens/s = {speed2 / speed:.2f}x; {'the same words' if new == words else f'the same for {same} of {len(words)} words'}; reading 128 at a time {n / few_s:.0f} tokens/s")
        result.update(shrunk=dict(n=k, saved=saved, s=s, scores=w, layers=o, writing=speed2, same=same, few_s=few_s))
        c, _ = by_mlx(few[:-1])
        times = {}
        for rows in (1, 2, 3, 5, 8, 16):                                 # a few words at once, as when it looks ahead
            x = []
            for i in range(6):
                q = time.perf_counter()
                mx.eval(model(mx.array(np.resize(few, 96)[i * rows:(i + 1) * rows])[None], cache=c)[0, -1])
                x.append(time.perf_counter() - q)
            times[rows] = 1000 * statistics.median(x[1:])
        say("  ms for a step of so many words: " + ", ".join(f"{r}: {v:.0f}" for r, v in times.items()))
        result["step_ms"] = times
        del c, new
        save()
    # -------------------------------------------------------------------------------------------------- Trio reads: is it right?
    s = time.perf_counter()
    r = llm.Reader(model, room=a.tokens + 256, rows=a.rows)
    say(f"  Trio is ready after {time.perf_counter() - s:.1f} s; {r.m.count} layers, {sum(r.m.carries)} of them with a memory; {r.engine.lib.trio_copied(r.engine.h) / 1e6:.0f} MB of weights had to be copied")

    def read(t, engines="all"):
        r.tokens = r.tokens[:0]
        return r.read(t, engines)["read_s"]

    result["right"] = {}
    for engines in ("gpu", "cpu", "gpu+ane", "all"):
        try:
            read(few[:-1], engines)
        except trio.TrioError as e:
            say(f"  {engines:8} {e}")
            bad += 1
            continue
        c = r.cache()
        o, new = layers(memory(c, n), want), scores(c, few)
        note = r.engine.lib.trio_error(r.engine.h).decode()
        ok = off(new, said) < max(0.05, 3 * noise) and new.argmax() == said.argmax() and not note
        bad += not ok
        result["right"][engines] = dict(scores=off(new, said), layers=o, first=int(new.argmax()), want=int(said.argmax()), note=note)
        say(f"  {engines:8} scores {100 * off(new, said):.2f}% off, layers {100 * statistics.median(o):.2f}% (the worst {100 * max(o):.2f}%, layer {int(np.argmax(o)) + 1}), {'the same' if new.argmax() == said.argmax() else 'NOT the same'} next word {'' if ok else '  NOT OK '}{note}")
        del c
        save()
    del want
    # -------------------------------------------------------------------------------------------------- how fast?
    n, runs = len(t) - 1, []
    for what in ("held again", "held again", "never let go", "never let go", "not held"):
        if what == "never let go":
            rest, r.engine.rest = r.engine.rest, lambda: None
        if what == "not held":
            r.engine.rest()
            os.environ["TRIO_NOT_HELD"] = "1"
        runs.append((what, read(t[:-1]), r.engine.lib.trio_held(r.engine.h)))
        if what == "never let go":
            r.engine.rest = rest
        if what != "not held":
            busy, speeds, parts, events = {"/".join(k): v for k, v in r.job.report()[1].items()}, r.engine.speeds(), r.engine.cpu_times(), [e for e in r.job.events()]
        say(f"  reading {n} tokens, memory {what:12}: {runs[-1][1]:.2f} s ({n / runs[-1][1]:.0f} tokens/s), of which {runs[-1][2]:.2f} s to get the memory ready")
    os.environ.pop("TRIO_NOT_HELD", None)
    got = scores(r.cache(), t)
    best = min(x[1] for x in runs)
    ok = off(got, said_all) < max(0.05, 3 * noise) and got.argmax() == said_all.argmax()
    bad += not ok
    result.update(tokens=n, runs=runs, differs=off(got, said_all), busy=busy, speeds=speeds, cpu_parts=parts)
    with open(os.path.join(OUT, "events.json"), "w") as x:
        json.dump(events, x)
    save()
    say(f"  the best is {theirs / best:.2f}x of MLX as it is; scores {100 * off(got, said_all):.2f}% off, {'the same' if got.argmax() == said_all.argmax() else 'NOT the same'} next word {'' if ok else '  NOT OK'}")
    say("  busy: " + ", ".join(f"{k} {100 * v:.0f}%" for k, v in busy.items()) + "; TFLOPS " + "  ".join(f"{k} {v[0]:.1f} products {v[1]:.1f} attention" for k, v in speeds.items()) + "; the CPU's seconds: " + " ".join(f"{x:.2f}" for x in parts))
    short = {k: min(read(t[:k]) for _ in range(2)) for k in (32, 64, 128, 256, 512, 1024) if k < n}
    say("  shorter ones: " + ", ".join(f"{k} tokens {s:.2f} s ({k / s:.0f}/s)" for k, s in short.items()))
    result["short"] = short
    # -------------------------------------------------------------------------------------------------- and then it writes
    for what, prompt, ahead in (("after Trio has read the question", ask, False), ("something that repeats the text, one word at a time", again, False), ("the same, looking ahead", again, True)):
        r.tokens = r.tokens[:0]
        r.read(prompt[:-1])
        w, speed, first = write(prompt, ahead, r.cache())
        result.setdefault("then", {})[what] = dict(speed=speed, first=first, words=w)
        say(f"  writing {what}: {speed:.1f} tokens/s, the first word after {first:.2f} s")
    x, y = (result["then"][k]["words"] for k in list(result["then"])[1:])
    say(f"  looking ahead gives {'the same words' if x == y else 'other words from word %d on' % next((i for i in range(min(len(x), len(y))) if x[i] != y[i]), min(len(x), len(y)))}")
    save()
    say(f"  memory: {mx.get_active_memory() / 1e9:.1f} GB in use, {mx.get_peak_memory() / 1e9:.1f} GB at most")
    r.close()
    return bad


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
