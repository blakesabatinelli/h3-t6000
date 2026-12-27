#!/usr/bin/env python3
"""
write.py - how fast does the model write when it checks several words at once, and are they still its own words?

    write.py MODEL [--words 120]
"""
import argparse, json, os, statistics, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..")]
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402

import five, llm, once, writer  # noqa: E402

OUT = os.environ.get("TRIO_OUT") or os.path.normpath(os.path.join(HERE, "..", "results", "write"))
ASK = {"mixed": "Explain in three sentences what a compiler does, then write a short Python function that reverses a list.",
       "code": "Write a Python class for an LRU cache with get and put, with short comments.",
       "story": "Write the opening of a short story about a lighthouse keeper who finds a letter.",
       "email": "Write an email to a customer whose order is late. Friendly, five sentences.",
       "list": "List the planets of the solar system with one surprising fact about each.",
       "numbers": "A shop sells pens at 1.20 and notebooks at 3.50. I buy 7 pens and 4 notebooks and pay with 50. What do I get back? Show every step."}


def say(*a):
    print(*a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--words", type=int, default=120)
    ap.add_argument("--guesser")
    a = ap.parse_args()
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache
    g = llm.writing()
    os.makedirs(OUT, exist_ok=True)
    result, bad, f = dict(model=a.model), 0, lambda x: np.array(x.astype(mx.float32), np.float64)

    def save():
        with open(os.path.join(OUT, "write.json"), "w") as h:
            json.dump(result, h)

    m = llm.Model(a.model, store=None, trio_reads=False, guesses=a.guesser, say=lambda s: say(f"  {s}"))
    model, tok, steps = m.model, m.tok, m.prompts.steps
    if steps is None:
        sys.exit("this model cannot check several words in one step yet")
    small = steps.guesser
    say(f"  {mx.get_active_memory() / 1e9:.1f} GB; guesses {'from the small layer' if small is not None else 'only from the text itself: no small layer'}; the matrix that chooses is {type(steps.head).__name__}")
    ways = dict(ternary=five.WAYS, once=once.WAYS, measured=os.path.exists(five.MEASURED))
    result.update(ways=ways, taste=llm.taste(m.folder))

    def ask(q):
        return m.tokens([dict(role="user", content=q)])

    def run(prompt, how, choose=None, rows=None, words=None):
        """how: "one" word at a time as mlx_lm does it, or "several". Gives the words, words a second and the steps"""
        c, out, first, count = make_prompt_cache(model), [], None, {}
        model(mx.array(prompt[:-1])[None], cache=c)
        mx.eval([x.state[:2] for x in c])
        more = dict(max_tokens=words or a.words, sampler=llm.sampler(**(choose or {})), prompt_cache=c)
        last = mx.array(prompt[-1:])
        end = set(tok.eos_token_ids)
        with g.wired_limit(model, [mx.default_stream(mx.default_device())]):
            for w, _ in (llm.PLAIN(last, model, **more) if how == "one" else writer.write(last, model, steps=steps, before=prompt[:-1], rows=rows, count=count, **more)):
                first = first or time.perf_counter()
                out.append(int(w))
                if out[-1] in end:
                    break
            s = time.perf_counter() - first
        return out, (len(out) - 1) / max(s, 1e-9), count.get("steps", len(out))

    # -------------------------------------------------------------------------------------------------- the same scores?
    # the model writes a text word by word; then the same words four at a time, every one of them right: what does it say after each of them?
    prompt = ask(ASK["mixed"])
    text, slow, _ = run(prompt, "one")
    n = len(text) // 4 * 4 - 1
    c = make_prompt_cache(model)
    model(mx.array(prompt[:-1])[None], cache=c)
    want = []
    for w in ([prompt[-1]] + text)[:n + 1]:
        want.append(f(model(mx.array([[w]]), cache=c)[0, -1]))
    c = make_prompt_cache(model)
    model(mx.array(prompt[:-1])[None], cache=c)
    mx.eval([x.state[:2] for x in c])

    state, got = steps.take(c), []
    words = mx.array(([prompt[-1]] + text)[:n + 1], mx.int32)
    for i in range(0, n + 1, 4):
        r = writer.Round(steps, writer.Sure(), words[i:i + 4], None, state, mx.array(0)).go()
        state = r.state
        got.extend(f(r.y))
    off = [np.linalg.norm(x - y) / np.linalg.norm(y) for x, y in zip(got, want)]
    first = [int(x.argmax()) == int(y.argmax()) for x, y in zip(got, want)]
    close = [float(y.max() - y[int(x.argmax())]) for x, y, z in zip(got, want, first) if not z]
    ok = statistics.median(off) < 0.02 and all(x < 0.5 for x in close)
    bad += not ok
    say(f"  four words at a time or one: scores differ by {100 * statistics.median(off):.2f}% (at most {100 * max(off):.2f}%), the same first choice {sum(first)} of {len(first)} times"
        + (f", otherwise it was as good as a tie ({', '.join(f'{x:.2f}' for x in close)} apart, of about {np.mean([y.max() - y.mean() for y in want]):.0f})" if close else "") + ("" if ok else "   NOT OK"))
    result.update(off=off, same_first=first, close=close)
    del c, state, got, want, r
    steps.keys = steps.mine = None
    save()

    # -------------------------------------------------------------------------------------------------- how long do the parts take?
    def clock(make, least=0.25):
        """ms, one after the other"""
        times = []
        while len(times) < 4 or sum(times[1:]) < least:
            q = time.perf_counter()
            mx.eval(make())
            times.append(time.perf_counter() - q)
        return 1000 * statistics.median(times[1:])

    H, parts = steps.lm.args.hidden_size, {}
    c = make_prompt_cache(model)
    model(mx.array(prompt)[None], cache=c)
    mx.eval([x.state[:2] for x in c])
    state = steps.take(c)
    for rows in (1, 2, 3, 4, 8, 12):
        w = mx.array((prompt * 12)[:rows], mx.int32)
        hidden = mx.random.normal((1, rows, H)).astype(mx.float16)
        mx.eval(w, hidden)

        def step():
            h, s = steps.step(w, state)
            return [h] + [x for l in s.linear for x in (l[0], l[1], *l[2])] + [x for kv in steps.keys for x in kv]
        parts[rows] = dict(model=clock(step), choose=clock(lambda: steps.head(hidden)))
        if small is not None:
            parts[rows]["small"] = clock(lambda: steps.think(hidden, w, mx.array(0)))
    look, five.Ternary.__call__ = five.Ternary.__call__, lambda q, x: mx.broadcast_to(x[..., :1] * 0, (*x.shape[:-1], q.N))
    for rows in (1, 4):                                                  # the same without the big matrices
        w = mx.array((prompt * 12)[:rows], mx.int32)
        parts[rows]["rest"] = clock(step)
    five.Ternary.__call__ = look
    build = []
    for _ in range(6):
        q = time.perf_counter()
        r = writer.Round(steps, writer.Choice(), mx.array(prompt[:4], mx.int32), None, state, mx.array(0))
        r = r.after(writer.Choice(), 4 if small is not None else 1)
        build.append(1000 * (time.perf_counter() - q) / 2)
        q = time.perf_counter()
        r.go()
        result["submit_ms"] = 1000 * (time.perf_counter() - q)
        mx.eval(r.said)
    if small is not None:
        result["guess_ms"] = clock(lambda: steps.short(steps.think(hidden[:, :1], w[:1], mx.array(0))))
    result.update(parts=parts, build_ms=statistics.median(build))
    del c, state, r
    steps.keys = steps.mine = None
    say("  ms for a step of so many words: " + ", ".join(f"{r}: {p['model']:.0f} + {p['choose']:.1f} to choose" for r, p in parts.items()))
    say(f"  without the big matrices {parts[1]['rest']:.1f} ms for 1 word, {parts[4]['rest']:.1f} for 4; Python needs {result['build_ms']:.0f} ms to write a step down and {result['submit_ms']:.0f} to hand it over"
        + (f"; the small layer {parts[1]['small']:.1f} ms, for 4 words {parts[4]['small']:.1f}, a guess {result['guess_ms']:.1f}" if small is not None else ""))
    save()

    # -------------------------------------------------------------------------------------------------- how fast does it write?
    taste, speeds = llm.taste(m.folder), {}
    fixed = (2, 3, 4) if small is not None else ()
    for name, q in ASK.items():
        prompt, line = ask(q), []
        plain, one, _ = run(prompt, "one")
        speeds[name] = dict(one=one, words=len(plain))
        for rows in (*fixed, None):
            out, speed, k = run(prompt, "several", rows=rows)
            same = next((i for i in range(min(len(out), len(plain))) if out[i] != plain[i]), min(len(out), len(plain)))
            speeds[name][str(rows or "free")] = dict(speed=speed, steps=k, words=len(out), same=same)
            line.append(f"{rows or 'as it likes'}: {speed:.1f} ({len(out) / k:.2f} a step)")
        out, speed, k = run(prompt, "several", choose=taste)
        speeds[name]["taste"] = dict(speed=speed, steps=k, words=len(out))
        say(f"  {name:8} {len(plain):3} words, one at a time {one:.1f} tokens/s; checking " + ", ".join(line) + f"; chosen at random as recommended {speed:.1f} ({len(out) / k:.2f}); the same words "
            + (f"for {speeds[name]['free']['same']} of {len(plain)}" if speeds[name]["free"]["same"] < len(plain) else "to the end"))
        result["speeds"] = speeds
        save()
    # -------------------------------------------------------------------------------------------------- does room for a long talk cost time?
    prompt, rows, take = ask(ASK["mixed"]), 4 if small is not None else None, steps.take
    ms = []
    for more in (512, 8192, 512, 8192):
        steps.take = lambda cache: take(cache, more)
        q = time.perf_counter()
        out, speed, k = run(prompt, "several", rows=rows)
        ms.append(1000 * (len(out) - 1) / speed / max(k - 1, 1))
    steps.take = take
    result["room"] = ms
    say(f"  a step with room for 512 more words: {ms[0]:.1f} and {ms[2]:.1f} ms, with room for 8,192: {ms[1]:.1f} and {ms[3]:.1f} ms")
    save()
    mean = lambda key: len(ASK) / sum(1 / (s[key]["speed"] if isinstance(s[key], dict) else s[key]) for s in speeds.values())
    # -------------------------------------------------------------------------------------------------- a text that repeats itself
    source = "\n".join(open(os.path.join(HERE, "..", "writer.py")).read().split("\n")[30:75])
    prompt = ask(f"Repeat this code exactly, without any changes:\n\n```python\n{source}\n```")
    n = min(len(tok.encode(source)), 400)
    plain, one, _ = run(prompt, "one", words=n)
    out, speed, k = run(prompt, "several", words=n)
    result["repeat"] = dict(one=one, speed=speed, steps=k, words=len(out), same=next((i for i in range(min(len(out), len(plain))) if out[i] != plain[i]), min(len(out), len(plain))))
    say(f"  repeating {len(plain)} words of code: one at a time {one:.1f} tokens/s, with guesses {speed:.1f} ({len(out) / k:.2f} a step); the same words " + ("to the end" if out == plain else f"for {result['repeat']['same']} of {len(plain)}"))
    result["mean"] = {k: mean(k) for k in ("one", "free", "taste")}
    save()
    v = result["mean"]
    say(f"  == on average: one word at a time {v['one']:.1f} tokens/s, with guesses {v['free']:.1f} = {v['free'] / v['one']:.2f}x, chosen at random as recommended {v['taste']:.1f} = {v['taste'] / v['one']:.2f}x; repeating {speed:.1f} = {speed / one:.2f}x"
        + ("" if not bad else "   BUT NOT OK, see above"))
    return bad


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
