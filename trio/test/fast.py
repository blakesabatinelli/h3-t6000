#!/usr/bin/env python3
"""
fast.py - writing with the real model: few GPU programs a layer (step.py), the processor's part of every product (share.py). Finds out how much of a
product the processor should take on this Mac, keeps it (build/ways.json), and compares: the same words? How fast?

    fast.py MODEL [--words 160] [--no-tuning]
"""
import argparse, json, os, sys, time, traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), HERE]
sys.dont_write_bytecode = True

OUT = os.environ.get("TRIO_OUT") or os.path.normpath(os.path.join(HERE, "..", "results", "fast"))
ASK = {"code": "Write a Python class for an LRU cache with get and put, with short comments.",
       "story": "Write the opening of a short story about a lighthouse keeper who finds a letter.",
       "mixed": "Explain in three sentences what a compiler does, then write a short Python function that reverses a list."}
# how it was before: these ways to multiply, MLX looks back, every small thing a program of its own
BEFORE = [[1, "full", 1, 8, 9, True], [2, "full", 2, 16, 9, False], [4, "three", 4, 16, 9, False], [11, "three", 4, 16, 17, False], [64, "three", 4, 8, 25, False]]
ROWS = (1, 2, 3, 4, 8)


def say(*a):
    print(*a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--words", type=int, default=160)
    ap.add_argument("--long", type=int, default=12288)
    ap.add_argument("--no-tuning", action="store_true")
    a = ap.parse_args()
    import mlx.core as mx
    import five, llm, recall, share, writer
    from mlx_lm.models.cache import KVCache, make_prompt_cache
    g = llm.writing()
    os.makedirs(OUT, exist_ok=True)
    result, table = dict(model=a.model), {}

    def save():
        with open(os.path.join(OUT, "fast.json"), "w") as h:
            json.dump(result, h)

    m = llm.Model(a.model, store=None, trio_reads=False, say=lambda s: say(f"  {s}"))
    model, tok, steps = m.model, m.tok, m.prompts.steps
    if steps is None or not steps.fused:
        sys.exit("  this model's steps cannot be put into few programs" + (f": {steps.why[:3000]}" if steps else ""))
    fused, the, ways, back, units = steps.fused, steps.fused.share, five.WAYS, recall.WAYS, steps.fused.units
    few, glance = steps.few, steps.glance
    all_ = ("before", "few programs") + ("whole numbers",) * bool(units) + ("processor",) * bool(the)
    say(f"  {mx.get_active_memory() / 1e9:.1f} GB; looking back: {'recall.py, ' + recall.TWO_OF[0] if recall.WORKS else 'MLX'}; the processor " + (f"helps with {the.threads} threads" if the else f"does NOT help: {steps.why[:3000]}"))

    def keep(**what):
        """for all programs on this Mac"""
        try:
            old = json.load(open(five.MEASURED))
        except (OSError, ValueError):
            old = {}
        with open(five.MEASURED, "w") as h:
            json.dump({**old, **what}, h)

    def how(which):
        """before; few programs; whole numbers: that and whole.py; processor: all that and the processor's part. The last one also chooses words with glance.py"""
        steps.fused, fused.share = (None if which == "before" else fused), (the if which == "processor" else None)
        five.WAYS, recall.WAYS = (BEFORE, [[4, 0, 0]]) if which == "before" else (ways, back)
        fused.units = units if which in ("whole numbers", "processor") else None
        steps.glance = glance if which == all_[-1] else None

    def ask(q):
        return m.tokens([dict(role="user", content=q)])

    def alone(part):
        """if a part of this test fails, the others still run"""
        try:
            with g.wired_limit(model, [mx.default_stream(mx.default_device())]):
                part()
        except Exception as e:
            say(f"  {part.__name__}: {type(e).__name__}: {str(e)[:1500]}\n    " + "    ".join(traceback.format_exc().splitlines(True)[-6:]))
            result.setdefault("failed", {})[part.__name__] = str(e)
        how(all_[-1])
        steps.keys = steps.mine = steps.going = None
        mx.clear_cache()
        save()

    # -------------------------------------------------------------------------------------------------- how long is a step?
    words = mx.array((ask(ASK["mixed"]) * 8)[:12], mx.int32)

    def begin(n):
        """a talk: a real short one, or n made-up keys and values"""
        c = make_prompt_cache(model)
        if not n:
            model(mx.array(ask(ASK["mixed"]))[None], cache=c)
        else:
            layer = next(l for l in steps.layers if not l.is_linear).self_attn
            for x in c:
                if isinstance(x, KVCache):
                    x.state = (*(mx.random.normal((1, layer.num_key_value_heads, n, layer.head_dim)).astype(mx.float16) for _ in range(2)), n)
        mx.eval([x.state[:2] for x in c])
        state = steps.take(c, 1024)
        steps.known = int(state.at.item())
        return state

    def clock(rows, state, n=6, times=2, learn=False):
        """ms for a step, one after the other as in writing: the next one is on its way before this one is done, and its words come from this one"""
        best, one = [], mx.array(1)
        for _ in range(times):
            q, now, w = time.perf_counter(), state, words[:rows]
            for _ in range(n):
                h, new = steps.step(w, now)
                new.at, new.count, w = now.at + 1, one, words[:rows] + (h[0, 0, 0] > 1e9)
                mx.async_eval(w, h, *new.arrays(), *(x for kv in steps.keys for x in kv))
                if learn and now is not state:
                    mx.eval(now.arrays())
                    fused.share.learn(rows, every=1)
                now = new
            mx.eval(w, h, new.arrays())
            best.append((time.perf_counter() - q) / n)
        if fused.share and fused.share.lost():
            say(f"    the processor was too late: {fused.share.state()}")
            fused.share.forget()
            return float("inf")
        return 1000 * min(best)

    def a_step():
        say(f"  the programs were compiled in {steps.warm():.1f} s")
        for which in all_:
            how(which)
            state = begin(0)                                             # each keeps what waits in its own way
            for rows in ROWS:
                clock(rows, state, 2, 1)                                 # the programs are compiled
                table.setdefault(rows, {})[which] = clock(rows, state)
        for rows in ROWS:
            say(f"  a step of {rows} word{'s' * (rows > 1)}: " + ", ".join(f"{k} {v:.1f} ms" for k, v in table[rows].items()) + " (its part is a guess)" * bool(the))
        result["steps"] = table
    alone(a_step)

    # -------------------------------------------------------------------------------------------------- how much is the processor's?
    def the_processor():
        """the more it does, the less is left for the GPU; but what it reads from memory, the GPU cannot read. So nothing helps but trying: one kind of product
        after the other is shared in another way, and what makes a whole step faster stays"""
        state, kinds, none = begin(0), share.KINDS, [0] * len(share.KINDS)

        def use(rows, blocks):
            fused.share = the if any(blocks) else None
            the.part[rows] = [b / the.total[k] if the.total[k] else 0.0 for b, k in zip(blocks, kinds)]
            the.take.pop(rows, None)

        def ms(rows, blocks, times=2):
            use(rows, blocks)
            clock(rows, state, 2, 1)
            t = clock(rows, state, max(2, 24 // rows), times)
            fused.share = the
            return t

        def saved(rows, new, old, turns=1):
            """ms that a step gets faster. They take turns: a Mac that gets warmer or busier must not decide"""
            v = []
            for _ in range(turns):
                a_, b, c, d = (ms(rows, way) for way in (old, new, new, old))
                v.append((a_ + d - b - c) / 2 if max(b, c) < float("inf") else -1.0)
            return sorted(v)[turns // 2]

        def climb(rows, here):
            for size in (32, 16, 8):
                for i, k in enumerate(kinds):
                    for d in (size, -size):
                        while True:
                            new = list(here)
                            new[i] = max(0, min(the.most[k], here[i] + d))
                            if new == here or saved(rows, new, here) < 0.1 or saved(rows, new, here, 3) < 0.05:
                                break
                            here = new
            return here
        blocks = lambda part: [min(the.most[k], round(p * the.total[k])) for p, k in zip(part, kinds)]
        four, kept = climb(4, blocks(the.best(4))), []
        for threads in (the.threads - 1, the.threads + 1):
            now = the.threads
            before = ms(4, four, 6)
            the.start(threads)
            if ms(4, four, 6) > before - 0.2:
                the.start(now)
        for rows, until in ((1, 1), (2, 2), (4, 4), (8, 12)):
            here = four if rows == 4 else blocks(the.best(rows))
            if rows == 8:
                here = climb(rows, here)
            elif rows < 4 and not any(here):
                here = [b // 2 for b in four]
            if saved(rows, here, none, 3) < 0.1:
                here = none
            kept.append([until, *(round(b / the.total[k], 4) if the.total[k] else 0.0 for b, k in zip(here, kinds))])
            table.setdefault(rows, {})["learned"] = ms(rows, here, 4)
            say(f"    {rows} word{'s' * (rows > 1)}: {table[rows]['learned']:.1f} ms with {the.threads} threads, {ms(rows, none, 4):.1f} without; the processor's part {', '.join(f'{100 * p:.0f}% of {k}' for k, p in zip(kinds, kept[-1][1:]))}")
        result.update(share=kept, threads=the.threads, look=the.look, patience=the.patience)
        share.TAKE[:] = kept
        keep(share=kept, threads=the.threads)
        the.part.clear()
        the.take.clear()
        clock(4, state, 4, 1)
        result["notes"] = the.notes(4 * len(the.products))               # when the processor had an input, and when it was done: product, rows, seconds
    if the and not a.no_tuning:
        alone(the_processor)

    # -------------------------------------------------------------------------------------------------- after a long talk
    def a_long_talk():
        line = {}
        for which in all_:
            how(which)
            state = begin(a.long)
            for rows in (1, 4):
                clock(rows, state, 2, 1)
                line.setdefault(rows, {})[which] = clock(rows, state)
        for rows in (1, 4):
            say(f"  after {a.long} words, a step of {rows}: " + ", ".join(f"{k} {v:.1f} ms" for k, v in line[rows].items()))
        result["long"] = line
    alone(a_long_talk)

    # -------------------------------------------------------------------------------------------------- what else is there in a step?
    def the_rest():
        """whole steps as in writing, always four words: with everything, and with less and less of what comes after the layers"""
        how(all_[-1])
        choice, line = writer.Choice(), {}

        def rounds(what, n=8):
            state, last, best = begin(0), words[:4], []
            pairs = mx.array(0)
            for _ in range(3):
                q, now, w, at, hidden, said = time.perf_counter(), state, last, pairs, None, None
                for i in range(n):
                    h, new = steps.step(w, now)
                    new.at, new.count, extra = now.at + 1, mx.array(1), []
                    if what == "layers":
                        w = words[:4] + (h[0, 0, 0] > 1e9)
                    else:
                        y = steps.look(h, choice)
                        said, right = choice.check(y, w[1:], None)
                        w = mx.minimum(said, 0) + words[:4]
                        if what != "and the words":
                            extra.append(y.score(said) - y.all() if steps.glance else mx.take_along_axis(y.astype(mx.float32), said[:, None], axis=1)[:, 0] - mx.logsumexp(y.astype(mx.float32), axis=-1))
                        if what == "and guesses" and steps.guesser is not None:
                            g = steps.think(h, said, at, right.reshape(1))
                            found = [steps.guess(choice, g)[0]]
                            for j in range(2):
                                g = steps.think(g, found[-1], at + 1 + j)
                                found.append(steps.guess(choice, g)[0])
                            w = mx.minimum(mx.concatenate([said[:1], *found]), 0) + words[:4]
                            extra += steps.mine
                            at = at + 1
                    mx.async_eval(w, h, *extra, *new.arrays(), *(x for kv in steps.keys for x in kv))
                    now = new
                mx.eval(w)
                best.append((time.perf_counter() - q) / n)
            return 1000 * min(best)
        for what in ("layers", "and the words", "and how likely", "and guesses"):
            line[what] = rounds(what)
        say("  a step of 4 words: " + ", ".join(f"{k} {v:.1f} ms" for k, v in line.items()))
        result["rest"] = line
    alone(the_rest)

    # -------------------------------------------------------------------------------------------------- writing
    def write(prompt, which, n, choose=None):
        c, out, first, count, end = make_prompt_cache(model), [], None, {}, set(tok.eos_token_ids)
        writer.HEARS, steps.few = which == all_[-1], few if which == all_[-1] else None      # now the small layer knows the question too, and looks at fewer words
        if not writer.HEARS:
            model(mx.array(prompt[:-1])[None], cache=c)
            mx.eval([x.state[:2] for x in c])
            prompt, before = prompt[-1:], prompt[:-1]
        else:
            before = []
        last, more = mx.array(prompt), dict(max_tokens=n, sampler=llm.sampler(**(choose or {})), prompt_cache=c, prefill_step_size=llm.PIECE)
        how(which if which != "one" else "before")
        steps.pace = writer.Pace(writer.MOST if steps.guesser is not None else 1)
        for w, _ in (llm.PLAIN(last, model, **more) if which == "one" else writer.write(last, model, steps=steps, before=before, count=count, light=True, **more)):
            first = first or time.perf_counter()
            out.append(int(w))
            if out[-1] in end:
                break
        return out, (len(out) - 1) / max(time.perf_counter() - first, 1e-9), count.get("steps", len(out))

    def same(x, y, prompt):
        n = next((i for i in range(min(len(x), len(y))) if x[i] != y[i]), min(len(x), len(y)))
        if n in (len(x), len(y)):
            return "to the end" if n == len(x) == len(y) else f"for {n} of {len(y)}"
        how("before")                                                    # how sure was the model of this word?
        c = make_prompt_cache(model)
        s = model(mx.array(prompt + y[:n])[None], cache=c)[0, -1].astype(mx.float32)
        order = mx.argsort(-s)[:2].tolist()
        return f"for {n} of {len(y)}, then the other of two it finds " + (f"as good: {abs((s[y[n]] - s[x[n]]).item()):.3f} apart" if {x[n], y[n]} == set(order) else f"NOT the best: {abs((s[y[n]] - s[x[n]]).item()):.3f} apart")

    def writing():
        best, speeds = all_[-1], {}
        source = "\n".join(open(os.path.join(HERE, "..", "writer.py")).read().split("\n")[30:75])
        asks = {**{k: ask(q) for k, q in ASK.items()}, "repeat": ask(f"Repeat this code exactly, without any changes:\n\n```python\n{source}\n```")}
        for name, prompt in asks.items():
            n = a.words if name != "repeat" else 300
            plain, one, _ = write(prompt, "one", n) if name in ("code", "repeat") else (None, 0, 0)
            old, was, k0 = write(prompt, "before", n)
            new, now, k1 = write(prompt, best, n)
            speeds[name] = dict(one=one, before=was, now=now, steps=[k0, k1], words=[len(old), len(new)])
            say(f"  {name:6} {len(new):3} words: {f'one at a time {one:.1f}, ' if one else ''}before {was:.1f}, now {now:.1f} tokens/s = {now / was:.2f}x ({len(new) / k1:.2f} words and {1000 * len(new) / now / k1:.0f} ms a step, before {len(old) / k0:.2f} and "
                f"{1000 * len(old) / was / k0:.0f}); the same words {same(new, plain or old, prompt)}")
            result["speeds"] = speeds
            save()
        out, chosen, k = write(asks["code"], best, a.words, llm.taste(m.folder))
        speeds["code, at random as recommended"] = dict(now=chosen, steps=k, words=len(out))
        if the:                                                          # while writing the parts have changed so that nobody waits
            result["learned"], result["waited_us"] = the.part, the.waited
        mean = lambda key: len(ASK) / sum(1 / speeds[s][key] for s in ASK)
        say(f"  == before {mean('before'):.1f}, now {mean('now'):.1f} tokens/s on average = {mean('now') / mean('before'):.2f}x; repeating {speeds['repeat']['before']:.1f}, now {speeds['repeat']['now']:.1f}; code chosen at random as recommended {chosen:.1f}")
    alone(writing)
    writer.HEARS, steps.few = True, few
    return bool(result.get("failed"))


if __name__ == "__main__":
    sys.exit(main())
