#!/usr/bin/env python3
"""
guess.py - how often is the small layer right that Qwen trained to guess the next words of this model? And how long does the first word take after reading?

    guess.py MODEL [--words 120]
"""
import argparse, json, os, statistics, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..")]
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402

import five, guesser, llm  # noqa: E402

OUT = os.environ.get("TRIO_OUT") or os.path.normpath(os.path.join(HERE, "..", "results", "guess"))
ASK = {"mixed": "Explain in three sentences what a compiler does, then write a short Python function that reverses a list.",
       "code": "Write a Python class for an LRU cache with get and put, with short comments.",
       "story": "Write the opening of a short story about a lighthouse keeper who finds a letter.",
       "email": "Write an email to a customer whose order is late. Friendly, five sentences.",
       "list": "List the planets of the solar system with one surprising fact about each.",
       "numbers": "A shop sells pens at 1.20 and notebooks at 3.50. I buy 7 pens and 4 notebooks and pay with 50. What do I get back? Show every step."}


def say(*a):
    print(*a, flush=True)


def moved():
    """MB this Mac has moved between memory, compressed memory and the SSD so far"""
    try:
        v = {k.strip(): int(x.strip(" .")) for k, x in (l.split(":") for l in subprocess.run(["vm_stat"], capture_output=True, text=True).stdout.splitlines()[1:] if ":" in l)}
        return {k: v.get(n, 0) * 16384 / 1e6 for k, n in dict(read="Pageins", swapped_in="Swapins", swapped_out="Swapouts", unpacked="Decompressions", packed="Compressions").items()}
    except (OSError, ValueError):
        return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--words", type=int, default=120)
    ap.add_argument("--guesser")
    ap.add_argument("--tokens", type=int, default=1024)
    a = ap.parse_args()
    import mlx.core as mx
    from mlx_lm.models.cache import KVCache, make_prompt_cache
    from mlx.utils import tree_flatten
    from mlx_lm.utils import _download, load
    g = llm.writing()
    os.makedirs(OUT, exist_ok=True)
    result = dict(model=a.model)

    def save():
        with open(os.path.join(OUT, "guess.json"), "w") as f:
            json.dump(result, f)

    s = time.perf_counter()
    folder = a.model if os.path.isdir(a.model) else str(_download(a.model))
    model, tok = load(folder)
    k, saved = five.shrink(model)
    say(f"  loaded in {time.perf_counter() - s:.0f} s, {mx.get_active_memory() / 1e9:.1f} GB, {k} matrices with five weights in a byte")
    s = time.perf_counter()
    guess = guesser.load(model, a.guesser, lambda s: say(f"  {s}"), folder, old=True)
    if guess is None:
        return say("  no small layer fits this model")
    lm = model.language_model
    embed, head = lm.model.embed_tokens, getattr(lm, "lm_head", None) or lm.model.embed_tokens.as_linear
    say(f"  the guesser is there after {time.perf_counter() - s:.0f} s, {sum(v.nbytes for _, v in tree_flatten(guess.parameters())) / 1e6:.0f} MB")

    def chances(y):
        """what the model's makers recommend: temperature 1, top_p 0.95, top_k 20"""
        y = y.astype(mx.float32)
        top = mx.sort(mx.topk(y, 20, axis=-1), axis=-1)[..., ::-1]
        p = mx.softmax(top, axis=-1)
        keep = mx.sum((mx.cumsum(p, axis=-1) - p) < 0.95, axis=-1, keepdims=True)
        least = mx.take_along_axis(top, keep - 1, axis=-1)
        return mx.softmax(mx.where(y >= least, y, -mx.inf), axis=-1)

    def write(prompt, n, choose):
        """words, and what the model made of every word"""
        c, words, hs = make_prompt_cache(model), [], []
        h = lm.model(mx.array(prompt)[None], cache=c)
        hs.append(h)
        t = choose(head(h[:, -1:])[0, -1])
        mx.async_eval(t)
        while True:
            h = lm.model(t.reshape(1, 1), cache=c)
            u = choose(head(h)[0, -1])
            mx.async_eval(u, h)
            words.append(t.item())
            hs.append(h)
            if len(words) == n or words[-1] in tok.eos_token_ids:
                return words, mx.concatenate(hs, axis=1)[:, :-1] if len(words) > 1 else hs[0]
            t = u

    def off(tokens, H, start, way):
        """first guesses for all places at once: how many are right? way: the state before or after the last norm; with or without the question"""
        x = mx.array(tokens)
        a0 = 0 if "question" in way else start - 1
        h = H[:, a0:len(tokens) - 2]
        if "before" in way:
            h = h / lm.model.norm.weight.astype(mx.float32)
        y = guess(h.astype(mx.float16), embed(x[None, a0 + 1:len(tokens) - 1]), KVCache())
        return (mx.argmax(head(y[:, start - 1 - a0:])[..., :1 << 16 if "64K" in way else None], axis=-1)[0] == x[start + 1:]).tolist()

    with g.wired_limit(model, [mx.default_stream(mx.default_device())]):
        ways = ("after the norm, with the question", "after the norm, answer only", "before the norm, with the question", "of 64K words, with the question")
        kinds = {}
        for warm in (False, True):
            for kind, q in ASK.items():
                prompt = tok.apply_chat_template([dict(role="user", content=q)], add_generation_prompt=True, **({"enable_thinking": False} if "enable_thinking" in (tok.chat_template or "") else {}))
                mx.random.seed(1)
                s = time.perf_counter()
                words, H = write(prompt, a.words, (lambda y: mx.random.categorical(mx.log(chances(y)))) if warm else (lambda y: mx.argmax(y, axis=-1)))
                s = time.perf_counter() - s
                t, p = list(prompt) + words, len(prompt)
                if len(words) < 8:
                    continue
                one = kinds.setdefault((kind, warm), dict(text=tok.decode(words[:40]), s=s, words=len(words)))
                for way in ways:
                    one[way] = statistics.mean(off(t, H, p, way))
                # as it would be used: three guesses in a row at every place
                c, x, same, rate = KVCache(), mx.array(t), [], []
                y = guess(H[:, :p - 1], embed(x[None, 1:p]), c)
                mx.eval(y, c.state)
                q = time.perf_counter()
                for i in range(p - 1, len(t) - 4):
                    h, ok, ps = H[:, i:i + 1], [], []
                    for d in range(3):
                        h = guess(h, embed(x[None, i + 1 + d:i + 2 + d]), c)
                        z = head(h)[0, -1]
                        ok.append(mx.argmax(z) == x[i + 2 + d])
                        ps.append(mx.minimum(chances(z), chances(head(H[:, i + 1 + d:i + 2 + d])[0, -1])).sum())
                    mx.eval(ok, ps, c.state)
                    c.trim(2)
                    same.append([v.item() for v in ok])
                    rate.append([v.item() for v in ps])
                q = (time.perf_counter() - q) / max(1, 3 * len(same))
                same, rate = np.cumprod(np.array(same, float), 1).mean(0), np.cumprod(np.array(rate), 1).mean(0)
                one.update(same=same.tolist(), rate=rate.tolist(), ms=1000 * q)
                say(f"  {kind:8} {'chosen at random as recommended' if warm else 'always the likeliest word':31} {len(words):3} words. The next 1, 2, 3 are right: {' '.join(f'{100 * v:3.0f}%' for v in same)}; "
                    f"can be used: {' '.join(f'{100 * v:3.0f}%' for v in rate)}; first guess {', '.join(f'{100 * one[w]:.0f}% {w}' for w in ways)}")
                result["kinds"] = {f"{k} {'warm' if w else 'cold'}": v for (k, w), v in kinds.items()}
                save()
        for warm in (False, True):
            v = np.mean([np.array(o["rate" if warm else "same"]) for (k, w), o in kinds.items() if w == warm], 0)
            say(f"  {'as recommended' if warm else 'the likeliest word'}: words for every step of the model with 1, 2 or 3 guesses: {1 + v[0]:.2f} {1 + v[:2].sum():.2f} {1 + v.sum():.2f}")
            result["words a step, " + ("warm" if warm else "cold")] = [1 + v[0], 1 + v[:2].sum(), 1 + v.sum()]
        # how long does a guess take?
        c, h, x, times = KVCache(), H[:, :1], mx.array(t), {}
        for n in (1, 2, 4):
            z = []
            for i in range(12):
                s = time.perf_counter()
                y = guess(H[:, i:i + n], embed(x[None, i:i + n]), c)
                mx.eval(mx.argmax(head(y[:, -1:]), axis=-1))
                z.append(time.perf_counter() - s)
            times[n] = 1000 * statistics.median(z[2:])
        s = []
        for i in range(12):
            q = time.perf_counter()
            mx.eval(mx.argmax(head(H[:, i:i + 1]), axis=-1))
            s.append(time.perf_counter() - q)
        times["head"] = 1000 * statistics.median(s[2:])
        say(f"  a guess takes {times[1]:.1f} ms, after 2 or 4 new words {times[2]:.1f} and {times[4]:.1f} ms; {times['head']:.1f} ms of it to choose from {lm.args.vocab_size} words")
        result["guess_ms"] = {str(k): v for k, v in times.items()}
        save()
    del guess, H
    mx.clear_cache()
    # -------------------------------------------------------------------------------------------------- the first word after reading
    text = tok.encode("\n\n".join(open(os.path.join(HERE, "..", f)).read() for f in ("trio.py", "engine.py")))
    r, first = llm.Reader(model, room=a.tokens + 256), []
    for what, n, let_go in (("let go", a.tokens, True), ("let go", 40, True), ("let go", 40, True), ("kept", a.tokens, False), ("kept", 40, False), ("kept", 40, False)):
        r.tokens = r.tokens[:0]
        r.engine.rest(True)
        at = moved()
        read = r.read(text[:n])["read_s"]
        if let_go:
            r.engine.rest(True)
        c, b, cached, y = r.cache(), moved(), mx.get_cache_memory() / 1e6, mx.array(text[n:n + 1])
        q = time.perf_counter()
        most = mx.device_info().get("max_recommended_working_set_size")
        old = mx.set_wired_limit(most) if most else None
        times = [time.perf_counter() - q]
        for i in range(3):
            q = time.perf_counter()
            y = mx.argmax(model(y[None], cache=c)[0, -1:], axis=-1)
            mx.eval(y)
            times.append(time.perf_counter() - q)
        mx.synchronize()
        if most:
            mx.set_wired_limit(old)
        e = moved()
        first.append(dict(what=what, n=n, read=read, times=times, cached=cached, reading={k: b[k] - at[k] for k in b}, writing={k: e[k] - b[k] for k in e}))
        d = first[-1]
        say(f"  {n:4} tokens read in {read:.2f} s, weights {what:6}: getting ready {times[0]:.2f} s, then words after {' '.join(f'{x:.2f}' for x in times[1:])} s; MB moved while reading: "
            + " ".join(f"{k} {v:.0f}" for k, v in d["reading"].items() if v >= 1) + "; while writing: " + " ".join(f"{k} {v:.0f}" for k, v in d["writing"].items() if v >= 1) + f"; {cached:.0f} MB in MLX's cache")
        result["first"] = first
        save()
    r.close()


if __name__ == "__main__":
    main()
