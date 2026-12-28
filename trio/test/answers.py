#!/usr/bin/env python3
"""
answers.py - what people ask a model on their own Mac (asks.py), with questions the small layer has not learned from: how long until the first word, and how
fast do the others come? Words are chosen as the makers of the model recommend, as in a chat.

    answers.py MODEL [--questions 24] [--words 300] [--likeliest]
"""
import argparse, json, os, statistics, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..")]
sys.dont_write_bytecode = True

OUT = os.environ.get("TRIO_OUT") or os.path.normpath(os.path.join(HERE, "..", "results", "answers"))
KINDS = dict(new="new code", change="code that is changed", agent="an agent with tools", explain="explanations", write="letters and stories", data="tables, queries, sums", more="a talk that goes on")


def say(*a):
    print(*a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--questions", type=int, default=24)
    ap.add_argument("--words", type=int, default=300)
    ap.add_argument("--likeliest", action="store_true", help="always the likeliest word instead")
    a = ap.parse_args()
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache
    import asks, llm, writer
    g = llm.writing()
    os.makedirs(OUT, exist_ok=True)
    m = llm.Model(a.model, store=None, say=lambda s: say(f"  {s}"))
    ends, choose, rows, warm = set(m.tok.eos_token_ids), {} if a.likeliest else llm.taste(m.folder), [], True
    say(f"  words are chosen: {choose or 'always the likeliest'}")
    for q in asks.asks(77):                                              # teach.py uses other numbers
        if len(rows) >= a.questions:
            break
        key = list(m.tok.apply_chat_template(q["messages"], tools=q["tools"], add_generation_prompt=True, enable_thinking=False))
        t, first, last, n, count = time.perf_counter(), None, None, 0, {}
        cache, rest = m.prompts.fetch_nearest_cache(m.folder, key)
        cache = cache or make_prompt_cache(m.model)
        with g.wired_limit(m.model, [g.generation_stream]) if hasattr(g, "wired_limit") else mx.stream(mx.default_device()):
            for w, _ in writer.write(mx.array(rest), m.model, steps=m.prompts.steps, before=key[:len(key) - len(rest)], max_tokens=a.words, sampler=llm.sampler(**choose), prompt_cache=cache, count=count, light=True, prefill_step_size=llm.PIECE):
                last, n = time.perf_counter(), n + 1
                first = first or last
                if w in ends:
                    break
        m.prompts.claim.end()
        del cache
        mx.clear_cache()
        if warm:                                                         # the first one only wakes everything up
            warm = False
            continue
        if n < 16:
            continue
        rows.append(dict(kind=q["kind"], asked=len(key), words=n, wait=first - t, speed=(n - 1) / (last - first), each=n / max(count.get("steps", n), 1)))
        with open(os.path.join(OUT, "answers.json"), "w") as f:
            json.dump(rows, f)
    say(f"  {'':24} answers   words   words a step   tokens/s (slowest to fastest)   first word after")
    for kind in [*KINDS, None]:
        some = [r for r in rows if kind in (None, r["kind"])]
        if some:
            words, seconds = sum(r["words"] - 1 for r in some), sum((r["words"] - 1) / r["speed"] for r in some)
            say(f"  {KINDS.get(kind, 'all'):24} {len(some):7} {sum(r['words'] for r in some):7} {sum(r['words'] for r in some) / sum(r['words'] / r['each'] for r in some):14.2f} {words / seconds:10.1f} ({min(r['speed'] for r in some):.0f} to {max(r['speed'] for r in some):.0f})"
                f"{'':12}{statistics.median(r['wait'] for r in some):5.1f} s for {statistics.median(r['asked'] for r in some):.0f} words")


if __name__ == "__main__":
    sys.exit(main())
