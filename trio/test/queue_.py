#!/usr/bin/env python3
"""
queue_.py - how much work should wait in the GPU's queue? MLX hands it over in small packages, 10 at a time. If they run out before Python has
written the next step down, the GPU waits. MLX_MAX_OPS_PER_BUFFER says how large a package is; it is read when MLX starts, so every size is a
program run of its own.

    MLX_MAX_OPS_PER_BUFFER=200 queue_.py MODEL
"""
import json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..")]
sys.dont_write_bytecode = True

import mlx.core as mx  # noqa: E402

import llm, writer  # noqa: E402

OUT = os.environ.get("TRIO_OUT") or os.path.normpath(os.path.join(HERE, "..", "results", "queue"))
QUESTION = "A shop sells pens at 1.20 and notebooks at 3.50. I buy 7 pens and 4 notebooks and pay with 50. What do I get back? Show every step."


def main():
    from mlx_lm.models.cache import make_prompt_cache
    g = llm.writing()
    m = llm.Model(sys.argv[1], store=None, trio_reads=False, say=lambda s: None)
    steps, prompt, n = m.prompts.steps, m.tokens([dict(role="user", content=QUESTION)]), int(os.environ.get("WORDS", 100))
    mx.reset_peak_memory()
    before, line = mx.get_active_memory(), []

    def run(rows):
        """ms for a step"""
        c, times, count = make_prompt_cache(m.model), [], {}
        m.model(mx.array(prompt[:-1])[None], cache=c)
        mx.eval([x.state[:2] for x in c])
        more = dict(max_tokens=n if rows else n // 2, prompt_cache=c)
        with g.wired_limit(m.model, [mx.default_stream(mx.default_device())]):
            for _ in (writer.write(mx.array(prompt[-1:]), m.model, steps=steps, rows=rows, copy=False, count=count, **more) if rows else llm.PLAIN(mx.array(prompt[-1:]), m.model, **more)):
                times.append(time.perf_counter())
        k = count.get("steps", len(times))
        return 1000 * (times[-1] - times[0]) / max(k - 1, 1), (len(times) - 1) / (times[-1] - times[0])
    result = dict(ops=os.environ.get("MLX_MAX_OPS_PER_BUFFER", "as it is"))
    for name, rows in (("4 words a step", 4), ("one word", None), ("4 words a step, again", 4), ("2 words a step", 2)):
        if rows and steps is None:
            continue
        ms, speed = run(rows)
        result[name] = [ms, speed]
        line.append(f"{name} {ms:.1f} ms = {speed:.1f} tokens/s")
    result["gb"] = (mx.get_peak_memory() - before) / 1e9
    print(f"  packages of {result['ops']}: " + ", ".join(line) + f"; {result['gb']:.2f} GB more at most", flush=True)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"queue_{result['ops']}.json".replace(" ", "_")), "w") as f:
        json.dump(result, f)


if __name__ == "__main__":
    main()
