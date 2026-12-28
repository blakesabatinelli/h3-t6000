#!/usr/bin/env python3
"""
stock.py - the same questions to mlx_lm as it is and to Trio. run_stock.sh calls it. Every turn is a program run of its own, so neither helps
the other, and they take turns, so heat and other programs hit both alike.

    stock.py stock MODEL TURN      mlx_lm alone, the model as it was downloaded. Of ours there is only the thread that ends this if the Mac gets stuck
    stock.py trio  MODEL TURN
    stock.py report
"""
import faulthandler, glob, json, os, statistics, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True
OUT = os.environ.get("TRIO_OUT") or os.path.normpath(os.path.join(HERE, "..", "results", "stock"))
WORDS, TOKENS = int(os.environ.get("WORDS", 200)), int(os.environ.get("TOKENS", 6000))
PIECE = int(os.environ.get("PIECE", 2048))                               # mlx_lm reads so many tokens at a time; 2048 is its own setting. Smaller pieces need less memory
sys.path[:0] = [os.path.join(HERE, "..")]
SHORT = "Explain to a new colleague how a refrigerator works, and why the back of it gets warm. Four paragraphs."
LONG = "Explain in four paragraphs what this program does and how its parts work together."


def questions(tok):
    text = "\n\n".join(open(os.path.join(HERE, "..", f), encoding="utf-8").read() for f in ("trio.py", "engine.py", "writer.py", "five.py", "llm.py"))
    text = tok.decode(list(tok.encode(text))[:TOKENS])
    for name, q in (("short", SHORT), ("long", text + "\n\n" + LONG)):
        yield name, list(tok.apply_chat_template([dict(role="user", content=q)], add_generation_prompt=True, enable_thinking=False))


def alive(seconds=180, *_):
    """if nothing comes for so long, this program says where it stands and ends"""
    faulthandler.dump_traceback_later(seconds, exit=True)


def main():
    what = sys.argv[1]
    if what == "report":
        return report()
    model, turn = sys.argv[2:4]
    import engine
    engine.care()
    alive(300)
    s = time.perf_counter()
    if what == "stock":
        from mlx_lm import load, stream_generate
        from mlx_lm.sample_utils import make_sampler
        m, tok = load(model)

        def answer(q):
            return (r.text for r in stream_generate(m, tok, q, max_tokens=WORDS, sampler=make_sampler(0.0), prefill_step_size=PIECE, prompt_progress_callback=lambda *a: alive()))
    else:
        import llm
        m = llm.Model(model, store=None, say=lambda s: print(f"  [{s}]") if "mlx_lm reads" in s or "one word at a time" in s or "no AMX" in s else None)
        tok = m.tok

        def answer(q):
            return m.answer(q, WORDS)
    import mlx.core as mx
    print(f"  {turn}. {what:5} loaded in {time.perf_counter() - s:.0f} s" + (f"; reads {PIECE} tokens at a time" if PIECE != 2048 and what == "stock" else ""), flush=True)
    out = {}
    for name, q in questions(tok):
        said, first, s = [], None, time.perf_counter()
        alive()
        for x in answer(q):
            alive()
            first = first or time.perf_counter() - s
            said.append(x)
        total = time.perf_counter() - s
        out[name] = dict(tokens=len(q), first=first, words=len(said), speed=(len(said) - 1) / (total - first), total=total, text="".join(said))
        d = out[name]
        if what == "trio":
            d["by"] = m.stats["by"]
        print(f"  {turn}. {what:5} {name:5} {d['tokens']:5} tokens, first word after {first:6.1f} s, {d['words']} words at {d['speed']:.1f}/s, all in all {total:.1f} s", flush=True)
    out.update(gb=mx.get_peak_memory() / 1e9, piece=PIECE)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"stock_{turn}_{what}.json"), "w") as f:
        json.dump(out, f)


def report():
    runs = {w: [json.load(open(p)) for p in sorted(glob.glob(os.path.join(OUT, f"stock_*_{w}.json")))] for w in ("stock", "trio")}
    if not all(runs.values()):
        return print("  not enough turns yet")
    for name, what in (("short", "a short question"), ("long", "a question about a long text")):
        a, b = ({k: statistics.median(r[name][k] for r in runs[w]) for k in ("tokens", "first", "speed", "total")} for w in ("stock", "trio"))
        x, y = (runs[w][0][name]["text"] for w in ("stock", "trio"))
        print(f"  {what}, {a['tokens']:.0f} tokens:")
        print(f"    first word   MLX {a['first']:6.1f} s, Trio {b['first']:6.1f} s: {a['first'] / b['first']:.2f}x" + (f"   ({a['tokens'] / a['first']:.0f} and {b['tokens'] / b['first']:.0f} tokens/s)" if a["tokens"] > 1000 else ""))
        print(f"    writing      MLX {a['speed']:6.1f}/s, Trio {b['speed']:6.1f}/s: {b['speed'] / a['speed']:.2f}x")
        print(f"    all in all   MLX {a['total']:6.1f} s, Trio {b['total']:6.1f} s: {a['total'] / b['total']:.2f}x; " + ("the same answer" if x == y else f"the same answer for the first {len(os.path.commonprefix([x, y]))} of {len(x)} characters"))
    if any(r["long"]["by"] != "Trio" for r in runs["trio"]):
        print("  Trio did not read the long text here, mlx_lm did it for Trio as well: the messages above say why")
    if (piece := min(r["piece"] for r in runs["stock"])) < 2048:
        print(f"  With its own setting, 2048 tokens at a time, MLX ran out of memory. Its numbers here are for {piece} at a time")
    print("  memory at most: MLX {:.1f} GB, Trio {:.1f} GB (without what Trio's engines have for themselves, about 1 GB)".format(*(max(r["gb"] for r in runs[w]) for w in ("stock", "trio"))))


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as e:
        if "Insufficient Memory" not in str(e):
            raise
        print(f"  {sys.argv[3]}. {f'MLX, {PIECE} tokens at a time,' if sys.argv[1] == 'stock' else 'Trio'} ran out of memory for the GPU", flush=True)
        sys.exit(76)
