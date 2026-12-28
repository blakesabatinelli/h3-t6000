#!/usr/bin/env python3
"""
teach.py - teaches the small layer that guesses words (guesser.py) what this very model would say

The small layer was trained together with the original model. But this Mac runs a compressed one, which sees things a little differently, and the layer was
only trained to guess one word ahead, not three or four in a row. Here the model answers many questions (asks.py), and what it made of every word and what
came next is written down. Then the small layer goes to school with that: it learns a correction for each of its matrices, for all guesses of a row at once.

The model still checks every guess, so its answers do not change at all; they only come faster. And the taught layer is only used if it guesses better than
the old one on answers it has never seen.

    teach.py collect MODEL [--minutes 180]      the model writes, and it is kept: 10 KB a word, in build/lessons/
    teach.py ask MODEL                          reads the questions of older lessons once more, for what they do not have
    teach.py learn MODEL [--minutes 300]        the small layer learns. Every few minutes it is tested; the best one so far is kept, in build/guesser/
    teach.py words MODEL                        which words are frequent (few.py)? A guess only looks at those and at the words of this talk
    teach.py test MODEL                         old against new
"""
import argparse, glob, json, math, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE]

LESSONS, TAUGHT = os.environ.get("TRIO_LESSONS") or os.path.join(HERE, "build", "lessons"), os.path.join(HERE, "build", "guesser")
SHORT, AHEAD, KNOWN = 1 << 16, 4, 8                                      # a guess is one of so many words (writer.py); guesses in a row; so many likely words are kept for each place
LOOKS, FINE = (16, 32, 48), 28.0                                         # what the model has made of a word after so many layers is kept too: there it thinks of more than the very next word. In 1 / 28 of its usual size


def say(*a):
    print(*a, flush=True)


def enough(since):
    """has somebody touched build/lessons/stop since then? Then it ends early, with what there is"""
    p = os.path.join(LESSONS, "stop")
    return os.path.exists(p) and os.path.getmtime(p) > since


# ---------------------------------------------------------------------------------------------------------------------- the model writes
class Lesson:
    """what the model made of every word, the word that came next, and what else it thought of. The GPU copies it while it writes; it is read some steps later"""
    usual = None                                                         # (what the numbers in the middle of the model are on average, how far they are from that)

    def __init__(self, asked=()):
        """asked: the words of the question. listen() is told what the model made of all of them but the last"""
        self.parts, self.asked, self.heard = [], list(asked), []

    def listen(self, hidden):
        self.heard.append(hidden)

    def __call__(self, step, said):
        import mlx.core as mx
        n = len(said)
        y = step.y[:n].astype(mx.float32)
        ids = mx.argpartition(-y, KNOWN - 1, axis=-1)[:, :KNOWN]
        p = mx.exp(mx.take_along_axis(y, ids, axis=1) - mx.logsumexp(y, axis=-1, keepdims=True))
        part = [mx.contiguous(step.hidden[0, :n].astype(mx.float16)), ids.astype(mx.int32), p.astype(mx.float16)]
        if step.middle:
            m = mx.stack([x[:n] for x in step.middle], axis=1)
            part.append(self.small(m) if self.usual else mx.contiguous(m))
        mx.async_eval(part)
        self.parts.append((part, said))

    def small(self, m):
        import mlx.core as mx
        return mx.clip(mx.round((m - self.usual[0]) / self.usual[1] * FINE), -127, 127).astype(mx.int8)

    def words(self):
        return sum(len(said) for _, said in self.parts)

    def save(self, path, **about):
        import mlx.core as mx
        x = [mx.concatenate([part[i] for part, _ in self.parts]) for i in range(len(self.parts[0][0]))]
        if len(x) > 3 and x[3].dtype != mx.int8:
            x[3] = self.small(x[3])
        x = dict(zip(("hidden", "ids", "p", "middle"), x), words=mx.array([w for _, said in self.parts for w in said], mx.int32))
        x.update(self.question())
        mx.save_safetensors(path + ".part.safetensors", x, metadata={k: str(v) for k, v in about.items()})
        os.replace(path + ".part.safetensors", path)
        return len(x["words"])

    def question(self):
        """what the model made of the question, in small numbers: each has a unit of its own"""
        import mlx.core as mx
        if not self.heard or sum(len(h) for h in self.heard) != len(self.asked) - 1:
            return {}
        h = mx.concatenate(self.heard).astype(mx.float32)
        unit = mx.maximum(mx.sqrt((h * h).mean(axis=0)), 1e-6) / FINE
        return dict(before=mx.clip(mx.round(h / unit), -127, 127).astype(mx.int8), unit=unit, asked=mx.array(self.asked, mx.int32))

    @classmethod
    def find_usual(cls, folder, lessons=()):
        """measured once, with the first few answers, and then always the same. Returns whether it is known"""
        import mlx.core as mx
        path = os.path.join(folder, "usual.safetensors")
        if not os.path.exists(path) and lessons:
            m = mx.concatenate([part[3] for l in lessons for part, _ in l.parts])
            mean = m.mean(axis=0)
            mx.save_safetensors(path, dict(mean=mean, far=mx.maximum(mx.sqrt(((m - mean) ** 2).mean(axis=0)), 1e-6)), metadata=dict(looks=json.dumps(LOOKS)))
        if os.path.exists(path):
            x = mx.load(path)
            cls.usual = x["mean"], x["far"]
        return cls.usual is not None


def collect(a):
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache
    import asks, llm, writer
    g = llm.writing()
    m = llm.Model(a.model, store=None, guesses=a.guesser, say=lambda s: say(f"  {s}"))
    steps, folder = m.prompts.steps, os.path.join(LESSONS, llm.fingerprint(m.folder).split()[-1])
    os.makedirs(folder, exist_ok=True)
    end, begin, total, count, wait = time.time() + 60 * a.minutes, time.time(), 0, 0, []
    if steps.fused:
        steps.fused.looks = LOOKS
        Lesson.find_usual(folder)
    ends = set(m.tok.eos_token_ids)
    for i, q in enumerate(asks.asks(a.seed)):
        if time.time() > end or i >= a.answers or enough(begin):
            break
        path = os.path.join(folder, f"{a.seed}_{i:05}.safetensors")
        if os.path.exists(path):
            continue
        try:
            key = list(m.tok.apply_chat_template(q["messages"], tools=q["tools"], add_generation_prompt=True, enable_thinking=False))
        except TypeError:                                                # a template without tools
            key = m.tokens(q["messages"])
        choose = llm.taste(m.folder) if i % 2 else dict(temp=0.0)        # half of it as recommended, half always the likeliest word
        lesson, s, n = Lesson(key), time.time(), 0
        steps.listen = lesson.listen
        cache, rest = m.prompts.fetch_nearest_cache(m.folder, key)
        cache = cache or make_prompt_cache(m.model)
        with g.wired_limit(m.model, [g.generation_stream]) if hasattr(g, "wired_limit") else mx.stream(mx.default_device()):
            for w, _ in writer.write(mx.array(rest), m.model, steps=steps, before=key[:len(key) - len(rest)], max_tokens=a.words, sampler=llm.sampler(**choose), prompt_cache=cache, light=True, keep=lesson, prefill_step_size=llm.PIECE):
                n += 1
                if w in ends:
                    break
        m.prompts.claim.end()
        steps.listen = None
        for when, how in steps.late:                                     # it went on anyway; but why?
            say(f"  {(when - begin) / 60:5.1f} min: the processor was too late, that step was done again: {how}")
        if steps.late and steps.fused and not steps.fused.share:
            steps.share(True)
        steps.late.clear()
        if n >= 24:
            wait.append((lesson, path, dict(prompt=len(key), greedy=i % 2 == 0)))
            if Lesson.usual or not steps.fused or (sum(l.words() for l, _, _ in wait) >= a.first and Lesson.find_usual(folder, [l for l, _, _ in wait])):
                total += sum(l.save(p, **about) for l, p, about in wait)
                count += len(wait)
                wait = []
        del cache, lesson
        mx.clear_cache()
        if count % 20 == 0 or count in (1, 5):
            say(f"  {(time.time() - begin) / 60:5.1f} min: {count} answers, {total} words, {total / (time.time() - begin):.0f} a second ({n} words to a prompt of {len(key)} in {time.time() - s:.0f} s)")
    say(f"  {count} answers, {total} words in {(time.time() - begin) / 60:.0f} minutes: {folder}")


def ask(a):
    """reads the questions of older lessons once more: they do not say what the model made of them"""
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.utils import _download
    import asks, llm, writer
    folder = os.path.join(LESSONS, llm.fingerprint(a.model if os.path.isdir(a.model) else str(_download(a.model))).split()[-1])
    todo = {int(os.path.basename(p)[len(str(a.seed)) + 1:-len(".safetensors")]): p for p in sorted(glob.glob(os.path.join(folder, f"{a.seed}_*.safetensors"))) if "before" not in mx.load(p)}
    if not todo:
        return
    g, begin, n, words, other = llm.writing(), time.time(), 0, 0, 0
    m = llm.Model(a.model, store=None, guesses=a.guesser, say=lambda s: say(f"  {s}"))
    steps = m.prompts.steps
    for i, q in enumerate(asks.asks(a.seed)):
        if i > max(todo) or enough(begin):
            break
        if i not in todo:
            continue
        key = list(m.tok.apply_chat_template(q["messages"], tools=q["tools"], add_generation_prompt=True, enable_thinking=False))
        lesson, first = Lesson(key), None
        steps.listen = lesson.listen
        cache, rest = m.prompts.fetch_nearest_cache(m.folder, key)
        cache = cache or make_prompt_cache(m.model)
        with g.wired_limit(m.model, [g.generation_stream]) if hasattr(g, "wired_limit") else mx.stream(mx.default_device()):
            for first, _ in writer.write(mx.array(rest), m.model, steps=steps, before=key[:len(key) - len(rest)], max_tokens=1, prompt_cache=cache, light=True, prefill_step_size=llm.PIECE):
                pass
        m.prompts.claim.end()
        steps.listen = None
        x, about = mx.load(todo[i], return_metadata=True)
        other += about.get("greedy") == "True" and first != x["words"][0].item()
        x.update(lesson.question())
        mx.save_safetensors(todo[i] + ".part.safetensors", x, metadata=about)
        os.replace(todo[i] + ".part.safetensors", todo[i])
        n, words = n + 1, words + len(key)
        del cache, lesson, x
        mx.clear_cache()
        if n in (1, 5) or n % 40 == 0:
            say(f"  {(time.time() - begin) / 60:5.1f} min: {n} of {len(todo)} questions read once more, {words} words; {other} times another first word")
    say(f"  {n} questions, {words} words in {(time.time() - begin) / 60:.0f} minutes; {other} times another first word")


# ---------------------------------------------------------------------------------------------------------------------- the small layer learns
def lessons(folder):
    """(paths to learn from, paths to test with): every twelfth answer is never learned"""
    all_ = sorted(glob.glob(os.path.join(folder, "[0-9]*.safetensors")))
    return [p for i, p in enumerate(all_) if i % 12], [p for i, p in enumerate(all_) if not i % 12]


class Words:
    """what the small layer needs of the large model: the words as it sees them, and the matrix that chooses among the frequent ones"""
    def __init__(self, folder):
        import mlx.core as mx
        from mlx_lm.utils import load
        model, self.tok = load(folder, lazy=True)
        lm = getattr(model, "language_model", model)
        self.embed, self.model = lm.model.embed_tokens, model
        q = getattr(lm, "lm_head", None) or self.embed
        n = min(SHORT, q.weight.shape[0])
        self.n, self.quantized = n, hasattr(q, "scales")
        self.head = [x[:n] for x in ((q.weight, q.scales, q.biases) if self.quantized else (q.weight,))]
        self.how = dict(group_size=q.group_size, bits=q.bits) if self.quantized else {}
        mx.eval(self.embed.parameters(), self.head)
        self.args = lm.args

    def say(self, h):
        import mlx.core as mx
        return mx.quantized_matmul(h, *self.head, transpose=True, **self.how) if self.quantized else h @ self.head[0].T

    def some(self, ids):
        """only these rows of it, as numbers"""
        import mlx.core as mx
        return (mx.dequantize(*(x[ids] for x in self.head), **self.how) if self.quantized else self.head[0][ids]).astype(mx.float16)


def corrected(g, rank):
    """every matrix of the small layer gets a correction that is learned: two thin matrices, at first nothing"""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_unflatten

    class Corrected(nn.Module):
        def __init__(self, q):
            super().__init__()
            N, K = (q.scales.shape[0], q.scales.shape[1] * q.group_size) if hasattr(q, "scales") else q.weight.shape
            self.q, self.a, self.b = q, mx.random.normal((rank, K)) / math.sqrt(K), mx.zeros((N, rank))
            q.freeze()

        def __call__(self, x):
            return self.q(x) + ((x.astype(mx.float32) @ self.a.T) @ self.b.T).astype(x.dtype)

        def whole(self):
            q = self.q
            w = mx.dequantize(q.weight, q.scales, q.biases, q.group_size, q.bits) if hasattr(q, "scales") else q.weight
            return w.astype(mx.float32) + self.b @ self.a
    g.freeze()
    g.update_modules(tree_unflatten([(n, Corrected(q)) for n, q in g.named_modules() if isinstance(q, (nn.Linear, nn.QuantizedLinear))]))
    for n, q in g.named_modules():
        if isinstance(q, nn.RMSNorm):
            q.weight = q.weight.astype(mx.float32)
            q.unfreeze()
        elif isinstance(q, Corrected):
            q.unfreeze(keys=["a", "b"], recurse=False)
    return g


def slimmer(g, w, paths, units, most=20000):
    """the feed-forward part of the small layer keeps only so many of its units: those that add the most, on average over some real words. Half of them do 95% of
    the work, and it has to be read from memory for every guess"""
    import random
    import mlx.core as mx
    import mlx.nn as nn
    mlp, seen = g.layers[0].mlp, [0.0, 0]
    N = mlp.gate_proj.weight.shape[0]
    n = round(units * N / 256) * 256 if units <= 1 else round(units / 256) * 256
    if n >= N:
        return N
    real = type(mlp).__call__

    def call(self, x):
        a = nn.silu(self.gate_proj(x)) * self.up_proj(x)
        b = a.reshape(-1, N).astype(mx.float32)
        seen[0], seen[1] = seen[0] + (b * b).sum(axis=0), seen[1] + len(b)
        return self.down_proj(a)
    type(mlp).__call__ = call
    try:
        for x in batches(paths, 2048, random.Random(1), AHEAD, bool(g.looks)):
            mx.eval(right(w, g, w.embed, x, AHEAD), seen[0])
            if seen[1] > most * AHEAD:
                break
    finally:
        type(mlp).__call__ = real
    d = mlp.down_proj
    whole = mx.dequantize(d.weight, d.scales, d.biases, d.group_size, d.bits) if hasattr(d, "scales") else d.weight
    whole = whole.astype(mx.float32)
    keep = mx.sort(mx.argsort(-seen[0] * (whole * whole).sum(axis=0))[:n])
    for q in (mlp.gate_proj, mlp.up_proj):
        for k in ("weight", "scales", "biases") if hasattr(q, "scales") else ("weight",):
            setattr(q, k, mx.contiguous(getattr(q, k)[keep]))
    if hasattr(d, "scales"):
        d.weight, d.scales, d.biases = (x if x.dtype == mx.uint32 else x.astype(d.scales.dtype) for x in mx.quantize(whole[:, keep], group_size=d.group_size, bits=d.bits))
    else:
        d.weight = whole[:, keep].astype(d.weight.dtype)
    mx.eval(mlp.parameters())
    return n


def pace(step, g):
    """words a second: so many words a step, and a guess takes as long as its matrices take to read. ms on an M1 Pro with a model of 5.5 GB"""
    from mlx.utils import tree_flatten
    return 1000 * step / (50.7 + 17.9e-9 * sum(v.nbytes for k, v in tree_flatten(g.parameters()) if not k.startswith(("seen", "told")) and not k.endswith((".a", ".b"))))


def row_of_guesses(g, embed, hidden, words, ahead, saw=None, question=None, real=None):
    """hidden [B][T][H]: what the model made of T words, words [B][T + ahead - 1]: those that followed. The guesses for every place at once, as writer.py
    makes them one after the other: the first sees what the model made of the words up to here; the next ones go on from what the small layer itself made
    of the guess before, and remember the question, the certain words and the guesses of their own row. saw [B][T][rank]: what it has seen in the middle of
    the model. question: (what the model made of Q words [B][Q][H], the words that followed [B][Q], which of these places are real [B][Q]): the last one is
    just before the answer. real [B][T]: which of the T places there are; the others are not looked at. -> [ahead] x [B][T][H]"""
    import mlx.core as mx
    a, layer = g.layers[0].self_attn, g.layers[0]
    B, T, _ = hidden.shape
    H, G, D = a.num_attention_heads, a.num_key_value_heads, a.head_dim
    e, Q = g.pre_fc_norm_embedding(embed(words).astype(mx.float16)), question[0].shape[1] if question else 0
    h, out, keys, values, own = hidden, [], None, None, []
    past = mx.triu(mx.full((T, T), -1e9), k=1)
    if real is not None:
        past = mx.where(real[:, None], past[None], -1e9)

    def key(u, at):                                                      # [B][G][places][D] each
        n = u.shape[1]
        k = a.rope(a.k_norm(a.k_proj(u).reshape(B, n, G, D)).transpose(0, 2, 1, 3), offset=at)
        return k.astype(mx.float32), a.v_proj(u).reshape(B, n, G, D).transpose(0, 2, 1, 3).astype(mx.float32)
    if Q:
        asked = key(layer.input_layernorm(g.fc(mx.concatenate([g.pre_fc_norm_embedding(embed(question[1]).astype(mx.float16)), g.pre_fc_norm_hidden(question[0])], axis=-1))), 0)
        past = mx.concatenate([mx.broadcast_to(mx.where(question[2], 0.0, -1e9)[:, None], (B, T, Q)), mx.broadcast_to(past, (B, T, T))], axis=-1)
    past = past if past.ndim == 2 else past[:, None]                     # the same for every head
    many = H // G
    for j in range(ahead):
        x = g.fc(mx.concatenate([e[:, j:j + T], g.pre_fc_norm_hidden(h)], axis=-1))
        if saw is not None:
            x = (x + g.more(saw, j)).astype(x.dtype)
        u = layer.input_layernorm(x)
        q, gate = mx.split(a.q_proj(u).reshape(B, T, H, -1), 2, axis=-1)
        # guess j of place t stands at place t + j
        q = a.rope(a.q_norm(q).transpose(0, 2, 1, 3), offset=Q + j).astype(mx.float32) * a.scale
        k, v = key(u, Q + j)
        if j == 0:
            keys, values = (mx.concatenate([o, x_], axis=2) if Q else x_ for o, x_ in zip(asked if Q else (None, None), (k, v)))
        else:
            own.append((k, v))
        some = q.reshape(B, G, many * T, D)                              # heads that share keys, next to each other
        s = (some @ keys.transpose(0, 1, 3, 2)).reshape(B, H, T, Q + T) + past
        if own:
            s = mx.concatenate([s] + [(q.reshape(B, G, many, T, D) * k_[:, :, None]).sum(-1).reshape(B, H, T, 1) for k_, _ in own], axis=-1)
        w = mx.softmax(s, axis=-1)
        y = (w[..., :Q + T].reshape(B, G, many * T, Q + T) @ values).reshape(B, H, T, D)
        for i, (_, v_) in enumerate(own):
            y = y + w[..., Q + T + i:Q + T + i + 1] * mx.repeat(v_, many, axis=1)
        y = a.o_proj((y.astype(x.dtype).transpose(0, 2, 1, 3) * mx.sigmoid(gate)).reshape(B, T, -1))
        h = x + y
        h = g.norm(h + layer.mlp(layer.post_attention_layernorm(h)))
        out.append(h)
    return out


def batches(paths, places, rng, ahead, looks=False, asked=512):
    """some answers next to each other, together not more than so many places: hidden, words, likely words, how likely, which places count. An answer begins at
    place 0, as in writer.py. looks: also what the model had in the middle; the oldest lessons do not have that, and get zeros: nothing unusual. asked: also so
    many words of the question, the last ones"""
    import mlx.core as mx
    order = list(paths)
    rng.shuffle(order)
    group, most, before_ = [], 0, 0
    for p in order:
        d = mx.load(p)
        n, q = min(len(d["words"]), places), min(len(d["asked"]) - 1, asked) if asked and "before" in d else 0
        if n < ahead + 8:
            continue
        if group and (max(most, n) * (len(group) + 1) > places or max(before_, q) * (len(group) + 1) > places):
            yield together(group, ahead)
            group, most, before_ = [], 0, 0
        before = None
        if asked and "before" in d:
            before = (d["before"][-asked:].astype(mx.float32) * d["unit"]).astype(mx.float16), d["asked"][1:][-asked:]
        d = {k: v[:n] for k, v in d.items() if k in ("hidden", "words", "ids", "p") or looks and k == "middle"}
        d["question"] = before
        if looks and "middle" not in d:
            d["middle"] = mx.zeros((n, len(LOOKS), d["hidden"].shape[1]), mx.int8)
        group, most, before_ = group + [d], max(most, n), max(before_, q)
    if group:
        yield together(group, ahead)


def together(group, ahead):
    import mlx.core as mx
    most = max(len(d["words"]) for d in group)
    pad = lambda x: mx.concatenate([x, mx.zeros((most - len(x), *x.shape[1:]), x.dtype)]) if len(x) < most else x
    x = {k: mx.stack([pad(d[k]) for d in group]) for k in group[0] if k != "question"}
    x["n"] = mx.array([len(d["words"]) for d in group])
    asked = [d.get("question") for d in group]
    Q = max((len(q[0]) for q in asked if q), default=0)
    if Q:                                                                # they end together, where the answers begin
        H, first = group[0]["hidden"].shape[1], lambda x: mx.concatenate([mx.zeros((Q - len(x), *x.shape[1:]), x.dtype), x]) if len(x) < Q else x
        x["before"] = mx.stack([first(q[0]) if q else mx.zeros((Q, H), mx.float16) for q in asked])
        x["asked"] = mx.stack([first(q[1]) if q else mx.zeros((Q,), mx.int32) for q in asked])
        x["real"] = mx.stack([mx.arange(Q) >= Q - (len(q[0]) if q else 0) for q in asked])
    mx.eval(x)
    return x


def question(x):
    """for row_of_guesses"""
    return (x["before"], x["asked"], x["real"]) if "before" in x else None


def seeing(g, x, T):
    """what it has seen in the middle of the model at the first T places, if it looks there. In the lessons these numbers are small integers"""
    if not g.looks:
        return None
    import mlx.core as mx
    m = x["middle"][:, :T]
    return m.reshape(*m.shape[:2], -1).astype(mx.float32) @ (g.seen / FINE).T


def right(w, g, embed, x, ahead):
    """for every place: is guess 1, 2, .. the word the model finds likeliest there? [ahead][B][T], and which places count"""
    import mlx.core as mx
    T = x["words"].shape[1] - ahead
    hs = row_of_guesses(g, embed, x["hidden"][:, :T], x["words"][:, :T + ahead - 1], ahead, seeing(g, x, T), question(x))
    best = mx.take_along_axis(x["ids"], mx.argmax(x["p"], axis=-1, keepdims=True), axis=-1)[..., 0]
    ok = [mx.argmax(w.say(h), axis=-1) == best[:, j + 1:j + 1 + T] for j, h in enumerate(hs)]
    return mx.stack(ok), mx.arange(T)[None] < x["n"][:, None] - ahead


def exam(w, g, paths, ahead=AHEAD, most=60000):
    """how often are 1, 2, .. guesses in a row right, and what does that make for a step with three of them"""
    import random
    import mlx.core as mx
    good, n = [0.0] * ahead, 0
    for x in batches(paths, 2048, random.Random(0), ahead, bool(g.looks)):
        ok, count = right(w, g, w.embed, x, ahead)
        row = mx.cumprod(ok.astype(mx.int32), axis=0) * count[None]
        r = row.sum((1, 2)).tolist()
        good, n = [a + b for a, b in zip(good, r)], n + count.sum().item()
        if n > most:
            break
    p = [x / max(n, 1) for x in good]
    return p, 1 + sum(p[:3]), n


def learn(a):
    import random
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten, tree_map
    import guesser, llm
    folder = a.model if os.path.isdir(a.model) else str(__import__("mlx_lm.utils", fromlist=["_download"])._download(a.model))
    mark = llm.fingerprint(folder).split()[-1]
    learnt, unseen = lessons(os.path.join(LESSONS, mark))
    usual = os.path.join(LESSONS, mark, "usual.safetensors")
    looks = a.look > 0 and os.path.exists(usual)
    if looks:                                                            # tested with answers for which it can look
        unseen = [p for p in unseen if "middle" in mx.load(p)] or unseen
    many = lambda ps: sum(mx.load(p)["words"].shape[0] for p in ps)
    say(f"  {len(learnt)} answers to learn from, {many(learnt)} words; {len(unseen)} to test with, {many(unseen)} words")
    w, begin = Words(folder), time.time()
    results = {}
    for old in (True, False) if guesser.taught(folder) else (True,):     # as it came, and the one that is used now
        g = guesser.load(w.model, a.guesser, folder_=folder, old=old)
        p0, step0, n = exam(w, g, unseen)
        say(f"  {'as it came' if old else 'the one from before'}: {', '.join(f'{100 * p:.1f}%' for p in p0)} right in a row, {step0:.3f} words a step with three guesses ({n} places)")
        results[old] = step0, pace(step0, g)
    step0, pace0 = max(results.values(), key=lambda r: r[1])
    g = guesser.load(w.model, a.guesser, folder_=folder, old=a.from_start)
    if a.units:
        units = slimmer(g, w, learnt[::7], a.units)
        p, step, _ = exam(w, g, unseen)
        say(f"  {units} units in its feed-forward part: {', '.join(f'{100 * q:.1f}%' for q in p)} right in a row, {step:.3f} words a step; as good as {step * pace0 / pace(step, g):.3f} before")
    corrected(g, a.rank)
    if looks:
        x = next(batches(unseen, 512, random.Random(0), AHEAD))          # what it sees is added to something of this size; it begins with little of that
        x = g.fc(mx.concatenate([g.pre_fc_norm_embedding(w.embed(x["words"]).astype(mx.float16)), g.pre_fc_norm_hidden(x["hidden"])], axis=-1)).astype(mx.float32)
        size = 0.2 * mx.sqrt((x * x).mean()).item()
        if g.looks:                                                      # it looks there already
            g.told = g.told / size
        else:
            x = mx.load(usual)
            g.look(LOOKS, (x["mean"], x["far"]), rank=a.look, guesses=AHEAD)
        g._size = size
        g.unfreeze(keys=["seen", "told"], recurse=False)
    ready = os.path.join(TAUGHT, mark + ".learning.safetensors")
    os.makedirs(TAUGHT, exist_ok=True)
    if a.go_on and os.path.exists(ready):
        old = {k: v for k, v in mx.load(ready).items() if looks or k not in ("seen", "told", "size")}
        g._size = old.pop("size", mx.array(1.0)).item() if looks and "told" in old else getattr(g, "_size", 1.0)
        g.load_weights(list(old.items()), strict=False)
        p, step, _ = exam(w, g, unseen)
        say(f"  goes on from what it has learned before: {', '.join(f'{100 * q:.1f}%' for q in p)} right in a row, {step:.3f} words a step")
    own = lambda: dict(tree_flatten(g.trainable_parameters()))
    say(f"  {sum(v.size for v in own().values()) / 1e6:.1f} million numbers to learn; {mx.get_active_memory() / 1e9:.1f} GB")
    rng, weights = random.Random(a.seed), [1.0, 0.8, 0.6, 0.45, 0.3][:AHEAD]
    some = mx.arange(min(w.n, a.words))                                  # the most frequent words are always among those it has to tell apart

    def far(hs, head, place, ids, p_, count):
        """how far the guesses are from what the model thinks, summed up over these places"""
        T, total = count.shape[1], 0.0
        for j, h in enumerate(hs):
            y = (h.astype(mx.float16) @ head.T).astype(mx.float32)
            y = y - mx.logsumexp(y, axis=-1, keepdims=True)
            at, p = place[:, j + 1:j + 1 + T], p_[:, j + 1:j + 1 + T].astype(mx.float32) * (ids[:, j + 1:j + 1 + T] < w.n)
            p = p ** a.sharp
            p = p / mx.maximum(p.sum(-1, keepdims=True), 1e-6)
            total = total - weights[j] * ((mx.take_along_axis(y, at, axis=-1) * p).sum(-1) * count).sum()
        return total / sum(weights)

    def noise(h):                                                        # so that it does not learn single answers by heart
        return h if not a.noise else (h + a.noise * mx.sqrt((h.astype(mx.float32) ** 2).mean(-1, keepdims=True)) * mx.random.normal(h.shape)).astype(h.dtype)

    def loss(g, x, ids, head, place):
        T, saw, more = x["words"].shape[1] - AHEAD, None, 0.0
        if g.looks:
            saw = seeing(g, x, T)
            saw = saw * (mx.random.uniform(shape=saw.shape) >= a.blind) / (1 - a.blind) if a.blind else saw
        hs = row_of_guesses(g, w.embed, noise(x["hidden"][:, :T]), x["words"][:, :T + AHEAD - 1], AHEAD, saw, question(x))
        count = (mx.arange(T)[None] < x["n"][:, None] - AHEAD).astype(mx.float32)
        total, some_ = far(hs, head, place, x["ids"], x["p"], count), count.sum()
        if "thought" in x:                                               # the words of the question are something to learn from, too: other people's text, but the model has thoughts about it
            T = x["asked"].shape[1] - AHEAD
            hs = row_of_guesses(g, w.embed, noise(x["before"][:, :T]), x["asked"][:, :T + AHEAD - 1], AHEAD, real=x["real"][:, :T])
            count = x["real"][:, :T].astype(mx.float32)
            total, some_ = total + a.asked * far(hs, head, x["there"], x["thought"], x["sure"], count), some_ + a.asked * count.sum()
        return total / some_
    rate = lambda f: a.rate * min(1.0, 20 * f + 0.02) * (0.5 + 0.5 * math.cos(math.pi * min(1.0, f)))
    opt, both = optim.AdamW(learning_rate=a.rate, weight_decay=0.0), nn.value_and_grad(g, loss)
    first = 0.0 if a.units else step0                                    # a slimmer one may guess a little worse: it is faster
    best, tested, k, seen, losses, round_, calm = first, time.time(), 0, 0, [], 0, own()
    end = begin + 60 * a.minutes
    while time.time() < end and not enough(begin):
        round_ += 1
        for x in batches(learnt, a.places, rng, AHEAD, looks):
            if a.asked and "before" in x and x["asked"].shape[1] >= AHEAD + 8:
                y = w.say(x["before"].astype(mx.float16)).astype(mx.float32)
                y = y - mx.logsumexp(y, axis=-1, keepdims=True)
                x["thought"] = mx.argpartition(-y, KNOWN - 1, axis=-1)[..., :KNOWN].astype(mx.int32)
                x["sure"] = mx.exp(mx.take_along_axis(y, x["thought"], axis=-1)).astype(mx.float16)
                mx.eval(x["thought"], x["sure"])
                del y
            # the frequent words, those the model thought of here, and some others at random: enough to tell the right word from
            extra = mx.minimum(x["ids"].reshape(-1), w.n - 1)
            ids = mx.array(sorted(set(some.tolist()) | set(extra.tolist()) | (set(x["thought"].reshape(-1).tolist()) if "thought" in x else set()) | set(rng.randrange(w.n) for _ in range(a.others))))
            where = mx.zeros((w.n,), mx.int32)
            where[ids] = mx.arange(len(ids))
            head = w.some(ids)
            place = where[mx.minimum(x["ids"], w.n - 1)]
            if "thought" in x:
                x["there"] = where[x["thought"]]
            mx.eval(head, place, x.get("there", place))
            opt.learning_rate = rate((time.time() - begin) / (60 * a.minutes))
            v, grad = both(g, x, ids, head, place)
            grad, _ = optim.clip_grad_norm(grad, 1.0)
            opt.update(g, grad)
            k, seen = k + 1, seen + x["n"].sum().item()
            slow = min(a.calm, k / (k + 10))                             # an average over the last steps is better than the last one
            calm = tree_map(lambda c, v: slow * c + (1 - slow) * v, calm, own())
            mx.eval(v, g.trainable_parameters(), opt.state, calm)
            losses.append(v.item())
            if k in (1, 5, 20):
                say(f"  {k} steps, {(time.time() - begin) / k:.1f} s each at first, loss {losses[-1]:.3f}, {mx.get_peak_memory() / 1e9:.1f} GB at most")
            if time.time() - tested > 60 * a.every or time.time() > end or enough(begin):
                now = own()
                g.load_weights(list(calm.items()), strict=False)
                p, step, _ = exam(w, g, unseen)
                say(f"  {(time.time() - begin) / 60:5.0f} min, round {round_}, {k} steps, {seen} words: loss {sum(losses[-50:]) / len(losses[-50:]):.3f}; {', '.join(f'{100 * q:.1f}%' for q in p)} right in a row, {step:.3f} words a step{' *' if step > best else ''}")
                if step > best:
                    best = step
                    mx.save_safetensors(ready, {**calm, **(dict(size=mx.array(g._size)) if looks else {})})
                g.load_weights(list(now.items()), strict=False)
                tested = time.time()
                mx.clear_cache()
            if time.time() > end or enough(begin):
                break
    if best <= first:
        say("  it did not get better: the old one stays")
        return
    # ---------------------------------------------------------------- the corrections become a part of the matrices, with 4 bits as before
    g.load_weights([(k, v) for k, v in mx.load(ready).items() if k != "size"], strict=False)
    path = finish(g, folder, a.guesser, mark)
    fresh = guesser.load(w.model, a.guesser, folder_=folder)
    p, step, _ = exam(w, fresh, unseen)
    good = pace(step, fresh) > pace0 * 1.003
    say(f"  as a file: {', '.join(f'{100 * q:.1f}%' for q in p)} right in a row, {step:.3f} words a step; it was {step0:.3f}. About {pace(step, fresh):.1f} words a second, it was {pace0:.1f}")
    if not good:
        os.replace(path, path + ".not_better")
        if os.path.exists(path + ".before"):
            os.replace(path + ".before", path)
        say("  not better than the old one: it stays")
    else:
        say(f"  from now on Trio uses it: {path}")


def finish(g, folder, name, mark):
    """the taught layer as a file like the old one"""
    import mlx.core as mx
    from mlx.utils import tree_flatten
    out = {}
    for n, q in g.named_modules():
        if type(q).__name__ == "Corrected":
            w = q.whole()
            if hasattr(q.q, "scales"):
                out[n + ".weight"], out[n + ".scales"], out[n + ".biases"] = mx.quantize(w, group_size=q.q.group_size, bits=q.q.bits)
            else:
                out[n + ".weight"] = w
        elif type(q).__name__ == "RMSNorm":
            out[n + ".weight"] = q.weight
    out = {k: v.astype(mx.float16) if v.dtype == mx.float32 else v for k, v in out.items()}
    if g.looks:
        out.update({"look.seen": g.seen, "look.told": g.told * g._size, "look.mean": g._usual[0], "look.far": g._usual[1]})
    path = os.path.join(TAUGHT, mark + ".safetensors")
    if os.path.exists(path):
        os.replace(path, path + ".before")
    mx.save_safetensors(path + ".part.safetensors", out, metadata=dict(looks=json.dumps(g.looks)))
    os.replace(path + ".part.safetensors", path)
    return path


# ---------------------------------------------------------------------------------------------------------------------- which words can a guess be?
def words(a):
    """counts the words of all lessons, for few.py: which ones are frequent. What was never seen comes in the order of the vocabulary, in which frequent ones come first"""
    import collections
    import mlx.core as mx
    import few, llm
    folder = a.model if os.path.isdir(a.model) else str(__import__("mlx_lm.utils", fromlist=["_download"])._download(a.model))
    mark, count = llm.fingerprint(folder).split()[-1], collections.Counter()
    paths = sorted(glob.glob(os.path.join(LESSONS, mark, "[0-9]*.safetensors")))
    for p in paths:
        d = mx.load(p)
        for w in d["words"].tolist():
            count[w] += 1
        for w in d["asked"].tolist() if "asked" in d else ():
            count[w] += 0.3
    config = json.load(open(os.path.join(folder, "config.json")))
    size = config.get("text_config", config)["vocab_size"]
    order = sorted(range(size), key=lambda w: (-count[w] - 20000 / (w + 10000), w))[:2 * few.STATIC]
    os.makedirs(TAUGHT, exist_ok=True)
    path = os.path.join(TAUGHT, mark + ".words.safetensors")
    mx.save_safetensors(path + ".part.safetensors", dict(ids=mx.array(order, mx.int32)))
    os.replace(path + ".part.safetensors", path)
    say(f"  {len(paths)} answers, {len(count)} different words: {path}")


def test(a):
    import guesser, llm
    folder = a.model if os.path.isdir(a.model) else str(__import__("mlx_lm.utils", fromlist=["_download"])._download(a.model))
    _, unseen = lessons(os.path.join(LESSONS, llm.fingerprint(folder).split()[-1]))
    w = Words(folder)
    for what, old in (("old", True), ("new", False)):
        p, step, n = exam(w, guesser.load(w.model, a.guesser, folder_=folder, old=old), unseen)
        say(f"  {what}: {', '.join(f'{100 * q:.1f}%' for q in p)} right in a row, {step:.3f} words a step with three guesses ({n} places)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["collect", "ask", "learn", "words", "test"])
    ap.add_argument("model")
    ap.add_argument("--minutes", type=float, default=180)
    ap.add_argument("--answers", type=int, default=100000)
    ap.add_argument("--words", type=int, default=0)
    ap.add_argument("--first", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--guesser")
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--rate", type=float, default=2e-4)
    ap.add_argument("--places", type=int, default=1024, help="so many words a step")
    ap.add_argument("--look", type=int, default=128, help="so many numbers about the middle of the model; 0: it does not look there")
    ap.add_argument("--calm", type=float, default=0.98)
    ap.add_argument("--others", type=int, default=2000)
    ap.add_argument("--every", type=float, default=15)
    ap.add_argument("--sharp", type=float, default=1.0, help="above 1: the likeliest word counts more")
    ap.add_argument("--go-on", action="store_true")
    ap.add_argument("--from-start", action="store_true", help="begin with the small layer as it came, not with what it is now")
    ap.add_argument("--units", type=float, default=0, help="a slimmer one: this part of the units in its feed-forward part")
    ap.add_argument("--asked", type=float, default=0.5, help="how much a word of a question counts, next to one of an answer; 0: not at all")
    ap.add_argument("--noise", type=float, default=0.05, help="so much is added at random to what the model has made of the words")
    ap.add_argument("--blind", type=float, default=0.1, help="so much of what it sees in the middle of the model is left out at random")
    a = ap.parse_args()
    a.words = a.words or dict(collect=600, learn=4096).get(a.what, 0)
    dict(collect=collect, ask=ask, learn=learn, words=words, test=test)[a.what](a)


if __name__ == "__main__":
    main()
