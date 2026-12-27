"""
writer.py - writes with guesses: the model checks several words in one step and takes back what was wrong

    guess    a small layer that was trained with the model says what the next three words could be (guesser.py). Where the text repeats something
             that is already there (code, names, quotes), the guesses are what came next last time
    check    the model sees the last word and the guesses at once and says what follows each of them
    choose   guesses are used as long as the model would have written them itself; then comes a word of its own. Whoever chooses at random gets
             words with exactly the chances the model gives them

Three things make this fast. Weights are read once for all words of a step (five.py, once.py). Layers that hand on a memory from word to word cannot
forget a word, so the memory only takes in what is certain: the words of a step wait next to it, and the next step begins by adding those that were
right. And the GPU never waits for Python: how many guesses were right is a number on the GPU like any other, so the next step is on its way before
anybody has seen the words of this one.
"""
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np

import five, once

MOST = 4                                                                 # the last word and three guesses: as many rows as one look into a table gives
SHORT = 1 << 16                                                          # a guess is one of the first 65,536 words of the vocabulary, the most frequent ones

# The memory of a head is a matrix [128][128]. Every word fades it (g), takes away what it says about the word's key, and puts the word's value there
# (as much of it as beta says); the answer is the memory times the query. A SIMD group does 8 lines of the matrix, four lanes a line.
# First the words that waited, as many as were right: that is the new memory. Then the new words, for their answers only.
def _memory():
    each = "        #pragma unroll\n        for (uint i = 0; i < 32u; ++i) "

    def word(n):
        return f"""
        const float g = g{n}[t * HV + hv], v = float(v{n}[t * HV * 128u + vat]);
        float k[32];
{each}k[i] = float(k{n}[t * HK * 128u + kat + i]);
        float known = 0.0f;
{each}{{ m[i] *= g; known += m[i] * k[i]; }}
        known += simd_shuffle_xor(known, 1); known += simd_shuffle_xor(known, 2);
        const float d = (v - known) * b{n}[t * HV + hv];
{each}m[i] += k[i] * d;
"""
    return f"""
    const uint lane = thread_index_in_simdgroup, part = lane % 4u, hv = threadgroup_position_in_grid.y, hk = hv / (HV / HK);
    const uint line = (threadgroup_position_in_grid.x * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup) * 8u + lane / 4u;
    const uint at = (hv * 128u + line) * 128u + part * 32u, kat = hk * 128u + part * 32u, vat = hv * 128u + line, waiting = count[0];
    float m[32];
{each}m[i] = memory[at + i];
    for (uint t = 0; t < waiting; ++t) {{{word(1)}    }}
{each}memory2[at + i] = m[i];
    for (uint t = 0; t < ROWS; ++t) {{{word(2)}        float a = 0.0f;
{each}a += m[i] * float(q[t * HK * 128u + kat + i]);
        a += simd_shuffle_xor(a, 1); a += simd_shuffle_xor(a, 2);
        if (part == 0u) y[t * HV * 128u + vat] = half(a);
    }}
"""


MEMORY = _memory()


def remember(q, k, v, g, beta, waiting, count, memory):
    """the new rows' q, k [rows][HK][128], v [rows][HV][128], g, beta [rows][HV]; waiting: the same (k, v, g, beta) of the step before, of which the first
    `count` were right; memory [HV][128][128]. Returns the answers [rows][HV][128] and the memory with those words"""
    rows, HK, HV = *k.shape[:2], v.shape[1]
    if not five.READY:                                                   # without a GPU, for tests: the same in plain steps
        out = []
        k1, v1, g1, b1 = waiting
        m, sure = memory, None
        many = lambda a: mx.repeat(a, HV // HK, 0)
        for t in range(len(k1) + rows):
            old = t < len(k1)
            if t == len(k1):
                sure = m
            kk, vv, gg, bb = (many((k1 if old else k)[t if old else t - len(k1)]).astype(mx.float32), (v1 if old else v)[t if old else t - len(k1)].astype(mx.float32),
                              (g1 if old else g)[t if old else t - len(k1)], (b1 if old else beta)[t if old else t - len(k1)])
            n = m * gg[:, None, None]
            n = n + ((vv - (n * kk[:, None]).sum(-1)) * bb[:, None])[..., None] * kk[:, None]
            m = mx.where(t < count, n, m) if old else n
            if not old:
                out.append((n * many(q[t - len(k1)]).astype(mx.float32)[:, None]).sum(-1))
        return mx.stack(out).astype(q.dtype), sure
    y, memory = five.kernel("memory", MEMORY, ["q", "k2", "v2", "g2", "b2", "k1", "v1", "g1", "b1", "count", "memory"], ["y", "memory2"], HK=HK, HV=HV, ROWS=rows)(
        inputs=[q.astype(mx.float16), k.astype(mx.float16), v.astype(mx.float16), g, beta, *(a.astype(t) for a, t in zip(waiting, (mx.float16, mx.float16, mx.float32, mx.float32))), count.reshape(1).astype(mx.uint32), memory],
        grid=(8 * 64, HV, 1), threadgroup=(64, 1, 1), output_shapes=[(rows, HV, 128), (HV, 128, 128)], output_dtypes=[mx.float16, mx.float32])
    return y, memory


# ---------------------------------------------------------------------------------------------------------------------- choosing words
class Choice:
    """how the next word comes from what the model says: always the likeliest one, or at random among a few"""
    def __init__(self, temp=0.0, top_p=0.0, min_p=0.0, top_k=0, sampler=None):
        """sampler: somebody else's way, about which nothing is known. A guess then counts if it picks the same word"""
        self.temp, self.top_p, self.min_p, self.top_k, self.sampler = temp, top_p, min_p, top_k, sampler
        self.even = sampler is None and temp > 0                         # the chances are known, so a guess can be used more often than it is picked

    @staticmethod
    def of(sampler):
        """the same as mlx_lm's sampler. Whoever makes one writes its settings on it: sampler.choose = dict(temp=.., top_p=.., ..)"""
        from mlx_lm.sample_utils import greedy_sampler
        v = getattr(sampler, "choose", None)
        if sampler is None or sampler is greedy_sampler or (v is not None and not v.get("temp")):
            return Choice()
        return Choice(**v) if v and set(v) <= {"temp", "top_p", "min_p", "top_k"} and 0 < v.get("top_k", 0) <= 64 else Choice(sampler=sampler)

    def chances(self, y):
        """y [rows][words] -> the numbers of the top_k words and how likely each is chosen, both [rows][top_k]"""
        (R, V), k, B = y.shape, self.top_k, 64
        y = y.astype(mx.float32)
        z = y if V % B == 0 else mx.concatenate([y, mx.full((R, B - V % B), -mx.inf)], axis=1)
        # the k largest numbers lie in the k blocks with the largest maximum: no need to sort 250,000 numbers
        where = mx.broadcast_to(mx.arange(z.shape[1] // B)[None], (R, z.shape[1] // B))
        blocks = z.reshape(R, -1, B)
        if blocks.shape[1] > k:
            top = blocks.max(-1)
            if top.shape[1] > 2048:                                      # the same for the maxima
                m = -(-top.shape[1] // B) * B
                top = mx.concatenate([top, mx.full((R, m - top.shape[1]), -mx.inf)], axis=1).reshape(R, -1, B)
                far = mx.argpartition(-top.max(-1), k - 1, axis=-1)[:, :k]
                near = mx.take_along_axis(top, far[..., None], axis=1).reshape(R, -1)
                i = mx.argpartition(-near, k - 1, axis=-1)[:, :k]
                where = mx.take_along_axis(far, i // B, axis=1) * B + i % B
            else:
                where = mx.argpartition(-top, k - 1, axis=-1)[:, :k]
            blocks = mx.take_along_axis(blocks, where[..., None], axis=1)
        some = blocks.reshape(R, -1)
        i = mx.argsort(-some, axis=-1)[:, :k]
        ids = mx.take_along_axis(where, i // B, axis=1) * B + i % B
        p = mx.take_along_axis(some, i, axis=1) - mx.logsumexp(y, axis=-1, keepdims=True)
        x, keep = mx.exp(p), None
        if 0 < self.top_p < 1:
            keep = mx.cumsum(x, axis=-1) - x < self.top_p
        if self.min_p:
            keep = (x >= self.min_p * x[:, :1]) if keep is None else keep & (x >= self.min_p * x[:, :1])
        p = p / self.temp
        return ids.astype(mx.int32), mx.softmax(p if keep is None else mx.where(keep, p, -mx.inf), axis=-1)

    def guess(self, y):
        """a guess [1] from what the guesser says [1][words], and the chances it came from"""
        if not self.even:
            return mx.argmax(y, axis=-1).astype(mx.int32), None
        ids, p = self.chances(y)
        return mx.take_along_axis(ids, mx.random.categorical(mx.log(p))[:, None], axis=1)[:, 0], (ids, p)

    def check(self, y, guesses, chances):
        """y [rows][words]: what the model says after every word of the step; guesses [rows - 1]: the words that were seen from the second row on;
        chances: what they came from, or None. Returns the words [rows] that follow, and how many guesses were right: so many + 1 of them are certain"""
        R = len(y)
        if not self.even:
            s = (mx.argmax(y, axis=-1) if self.sampler is None else self.sampler(y - mx.logsumexp(y, axis=-1, keepdims=True))).astype(mx.int32)
            return s, mx.cumprod((s[:-1] == guesses).astype(mx.int32)).sum() if R > 1 else mx.array(0)
        ids, p = self.chances(y)
        rest = p
        if R > 1 and chances is None:                                    # nobody knows where the guesses came from: they count if the same word is picked
            s = mx.take_along_axis(ids, mx.random.categorical(mx.log(p))[:, None], axis=1)[:, 0]
            return s, mx.cumprod((s[:-1] == guesses).astype(mx.int32)).sum()
        if R > 1:
            # A guess with chance q is used with probability p / q, at most always; otherwise a word is picked from what p has more than q. Then
            # every word comes out with exactly the chance p
            qi, q = chances
            mine = ((ids[:-1] == guesses[:, None]) * p[:-1]).sum(-1)
            its = ((qi == guesses[:, None]) * q).sum(-1)
            ok = mx.random.uniform(shape=(R - 1,)) * its < mine
            both = ((ids[:-1, :, None] == qi[:, None, :]) * q[:, None, :]).sum(-1)
            left = mx.maximum(p[:-1] - both, 0)
            left = mx.where(left.sum(-1, keepdims=True) > 0, left, p[:-1])
            rest = mx.concatenate([left, p[-1:]])
        s = mx.take_along_axis(ids, mx.random.categorical(mx.log(rest))[:, None], axis=1)[:, 0]
        if R == 1:
            return s, mx.array(0)
        right = mx.cumprod(ok.astype(mx.int32)).sum()
        return mx.where(mx.arange(R) < right, mx.concatenate([guesses, guesses[-1:]]), s), right


class Sure(Choice):
    """all guesses are right: for tests"""
    def check(self, y, guesses, chances):
        return mx.argmax(y, axis=-1).astype(mx.int32), mx.array(len(guesses))


# ---------------------------------------------------------------------------------------------------------------------- the model, a few words at a time
class State:
    """what is certain and what waits: the memories, the words of the last step next to them, and how many of those were right. Keys and values of
    the layers that look back are not in here: they belong to the Steps, and what is written there too far is written over"""
    def __init__(self, at, count, linear):
        self.at, self.count, self.linear = at, count, linear             # at: how many words are certain; linear: for every such layer (rows before and of the step, memory, waiting)

    def arrays(self):
        return [self.at, self.count] + [a for rows, memory, waiting in self.linear for a in (rows, memory, *waiting)]


class Steps:
    """an mlx_lm model with Qwen's hybrid layers"""
    def __init__(self, model, guesser=None):
        self.model, self.lm = model, getattr(model, "language_model", model)
        self.body, self.layers, self.guesser = self.lm.model, self.lm.model.layers, guesser
        head = getattr(self.lm, "lm_head", None)
        self.head = self.short = head or self.body.embed_tokens.as_linear
        q = head or self.body.embed_tokens
        if once.Once.possible(q):
            self.head, self.short = once.Once(q), once.Once(q, SHORT) if q.scales.shape[0] > SHORT else once.Once(q)
        if guesser is not None and five.READY:
            once.upgrade(guesser)
        self.keys, self.mine, self.room, self.pace = None, None, 0, Pace(MOST if guesser is not None else 1)

    @staticmethod
    def possible(model):
        from mlx_lm.models.qwen3_5 import DecoderLayer
        layers = getattr(getattr(getattr(model, "language_model", model), "model", None), "layers", None)
        return bool(layers) and all(type(l) is DecoderLayer and hasattr(l.mlp, "gate_proj") and (not l.is_linear or (l.linear_attn.head_k_dim, l.linear_attn.head_v_dim, l.linear_attn.sharding_group) == (128, 128, None)) for l in layers)

    def check(self):
        """does it say the same as the model itself, four words at a time? Returns how far the scores are apart. Afterwards the GPU has its programs"""
        from mlx_lm.models.cache import make_prompt_cache
        words, caches = (mx.arange(9) * 37 + 11) % 256, [make_prompt_cache(self.model) for _ in range(2)]
        want = self.model(words[None], cache=caches[0])[0, 1:]
        self.model(words[None, :1], cache=caches[1])
        mx.eval(want, [c.state[:2] for c in caches[1]])
        state, got = self.take(caches[1]), []
        for i in (1, 5):
            r = Round(self, Sure(), words[i:i + 4], None, state, mx.array(0)).go()
            state = r.state
            got.append(r.y)
        got = mx.concatenate(got).astype(mx.float32)
        if self.guesser is not None:
            mx.eval(self.short(self.think(r.hidden, r.said, r.pairs)))
        off = (mx.linalg.norm(got - want.astype(mx.float32), axis=-1) / mx.linalg.norm(want.astype(mx.float32), axis=-1)).max().item()
        self.keys = self.mine = None
        return off

    # ------------------------------------------------------------------ from mlx_lm's memory and back
    def take(self, cache, more=512):
        """goes on from here; the words these caches know are certain. If they have room for more, their keys and values are not copied but taken:
        a long text should be in memory only once. give() brings them back"""
        at, linear, self.keys, self.mine = 0, [], [], None
        full = [c for layer, c in zip(self.layers, cache) if not layer.is_linear]
        for c in full:
            at = c.offset
        rooms = {x.shape[2] for c in full for x in (c.keys, c.values)} if at else {0}
        mine = len(rooms) == 1 and min(rooms) >= at + 256
        self.room = min(rooms) if mine else -(-(at + more) // 256) * 256
        for layer, c in zip(self.layers, cache):
            if layer.is_linear:
                n = layer.linear_attn
                C, HK, HV = n.conv_dim, n.num_k_heads, n.num_v_heads
                rows = mx.zeros((1, n.conv_kernel_size - 1, C), mx.float16) if c[0] is None else c[0]
                memory = mx.zeros((HV, 128, 128), mx.float32) if c[1] is None else c[1][0]
                linear.append((rows, memory, (mx.zeros((1, HK, 128), rows.dtype), mx.zeros((1, HV, 128), rows.dtype), mx.zeros((1, HV)), mx.zeros((1, HV)))))
            elif mine:
                self.keys.append([c.keys, c.values])
                c.keys = c.values = None
            elif at:
                self.keys.append([self.wider(x[:, :, :at]) for x in c.state[:2]])
            else:
                a = layer.self_attn
                self.keys.append([mx.zeros((1, a.num_key_value_heads, self.room, a.head_dim), mx.float16) for _ in range(2)])
        return State(mx.array(at), mx.array(0), linear)

    def wider(self, x):
        n = self.room - x.shape[2]
        return x if n <= 0 else mx.concatenate([x, mx.zeros((*x.shape[:2], n, x.shape[3]), x.dtype)], axis=2)

    def make_room(self, words):
        """for so many words in all"""
        if words > self.room:
            self.room = -(-(words + 1024) // 256) * 256
            for i, kv in enumerate(self.keys):                           # one after the other, or all of them would be in memory twice
                self.keys[i] = kv = [self.wider(x) for x in kv]
                mx.eval(kv)
            self.mine = self.mine and [self.wider(x) for x in self.mine]

    def give(self, state, at, count, cache):
        """back into mlx_lm's caches: `at` words, the last `count` of which are the first ones that wait in this state"""
        keys, linear = iter(self.keys), iter(state.linear)
        for layer, c in zip(self.layers, cache):
            if layer.is_linear:
                rows, memory, waiting = next(linear)
                n = layer.linear_attn.conv_kernel_size - 1
                k, v, g, b = waiting
                _, memory = remember(k[:1], k[:1], v[:1], g[:1], b[:1], waiting, mx.array(count), memory)
                c[0], c[1] = mx.contiguous(rows[:, count:count + n]), memory[None]
            else:
                k, v = next(keys)
                c.keys, c.values, c.offset = k, v, at
        mx.eval([c.state[:2] for c in cache])
        self.keys = None

    # ------------------------------------------------------------------ one step
    def linear(self, n, x, rows, memory, waiting, count):
        from mlx_lm.models.gated_delta import compute_g, normalize_qk
        R, C = x.shape[1], n.conv_dim
        qkv, z, b, a = n.in_proj_qkv(x), n.in_proj_z(x), n.in_proj_b(x), n.in_proj_a(x)
        rows = mx.concatenate([mx.slice(rows, count, (1,), (1, n.conv_kernel_size - 1, C)), qkv], axis=1)      # the words before these: the last ones that were right
        y = nn.silu(n.conv1d(rows))
        q, k, v = (t.reshape(1, R, -1, 128) for t in mx.split(y, [n.key_dim, 2 * n.key_dim], axis=-1))
        q, k = normalize_qk(q, k, inv_scale=128 ** -0.5, eps=1e-6)
        g, b = compute_g(n.A_log, a, n.dt_bias)[0], mx.sigmoid(b)[0].astype(mx.float32)
        y, memory = remember(q[0], k[0], v[0], g, b, waiting, count, memory)
        return n.out_proj(n.norm(y[None].astype(x.dtype), z.reshape(1, R, -1, 128)).reshape(1, R, -1)), (rows, memory, (k[0], v[0], g, b))

    @staticmethod
    def full(a, x, keys, at, mask):
        """a layer that looks back. keys: [keys, values], written in place"""
        R = x.shape[1]
        q, gate = mx.split(a.q_proj(x).reshape(1, R, a.num_attention_heads, -1), 2, axis=-1)
        k, v = a.k_proj(x), a.v_proj(x)
        q = a.rope(a.q_norm(q).transpose(0, 2, 1, 3), offset=at)
        k = a.rope(a.k_norm(k.reshape(1, R, a.num_key_value_heads, -1)).transpose(0, 2, 1, 3), offset=at)
        v = v.reshape(1, R, a.num_key_value_heads, -1).transpose(0, 2, 1, 3)
        keys[0] = mx.slice_update(keys[0], k.astype(keys[0].dtype), at, (2,))
        keys[1] = mx.slice_update(keys[1], v.astype(keys[1].dtype), at, (2,))
        y = mx.fast.scaled_dot_product_attention(q, keys[0], keys[1], scale=a.scale, mask=mask)
        return a.o_proj(y.transpose(0, 2, 1, 3).reshape(1, R, -1) * mx.sigmoid(gate.reshape(1, R, -1)))

    def sees(self, at, R):
        """which places a step's words may look at: everything up to themselves"""
        return (mx.arange(self.room)[None] <= at + mx.arange(R)[:, None])[None, None]

    def step(self, words, state):
        """words [R] -> what the model makes of each [1][R][H], and the state with these words waiting"""
        x, linear, i, j = self.body.embed_tokens(words[None]), [], 0, 0
        mask = self.sees(state.at, len(words))
        for layer in self.layers:
            u = layer.input_layernorm(x)
            if layer.is_linear:
                r, new = self.linear(layer.linear_attn, u, *state.linear[i], state.count)
                linear.append(new)
                i += 1
            else:
                r = self.full(layer.self_attn, u, self.keys[j], state.at, mask)
                j += 1
            h = x + r
            x = h + layer.mlp(layer.post_attention_layernorm(h))
        return self.body.norm(x), State(state.at, None, linear)          # how many of them are right comes out later

    # ------------------------------------------------------------------ guesses
    def think(self, hidden, words, at):
        """the guesser: what the model made of n words, and the words [n] that followed; `at` pairs before these are certain"""
        g, layer = self.guesser, self.guesser.layers[0]
        if self.mine is None:
            a = layer.self_attn
            self.mine = [mx.zeros((1, a.num_key_value_heads, self.room, a.head_dim), mx.float16) for _ in range(2)]
        x = g.fc(mx.concatenate([g.pre_fc_norm_embedding(self.body.embed_tokens(words[None])), g.pre_fc_norm_hidden(hidden)], axis=-1))
        h = x + self.full(layer.self_attn, layer.input_layernorm(x), self.mine, at, self.sees(at, len(words)))
        return g.norm(h + layer.mlp(layer.post_attention_layernorm(h)))


class Pace:
    """how many words should the next step check? More words cost more time, and only pay if the guesses are right"""
    def __init__(self, most):
        self.most, self.right, self.steps = most, 0.75, 0                # right: how likely a guess is, if the one before was
        self.time = {1: 1.0, 2: 1.2, 3: 1.6, 4: 1.7}                     # of a step with so many words; only what they are to each other counts, until there are seconds
        self.real = {}

    def tell(self, rows, right, seconds, guessed):
        """a step with so many rows has given right + 1 words. guessed: by the small layer"""
        if guessed:
            for i in range(min(right + 1, rows - 1)):
                self.right += 0.04 * ((i < right) - self.right)
        if seconds and rows <= self.most:
            old = self.real.get(rows)
            self.real[rows] = seconds if old is None else old + 0.1 * (min(seconds, 2 * old) - old)

    def rows(self):
        self.steps += 1
        if self.most == 1:
            return 1
        unit = [t / self.time[r] for r, t in self.real.items()]          # what was not tried yet takes its share of what was
        unit = sum(unit) / len(unit) if unit else 1.0
        words = [sum(self.right ** i for i in range(r)) for r in range(1, self.most + 1)]
        best = max(range(1, self.most + 1), key=lambda r: words[r - 1] / self.real.get(r, unit * self.time[r]))
        return best if best > 1 or self.steps % 16 else 2                # now and then a guess, or nobody would know that they are right again


class Repeats:
    """what came after the same three words before?"""
    def __init__(self, tokens=()):
        self.t, self.at = [], {}
        self.add(tokens)

    def add(self, tokens):
        for x in tokens:
            if len(self.t) >= 3:                                         # the three words before this one are followed by it
                self.at[tuple(self.t[-3:])] = len(self.t)
            self.t.append(int(x))

    def next(self, most):
        i = self.at.get(tuple(self.t[-3:]))
        return self.t[i:i + most] if i else []

    def alike(self, most=24):
        """so many words before this place are the same as before the earlier one"""
        i, n = self.at.get(tuple(self.t[-3:])), 0
        while i and n < min(most, i) and self.t[i - 1 - n] == self.t[-1 - n]:
            n += 1
        return n


# ---------------------------------------------------------------------------------------------------------------------- writing
class Round:
    """one step of the model: words go in, the words that follow come out"""
    def __init__(self, steps, choice, words, chances, state, pairs, guessed=False):
        """words [R]: the last certain word and guesses for those after it, chances: where the guesses came from; pairs: how many the guesser has seen for sure"""
        self.steps, self.words, self.rows, self.pairs, self.guessed = steps, words, len(words), pairs, guessed
        self.hidden, self.state = steps.step(words, state)
        self.y = steps.head(self.hidden)[0]
        self.said, self.right = choice.check(self.y, words[1:], chances)      # the words that follow; so many guesses were right
        n = self.right + 1
        self.state.at, self.state.count = state.at + n, n

    def score(self, i):
        """how likely every word was at this place"""
        y = self.y[i]
        return y - mx.logsumexp(y, axis=-1, keepdims=True)

    def go(self, light=False):
        """computes, but nobody waits for it"""
        if light:
            y = self.y.astype(mx.float32)
            self.likely = mx.take_along_axis(y, self.said[:, None], axis=1)[:, 0] - mx.logsumexp(y, axis=-1)
            mx.async_eval(self.likely)
        mx.async_eval(self.said, self.right, self.hidden, self.words, self.pairs, *self.state.arrays(), *(x for kv in self.steps.keys for x in kv), *(self.steps.mine or ()))
        return self

    def after(self, choice, rows, given=None):
        """the next step, with guesses. given [n]: words that are expected from this step on, instead of guesses; the next step checks rows - 1 of them"""
        s, n = self.steps, self.right + 1
        last, chances, pairs, found = self.said[self.right].reshape(1), None, self.pairs, []
        if s.guesser is not None:
            h = s.think(self.hidden, self.said, pairs)                   # now with what the model really made of these words
            pairs = pairs + n
            if given is None and rows > 1:
                h = mx.take(h, self.right.reshape(1), axis=1)
                for i in range(rows - 1):
                    found.append(choice.guess(s.short(h)[0]))
                    if i < rows - 2:
                        h = s.think(h, found[-1][0], pairs + i)
                if found[0][1] is not None:
                    chances = tuple(mx.concatenate([q[i] for _, q in found]) for i in range(2))
        words = mx.concatenate([last] + [g for g, _ in found]) if given is None else mx.concatenate([last, mx.slice(given, n.reshape(1), (0,), (rows - 1,))])
        return Round(s, choice, words, chances, self.state, pairs, bool(found))


class Scores:
    """how likely every word was. For the word that was chosen the answer is there already: to ask the GPU would mean to wait for the next step"""
    def __init__(self, step, i, word, likely):
        self.step, self.i, self.word, self.likely = step, i, word, likely

    def all(self):
        return self.step.score(self.i)

    def __getitem__(self, w):
        return np.float32(self.likely) if isinstance(w, int) and w == self.word else self.all()[w]

    def __neg__(self):
        return -self.all()


def write(prompt, model, stream=None, *, steps=None, before=(), max_tokens=256, sampler=None, prompt_cache=None, rows=None, copy=True, count=None, light=False, prefill_step_size=2048, prompt_progress_callback=None, **_):
    """like mlx_lm's generate_step: yields words and their scores. steps: the model as Steps, with a guesser or without. before: the words of the prompt
    that are already in the cache; afterwards it knows all words that were handed out. rows: always so many words a step, otherwise as many as pay.
    copy: where the text repeats itself, that is the guess. light: the scores are not arrays, but they know how likely the chosen word was"""
    count = count if count is not None else {}
    count.update(steps=0, words=0)
    s = steps or Steps(model)
    tell, choice, size = prompt_progress_callback or (lambda *_: None), Choice.of(sampler), len(prompt)
    seen = Repeats([*before, *prompt.tolist()]) if copy else None
    with mx.stream(stream or mx.default_stream(mx.default_device())):
        tell(0, size)
        while len(prompt) > 1:
            some = prompt[:min(prefill_step_size, len(prompt) - 1)]
            model(some[None], cache=prompt_cache)
            mx.eval([c.state[:2] for c in prompt_cache])
            prompt = prompt[len(some):]
            tell(size - len(prompt), size)
            mx.clear_cache()
        state = s.take(prompt_cache)
        known, now, new, n, handed, clock = int(state.at.item()), None, None, 0, 0, None      # known: words the caches know for sure before the step `now`
        try:
            now = Round(s, choice, prompt.astype(mx.int32), None, state, mx.array(0)).go(light)
            state = None
            while n < max_tokens:
                # the next step is on its way before anybody knows what this one said
                more, given = rows or s.pace.rows(), None
                alike = seen.alike() if copy else 0
                if alike >= 8:
                    k = 7 if alike < 24 else 11
                    given = seen.next(now.rows + k)
                    if len(given) >= now.rows + 3:
                        more, given = k + 1, mx.array(given + [0] * (now.rows + k - len(given)), mx.int32)
                    else:
                        given = None
                s.make_room(known + now.rows + more + 1)
                new = now.after(choice, more, given).go(light)
                said, right, likely, handed = now.said.tolist(), now.right.item(), now.likely.tolist() if light else None, 0
                if n == 0:
                    tell(size, size)
                t = time.perf_counter()
                s.pace.tell(now.rows, right, t - clock if clock else None, now.guessed)
                count["steps"] += 1
                for i in range(right + 1):
                    n, handed = n + 1, i + 1
                    count["words"] += 1
                    yield said[i], Scores(now, i, said[i], likely[i]) if light else now.score(i)
                    if n == max_tokens:
                        return
                if copy:
                    seen.add(said[:right + 1])
                known, now, new, handed, clock = known + right + 1, new, None, 0, t
                if n // 256 != (n - right - 1) // 256:
                    mx.clear_cache()
        finally:
            # the caches have to know the prompt and exactly the words that were handed out. The last one is a guess of this step that was right, or
            # the first word of the step after
            if now is None:
                s.give(state, known, 0, prompt_cache)
            else:
                this = now if handed == 0 or handed <= now.right.item() else new
                s.give(this.state, known + handed + 1, handed + 1 if this is now else 1, prompt_cache)
