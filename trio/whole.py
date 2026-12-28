"""
whole.py - products with -1, 0 and 1 (five.py), added up in whole numbers

In five.py a threadgroup looks up what 128 inputs add to its outputs and writes these pieces into memory; another program collects them. For four rows the
pieces are more than half as much traffic as the weights, and traffic is what a big product waits for. A GPU can also add to a number in memory on the
spot. With floats that takes too long, one addition for every row. Whole numbers can share: two rows have 16 bits each in one number of 32, because the
sum of packed numbers is the packed sum, as long as it fits. Nobody has to collect anything any more, and a product takes a fifth less time.

It has to fit, so every output counts in a unit of its own. How large it gets is measured once for every model, with a text in many languages (measure).
There is room for eight times as much as usual outputs ever reach. Pieces next to each other go to different copies of the sums: these are smaller, so
their units are finer, and rounding changes a result by only 0.1%, which is not much more than numbers of 16 bits do anyway. And whoever reads a sum that has used
three quarters of its room says so (danger): then this step is done again with five.py, and from now on these outputs have twice the room.
"""
import functools, os, re

import mlx.core as mx
import numpy as np

import five

# up to so many rows: kind, rows an entry of a table has, SIMD groups, blocks of 32 outputs each of them does at most, ahead, calm (five.py, and "four" from here)
WAYS = [[2, "full", 2, 16, 9, 1, 0], [12, "four", 4, 16, 17, 1, 0]]
FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "build", "units")
ROOM, SEEN, SPREAD = 32.0, 4.0, 4.0                                      # so many times the usual size, so many times the largest one that was seen; and so many times as far as a copy is off from its share
CUTS = {}                                                                # (K, N, rows of a table): blocks of 32 outputs for a SIMD group, if this product wants something else
LIMIT = 24576                                                            # three quarters of what 16 bits can hold


def way(rows):
    """how so many rows are multiplied, or None: a single row has all 32 bits of a number for itself, and gains nothing"""
    return next((tuple(w[1:]) for w in WAYS if rows <= w[0]), None) if rows > 1 else None


def copies(K):
    """more copies mean finer units, but whoever needs the sums has to read them all. 2 and 4: 0.1% for rounding; 4 and 8: 0.05%, and a step takes 2% longer"""
    return 2 if K <= 8192 else 4


FULL, FIRST = 8, 8                                                       # of the 26 tables for 128 inputs: so many have all 243 entries, from this one on


def four():
    """for four rows, the program of a step. Like five.py's "half", with less to do for every weight. There is room for 4096 entries, and eight tables can have
    all 243 of them: nothing has to be turned around after looking there. The last table has only three inputs, 27 entries. And a number becomes a whole one if
    1.5 * 2^23 is added to it: its lowest bits are what is wanted, so multiplying, rounding and converting are one instruction. 4 to 5% faster"""
    SMALL = FULL * 243                                                   # where the last table begins, and then the halves
    s = f"""
    const uint S = simdgroups_per_threadgroup, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint chunk = threadgroup_position_in_grid.x / 2u, piece = threadgroup_position_in_grid.x % 2u, first = threadgroup_position_in_grid.y * some[1], set = threadgroup_position_in_grid.z;
    const uint end = min(first + some[1], some[0]);
    threadgroup half4 T[{SMALL + 27 + (25 - FULL) * 122}];
    if (lane < 27u) {{
        device const half4 *v = reinterpret_cast<device const half4 *>(x) + set * K + chunk * 256u + piece * 128u;
        const half d0 = half(lane % 3u) - 1.0h, d1 = half(lane / 3u % 3u) - 1.0h, d2 = half(lane / 9u) - 1.0h;
        for (uint t = sg; t < 26u; t += S) {{
            device const half4 *y = v + t * 5u;
            const half4 x3 = t < 25u ? y[3] : half4(0.0h), x4 = t < 25u ? y[4] : half4(0.0h), m = d0 * y[0] + d1 * y[1] + d2 * y[2];
            if (t - {FIRST}u < {FULL}u) {{
                threadgroup half4 *to = T + (t - {FIRST}u) * 243u + lane;
                to[0]   = m - x3 - x4; to[27]  = m - x4; to[54]  = m + x3 - x4;
                to[81]  = m - x3;      to[108] = m;      to[135] = m + x3;
                to[162] = m - x3 + x4; to[189] = m + x4; to[216] = m + x3 + x4;
            }} else if (t == 25u) T[{SMALL}u + lane] = m;
            else {{
                threadgroup half4 *to = T + {SMALL + 27}u + (t < {FIRST}u ? t : t - {FULL}u) * 122u + lane;
                if (lane >= 13u) to[-13] = m;
                to[14] = m + x3; to[41] = m - x3 + x4; to[68] = m + x4; to[95] = m + x3 + x4;
            }}
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
"""
    for p in range(2):
        need = range(26 * p // 4, (26 * p + 25) // 4 + 1)                # the words these bytes are in
        s += f"""    {'else ' * p}if (piece == {p}u) {{
        device const uchar4 *q = reinterpret_cast<device const uchar4 *>(WEIGHTS(min(first + sg, end - 1u))) + lane;
        uchar4 {', '.join(f'n{i} = q[{32 * i}]' for i in need)};
        for (uint b = first + sg; b < end; b += S) {{
            const uchar4 {', '.join(f'w{i} = n{i}' for i in need)};
            q = reinterpret_cast<device const uchar4 *>(WEIGHTS(min(b + S, end - 1u))) + lane;
            {' '.join(f'n{i} = q[{32 * i}];' for i in need)}
            float4 a = float4(0.0f);
"""
        for t in range(26):
            c = 26 * p + t
            byte, half = f"w{c // 4}.{'xyzw'[c % 4]}", SMALL + 27 + (t if t < FIRST else t - FULL) * 122 - 121
            if 0 <= t - FIRST < FULL:
                s += f"            a += float4(T[{(t - FIRST) * 243}u + {byte}]);\n"
            elif t == 25:                                                # the two digits that are missing count as zeros
                s += f"            a += float4(T[{SMALL - 108}u + {byte}]);\n"
            else:
                s += f"            {{ const ushort c = {byte}, e = max(c, ushort(242 - c)); a += float4(T[{half}u + e]) * (c < 121 ? -1.0f : 1.0f); }}\n"
        s += f"""            const float much = float((SCALES(b) + lane)[{p}u * (EACH - 32u)]) * unit[b * 32u + lane];
            device atomic_uint *to_ = reinterpret_cast<device atomic_uint *>(y) + ((set * COPIES + threadgroup_position_in_grid.x % COPIES) * (N / 32u) + b) * 64u + lane;
            const uint4 i_ = as_type<uint4>(fma(a, float4(much), float4(12582912.0f)));      // 0x4B400000 and the number
            atomic_fetch_add_explicit(to_ + 0u, (i_.x << 16u) + i_.y - 0x4B400000u, memory_order_relaxed);
            atomic_fetch_add_explicit(to_ + 32u, (i_.z << 16u) + i_.w - 0x4B400000u, memory_order_relaxed);
        }}
    }}
"""
    return s


@functools.lru_cache(None)
def program(kind, wide, ahead=1, calm=0):
    """five.py's program, but what it would write is rounded and added. unit: how many units a one is, for every output. Matrices with the same input are done
    together, as if one stood below the other: they need the same tables"""
    if kind == "four":
        return four()
    H, F = f"half{wide}", f"float{wide}"
    write = re.compile(r"reinterpret_cast<device " + H + r" \*>\(y\)\[[^;]*\] = " + H + r"\((.*?)\);\n")

    def add(m):
        return f"""{{
                const int{wide} i_ = int{wide}(rint(({m[1]}) * unit[b * 32u + lane]));
                device atomic_uint *to_ = reinterpret_cast<device atomic_uint *>(y) + ((set * COPIES + threadgroup_position_in_grid.x % COPIES) * (N / 32u) + b) * {16 * wide}u + lane;
                {" ".join(f"atomic_fetch_add_explicit(to_ + {32 * r}u, uint(i_[{2 * r}] * 65536 + i_[{2 * r + 1}]), memory_order_relaxed);" for r in range(wide // 2))}
            }}
"""
    s, n = write.subn(add, five.program(kind, wide, ahead, calm, True).replace("BLOCKS", "some[1]"))
    assert n == five.cut(kind, wide)
    s, n = re.subn(r"reinterpret_cast<device const (\w+) \*>\(w\) \+ \(chunk \* \(N / 32u\) \+ (.*?)\) \* 416u \+ lane", r"reinterpret_cast<device const \1 *>(WEIGHTS(\2)) + lane", s)
    s, m = re.subn(r"s \+ \(chunk \* \(N / 32u\) \+ b\) \* EACH \+ lane", "SCALES(b) + lane", s)
    assert n and m == five.cut(kind, wide)
    return s


OTHERS = ("", "_b", "_c")                                              # w and s of the first matrix, w_b and s_b of the second, ..


def place(array, size, blocks):
    """where block b of all matrices together lies: in the first one, or in the second, .."""
    out, at = None, sum(blocks)
    for i in reversed(range(len(blocks))):
        at -= blocks[i]
        here = f"{array}{OTHERS[i]} + (chunk * {blocks[i]}u + (b) - {at}u) * {size}u"
        out = here if out is None else f"((b) < {at + blocks[i]}u ? {here} : {out})"
    return out


def parts(x, matrices, unit, kind, wide, S, blocks, ahead=1, calm=0, do=None):
    """x [sets][K][wide] times some five.Ternary -> [sets][copies][N / 32][wide / 2][32], the sums of all copies; N: the outputs of all these matrices. unit:
    also for all of them. do: only so many blocks of 32 outputs, the first ones"""
    K, N, some = matrices[0].K, sum(q.N for q in matrices), [q.N // 32 for q in matrices]
    B, C = N // 32 if do is None else do, copies(K)
    blocks = CUTS.get((K, N, wide)) or blocks                            # for this product: measured
    each, pieces = max(1, -(-B // (S * blocks))), K // 256 * (2 if kind == "four" else five.cut(kind, wide))
    names = [a + OTHERS[i] for i in range(len(matrices)) for a in "ws"]
    head = f"#define WEIGHTS(b) {place('w', 416, some)}\n#define SCALES(b) {place('s', matrices[0].apart, some)}\n"
    return five.kernel(f"whole_{kind}{wide}_{ahead}_{calm}_{'_'.join(map(str, some))}", program(kind, wide, ahead, calm), ["x", *names, "unit", "some"], ["y"], before=head, K=K, N=N, CHUNKS=pieces, COPIES=C, EACH=matrices[0].apart)(
        inputs=[x, *(a for q in matrices for a in (q.weight, q.scales)), unit, five.limits(B, -(-B // each))], grid=(pieces * S * 32, each, len(x)), threadgroup=(S * 32, 1, 1),
        output_shapes=[(len(x), C, N // 32, wide // 2, 32)], output_dtypes=[mx.uint32], init_value=0)[0]


def reading(name, N, C):
    """row `row` of a product, output c, for one of the programs that need it. The array that is given as y needs another one next to it, y_one: how much a unit
    is, and y_from: where the outputs of this matrix begin among the N of all that were done together. All loads come first: a GPU can wait for many of them at once. NOTE(), after the last one: if there was not enough room, danger[0] says in which product"""
    every = range(C)
    return (f"float {name}_(device const uint *y, thread int &most, uint row, uint c) {{ const uint first = (row / WIDE * {C}u * ({N}u / 32u) + c / 32u) * (16u * WIDE) + row % WIDE / 2u * 32u + c % 32u, next = {N}u / 2u * WIDE; "
            + "const uint " + ", ".join(f"v{p} = y[first + {p}u * next]" for p in every) + "; const bool odd = (row & 1u) != 0u; const int "
            + ", ".join(f"b{p} = odd ? as_type<int>(v{p} << 16u) >> 16u : as_type<int>(v{p} + 32768u) >> 16u" for p in every)
            + "; " + " ".join(f"most = max(most, abs(b{p}));" for p in every) + f" return float({' + '.join(f'b{p}' for p in every)}); }}\n"
            f"#define {name}(y, row, c) ({name}_(y, most_, row, (c) + y##_from) * y##_one[c])\n")


BEGIN, NOTE, NOTHING = "\n    int most_ = 0;\n", f"#define NOTE() if (most_ > {LIMIT}) ((device uint *)danger)[0] = whose[0];\n", "#define NOTE()\n"


class Sums:
    """how a product was added up: in so many copies; how much a unit is; N outputs were done together, and those of this matrix begin at `first`"""
    def __init__(self, copies, one, N, first):
        self.copies, self.one, self.N, self.first = copies, one, N, first

    def __str__(self):
        return f"w{self.copies}_{self.N}_{self.first}"


def together(y, q, one, wide):
    """for tests: [sets * wide][N]"""
    y = y.transpose(1, 0, 3, 2, 4).reshape(y.shape[1], len(y), -1, q.N)
    lo, hi = (y << 16).astype(mx.int32) >> 16, (y + 32768).astype(mx.int32) >> 16
    return mx.stack([hi, lo], axis=3).astype(mx.float32).sum(0).reshape(-1, q.N) * one


# ---------------------------------------------------------------------------------------------------------------------- how large do they get?
TEXT = """How do I reverse a list in Python? You can use `items[::-1]`, which makes a copy, or `items.reverse()`, which changes the list itself.

def merge(a, b):
    out, i, j = [], 0, 0
    while i < len(a) and j < len(b):
        if a[i] <= b[j]: out.append(a[i]); i += 1
        else: out.append(b[j]); j += 1
    return out + a[i:] + b[j:]

{"name": "lamp", "price": 12.50, "tags": ["home", "light"], "stock": null, "id": 90210}
<div class="card"><h2>Title</h2><p>Some text &amp; more</p></div>
SELECT name, SUM(total) FROM orders WHERE created_at > '2026-01-01' GROUP BY name ORDER BY 2 DESC LIMIT 10;
#include <stdio.h>
int main(void) { for (int i = 0; i < 10; ++i) printf("%d\\n", i * i); return 0; }
| Planet | Distance (million km) | Moons |
|--------|-----------------------|-------|
| Mars   | 227.9                 | 2     |
| Saturn | 1,434                 | 146   |
$ git commit -m "Fix the tests" && git push origin main
The integral of x^2 from 0 to 3 is 9, because F(x) = x^3 / 3. Therefore \\frac{27}{3} = 9.
Le conseil municipal a décidé hier soir de rénover la vieille bibliothèque; les travaux commenceront en septembre.
Der Zug nach München fährt heute wegen einer Störung vierzig Minuten später ab, bitte beachten Sie die Anzeige.
La receta lleva dos huevos, una taza de harina y una pizca de sal; se hornea a 180 grados durante media hora.
Il gatto dorme sul divano mentre fuori piove, e nessuno ha voglia di uscire a fare la spesa.
O navio chegou ao porto ao amanhecer, carregado de café, açúcar e cartas de quem ficou longe.
今天天气很好，我们打算去公园散步，然后在湖边的小店喝一杯茶。人工智能正在改变我们工作的方式。
明日の会議は十時に始まりますので、資料を三部印刷しておいてください。よろしくお願いいたします。
내일 아침에 비가 온다고 하니까 우산을 꼭 챙기고, 회의 자료는 오늘 밤까지 보내 주세요.
Завтра утром мы поедем на дачу, если не будет дождя, а вечером вернёмся в город на поезде.
في الصباح الباكر خرج الصياد إلى البحر، وكان الهواء بارداً والسماء صافية.
कल सुबह हम बाज़ार जाएंगे और ताज़ी सब्ज़ियाँ खरीदेंगे, फिर घर पर खाना बनाएंगे।
Η γιαγιά μου έλεγε πάντα ότι το καλό ψωμί θέλει χρόνο, νερό και υπομονή.
Tàu sẽ rời ga lúc bảy giờ tối, xin quý khách kiểm tra lại hành lý và vé của mình.
Yarın sabah erkenden yola çıkacağız; lütfen anahtarları masanın üzerine bırakmayı unutma.
aaaaaaaaaaaaaaaa 0000000000000000 ================ !!!!!!!! ???? ... ,,,, \t\t\t\t \n\n\n\n 🙂🚀🎉👍🏽 ½ ¼ ∑ ∫ √ ≤ ≠ → ← ∞ µ Ω € £ ¥
In 1969 the crew of Apollo 11 landed on the Moon; Neil Armstrong stepped onto its surface on July 20, at 10:56 p.m. in Houston.
Once upon a time there was a lighthouse keeper who wrote letters to ships that never answered. One winter a bottle came back.
I'm sorry, but I can't help with that. Is there anything else you'd like to talk about?
1. Preheat the oven. 2. Mix flour, sugar and butter. 3. Bake for 25 minutes. 4. Let it cool, then cut it into twelve pieces.
Dear Ms. Alvarez, thank you for your patience. Your order #48213 left our warehouse this morning and should reach you by Friday.
"""


def measure(model, tokens, module=None):
    """reads a text and writes down, for every output of every matrix, how large it usually is and how large it got: {id: (usual, most)}"""
    from mlx_lm.models.cache import make_prompt_cache
    seen, real = {}, five.Ternary.__call__

    def call(self, x):
        y = real(self, x)
        z = y.reshape(-1, y.shape[-1]).astype(mx.float32)
        n, squares, most = seen.get(id(self), (0, 0.0, 0.0))
        seen[id(self)] = n + len(z), squares + (z * z).sum(0), mx.maximum(most, mx.abs(z).max(0))
        return y
    five.Ternary.__call__ = call
    try:
        cache = make_prompt_cache(model)
        for at in range(0, len(tokens), 128):
            model(mx.array(tokens[at:at + 128])[None], cache=cache)
            mx.eval([c.state[:2] for c in cache], [a for _, a, b in seen.values()], [b for _, a, b in seen.values()])
    finally:
        five.Ternary.__call__ = real
    return {k: (mx.sqrt(a / n), b) for k, (n, a, b) in seen.items()}


def units(usual, most, K, more=1.0):
    """how many units a one is, and how much a unit is, for every output"""
    C = copies(K)
    usual = mx.maximum(usual, 0.05 * mx.median(usual)) + 1e-12
    room = more * (mx.maximum(ROOM * usual, SEEN * most) / C + SPREAD * usual / C ** 0.5)
    unit = 32767.0 / room
    return unit.astype(mx.float32), (1.0 / unit).astype(mx.float32)


class Units:
    """for all matrices of a model: {id of the matrix: (unit, one)}"""
    def __init__(self, matrices, path=None):
        """matrices: [five.Ternary], always in the same order. path: where to keep what was measured"""
        self.matrices, self.path, self.sizes, self.more, self.ready, self.joined = matrices, path, None, [1.0] * len(matrices), {}, {}
        if path and os.path.exists(path):
            x = mx.load(path)
            if x["usual"].shape == (sum(q.N for q in matrices),) and x["more"].shape == (len(matrices),):
                self.set(x["usual"], x["most"], x["more"].tolist())

    def set(self, usual, most, more=None):
        at, self.sizes, self.more, self.joined = 0, (usual, most), more or self.more, {}
        for q, m in zip(self.matrices, self.more):
            self.ready[id(q)] = units(usual[at:at + q.N].astype(mx.float32), most[at:at + q.N].astype(mx.float32), q.K, m)
            at += q.N
        mx.eval(list(self.ready.values()))

    def units(self, matrices):
        """of all these, one after the other"""
        key = tuple(map(id, matrices))
        if key not in self.joined:
            u = [self.ready[k][0] for k in key]
            self.joined[key] = u[0] if len(u) == 1 else mx.concatenate(u)
        return self.joined[key]

    def measure(self, model, tokens):
        seen = measure(model, tokens)
        self.set(*(mx.concatenate([seen[id(q)][i] for q in self.matrices]) for i in range(2)))
        self.save()

    def save(self):
        if self.path:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            mx.save_safetensors(self.path + ".part.safetensors", dict(usual=self.sizes[0], most=self.sizes[1], more=mx.array(self.more)))
            os.replace(self.path + ".part.safetensors", self.path)

    def widen(self, q):
        """twice the room for this one"""
        i = next(i for i, p in enumerate(self.matrices) if p is q)
        self.more[i] *= 2
        self.set(*self.sizes)
        self.save()
