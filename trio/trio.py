#!/usr/bin/env python3
"""
Trio - a small language for running AI models on the three engines of an Apple chip.

You write what one attention head does and what one unit of the feed-forward part does (`each head:`, `each unit:`). Everything written
inside `each` is a lane: it needs nothing from the other lanes until the results are added up with `+=`. From that the compiler works out
  * what can run at the same time, and where everybody has to wait (only where rows meet or lanes are added up)
  * which engine should do which part, from speeds measured on this Mac
  * what stays valid when rows are added or steps go by, so it is kept instead of computed again (an LLM's KV cache is found this way)
  * the GPU programs for everything that happens row by row

    trio.py show  programs/h3_layer.trio                    what the compiler found out
    trio.py metal programs/h3_layer.trio                    the GPU programs it writes

This file: the language itself and the exact interpreter every result is checked against. engine.py compiles and runs.
"""
import ast, math, os, re, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


class TrioError(Exception):
    pass


# ==================================================================================================================== reading a program
class Value:
    """something with a name: its sizes, where it comes from, and which rows it depends on (own, earlier or all)"""
    def __init__(self, name, dims, kind, seen="own", exact=False, lanes=(), spun=False):
        self.name, self.dims, self.kind, self.seen, self.exact, self.lanes, self.spun = name, tuple(dims), kind, seen, exact, tuple(lanes), spun


class Each:
    def __init__(self, lane, inside, line):
        self.lane, self.inside, self.line, self.body = lane, inside, line, []


class Assign:
    def __init__(self, name, add, tree, line):
        self.name, self.add, self.tree, self.line = name, add, tree, line


class Program:
    FUNCTIONS = {"rms": 1, "silu": 1, "sigmoid": 1, "softplus": 1, "exp": 1, "turn": 3, "look": (3, 4), "last": 2, "carry": 5}

    def __init__(self, text, name="program"):
        self.name, self.sizes, self.values, self.body, self.outputs = name, {}, {}, [], []
        blocks = [(-1, self.body)]
        for number, raw in enumerate(text.split("\n"), 1):
            line = raw.split("#")[0].rstrip()
            if not line.strip():
                continue
            depth = len(line) - len(line.lstrip())
            while depth <= blocks[-1][0]:
                blocks.pop()
            try:
                self.line(line.strip(), depth, blocks, number)
            except TrioError as e:
                raise TrioError(f"line {number}: {e}\n    {raw.strip()}") from None
            except SyntaxError:
                raise TrioError(f"line {number}: cannot read this\n    {raw.strip()}") from None
        self.check()

    @classmethod
    def load(cls, path, **sizes):
        """reads a program; sizes given here replace the ones in the file (the same program for a larger or smaller model)"""
        with open(path) as f:
            text = f.read()
        for n, v in sizes.items():
            text, k = re.subn(rf"(?m)^(size\b.*?\b{n}\b)( +\d+)?", rf"\g<1> {v}", text, count=1)
            if not k:
                raise TrioError(f"this program has no size `{n}`")
        return cls(text, os.path.basename(path))

    def line(self, s, depth, blocks, number):
        word, _, rest = s.partition(" ")
        rest = rest.strip()
        if word == "program":
            self.name = rest
        elif word == "size":
            for part in rest.split(","):
                p = part.split()
                self.sizes[p[0]] = int(p[1]) if len(p) > 1 else None
        elif word == "input":
            for m in re.finditer(r"(\w+)\s*\[([^\]]*)\]\s*(exact|index)?", rest):
                self.values[m[1]] = Value(m[1], self.dims(m[2]), "index" if m[3] == "index" else "input", exact=m[3] == "exact")
        elif word == "weight":
            for m in re.finditer(r"((?:\w+\s+)*\w+)\s*\[([^\]]*)\]\s*(spun\b)?", rest):
                for n in m[1].split():
                    self.values[n] = Value(n, self.dims(m[2]), "weight", spun=bool(m[3]))
        elif word == "output":
            self.outputs += [x.strip() for x in rest.split(",")]
        elif word == "each":
            m = re.fullmatch(r"(\w+)(?:\s+of\s+(\w+))?\s*:", rest)
            if not m or m[1] not in self.sizes:
                raise TrioError("expected `each NAME:` with a name from `size`")
            e = Each(m[1], m[2], number)
            blocks[-1][1].append(e)
            blocks.append((depth, e.body))
        else:
            m = re.fullmatch(r"(\w+)\s*(\+?=)\s*(.+)", s)
            if not m:
                raise TrioError("cannot read this")
            blocks[-1][1].append(Assign(m[1], m[2] == "+=", ast.parse(m[3], mode="eval").body, number))

    def dims(self, s):
        d = [x.strip() for x in s.split(",")]
        for x in d:
            if x not in self.sizes:
                raise TrioError(f"`{x}` has no size")
        return d

    # ------------------------------------------------------------------------------------------------ sizes and who depends on whom
    def check(self):
        def walk(body, lanes):
            for s in body:
                if isinstance(s, Each):
                    if s.inside and s.inside not in lanes:
                        raise TrioError(f"line {s.line}: `each {s.lane} of {s.inside}` has to stand inside `each {s.inside}`")
                    walk(s.body, lanes + (s.lane,))
                    continue
                try:
                    dims, seen = self.shape(s.tree, lanes)
                except TrioError as e:
                    raise TrioError(f"line {s.line}: {e}") from None
                old = self.values.get(s.name)
                if s.add and lanes and not (old and not old.lanes):
                    self.values[s.name] = Value(s.name, dims, "sum", seen)          # added up over the lanes
                elif s.add:
                    if not old or set(old.dims) != set(dims):
                        raise TrioError(f"line {s.line}: `{s.name}` {old and list(old.dims)} and {list(dims)} do not have the same sizes")
                    old.seen = worst(old.seen, seen)
                else:
                    self.values[s.name] = Value(s.name, dims, "local" if lanes else "value", seen, lanes=lanes)
        walk(self.body, ())
        for o in self.outputs:
            if o not in self.values:
                raise TrioError(f"output `{o}` is never made")

    def shape(self, t, lanes):
        """-> (dims without lanes, own / earlier / all)"""
        if isinstance(t, ast.Constant):
            return (), "own"
        if isinstance(t, ast.Name):
            if t.id not in self.values:
                raise TrioError(f"`{t.id}` is not known")
            v = self.values[t.id]
            return tuple(d for d in v.dims if d not in lanes), v.seen
        if isinstance(t, ast.Subscript):
            v = self.values[t.value.id]
            idx = t.slice.elts if isinstance(t.slice, ast.Tuple) else [t.slice]
            rows = any(isinstance(i, ast.Name) and self.values[i.id].kind == "index" for i in idx)
            return (("row",) if rows else ()) + v.dims[len(idx):], "own"
        if isinstance(t, ast.BinOp):
            (a, sa), (b, sb) = self.shape(t.left, lanes), self.shape(t.right, lanes)
            if isinstance(t.op, ast.MatMult):
                both = [d for d in a if d in b and d != "row"]
                if not both and not lanes:
                    raise TrioError("nothing to multiply over")
                return tuple(d for d in a if d not in both) + tuple(d for d in b if d not in both), worst(sa, sb)
            out = a + tuple(d for d in b if d not in a)
            return tuple(sorted(out, key=lambda d: d != "row")), worst(sa, sb)
        if isinstance(t, ast.Call):
            f = t.func.id
            n = self.FUNCTIONS.get(f)
            if n is None:
                raise TrioError(f"`{f}` is not a function")
            if len(t.args) not in (n if isinstance(n, tuple) else (n,)):
                raise TrioError(f"`{f}` has the wrong number of arguments")
            if f == "look":
                early = len(t.args) == 4
                if early and not (isinstance(t.args[3], ast.Name) and t.args[3].id == "earlier"):
                    raise TrioError("the fourth word of look() can only be `earlier`")
                got = [self.shape(a, lanes) for a in t.args[:3]]
                if len({frozenset(g[0]) for g in got}) != 1:
                    raise TrioError("q, k and v do not have the same sizes")
                return got[0][0], worst("earlier" if early else "all", *[g[1] for g in got])
            got = [self.shape(a, lanes) for a in t.args]
            if f == "last" and got[1][0][:-1] != tuple(d for d in got[0][0] if d != "row"):
                raise TrioError("last(v, w): w needs the sizes of v and then how many rows")
            if f == "carry" and (len({frozenset(g[0]) for g in got[:3]}) != 1 or any(set(g[0]) - {"row"} for g in got[3:])):
                raise TrioError("carry(q, k, v, keep, gain): q, k and v of the same sizes, one number per row for keep and gain")
            return got[2 if f == "carry" else 0][0], worst("earlier" if f in ("last", "carry") else "own", *[g[1] for g in got])
        if isinstance(t, ast.UnaryOp) and isinstance(t.op, ast.USub):
            return self.shape(t.operand, lanes)
        raise TrioError("this is not part of the language")

    def statements(self, kind=None):
        def walk(body, lanes):
            for s in body:
                if isinstance(s, Each):
                    yield from walk(s.body, lanes + (s.lane,))
                else:
                    yield s, lanes
        return walk(self.body, ())

    def kept(self):
        """values that later rows need and that never change again: the compiler keeps them instead of computing them again"""
        out = []
        for s, lanes in self.statements():
            for t in ast.walk(s.tree):
                if isinstance(t, ast.Call) and t.func.id == "look" and len(t.args) == 4:
                    out += [a.id for a in t.args[1:3] if self.values[a.id].seen in ("own", "earlier") and a.id not in out]
        return out

    def carried(self):
        """values that are handed on from row to row: a memory of fixed size instead of all earlier rows"""
        return [s.name for s, _ in self.statements() if any(isinstance(t, ast.Call) and t.func.id == "carry" for t in ast.walk(s.tree))]


def worst(*seen):
    order = ["own", "earlier", "all"]
    return order[max(order.index(s) for s in seen)]


# ==================================================================================================================== the exact interpreter
class Exact:
    """runs a program with 32-bit numbers and no tricks: what everything else is compared with"""
    def __init__(self, program, eps=1e-5, dtype=np.float32):
        self.p, self.eps, self.dtype = program, eps, dtype

    def run(self, values, rows=None):
        """values: arrays for all inputs and weights, sizes in the order of their names. rows: only these rows of the output (faster)"""
        p, self.v = self.p, dict(values)
        self.v["x"] = np.array(self.v["x"], self.dtype)
        self.size = dict(p.sizes)
        for v in p.values.values():
            if v.kind in ("input", "index", "weight"):
                for d, n in zip(v.dims, np.shape(self.v[v.name])):
                    if self.size.get(d) not in (None, n):
                        raise TrioError(f"`{v.name}`: {d} should be {self.size[d]}, not {n}")
                    self.size[d] = n
        for s in p.body:
            self.statement(s, {})
        return {o: self.v[o] for o in p.outputs}

    def statement(self, s, lanes):
        if isinstance(s, Each):
            n = self.size[s.lane]
            step = 1 if any(isinstance(t, ast.Call) and t.func.id == "look" for a in s.body for t in ast.walk(a.tree if isinstance(a, Assign) else ast.Constant(0))) or any(isinstance(a, Each) for a in s.body) else 1024
            lo, hi = 0, n
            if s.inside:
                share = n // self.size[s.inside]
                lo, hi = lanes[s.inside].start * share, lanes[s.inside].stop * share
            for a in range(lo, hi, step):
                for t in s.body:
                    self.statement(t, {**lanes, s.lane: slice(a, min(hi, a + step))})
            return
        lane = list(lanes)[-1] if lanes else None
        if s.add and lanes:                                     # added up over the lanes
            d, y = self.value(s.tree, lanes, total=True)
            first = all(v.start == 0 for v in lanes.values())
            self.v[s.name] = y if first else self.v[s.name] + y
        else:
            d, y = self.value(s.tree, lanes)
            if lanes:
                self.v["." + s.name] = (d, y)
            else:
                y = self.order(d, y, self.p.values[s.name].dims)
                self.v[s.name] = self.v[s.name] + y if s.add else y

    @staticmethod
    def order(d, y, want):
        return np.transpose(y, [d.index(x) for x in want])

    def value(self, t, lanes, total=False):
        """-> (names of the axes, array); lanes are axes too"""
        if isinstance(t, ast.Constant):
            return [], np.asarray(t.value, self.dtype)
        if isinstance(t, ast.Name):
            if "." + t.id in self.v and lanes:
                return self.v["." + t.id]
            dims, y = list(self.p.values[t.id].dims), self.v[t.id]
            for l, cut in lanes.items():
                if l in dims:
                    y = y[tuple(cut if d == l else slice(None) for d in dims)]
            return dims, y
        if isinstance(t, ast.Subscript):
            v, y = self.p.values[t.value.id], self.v[t.value.id]
            idx = t.slice.elts if isinstance(t.slice, ast.Tuple) else [t.slice]
            for i in idx:
                y = y[self.v[i.id]] if isinstance(i, ast.Name) else y[i.value]
            rows = any(isinstance(i, ast.Name) for i in idx)
            return (["row"] if rows else []) + list(v.dims[len(idx):]), y
        if isinstance(t, ast.BinOp):
            (da, a), (db, b) = self.value(t.left, lanes), self.value(t.right, lanes)
            if isinstance(t.op, ast.MatMult):
                over = [d for d in da if d in db and d != "row" and (total or d not in lanes)]
                keep = [d for d in da if d in db and d not in over]
                if keep:
                    raise TrioError("this product keeps a lane on both sides")
                y = np.tensordot(a, b, ([da.index(d) for d in over], [db.index(d) for d in over]))
                return [d for d in da if d not in over] + [d for d in db if d not in over], y
            dims = sorted(set(da) | set(db), key=lambda d: (da + db).index(d))
            f = lambda d, y: np.expand_dims(np.transpose(y, [d.index(x) for x in dims if x in d]), [i for i, x in enumerate(dims) if x not in d])  # noqa: E731
            a, b = f(da, a), f(db, b)
            return dims, {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.divide}[type(t.op)](a, b)
        if isinstance(t, ast.UnaryOp):
            d, x = self.value(t.operand, lanes)
            return d, -x
        f = t.func.id
        if f == "look":
            return self.look([self.value(a, lanes) for a in t.args[:3]], len(t.args) == 4)
        if f == "carry":
            return self.carry([self.value(a, lanes) for a in t.args])
        got = [self.value(a, lanes) for a in t.args]
        d, x = got[0]
        if f == "rms":
            return d, x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + self.dtype(self.eps))
        if f in ("silu", "sigmoid"):
            y = 1 / (1 + np.exp(-np.clip(x, -60, 60)))
            return d, x * y if f == "silu" else y
        if f == "softplus":
            return d, np.logaddexp(x, 0)
        if f == "exp":
            return d, np.exp(x)
        if f == "last":                                         # each number times the ones above it, with weights of its own
            dw, w = got[1]
            r, n = np.moveaxis(x, d.index("row"), 0), w.shape[-1]
            w = np.transpose(w, [dw.index(a) for a in d if a != "row"] + [len(dw) - 1])
            old = np.concatenate([np.zeros((n - 1,) + r.shape[1:], r.dtype), r])
            return d, np.moveaxis(sum(old[j:j + len(r)] * w[..., j] for j in range(n)), 0, d.index("row"))
        if f == "turn":
            (dc, c), (_, s) = got[1:]
            n = c.shape[1]
            r = np.moveaxis(x, d.index("row"), -2).copy()       # [.., row, d]
            a, b = r[..., :n // 2].copy(), r[..., n // 2:n].copy()
            r[..., :n // 2], r[..., n // 2:n] = a * c[:, :n // 2] - b * s[:, :n // 2], b * c[:, n // 2:] + a * s[:, n // 2:]
            return d, np.moveaxis(r, -2, d.index("row"))
        raise TrioError(f)

    def look(self, qkv, earlier):
        d = qkv[0][0]
        q, k, v = (np.moveaxis(y, dd.index("row"), -2).reshape(-1, y.shape[dd.index("row")], y.shape[-1])[0] for dd, y in qkv)
        out, n = np.empty((q.shape[0], v.shape[1]), self.dtype), q.shape[1]
        for a in range(0, len(q), 1024):
            s = q[a:a + 1024] @ k.T / self.dtype(math.sqrt(n))
            if earlier:
                s[np.arange(len(k))[None] > np.arange(a, a + len(s))[:, None] + len(k) - len(q)] = -np.inf
            s -= s.max(1, keepdims=True)
            np.exp(s, out=s)
            out[a:a + 1024] = (s @ v) / s.sum(1, keepdims=True)
        lane = [x for x in d if x not in ("row", "d")]
        return ["row"] + lane + ["d"], out.reshape((len(q),) + (1,) * len(lane) + (n,))


    def carry(self, qkvfb):
        """a memory of d x d numbers a lane, from the first row to the last: some of it is lost, what k should bring up is corrected to v, q reads"""
        d = qkvfb[2][0]
        lane = [x for x in d if x not in ("row", "d")]
        n = qkvfb[2][1].shape[d.index("d")]
        q, k, v = (np.moveaxis(y, (dd.index("row"), dd.index("d")), (0, -1)).reshape(y.shape[dd.index("row")], -1, n).astype(self.dtype) for dd, y in qkvfb[:3])
        keep, gain = (np.moveaxis(y, dd.index("row"), 0).reshape(y.shape[dd.index("row")], -1).astype(self.dtype) for dd, y in qkvfb[3:])
        T, H = v.shape[:2]
        q, k = (np.repeat(y, H // y.shape[1], 1) / self.dtype(math.sqrt(n)) for y in (q, k))
        M, out = np.zeros((H, n, n), self.dtype), np.empty((T, H, n), self.dtype)
        for t in range(T):
            M *= keep[t][:, None, None]
            M += ((v[t] - np.einsum("hvk,hk->hv", M, k[t])) * gain[t][:, None])[:, :, None] * k[t][:, None]
            out[t] = np.einsum("hvk,hk->hv", M, q[t]) / self.dtype(math.sqrt(n))
        return ["row"] + lane + ["d"], out.reshape((T,) + (1,) * (len(lane) - 1) + ((H,) if lane else ()) + (n,))


def show(path):
    """what the compiler finds out about a program, in words"""
    import engine
    p = Program.load(path)
    c = engine.Compiled(p, keep=bool(p.kept()))
    print(f"{p.name}\n")
    lanes = [s for s in p.body if isinstance(s, Each)]
    print("lanes:   " + ", ".join(f"{p.sizes[s.lane]} x {s.lane}" for s in lanes) + " - nothing in one lane needs another one until they are added up")
    meet = [s.name for s, _ in p.statements() if any(isinstance(t, ast.Call) and t.func.id == "look" for t in ast.walk(s.tree))]
    early = [s.name for s, _ in p.statements() if any(isinstance(t, ast.Call) and t.func.id == "look" and len(t.args) == 4 for t in ast.walk(s.tree))]
    for n in meet:
        print(f"rows:    only `{n}` looks at other rows" + (", and only at earlier ones: blocks of rows never have to wait for later blocks" if n in early else ": everything else goes on block by block while the last block still looks"))
    print("kept:    " + (", ".join(f"`{n}`" for n in p.kept()) + " of earlier rows never change again: kept instead of computed again (the KV cache)" if p.kept() else "nothing: every row can change every row"))
    kinds = {k: [s for s in c.steps if s.kind == k] for k in ("mul", "head", "map")}
    print(f"steps:   {len(kinds['mul'])} products (any engine), {len(kinds['head'])} attention heads (CPU or GPU), {len(kinds['map'])} row programs written for the GPU, for every block of rows")
    flop = sum(2 * s.data["K"] * s.data["oc"] for s in kinds["mul"])
    print(f"work:    {flop / 1e9:.2f} GFLOP a row for products, {4 * 128 * len(kinds['head']) / 1e3:.1f} kFLOP a row for every row that is looked at")


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in ("show", "metal"):
        sys.exit(__doc__)
    if sys.argv[1] == "show":
        for path in sys.argv[2:]:
            show(path)
            print()
    else:
        import engine
        p = Program.load(sys.argv[2])
        print(engine.Compiled(p, keep=bool(p.kept())).source())


if __name__ == "__main__":
    import trio                                                          # the same module engine.py uses, not a second copy of it
    trio.main()
