#!/usr/bin/env python3
"""
engine.py - from a Trio program to work for the three engines.

    e = Engine(program)                                 writes and compiles the GPU programs
    job = e.job(rows, values)                           the plan for this many rows: which products, heads and row programs there are
    job.run()                                           does it; job.view("x") is the result, job.report() who did what and when

Rows are cut into blocks. The program says which rows a value depends on, so the plan knows where blocks have to meet: only where a head
looks at all rows. Everything else goes on block by block, and the next layer starts on the first block while heads still look for the
last one. Where heads only look at earlier rows, blocks never meet and several layers run at the same time.
"""
import ast, ctypes, math, os, subprocess, sys
from collections import namedtuple

import numpy as np

import trio

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "rt", "h3")                                      # from h3-t6000: how to talk to the Neural Engine and the matrix unit
MLX4, MLX8, H3W8, MLX2, HALF, THREE = range(6)
SPIN = 1024                                                              # a spun matrix: its inputs are turned by Walsh-Hadamard in blocks of so many

# a stored matrix: `inputs` x `outputs`, w, s and b are numpy arrays (or anything with a buffer) in the container's own format.
# Several matrices can be stored as one: lane i of this one are the `wide` outputs from first + i * step on (step 0: all outputs in a row).
# signs, block: spun matrices only. +1 or -1 for every input, applied before Walsh-Hadamard, and how many inputs it mixes
Packed = namedtuple("Packed", "fmt w s b inputs outputs group bf16 first wide step signs block", defaults=(0, 0, 0, None, 0))


class CPart(ctypes.Structure):
    _fields_ = [("w", ctypes.c_void_p), ("s", ctypes.c_void_p), ("b", ctypes.c_void_p)] + [(n, ctypes.c_uint32) for n in
                ("fmt", "group", "bf16", "N", "n0", "cols", "at", "k0", "all")]


class CHead(ctypes.Structure):
    _fields_ = [(n, ctypes.c_int32) for n in ("q", "k", "v", "out")] + [(n, ctypes.c_uint32) for n in
                ("qcol", "kcol", "vcol", "ocol", "T", "S", "first", "causal", "turned", "angle_ld", "r0", "r1", "kv", "q_at")] + [(n, ctypes.c_float) for n in ("eps", "scale", "out_scale")] + \
               [(n, ctypes.c_int32) for n in ("cos", "sin", "cache_k", "cache_v")] + [("cache_at", ctypes.c_uint32), ("d", ctypes.c_uint32), ("q_norm", ctypes.c_void_p), ("k_norm", ctypes.c_void_p)]


class CKeep(ctypes.Structure):
    _fields_ = [(n, ctypes.c_int32) for n in ("x", "cos", "sin", "cache_k", "cache_v")] + [(n, ctypes.c_uint32) for n in ("lanes", "r0", "r1", "room", "turned", "angle_ld")] + \
               [("eps", ctypes.c_float), ("d", ctypes.c_uint32), ("unused", ctypes.c_uint32), ("cols", ctypes.c_void_p), ("k_norm", ctypes.c_void_p)]


class CEvent(ctypes.Structure):
    _fields_ = [("engine", ctypes.c_int32), ("kind", ctypes.c_int32), ("item", ctypes.c_int32), ("units", ctypes.c_uint32), ("t0", ctypes.c_double), ("t1", ctypes.c_double)]


def build(out=None):
    """compiles the runtime if it is missing or older than its sources; returns the library's path"""
    out = out or os.path.join(HERE, "build", "libtrio.dylib")
    rt = os.path.join(HERE, "rt")
    parts = [(f"{rt}/trio_rt.mm", "trio_rt.o"), (f"{SRC}/ane_worker.mm", "ane_worker.o"), (f"{rt}/trio_cpu.c", "trio_cpu.o"), (f"{rt}/care.c", "care.o"), (f"{SRC}/amx_kernels.S", "amx_kernels.o")]
    more = [f"{rt}/look_cpu.c", f"{rt}/look_cpu_d.h", f"{rt}/look_cpu.h", f"{rt}/trio_cpu.h", *(f"{SRC}/{n}" for n in ("amx_worker.c", "amx_worker.h", "ane_worker.h", "h3_common.h"))]
    if os.path.exists(out) and all(os.path.getmtime(p) <= os.path.getmtime(out) for p in [p for p, _ in parts] + more):
        return out
    d = os.path.dirname(out)
    os.makedirs(d, exist_ok=True)
    base = ["-O3", "-mcpu=apple-m1", "-fPIC", "-fvisibility=hidden", "-DACCELERATE_NEW_LAPACK", f"-I{SRC}", f"-I{rt}", "-c"]
    for path, name in parts:
        extra = ["-std=c++20", "-fobjc-arc"] if path.endswith(".mm") else ["-std=gnu11", "-D_DARWIN_C_SOURCE"] if path.endswith(".c") else []
        subprocess.run(["clang++" if path.endswith(".mm") else "clang", *base, *extra, path, "-o", os.path.join(d, name)], check=True)
    subprocess.run(["clang++", "-dynamiclib", *[os.path.join(d, n) for _, n in parts], "-framework", "Metal", "-framework", "Foundation", "-framework", "Accelerate",
                    "-framework", "IOSurface", "-lpthread", "-o", out], check=True)
    return out


CARE = None


def care(seconds=15):
    """Watches over this Mac from now on (rt/care.c): if other programs can hardly move for about so long because memory is short, this process ends with
    exit code 75. Returns the library, or None if there is no compiler"""
    global CARE
    if CARE is None:
        try:
            CARE = L = ctypes.CDLL(os.environ.get("TRIO_LIB") or build())
            L.trio_wait.restype, L.trio_wait.argtypes = ctypes.c_double, [ctypes.c_size_t]
            L.trio_care.restype, L.trio_care.argtypes = None, [ctypes.c_double]
            L.trio_waited.restype, L.trio_waited.argtypes = None, [ctypes.c_void_p]
            L.trio_care(float(seconds))
        except (OSError, AttributeError, subprocess.CalledProcessError):
            CARE = False
    return CARE or None


# ==================================================================================================================== row programs for the GPU
class RowProgram:
    """turns assignments that happen row by row into one GPU kernel. A row is done by 256 threads, each with every 256th channel.

    lines: (target, tree, how): how is "set", "fit" or a list of (buffer, signs, block): stored spun, once for every set of signs. fit: 16-bit numbers, every row scaled by a power of two so that its largest one lies
    between 32 and 64; the factor to multiply with later is stored next to them. Large enough that products with small weights do not get
    lost (the Neural Engine drops products below about 2^-15), small enough that their sums stay below the largest 16-bit number"""
    def __init__(self, name, chan, lines, types, sizes, eps, scratch=()):
        self.name, self.chan, self.types, self.sizes, self.eps, self.scratch = name, chan, types, sizes, eps, scratch
        self.lanes = 256 if chan % 256 == 0 else 128
        self.bufs, self.spans, self.writes, self.now, self.passes, self.arrays = [], [], [], {}, [], []
        final = []
        for target, tree, how in lines:
            e = self.expr(tree)
            if isinstance(how, list):
                self.now[target] = v = self.keep(e)
                for buf, signs, block in how:
                    final.append(f"{self.ref(buf, True)}[{self.at(buf)}] = half({self.spin(v, signs, block)});")
            elif how == "fit":
                e = self.reduce(e, "max")
                final.append(f"{self.ref(target, True)}[{self.at(target)}] = half({e});")
                self.after = f"if (sgid == 0u && lane == 0u) {self.ref(target + '.scale', True)}[{'line' if target in self.scratch else 'row'}] = up{len(self.passes) - 1};"
            else:
                v = self.keep(e)
                self.now[target] = v
                final.append(f"{self.ref(target, True)}[{self.at(target)}] = {'half' if types[target] == 'half' else ''}({v});")
        self.final = final

    def at(self, name):
        """where a row's channel is: buffers that hold one block only start with that block"""
        return "line * C + c" if name in self.scratch else "at"

    def ref(self, name, write=False):
        if name not in self.bufs and name not in self.spans:
            (self.spans if self.types[name].startswith("const") else self.bufs).append(name)
        if write and name not in self.writes:
            self.writes.append(name)
        return name.replace(".", "_")

    def keep(self, e):
        """computed in the pass that is being written and remembered per channel"""
        a = f"v{len(self.arrays)}"
        self.arrays.append((a, len(self.passes), e))
        return f"{a}[i]"

    def reduce(self, e, how):
        v, n = self.keep(e), len(self.passes)
        self.passes.append((v, how))
        return f"{v} * inv{n}" + ("[i]" if how == "rms128" else "")

    def spin(self, e, signs, block):
        """times signs, then Walsh-Hadamard in blocks of so many channels, on the values as they are in registers"""
        if self.chan % block or block % 256 or block & (block - 1):
            raise trio.TrioError(f"a row of {self.chan} cannot be spun in blocks of {block}")
        v = self.keep(f"{e} * float({self.ref(signs)}[c])")
        self.passes.append((v, ("spin", block)))
        return v

    def expr(self, t):
        if isinstance(t, str):
            return t
        if isinstance(t, ast.Constant):
            return f"{float(t.value)!r}f"
        if isinstance(t, ast.Name):
            if t.id in self.now:
                return self.now[t.id]
            kind = self.types.get(t.id)
            if kind is None:
                raise trio.TrioError(f"`{t.id}` is not there, or only spun for its products")
            if isinstance(kind, tuple):                                  # stands for something else: (expression as text with {name} for buffers)
                return "(" + kind[0].format(**{n.replace(".", "_"): self.ref(n) for n in kind[1]}) + ")"
            return f"float({self.ref(t.id)}[{'c' if kind.startswith('const') else self.at(t.id)}])"
        if isinstance(t, ast.Subscript):
            sizes = self.sizes[t.value.id]
            idx = t.slice.elts if isinstance(t.slice, ast.Tuple) else [t.slice]
            at = "0u"
            for i, n in zip(idx, sizes):
                at = f"({at} * {n}u + {f'{i.value}u' if isinstance(i, ast.Constant) else f'{self.ref(i.id)}[row]'})"
            return f"float({self.ref(t.value.id)}[{at} * C + c])"
        if isinstance(t, ast.BinOp):
            op = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}.get(type(t.op))
            if op is None:
                raise trio.TrioError("a product cannot stand inside a row program")
            return f"({self.expr(t.left)} {op} {self.expr(t.right)})"
        if isinstance(t, ast.Call) and t.func.id in ("rms", "rms128"):     # over the whole row, or over the 128 channels of a head
            return f"({self.reduce(self.expr(t.args[0]), t.func.id)})"
        if isinstance(t, ast.Call) and t.func.id in ("silu", "sigmoid"):
            return f"{t.func.id}({self.expr(t.args[0])})"
        if isinstance(t, ast.Call) and t.func.id == "spin":
            return self.spin(self.expr(t.args[0]), t.args[1].id, t.args[2].value)
        raise trio.TrioError(f"`{ast.unparse(t)}` cannot stand inside a row program")

    def source(self):
        n, L = self.chan // self.lanes, self.lanes
        args = []
        for i, b in enumerate(self.bufs + self.spans):
            t = self.types[b].replace("const ", "") if isinstance(self.types[b], str) else "half"
            args.append(f"    device {'' if b in self.writes else 'const '}{t} *{b.replace('.', '_')} [[buffer({i})]],\n")
        s = f"// {self.name}\nkernel void {self.name}(\n" + "".join(args)
        s += f"    constant uint2 &rows [[buffer({len(args)})]],                 // the first one, how many\n    uint2 tgid [[threadgroup_position_in_grid]],\n    uint sgid [[simdgroup_index_in_threadgroup]],\n    uint lane [[thread_index_in_simdgroup]])\n{{\n"
        s += f"    const uint line = tgid.x, row = rows.x + line, C = {self.chan}u; (void)row;\n    if (tgid.x >= rows.y) return;\n"
        for a, _, _ in self.arrays:
            s += f"    float {a}[{n}];\n"
        if any(isinstance(how, tuple) for _, how in self.passes):        # half of a threadgroup's memory, so there is one for all of them
            s += "    threadgroup float spinning[16][8][32];\n"
        loop = f"    #pragma unroll\n    for (uint i = 0; i < {n}u; ++i) {{\n        const uint c = i * {L}u + sgid * 32u + lane, at = row * C + c; (void)at;\n"
        for p, (v, how) in enumerate(self.passes):
            if how == "rms128" or isinstance(how, tuple):
                s += loop + "".join(f"        {a}[i] = {e};\n" for a, q, e in self.arrays if q == p) + "    }\n" + (self.heads(p, v[:-3], n) if how == "rms128" else self.spinning(v[:-3], n, how[1]))
                continue
            s += f"    float r{p} = 0.0f;\n" + loop
            s += "".join(f"        {a}[i] = {e};\n" for a, q, e in self.arrays if q == p)
            s += (f"        r{p} += {v} * {v};\n" if how == "rms" else f"        r{p} = max(r{p}, fabs({v}));\n") + "    }\n"
            all_ = [f"t{p}[{i}]" for i in range(L // 32)]
            s += f"    threadgroup float t{p}[{L // 32}];\n    const float q{p} = simd_{'sum' if how == 'rms' else 'max'}(r{p});\n    if (lane == 0u) t{p}[sgid] = q{p};\n    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            if how == "rms":
                s += f"    const float inv{p} = rsqrt(({' + '.join(all_)}) * {1.0 / self.chan!r}f + {self.eps!r}f);\n"
            else:
                m = all_[0]
                for x in all_[1:]:
                    m = f"max({m}, {x})"
                s += f"    const float m{p} = {m};\n"
                s += f"    const float up{p} = exp2(clamp(floor(log2(max(m{p}, 1e-12f) / 32.0f)), -40.0f, 24.0f)), inv{p} = 1.0f / up{p};\n"
        s += loop + "".join(f"        {a}[i] = {e};\n" for a, q, e in self.arrays if q == len(self.passes)) + "".join(f"        {f}\n" for f in self.final) + "    }\n"
        if hasattr(self, "after"):
            s += f"    {self.after}\n"
        return s + "}\n"

    def heads(self, p, v, n):
        """for every 128 channels: 1 / their size. They belong to four of the eight SIMD groups"""
        if self.lanes != 256:
            raise trio.TrioError("an odd number of heads is not supported here")
        return (f"    threadgroup float t{p}[{n}][8];\n    float inv{p}[{n}];\n    #pragma unroll\n    for (uint i = 0; i < {n}u; ++i) {{ const float q = simd_sum({v}[i] * {v}[i]); if (lane == 0u) t{p}[i][sgid] = q; }}\n"
                f"    threadgroup_barrier(mem_flags::mem_threadgroup);\n    #pragma unroll\n    for (uint i = 0; i < {n}u; ++i) {{ const uint g = sgid & 4u; inv{p}[i] = rsqrt((t{p}[i][g] + t{p}[i][g + 1u] + t{p}[i][g + 2u] + t{p}[i][g + 3u]) * (1.0f / 128.0f) + {self.eps!r}f); }}\n")

    def spinning(self, v, n, block):
        """channel c = 256 i + 32 sgid + lane, so a block are a few neighbors i: sums and differences over the bits of i, lane and sgid"""
        if self.lanes != 256:
            raise trio.TrioError(f"a row of {self.chan} cannot be spun")
        s = ""
        for step in (1 << k for k in range(int(math.log2(block // 256)))):
            s += f"""    #pragma unroll
    for (uint i = 0; i < {n}u; ++i) if (!(i & {step}u)) {{ const float a = {v}[i], b = {v}[i + {step}u]; {v}[i] = a + b; {v}[i + {step}u] = a - b; }}
"""
        return s + f"""    #pragma unroll
    for (uint i = 0; i < {n}u; ++i) {{
        float x = {v}[i];
        #pragma unroll
        for (uint k = 0; k < 5u; ++k) {{ const float y = simd_shuffle_xor(x, ushort(1u << k)); x = (lane >> k & 1u) ? y - x : x + y; }}
        {v}[i] = x * {1.0 / math.sqrt(block)!r}f;
    }}
""" + "".join(f"""    #pragma unroll
    for (uint i = {i0}u; i < {min(i0 + 16, n)}u; ++i) spinning[i - {i0}u][sgid][lane] = {v}[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint i = {i0}u; i < {min(i0 + 16, n)}u; ++i) {{
        float x = 0.0f;
        #pragma unroll
        for (uint k = 0; k < 8u; ++k) {{ const float y = spinning[i - {i0}u][k][lane]; x += popcount(k & sgid) & 1u ? -y : y; }}
        {v}[i] = x;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
""" for i0 in range(0, n, 16))


class Custom:
    """a GPU kernel written out, with the same outside as a RowProgram. rows: first row, how many, which block.
    fixed: so many threadgroups; otherwise one for every `per` rows"""
    def __init__(self, name, bufs, spans, writes, threads, types, body, fixed=0, per=1):
        self.name, self.bufs, self.spans, self.writes, self.lanes, self.types, self.body, self.fixed, self.per = name, bufs, spans, writes, threads, dict(types), body, fixed, per

    def source(self):
        args = "".join(f"    device {'' if b in self.writes else 'const '}{self.types[b].replace('const ', '')} *{b.replace('.', '_')} [[buffer({i})]],\n" for i, b in enumerate(self.bufs + self.spans))
        return (f"// {self.name}\nkernel void {self.name}(\n{args}    constant uint4 &rows [[buffer({len(self.bufs) + len(self.spans)})]],\n    uint2 tgid [[threadgroup_position_in_grid]],\n"
                f"    uint sgid [[simdgroup_index_in_threadgroup]],\n    uint lane [[thread_index_in_simdgroup]])\n{{{self.body}}}\n")


# ==================================================================================================================== the compiler
Step = namedtuple("Step", "kind name after data")            # kind: mul, head, keep or map; after: names of steps it waits for


def match(tree, pattern):
    """does an expression look like this? Names in capitals stand for anything: {name: what stood there} or None"""
    got = {}

    def same(t, p):
        if isinstance(p, ast.Name) and p.id.isupper():
            return ast.dump(got.setdefault(p.id, t)) == ast.dump(t)
        if type(t) is not type(p):
            return False
        if isinstance(p, ast.AST):
            return all(same(getattr(t, f, None), getattr(p, f, None)) for f in p._fields if f != "ctx")
        if isinstance(p, list):
            return len(t) == len(p) and all(same(a, b) for a, b in zip(t, p))
        return t == p
    return got if same(tree, ast.parse(pattern, mode="eval").body) else None


SMALL = """
inline float silu(float g) { return g < -40.0f ? 0.0f : g > 40.0f ? g : g / (1.0f + exp(-g)); }
inline float sigmoid(float g) { return 1.0f / (1.0f + exp(-clamp(g, -80.0f, 80.0f))); }
inline float softplus(float g) { return g > 30.0f ? g : log(1.0f + exp(max(g, -80.0f))); }

"""


class Compiled:
    """what a program becomes. Nothing here depends on the number of rows."""
    def __init__(self, p, slab=1792, units=3584, eps=1e-5, keep=False, tag="", basis=None):
        """keep: keys and values that never change again go to a cache that outlives the run, so later rows can be added to it.
        tag: goes into the names of kernels, so that several programs can be compiled together.
        basis: spun matrices only, {weight: (number, block)}; the same number stands for the same signs, so these matrices can share their inputs"""
        self.p, self.slab, self.units, self.eps, self.keep, self.tag = p, slab, units, eps, keep, tag
        self.basis = {w: (basis or {}).get(w, (0, SPIN)) for w, v in p.values.items() if v.spun}
        self.made, self.states, self.spins = {}, {}, {}                  # tables put together from weights: {name: (weight, function of the values)}; memory from row to row; {value: {basis: its buffer}}
        self.steps, self.buffers, self.kernels, self.pending, self.ready, self.meeting, self.scratch = [], {}, [], [], {}, set(), set()
        self.types = {v.name: self.type_of(v) for v in p.values.values() if v.kind in ("input", "index", "weight")}
        for i, s in enumerate(p.body):
            if isinstance(s, trio.Each):
                self.flush()
                calls = {t.func.id for t in self.trees(s) if isinstance(t, ast.Call)}
                (self.look_lanes if "look" in calls else self.carry_lanes if "carry" in calls else self.unit_lanes)(s)
            else:
                self.pending.append((s, self.spun(s.name, p.body[i + 1:])))
        self.flush()

    def spun(self, name, later):
        """are the matrices this value is multiplied with stored spun? Then the value has to be spun too: one of them for every set of signs"""
        found = []
        for s in later:
            for t in self.trees(s) if isinstance(s, trio.Each) else ast.walk(s.tree):
                if isinstance(t, ast.BinOp) and isinstance(t.op, ast.MatMult) and isinstance(t.left, ast.Name) and t.left.id == name:
                    found.append(t.right.id)
            if isinstance(s, trio.Assign) and s.name == name and not s.add:
                break
        if len({w in self.basis for w in found}) > 1:
            raise trio.TrioError(f"`{name}` is multiplied with matrices of which only some are spun")
        first = {}
        for w in found:
            if w in self.basis:
                first.setdefault(self.basis[w], w)
        return list(first.values())

    def input_of(self, x, w):
        """the buffer with the rows this matrix is multiplied with"""
        return self.spins[x][self.basis[w]] if w in self.basis else x

    def type_of(self, v):
        return "const half" if v.kind == "weight" else "uint" if v.kind == "index" else "float" if v.exact else "half" if v.dims[0] == "row" and v.dims[-1] == "chan" else "const half" if v.dims[0] != "row" else "float"

    def trees(self, s):
        for a in s.body:
            if isinstance(a, trio.Each):
                yield from self.trees(a)
            else:
                yield from ast.walk(a.tree)

    def step(self, kind, name, after, **data):
        self.steps.append(Step(kind, name, sorted(set(after)), data))
        return name

    def buffer(self, name, cols, type_="half"):
        self.buffers.setdefault(name, (cols, type_))
        self.types[name] = type_
        return name

    # ------------------------------------------------------------------------------------------------ everything that happens row by row
    def flush(self):
        """the assignments that have piled up become one kernel; a sum over many pieces is added piece by piece"""
        spun, todo, self.pending = dict((id(s), w) for s, w in self.pending), [s for s, _ in self.pending], []
        while todo:
            lines, s = [], todo[0]
            many = [n.id for n in ast.walk(s.tree) if isinstance(n, ast.Name) and isinstance(self.types.get(n.id), list)]
            if many:                                                     # x += (..) * f, with f in pieces: linear, so one piece after the other
                if not s.add or not self.linear(s.tree, many[0]):
                    raise trio.TrioError(f"line {s.line}: `{many[0]}` can only be added to something, times a factor")
                pieces = self.types[many[0]]
                for i, (text, bufs, ready) in enumerate(pieces):
                    self.types[many[0]] = (text, bufs)
                    self.ready.update({b: ready for b in bufs})          # not whoever writes these buffers last
                    self.kernel(f"add_{many[0]}{i}", [(s.name, self.plus(s), "set")], ready)
                self.types[many[0]] = pieces
                todo = todo[1:]
                continue
            while todo and not any(isinstance(n, ast.Name) and isinstance(self.types.get(n.id), list) for n in ast.walk(todo[0].tree)):
                a = todo.pop(0)
                if spun[id(a)]:
                    how = [(self.buffer(f"{a.name}.{k}", self.p.sizes["chan"]), self.signs(w), self.basis[w][1]) for k, w in enumerate(spun[id(a)])]
                    self.spins[a.name] = {self.basis[w]: b for w, (b, _, _) in zip(spun[id(a)], how)}
                    lines.append((a.name, self.plus(a), how))
                    continue
                if a.name not in self.types:
                    self.buffer(a.name, self.p.sizes["chan"])
                lines.append((a.name, self.plus(a), "set"))
            self.kernel("rows_" + "_".join(n for n, _, _ in lines), lines, [])

    def signs(self, weight, first=0, many=None):
        """the table with the signs of (some of) the inputs of a spun matrix"""
        name = f"{weight}.signs{first or ''}"
        self.types[name] = "const half"
        self.made[name] = (weight, lambda v: (np.ones(v[weight].inputs) if v[weight].signs is None else v[weight].signs)[first:first + many if many else None])
        return name

    def spin(self, tree, weight, first=0, many=None):
        """what is multiplied with this matrix, spun if the matrix is"""
        return ast.Call(ast.Name("spin"), [tree, ast.Name(self.signs(weight, first, many)), ast.Constant(self.basis[weight][1])], []) if weight in self.basis else tree

    @staticmethod
    def plus(s):
        return ast.BinOp(ast.Name(s.name), ast.Add(), s.tree) if s.add else s.tree

    @classmethod
    def linear(cls, t, name):
        if isinstance(t, ast.Name):
            return t.id == name
        return isinstance(t, ast.BinOp) and isinstance(t.op, ast.Mult) and (cls.linear(t.left, name) != cls.linear(t.right, name))

    def kernel(self, name, lines, after, chan=None):
        chan = chan or self.p.sizes["chan"]
        name = f"{name}{self.tag}_{len(self.kernels)}"
        k = RowProgram(name, chan, lines, self.types, {v.name: [self.p.sizes[d] for d in v.dims] for v in self.p.values.values()}, self.eps, self.scratch)
        self.kernels.append(k)
        for b in k.bufs:
            after = after + self.ready.get(b, [])
        for b in k.writes:                                               # nobody may still be reading what is written
            after = after + self.readers(b)
        self.step("map", name, after, kernel=k)
        for b in k.writes:
            self.ready[b] = [name]
        return name

    def readers(self, buf):
        """steps that read a buffer since it was last written"""
        out = []
        for s in reversed(self.steps):
            if s.name in self.ready.get(buf, []):
                break
            if buf in (s.data.get("x"), s.data.get("q")) or (s.kind == "map" and buf in s.data["kernel"].bufs):
                out.append(s.name)
        return out

    # ------------------------------------------------------------------------------------------------ lanes
    def product(self, t):
        """h @ W -> (h, W)"""
        if not (isinstance(t, ast.BinOp) and isinstance(t.op, ast.MatMult) and isinstance(t.left, ast.Name) and isinstance(t.right, ast.Name)):
            raise trio.TrioError(f"expected a product of a value and a weight, not `{ast.unparse(t)}`")
        return t.left.id, t.right.id

    def prepared(self, t):
        """turn(rms(h @ Q) * nq, cos, sin) -> (h, Q, nq, (cos, sin)); norm and turn may be missing"""
        angles = norm = None
        if isinstance(t, ast.Call) and t.func.id == "turn":
            angles, t = (t.args[1].id, t.args[2].id), t.args[0]
        if isinstance(t, ast.BinOp) and isinstance(t.op, ast.Mult):
            norm, t = t.right.id, t.left
            if not (isinstance(t, ast.Call) and t.func.id == "rms"):
                raise trio.TrioError(f"`{ast.unparse(t)}`: only rms() can be multiplied by a weight here")
            t = t.args[0]
        return (*self.product(t), norm, angles)

    def slabs(self, name, x, y, units):
        """products of x with the columns in `units` = [(weight, first output, columns)], cut into slabs; returns {unit: step names}.
        Units whose matrices need different inputs have to stand together: what they have in common comes first"""
        K, where, at, n = self.p.sizes["chan"], {}, 0, 0
        inputs = [self.input_of(x, u[0]) for u in units]
        for b in dict.fromkeys(inputs):                                  # one group of slabs for every input
            todo = [(i, u) for i, (u, v) in enumerate(zip(units, inputs)) if v == b]
            if [i for i, _ in todo] != list(range(todo[0][0], todo[-1][0] + 1)):
                raise trio.TrioError(f"{name}: products with the same input have to stand together")
            total = sum(u[2] for _, u in todo)
            count = max(1, -(-total // self.slab))
            while count < total // 64 and (total % count or total // count % 64):
                count += 1
            oc, parts, used = total // count, [], 0
            while todo:
                i, (w, n0, cols) = todo.pop(0)
                take = min(cols, oc - used)
                parts.append((w, n0, take, used, 0))
                where.setdefault(i, []).append(f"{name}{n}")
                used += take
                if take < cols:
                    todo.insert(0, (i, (w, n0 + take, cols - take)))
                if used == oc:
                    self.step("mul", f"{name}{n}", self.ready.get(b, []), x=b, y=y, col=at, K=K, oc=oc, parts=parts, fit=False)
                    at, n, parts, used = at + oc, n + 1, [], 0
        return where

    def sorted_by_input(self, x, units):
        """the same units, those with the same input next to each other"""
        order = list(dict.fromkeys(self.input_of(x, u[0]) for u in units))
        return sorted(units, key=lambda u: order.index(self.input_of(x, u[0])))

    def half(self, x, lanes):
        """products take 16-bit rows; a value that is kept in 32 bits gets a copy first"""
        if self.types.get(x) != "float":
            return x
        y = self.buffer(f"{x}.half.{lanes}", self.p.sizes["chan"], "half")
        self.ready[y] = [self.kernel(f"half_{x}_{lanes}", [(y, ast.Name(x), "set")], self.ready.get(x, []))]
        return y

    def look_lanes(self, s):
        p, P, d = self.p, self.p.sizes, self.p.sizes["d"]
        if d not in (128, 256):
            raise trio.TrioError("heads have to be 128 or 256 wide")
        outer, inner = s, next((a for a in s.body if isinstance(a, trio.Each)), None)
        defs = {a.name: a for a in outer.body + (inner.body if inner else []) if isinstance(a, trio.Assign) and not a.add}
        final = next(a for a in (inner or outer).body if isinstance(a, trio.Assign) and a.add)
        call, O = final.tree.left, final.tree.right.id
        gate = match(call, "LOOK * sigmoid(X @ Z)")
        call = gate["LOOK"] if gate else call
        (x, Q, qn, ang), (x2, K, kn, ang2), (x3, V, vn, ang3) = (self.prepared(defs[a.id].tree if isinstance(a, ast.Name) else a) for a in call.args[:3])
        if len({x, x2, x3}) != 1 or ang != ang2 or vn or ang3 or (gate and gate["X"].id != x):
            raise trio.TrioError(f"line {s.line}: q, k and v have to come from the same value, with q and k prepared alike")
        x = self.half(x, final.name)
        heads, share = P[(inner or outer).lane], P[inner.lane] // P[outer.lane] if inner else 1
        units = []
        for g in range(P[outer.lane]):                                   # lane after lane, so the first lanes are complete early
            units += [(w, i * d, d) for w, i in [(Q, g * share + j) for j in range(share)] + [(K, g), (V, g)]]
        units = self.sorted_by_input(x, units + ([(gate["Z"].id, i * d, d) for i in range(heads)] if gate else []))
        col = {(w, n0 // d): i for i, (w, n0, _) in enumerate(units)}
        qkv, o = self.buffer(f"qkv.{final.name}", len(units) * d), self.buffer(f"o.{final.name}", heads * d)
        kept = self.keep and all(isinstance(a, ast.Name) and a.id in p.kept() for a in call.args[1:3])
        (self.scratch if kept else self.meeting).add(qkv)                # not kept: rows of other blocks are read here
        where = self.slabs(f"{final.name}.in", x, qkv, units)
        self.ready[qkv] = sorted({n for u in where.values() for n in u})
        names, lanes = [], heads // share
        if kept:
            kv = [col[(w, i)] for w in (K, V) for i in range(lanes)]
            keep = self.step("keep", f"{final.name}.keep", [n for u in kv for n in where[u]], q=qkv, cols=[u * d for u in kv], k_norm=kn, angles=ang, lanes=lanes, d=d)
        for h in range(heads):
            if kept:
                names.append(self.step("head", f"{final.name}.head{h}", where[col[(Q, h)]] + [keep], q=qkv, cols=[col[(Q, h)] * d], lane=h // share, out=o, ocol=h * d, q_norm=qn, k_norm=kn, angles=ang, causal=True, d=d))
                continue
            c = [col[(Q, h)], col[(K, h // share)], col[(V, h // share)]]
            names.append(self.step("head", f"{final.name}.head{h}", [n for u in c for n in where[u]], q=qkv, cols=[u * d for u in c], out=o, ocol=h * d, q_norm=qn, k_norm=kn, angles=ang,
                                   causal=len(call.args) == 4, d=d))
        tree = ast.Name(o)
        if gate:                                                         # the gates of all heads lie next to each other
            self.types["gate"] = (f"float({{{qkv.replace('.', '_')}}}[{'line' if kept else 'row'} * {len(units) * d}u + {col[gate['Z'].id, 0] * d}u + c])", [qkv])
            tree = ast.BinOp(tree, ast.Mult(), ast.Call(ast.Name("sigmoid"), [ast.Name("gate")], []))
        self.answers(final.name, o, tree, names, heads * d, O)

    def answers(self, name, o, tree, after, K, O):
        """the answers of all heads times their matrix. They can be tiny or huge, so every row is brought to the same size first"""
        self.ready[o] = after
        self.buffer(f"{o}.scale", 1, "float")
        fit = self.kernel(f"fit_{name}", [(o, self.spin(tree, O), "fit")], [], chan=K)
        self.ready[o] = self.ready[f"{o}.scale"] = [fit]
        y = self.buffer(f"y.{name}", self.p.sizes["chan"])
        ready = self.columns(f"{name}.out", o, y, O, [fit], 0, K)
        self.types[name] = ("float({" + y.replace(".", "_") + "}[at]) * {" + f"{o}.scale".replace(".", "_") + "}[row]", [y, f"{o}.scale"])
        self.ready[name] = self.ready[y] = ready

    def carry_lanes(self, s):
        """heads that carry a memory from row to row: a kernel for everything before the memory, one for the memory itself"""
        P, d = self.p.sizes, self.p.sizes["d"]
        inner = next((a for a in s.body if isinstance(a, trio.Each)), None)
        if d != 128 or inner is None or not self.keep:
            raise trio.TrioError(f"line {s.line}: heads that carry have to be 128 wide, share their keys and be compiled with keep=True")
        defs = {a.name: a.tree for a in s.body + inner.body if isinstance(a, trio.Assign) and not a.add}
        final = next(a for a in inner.body if isinstance(a, trio.Assign) and a.add)
        out = match(final.tree, "rms(M) * NO * silu(X @ Z) @ O")
        c = out and match(defs[out["M"].id], "carry(QQ, KK, VV, exp(-exp(AL) * softplus(X @ A + AB)), sigmoid(X @ B))")
        q, k = (c and match(defs[c[n].id], "rms(silu(last(X @ W, N)))") for n in ("QQ", "KK"))
        v = c and match(defs[c["VV"].id], "silu(last(X @ W, N))")
        if not (q and k and v) or len({m["X"].id for m in (out, c, q, k, v)}) != 1:
            raise trio.TrioError(f"line {s.line}: only the form in programs/qwen35_linear.trio is known for heads that carry")
        name, x, keys, heads, near = final.name, out["X"].id, P[s.lane], P[inner.lane], P[self.p.values[q["N"].id].dims[-1]]
        x = self.half(x, name)
        W = lambda m, n="W": m[n].id
        units = [(W(m), i * d, d) for m, n in ((q, keys), (k, keys), (v, heads)) for i in range(n)] + [(W(out, "Z"), i * d, d) for i in range(heads)]
        C, all_ = (2 * keys + heads) * d, len(units) * d
        if units != self.sorted_by_input(x, units):
            raise trio.TrioError(f"line {s.line}: matrices with the same signs have to stand together")
        qkv, ab = self.buffer(f"qkv.{name}", all_), self.buffer(f"ab.{name}", 2 * up_to(heads, 64))
        new, gains, o = self.buffer(f"new.{name}", C), self.buffer(f"gains.{name}", 2 * heads + 2 * keys, "float"), self.buffer(f"o.{name}", heads * d)
        self.scratch |= {qkv, ab, new, gains}
        self.ready[qkv] = sorted({n for u in self.slabs(f"{name}.in", x, qkv, units).values() for n in u})
        self.ready[ab] = sorted({n for u in self.slabs(f"{name}.ab", x, ab, [(W(c, n), 0, up_to(heads, 64)) for n in ("A", "B")]).values() for n in u})
        self.states = {f"last.{name}": 0, f"memory.{name}": 1}           # which of the two arrays the caller gives as `keep`
        self.types.update({f"last.{name}": "half", f"memory.{name}": "float", "near.w": "const half", "keep.w": "const float", "keep.b": "const float"})
        self.made["near.w"] = (W(q, "N"), lambda val: np.concatenate([np.asarray(val[W(a, "N")]).reshape(-1, near) for a in (q, k, v)]))
        self.made["keep.w"], self.made["keep.b"] = (W(c, "AL"), lambda val: np.exp(np.asarray(val[W(c, "AL")], np.float32))), (W(c, "AB"), lambda val: val[W(c, "AB")])
        if near != 4 or heads > 64 or 64 + 2 * keys > 256:
            raise trio.TrioError(f"line {s.line}: so many heads, or rows that are mixed, are not supported")
        G = 2 * heads + 2 * keys                                         # numbers a row in `gains`: what is kept, what is added, 1 / the lengths of q and k
        one = Custom(f"last_{name}{self.tag}_{len(self.kernels)}", [qkv, ab, f"last.{name}", new, gains], ["near.w", "keep.w", "keep.b"], [f"last.{name}", new, gains], 256, self.types, f"""
    const uint first = tgid.x * 16u;
    if (first >= rows.y) return;
    const uint many = min(16u, rows.y - first);
    device const half *before = last_{name} + rows.z * {3 * C}u;                  // the three rows above this block, saved by the block before
    threadgroup float t[16][{2 * keys}][4];                                    // the length of every q and k, in quarters
    for (uint i = 0; i < {C // 256}u; ++i) {{
        const uint c = i * 256u + sgid * 32u + lane;
        const float4 w = float4(reinterpret_cast<device const half4 *>(near_w)[c]);
        float a, b, d;
        if (first == 0u) {{ a = before[c]; b = before[{C}u + c]; d = before[{2 * C}u + c]; }}
        else {{ device const half *u = qkv_{name} + (first - 3u) * {all_}u + c; a = u[0]; b = u[{all_}]; d = u[{2 * all_}]; }}
        for (uint r = 0; r < many; ++r) {{
            const float e = qkv_{name}[(first + r) * {all_}u + c], v = silu(w.x * a + w.y * b + w.z * d + w.w * e);
            a = b; b = d; d = e;
            new_{name}[(first + r) * {C}u + c] = half(v);
            if (i < {2 * keys * d // 256}u) {{ const float q = simd_sum(v * v); if (lane == 0u) t[r][i * 2u + (sgid >> 2u)][sgid & 3u] = q; }}
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint who = sgid * 32u + lane;
    for (uint r = 0; r < many; ++r) {{
        device float *g = gains_{name} + (first + r) * {G}u;
        if (who < {heads}u) {{
            device const half *x = ab_{name} + (first + r) * {2 * up_to(heads, 64)}u + who;
            g[who] = exp(-keep_w[who] * softplus(float(x[0]) + keep_b[who]));
            g[{heads}u + who] = sigmoid(float(x[{up_to(heads, 64)}]));
        }} else if (who >= 64u && who < {64 + 2 * keys}u) {{
            const uint h = who - 64u;
            g[{2 * heads}u + h] = rsqrt(t[r][h][0] + t[r][h][1] + t[r][h][2] + t[r][h][3] + {self.eps!r}f);
        }}
    }}
    if (first + many == rows.y) {{                                       // the last rows, for the next block
        device half *after = last_{name} + (rows.z + 1u) * {3 * C}u;
        for (uint i = 0; i < {C // 256}u; ++i) {{
            const uint c = i * 256u + who;
            if (rows.y >= 3u) {{ for (uint j = 0; j < 3u; ++j) after[j * {C}u + c] = qkv_{name}[(rows.y - 3u + j) * {all_}u + c]; }}
            else {{
                half v[3];
                for (uint j = 0; j < 3u - rows.y; ++j) v[j] = before[(rows.y + j) * {C}u + c];
                for (uint j = 3u - rows.y; j < 3u; ++j) v[j] = qkv_{name}[(rows.y + j - 3u) * {all_}u + c];
                for (uint j = 0; j < 3u; ++j) after[j * {C}u + c] = v[j];
            }}
        }}
    }}
""", per=16)
        self.kernels.append(one)
        first = self.step("map", one.name, self.ready[qkv] + self.ready[ab], kernel=one, chain=True)
        # eight rows of a head's memory per SIMD group, four lanes each, as in MLX's gated_delta_step_packed
        two = Custom(f"carry_{name}{self.tag}_{len(self.kernels)}", [new, gains, f"memory.{name}", o], [], [f"memory.{name}", o], 64, self.types, f"""
    const uint h = tgid.x / 8u, part = lane & 3u, r = (tgid.x % 8u) * 16u + sgid * 8u + lane / 4u;      // head, a quarter of a row of its memory, which row
    device float *m = memory_{name} + ((h * 128u + r) * 128u + part * 32u);
    float4 M[8];
    for (uint i = 0; i < 8u; ++i) M[i] = reinterpret_cast<device const float4 *>(m)[i];
    const uint key = h / {heads // keys}u;
    for (uint t = 0; t < rows.y; ++t) {{
        device const half4 *q = reinterpret_cast<device const half4 *>(new_{name} + t * {C}u + key * 128u + part * 32u), *k = q + {keys * d // 4}u;
        device const float *g = gains_{name} + t * {G}u;
        const float f = g[h], b = g[{heads}u + h], iq = g[{2 * heads}u + key], ik = g[{2 * heads + keys}u + key];
        float x = 0.0f;
        for (uint i = 0; i < 8u; ++i) {{ M[i] *= f; x += dot(M[i], float4(k[i])); }}
        x += simd_shuffle_xor(x, ushort(1)); x += simd_shuffle_xor(x, ushort(2));
        const float e = (float(new_{name}[t * {C}u + {2 * keys * d}u + h * 128u + r]) - x * ik) * b * ik;
        float y = 0.0f;
        for (uint i = 0; i < 8u; ++i) {{ M[i] += float4(k[i]) * e; y += dot(M[i], float4(q[i])); }}
        y += simd_shuffle_xor(y, ushort(1)); y += simd_shuffle_xor(y, ushort(2));
        if (part == 0u) o_{name}[(rows.x + t) * {heads * d}u + h * 128u + r] = half(y * iq * {1 / math.sqrt(d)!r}f);
    }}
    for (uint i = 0; i < 8u; ++i) reinterpret_cast<device float4 *>(m)[i] = M[i];
""", fixed=heads * 8)
        self.kernels.append(two)
        second = self.step("map", two.name, [first], kernel=two, chain=True)
        self.types["gate"] = (f"float({{{qkv.replace('.', '_')}}}[line * {all_}u + {C}u + c])", [qkv])
        no = W(out, "NO")
        self.types["norm"] = (f"float({{{no}}}[c % 128u])", [no])
        self.types["heads"] = (f"float({{{o.replace('.', '_')}}}[at])", [o])
        self.answers(name, o, ast.parse("rms128(heads) * norm * silu(gate)", mode="eval").body, [second], heads * d, W(out, "O"))

    def columns(self, name, x, y, w, after, k0, K):
        """y = x[:, k0 .. k0 + K] @ w[k0 .. k0 + K, :], cut into slabs of outputs"""
        N = self.p.sizes["chan"]
        count = max(1, -(-N // self.slab))
        while N % count or N // count % 64:
            count += 1
        return [self.step("mul", f"{name}{i}", after, x=x, xcol=k0, y=y, col=i * (N // count), K=K, oc=N // count, parts=[(w, i * (N // count), N // count, 0, k0)], fit=True) for i in range(count)]

    def unit_lanes(self, s):
        P = self.p.sizes
        final = s.body[-1]
        D = final.tree.right.id
        base = {}
        for t in ast.walk(final.tree.left):
            if isinstance(t, ast.BinOp) and isinstance(t.op, ast.MatMult):
                base.setdefault(self.product(t), f"u{len(base)}")
        x = self.half(next(iter(base))[0], final.name)
        n, D_spun = P[s.lane], D in self.basis
        step = self.basis[D][1] if D_spun else 128                       # spinning needs whole blocks
        count = max(1, -(-n // up_to(self.units, step)))
        if n % step or (not D_spun and n % count):
            while n % count or n // count % 128:
                count += 1
        sizes = [(n // step // count + (i < n // step % count)) * step for i in range(count)]

        class Local(ast.NodeTransformer):                                # h @ G becomes a column of what was multiplied before
            def visit_BinOp(_, t):
                return ast.Name(base[self.product(t)]) if isinstance(t.op, ast.MatMult) else ast.BinOp(_.visit(t.left), t.op, _.visit(t.right))
        tree = Local().visit(ast.parse(ast.unparse(final.tree.left), mode="eval").body)
        pieces, at = [], 0
        for i, U in enumerate(sizes):
            g, a, y = f"g{i}.{final.name}", f"a{i}.{final.name}", f"z{i}.{final.name}"
            for b, cols, t in ((g, U * len(base), "half"), (a, U, "half"), (a + ".scale", 1, "float"), (y, P["chan"], "half")):
                self.scratch.add(self.buffer(b, cols, t))
            ups = self.slabs(f"{final.name}{i}.up", x, g, [(w, at, U) for _, w in base])
            for (_, w), v in base.items():
                self.types[v] = ("float({" + g.replace(".", "_") + "}[line * " + f"{U * len(base)}u + {int(v[1:]) * U}u + c])", [g])
            self.ready[g] = sorted({m for u in ups.values() for m in u})
            act = self.kernel(f"act_{final.name}", [(a, self.spin(tree, D, at, U), "fit")], [], chan=U)
            down = self.columns(f"{final.name}{i}.down", a, y, D, [act], at, U)
            self.steps[-len(down):] = [st._replace(data={**st.data, "xcol": 0}) for st in self.steps[-len(down):]]      # a holds this piece only
            pieces.append(("float({" + y.replace(".", "_") + "}[line * C + c]) * {" + f"{a}.scale".replace(".", "_") + "}[line]", [y, f"{a}.scale"], down + [act]))
            at += U
        self.types[final.name] = pieces

    def order(self):
        """the steps so that nothing comes before what it waits for"""
        done, out, todo = set(), [], list(self.steps)
        while todo:
            some = [s for s in todo if all(a in done for a in s.after)]
            if not some:
                raise trio.TrioError("the plan waits for itself: " + ", ".join(s.name for s in todo[:5]))
            for s in todo[:]:
                if all(a in done for a in s.after):
                    out.append(s); done.add(s.name); todo.remove(s)
        return out

    def source(self):
        return source([self])


def compiled(programs, each=None, **options):
    """one program, or several for a model whose layers differ. each: a dict of options for every one of them"""
    programs = programs if isinstance(programs, (list, tuple)) else [programs]
    return [Compiled(p, **{**options, **(each[i] if each else {})}, tag=f"_{i}" if len(programs) > 1 else "") for i, p in enumerate(programs)]


def source(plans):
    """everything the GPU needs, in Metal's language"""
    with open(os.path.join(HERE, "rt", "trio.metal")) as f:
        base = f.read()
    return base + SMALL + "\n".join(k.source() for c in plans for k in c.kernels)


# ==================================================================================================================== running
def up_to(n, k):
    return -(-n // k) * k


class Plan:
    """the steps of a compiled program in an order that works, and what the job has to know about them"""
    def __init__(self, c):
        self.c, self.steps = c, c.order()
        step = {s.name: s for s in self.steps}
        self.place = {s.name: i / len(self.steps) for i, s in enumerate(self.steps)}

        def before(names):                                               # everything these wait for
            out, todo = set(), list(names)
            while todo:
                a = todo.pop()
                if a not in out:
                    out.add(a)
                    todo += step[a].after
            return out
        first = before(a for s in self.steps if s.kind == "head" for a in s.after) if c.meeting else set()       # blocks never meet: one after the other from beginning to end
        self.keeping = before(s.name for s in self.steps if s.kind == "keep" or s.data.get("chain"))
        self.early, self.late = [s for s in self.steps if s.name in first], [s for s in self.steps if s.name not in first]
        waited = {a for s in self.steps for a in s.after}
        self.last = [s.name for s in self.steps if s.name not in waited]


class Engine:
    ENGINES = {"gpu": 1, "cpu": 2, "gpu+cpu": 3, "gpu+ane": 5, "cpu+ane": 6, "all": 7}

    def __init__(self, program, library=None, each=None, **options):
        """program: one, or a list of them if the layers of a model differ; each: a dict of options for every program in the list"""
        self.plans, self.ups = [Plan(c) for c in compiled(program, each, **options)], {}
        self.c, self.steps = self.plans[0].c, self.plans[0].steps
        self.lib = L = ctypes.CDLL(library or os.environ.get("TRIO_LIB") or build())
        P, I, U, D = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, ctypes.c_double
        for name, res, args in (("open", P, [ctypes.c_char_p, ctypes.c_char_p, I]), ("buf", I, [P, U, U, U, P]), ("ptr", P, [P, I]),
                                ("mul", I, [P, I, U, I, U, U, U, U, U, U, U, U, U, ctypes.c_float, I, P, I, P]), ("head", I, [P, P, I, P]), ("map", I, [P, ctypes.c_char_p, U, U, U, U, U, U, I, P, I, P, P, I, P]), ("rest", None, [P, I]), ("held", D, [P]),
                                ("go", I, [P, U]), ("phase", None, [P, I, I]), ("keep", I, [P, P, I, P]), ("rows", None, [P, U, U]), ("rank", None, [P, I, D]), ("clear", None, [P]), ("close", None, [P]), ("weights_changed", None, [P]), ("error", ctypes.c_char_p, [P]), ("log", I, [P, P, I]), ("set", None, [P, ctypes.c_char_p, D]), ("speeds", None, [P, P]), ("cpu_times", None, [P, P]), ("ane", I, [P, U, U, U, P, P, P]), ("copied", D, [P]), ("memory", D, [P]), ("scratch", None, [P, I]), ("also", None, [P, P, ctypes.c_size_t])):
            f = getattr(L, "trio_" + name)
            f.restype, f.argtypes = res, args
        err = ctypes.create_string_buffer(2000)
        self.h = L.trio_open(source([p.c for p in self.plans]).encode(), err, len(err))
        if not self.h:
            raise trio.TrioError(err.value.decode())

    def up(self, m):
        """the power of two that brings small weights to the size the video model's have (0.13 to 0.25). The Neural Engine loses products
        below about 2^-15, and with weights around 0.01 that would be many. Estimated from the scales, longest column at most 64"""
        key = (m.w if m.s is None else m.s).ctypes.data
        if key not in self.ups and m.fmt == THREE:                       # two of three weights are not zero, more or less
            v = (np.asarray(m.s, np.float32).reshape(m.inputs // 256, m.outputs // 32, 2, 32) ** 2) * (2 / 3)
            self.ups[key] = 2.0 ** max(0, min(10, math.floor(math.log2(min(0.25 / max(math.sqrt(float(v.mean())), 1e-9), 64 / max(math.sqrt(float(v.sum((0, 2)).max()) * 128), 1e-9))))))
        if key not in self.ups and m.fmt == HALF:
            w = np.asarray(m.w, np.float32)
            self.ups[key] = 2.0 ** max(0, min(10, math.floor(math.log2(min(0.25 / max(float(np.sqrt((w ** 2).mean())), 1e-9), 64 / max(float(np.sqrt((w ** 2).sum(1).max())), 1e-9))))))
        if key not in self.ups:
            s, b = (None if a is None else (a.astype(np.uint32) << 16).view(np.float32) if m.bf16 else a.view(np.float16).astype(np.float32) for a in (m.s, m.b))
            if m.fmt == H3W8:                                            # the largest of 32 weights is 127 scales
                v = ((127 * s) ** 2 / 5).reshape(m.outputs // 32, -1, 32).transpose(0, 2, 1).reshape(m.outputs, -1)
            else:                                                        # the 32, 64 or 128 weights of a group reach from b to b + width
                width = s * {MLX2: 3, MLX4: 15, MLX8: 255}[m.fmt]
                v = (width ** 2 / 22 + (b + width / 2) ** 2).reshape(m.outputs, -1)
            longest = math.sqrt(float(v.sum(1).max()) * m.group)
            self.ups[key] = 2.0 ** max(0, min(10, math.floor(math.log2(min(0.25 / max(math.sqrt(float(v.mean())), 1e-9), 64 / max(longest, 1e-9))))))
        return self.ups[key]

    def set(self, what, value):
        self.lib.trio_set(self.h, what.encode(), float(value))

    def speeds(self):
        """TFLOPS learned so far: {engine: (products, attention)}"""
        v = (ctypes.c_double * 6)()
        self.lib.trio_speeds(self.h, v)
        return {n: (v[2 * i] / 1e12, v[2 * i + 1] / 1e12) for i, n in enumerate(("gpu", "cpu", "ane"))}

    def cpu_times(self):
        """seconds of the CPU in the last run: unpacking weights, bringing rows into the matrix unit's order, products, attention"""
        v = (ctypes.c_double * 4)()
        self.lib.trio_cpu_times(self.h, v)
        return list(v)

    def ane(self, X, W):
        """X @ W on the Neural Engine alone, without the scaling that protects small products; for tests"""
        X, W = (np.ascontiguousarray(a, np.float16) for a in (X, W))
        Y = np.zeros((X.shape[0], W.shape[1]), np.float16)
        if self.lib.trio_ane(self.h, W.shape[0], W.shape[1], X.shape[0], *(a.ctypes.data for a in (X, W, Y))):
            raise trio.TrioError(self.lib.trio_error(self.h).decode())
        return Y.astype(np.float32)

    def rest(self, all=False):
        """nothing will run for a while, so others may have the memory; all: the weights' too. Metal gets everything ready again before the next run"""
        if self.h:
            self.lib.trio_rest(self.h, int(all))

    def clear(self):
        """forgets the last job and the memory it was given, which may then go back to where it came from"""
        if self.h:
            self.lib.trio_clear(self.h)

    def also(self, arrays):
        """weights this engine does not use, but whoever goes on after a run does. While it runs they stay in memory like its own; until the next job"""
        for a in arrays:
            self.lib.trio_also(self.h, a.ctypes.data, a.nbytes)

    def memory(self):
        """bytes this engine has for itself: what a job works in, and the Neural Engine's places. Not the weights, not what is kept"""
        return self.lib.trio_memory(self.h) if self.h else 0.0

    def close(self):
        """gives everything back; jobs made with this engine are over"""
        if self.h:
            self.lib.trio_close(self.h)
            self.h = None

    def job(self, rows, values, layers=1, block=None, scratch=2, only_kept=False):
        """values: inputs and weights by name. A list of them: several shots (or prompts) at once, each with its own inputs.
        layers: the program this many times in a row; values["weights"] may then be a list with the weights of every layer. If there are
        several programs, "program" in there says which one it is for.
        block: rows of a block. scratch: how many blocks can be in work at the same time in the parts that need a lot of memory.
        only_kept: the kept keys and values are all that is wanted, so the last layer ends with them"""
        return Job(self, rows, values if isinstance(values, (list, tuple)) else [values], layers, block, scratch, only_kept)


def rows_of_a_block(T):
    """small blocks give everybody something to do, but the Neural Engine and the matrix unit like large ones (measured: 2816 to 3712)"""
    n = max(-(-T // 2816), min(3, T // 1280), 1)
    return up_to(-(-T // n), 64)


class Job:
    """a compiled program with real sizes, inputs and weights"""
    WINDOW = 4                                                           # so many layers can be in work at the same time if blocks never meet
    LAG = 0.3                                                            # how many layers a block stays behind the one before

    def __init__(self, e, rows, shots, layers, block, scratch, only_kept):
        self.e, self.rows, self.keep, self.names, self.items, self.scratch = e, rows, [], [], [], scratch
        e.lib.trio_clear(e.h)
        self.block = up_to(block or rows_of_a_block(rows), 64)
        self.blocks = [(a, min(a + self.block, rows)) for a in range(0, rows, self.block)]
        self.small, self.shots, self.bufs = {}, shots, [{} for _ in shots]
        self.xids, self.kvs, self.version, self.turn, self.places = {}, {}, {}, {}, []
        self.causal = all(s.data["causal"] for p in e.plans for s in p.steps if s.kind == "head")
        last, heads, period = [[[] for _ in self.blocks] for _ in shots], {}, 1 if len(e.plans) == 1 else max(len(v["weights"]) for v in shots)
        for layer in range(layers):                                      # layer after layer, so earlier layers go first
            for k, values in enumerate(shots):
                w = values.get("weights")
                values = {**values, **(w[layer % len(w)] if w else {})}
                plan = e.plans[values.get("program", 0)]
                last[k] = self.add(plan, values, k, layer, last[k], heads, plan.keeping if only_kept and layer == layers - 1 else None)
            if layer == min(layers, 3 if not self.causal else self.WINDOW + (1 if period == 1 else 2 * min(period, 4))) - 1:
                self.prove()                                             # later layers repeat what has been proven for these
        if len(shots) == 1 and not self.causal and len(self.blocks) > 1:
            self.phases()
        if not any(p.c.meeting for p in e.plans) and len(self.blocks) > 1:                    # every block follows the one before at a distance, so they never all want the same thing at once
            for i, (layer, b, place) in enumerate(self.places):
                e.lib.trio_rank(e.h, i, layer + self.LAG * b + place)

    def add(self, plan, values, shot, layer, last, heads, only=None):
        """one layer of one shot; last: per block, what it waits for. Returns the same for the layer after. only: just these steps"""
        e, buf = self.e, self.bufs[shot]
        L, h, c, p = e.lib, e.h, plan.c, plan.c.p
        sets = self.WINDOW if self.causal else 2                         # a layer's keys and values are read until the last block is done with them

        def ints(v):
            return (ctypes.c_int * max(1, len(v)))(*v)

        def pointer(a):
            if not a.flags.c_contiguous:
                raise trio.TrioError("weights have to lie in memory in one piece, row after row")
            self.keep.append(a)
            return a.ctypes.data

        angles = {n for s in plan.steps for n in s.data.get("angles") or ()}

        def cache():
            """where this layer keeps its keys and values: [lane][room][d] each, or what its heads carry: the last rows [blocks + 1][near - 1][..]
            and the memory [head][d][d]. Both belong to the caller"""
            if f"keep {layer}" not in buf:
                for i, a in enumerate(values["keep"]):
                    self.keep.append(a)
                    b = L.trio_buf(h, a.shape[0] * a.shape[1], a.shape[2], a.itemsize, a.ctypes.data)
                    if b < 0:
                        raise trio.TrioError(L.trio_error(h).decode())
                    buf[f"keep {layer}" if i == 0 else f"kept {layer}"] = b
            return buf[f"keep {layer}"], buf[f"kept {layer}"], values["keep"][0].shape[1]

        def buffer(n):
            if n in c.states:
                return cache()[c.states[n]]
            key = f"{n} {layer % sets}" if n in c.meeting else f"{n} {b % self.scratch}" if n in c.scratch else n
            if n in c.buffers and len(e.plans) > 1:                      # programs share what is alike
                key += " x{} {}".format(*c.buffers[n])
            if key in buf:
                return buf[key]
            if n in c.buffers:
                cols, kind = c.buffers[n]
                i = L.trio_buf(h, self.block if n in c.scratch else self.rows, cols, 2 if kind == "half" else 4, None)
                if i >= 0:
                    L.trio_scratch(h, i)
            else:
                v, kind = p.values[n], c.types[n]
                a = np.asarray(values[n])
                have = len(a) if c.keep and n in angles else self.rows   # angles are needed for all rows that will ever be kept
                if a.shape[0] != have:
                    raise trio.TrioError(f"`{n}` has {a.shape[0]} rows, not {self.rows}")
                a = a.astype({"half": np.float16, "float": np.float32, "uint": np.uint32}[kind]).reshape(have, -1)
                i = L.trio_buf(h, have, a.shape[1], a.itemsize, None)
                if i >= 0:
                    ctypes.memmove(L.trio_ptr(h, i), pointer(np.ascontiguousarray(a)), a.nbytes)
            if i < 0:
                raise trio.TrioError("no memory")
            buf[key] = i
            return i

        def span(n):                                                     # the rows of this block in that buffer
            return (0, r1 - r0) if n in c.scratch else (r0, r1)

        def before(names):
            """whoever used these buffers for an earlier block has to be done with them"""
            out = []
            for n in names:
                if n in c.scratch:
                    t = self.turn.setdefault(buffer(n), [None, [], []])
                    if t[0] != (layer, b):
                        t[:] = [(layer, b), [], t[1]]
                    out += t[2]
            return out

        def small(n):                                                    # tables and vectors
            weight, make = c.made.get(n, (n, None))
            key = (n, id(c), id(values[weight]))
            if key not in self.small:
                self.small[key] = np.ascontiguousarray(np.asarray(make(values) if make else values[n]).astype(np.float32 if c.types[n] == "const float" else np.float16))
            return self.small[key]

        def number(table, key):
            return table.setdefault(key, len(table))

        done, slabs = {}, {s.name: s.data for s in plan.steps if s.kind == "mul"}
        every = range(len(self.blocks))
        for s, b in [(s, b) for s in plan.early for b in every] + [(s, b) for b in every for s in plan.late]:
            if only is not None and s.name not in only:
                continue
            (r0, r1), d = self.blocks[b], s.data
            if s.kind == "head":                                         # its own queries, but keys and values of all blocks (or the earlier ones)
                kv, wide = [k for k in d["cols"][1:]], d["d"]
                meets = {a for a in s.after if a.endswith(".keep")} if "lane" in d else {a for a in s.after if a in slabs and any(slabs[a]["col"] < k + wide and k < slabs[a]["col"] + slabs[a]["oc"] for k in kv)}
                wait = [done[a, o] for a in s.after for o in every if o == b or (a in meets and (o < b or not d["causal"]))]
            else:
                wait = [done[a, b] for a in s.after] or list(last[b])
                if s.kind == "mul" and d["y"] in c.meeting and self.causal:
                    wait += heads.get((shot, layer - sets), [])          # these keys and values are written over what that layer used
                if d.get("chain") and b:                                 # the memory goes from block to block
                    wait.append(done[s.name, b - 1])
            wait += before([d["y"]] if s.kind == "mul" else [d["out"]] if s.kind == "head" else d["kernel"].writes if s.kind == "map" else [])
            uses = []
            if s.kind == "mul":
                parts = (CPart * len(d["parts"]))()
                for q, (w, n0, cols, at, k0) in zip(parts, d["parts"]):
                    m = values[w]
                    q.w, q.s, q.b = (None if a is None else pointer(a) for a in (m.w, m.s, m.b))
                    q.fmt, q.group, q.bf16, q.N, q.n0, q.cols, q.at, q.k0, q.all = m.fmt, m.group, m.bf16, m.outputs, m.first + (n0 if not m.step else self.column(m, n0, cols)), cols, at, k0, m.inputs
                x, y, xcol, n = buffer(d["x"]), buffer(d["y"]), d.get("xcol", 0), up_to(r1 - r0, 64)
                i = L.trio_mul(h, x, xcol, y, d["col"], d["K"], d["oc"], r0, span(d["x"])[0], span(d["y"])[0], n, self.block, number(self.xids, (x, xcol, d["K"], b, self.version.get((x, b), 0))),
                               1.0 if d["fit"] else min(e.up(values[w]) for w, *_ in d["parts"]), len(parts), parts, len(wait), ints(wait))
                uses = [(x, *span(d["x"]), xcol, xcol + d["K"], False), (y, *span(d["y"]), d["col"], d["col"] + d["oc"], True)]
            elif s.kind == "head":
                S = r1 if d["causal"] else self.rows
                x, y = buffer(d["q"]), buffer(d["out"])
                here = span(d["q"])[0]                                   # the queries may lie in a buffer that only holds this block
                q = CHead(q=x, k=x, v=x, out=y, qcol=d["cols"][0], kcol=kv[0] if kv else 0, vcol=kv[1] if kv else 0, ocol=d["ocol"], T=S, S=S, r0=r0, r1=r1, q_at=r0 - here,
                          kv=number(self.kvs, (shot, layer, d.get("lane"), *kv)), causal=int(d["causal"]), eps=c.eps, scale=1 / math.sqrt(wide), d=wide, out_scale=1, cos=-1, sin=-1, cache_k=-1, cache_v=-1)
                if d["angles"]:
                    q.cos, q.sin = (buffer(n) for n in d["angles"])
                    q.turned = q.angle_ld = np.shape(values[d["angles"][0]])[1]
                if d["q_norm"]:
                    q.q_norm, q.k_norm = pointer(small(d["q_norm"])), pointer(small(d["k_norm"]))
                if "lane" in d:
                    q.cache_k, q.cache_v, room = cache()
                    q.cache_at = d["lane"] * room
                i = L.trio_head(h, ctypes.byref(q), len(wait), ints(wait))
                heads.setdefault((shot, layer), []).append(i)
                uses = [(x, *span(d["q"]), d["cols"][0], d["cols"][0] + wide, False)] + [(x, 0, S, k, k + wide, False) for k in kv] + [(y, r0, r1, d["ocol"], d["ocol"] + wide, True)]
                if "lane" in d:
                    uses += [(k, 0, r1, 0, 1, False) for k in cache()[:2]]
            elif s.kind == "keep":
                x, (ck, cv, room), cols = buffer(d["q"]), cache(), (ctypes.c_uint32 * len(d["cols"]))(*d["cols"])
                q = CKeep(x=x, cos=-1, sin=-1, cache_k=ck, cache_v=cv, lanes=d["lanes"], r0=r0, r1=r1, room=room, eps=c.eps, d=d["d"], cols=ctypes.addressof(cols))
                if d["angles"]:
                    q.cos, q.sin = (buffer(n) for n in d["angles"])
                    q.turned = q.angle_ld = np.shape(values[d["angles"][0]])[1]
                if d["k_norm"]:
                    q.k_norm = pointer(small(d["k_norm"]))
                i = L.trio_keep(h, ctypes.byref(q), len(wait), ints(wait))
                uses = [(x, *span(d["q"]), k, k + d["d"], False) for k in d["cols"]] + [(k, r0, r1, 0, 1, True) for k in (ck, cv)]
            else:
                k = d["kernel"]
                spans, bufs = [small(n) for n in k.spans], [buffer(n) for n in k.bufs]
                i = L.trio_map(h, k.name.encode(), r0, r1 - r0, k.lanes, getattr(k, "fixed", 0), getattr(k, "per", 1), b, len(bufs), ints(bufs), len(spans), (ctypes.c_void_p * max(1, len(spans)))(*[pointer(a) for a in spans]),
                               (ctypes.c_size_t * max(1, len(spans)))(*[a.nbytes for a in spans]), len(wait), ints(wait))
                uses = [(buffer(n), *((0, 1) if n in c.states else span(n)), 0, 1 << 30, n in k.writes) for n in k.bufs]
            if i < 0:
                raise trio.TrioError(f"{s.name}: {L.trio_error(h).decode()}")
            for x, _, _, _, _, w in uses:
                if w:
                    self.version[x, b] = self.version.get((x, b), 0) + 1
                if x in self.turn:
                    self.turn[x][1].append(i)
            done[s.name, b] = i
            self.names.append(f"{shot}.{layer}.{s.name}@{b}")
            self.places.append((layer, b, plan.place[s.name]))
            self.items.append((s.kind, wait, uses))
        return [[done[a, b] for a in plan.last if (a, b) in done] for b in every]

    @staticmethod
    def column(m, n0, cols):
        """matrices that lie in one another: where these outputs are"""
        if n0 // m.wide != (n0 + cols - 1) // m.wide:
            raise trio.TrioError("a product reaches over the end of a piece of a matrix")
        return n0 // m.wide * m.step + n0 % m.wide

    def phases(self):
        """While the heads of a layer look, which products can go on next to them? Everything that does not wait for the last block, and
        what the next heads do not need to begin. The runtime balances the two: attention against these products."""
        last, heads, layer, first = len(self.blocks) - 1, {}, [], {}
        of = [-1] * len(self.items)                                      # the latest heads an item waits for
        tail = [False] * len(self.items)                                 # does it wait for those of the last block?
        for i, (kind, wait, _) in enumerate(self.items):
            here = self.names[i].split(".")[1]
            for a in wait:
                p, t = (heads[a], self.names[a].endswith(f"@{last}")) if a in heads else (of[a], tail[a])
                if p > of[i]:
                    of[i], tail[i] = p, t
                elif p == of[i]:
                    tail[i] |= t
            if kind == "head":
                if here not in layer:
                    layer.append(here)
                    first[len(layer) - 1] = i
                heads[i] = len(layer) - 1
        needed, todo = set(), list(first.values())                       # what the first head of a layer waits for
        while todo:
            for a in self.items[todo.pop()][1]:
                if a not in needed and a not in heads:
                    needed.add(a)
                    todo.append(a)
        for i, (kind, _, _) in enumerate(self.items):
            p = heads[i] if kind == "head" else of[i] if of[i] >= 0 and not tail[i] else of[i] + 1 if i not in needed else -1
            self.e.lib.trio_phase(self.e.h, i, p)

    def prove(self):
        """no two items that could run at the same time may use the same memory, unless both only read it"""
        before, used = [], {}                                            # before: as bits, everything that is surely over when an item starts
        for i, (_, wait, uses) in enumerate(self.items):
            b = 0
            for a in wait:
                b |= before[a] | 1 << a
            before.append(b)
            for x, r0, r1, c0, c1, w in uses:
                for j, q0, q1, d0, d1, w2 in used.get(x, ()):
                    if (w or w2) and r0 < q1 and q0 < r1 and c0 < d1 and d0 < c1 and j != i and not b >> j & 1:
                        raise trio.TrioError(f"`{self.names[i]}` and `{self.names[j]}` could use the same memory at the same time")
                used.setdefault(x, []).append((i, r0, r1, c0, c1, w))

    def view(self, name, shot=0):
        """a buffer's memory as an array, no copy"""
        c = next(p.c for p in self.e.plans if name in p.c.buffers or name in p.c.p.values)
        cols, kind = c.buffers[name] if name in c.buffers else (int(np.prod([c.p.sizes[k] for k in c.p.values[name].dims[1:]])), c.types[name])
        t = {"half": (ctypes.c_uint16, np.float16), "float": (ctypes.c_float, np.float32), "uint": (ctypes.c_uint32, np.uint32)}[kind]
        a = np.ctypeslib.as_array(ctypes.cast(self.e.lib.trio_ptr(self.e.h, self.bufs[shot][name]), ctypes.POINTER(t[0])), (self.rows, cols))
        return a.view(t[1])

    def put(self, name, array, shot=0):
        self.view(name, shot)[:] = array

    def run(self, engines="all", past=0, rows=0):
        """past: rows that were kept before the first row of this run; rows: only the first ones of the plan"""
        self.e.lib.trio_rows(self.e.h, past, rows)
        rc = self.e.lib.trio_go(self.e.h, Engine.ENGINES[engines] if isinstance(engines, str) else engines)
        if rc:
            raise trio.TrioError(self.e.lib.trio_error(self.e.h).decode())

    def events(self):
        n = self.e.lib.trio_log(self.e.h, None, 0)
        v = (CEvent * max(1, n))()
        self.e.lib.trio_log(self.e.h, v, n)
        return [(("gpu", "cpu", "ane")[x.engine], ("mul", "head", "map", "feed")[x.kind], self.names[x.item], x.units, x.t0, x.t1) for x in v[:n]]

    def report(self):
        """seconds, and how much of that time every engine was working on what"""
        ev = self.events()
        total = max(e[5] for e in ev)
        busy, seen = {}, set()
        for who, kind, name, units, a, b in ev:
            if who == "gpu" and (a, b) in seen:                          # several small things in one GPU command: count them once
                continue
            seen.add((a, b))
            busy[(who, kind)] = busy.get((who, kind), 0.0) + b - a
        return total, {k: v / total for k, v in sorted(busy.items())}


if os.environ.get("TRIO_CARE"):                                          # the tests: also while a model is loaded that we have nothing to do with
    care()
