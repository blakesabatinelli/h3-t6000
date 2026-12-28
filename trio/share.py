"""
share.py - the processor takes part in the products while words are written

To hand work from the GPU to the processor and back the usual way takes longer than most products of a step. So nobody hands anything over: a GPU program
that has an input ready also puts it where the processor's threads look (rt/share.c), and a number next to it. They compute the last outputs of the
matrix while the GPU computes the others, and the next GPU program picks them up. A word is written with some 250 such products.

    tell     the end of a GPU program: rows and number are there for everybody, not only for the GPU
    wait     the beginning of the program that needs the outputs. If the processor does not answer in time, it goes on without, and lost() says so
    learn    how much is best for the processor was measured once for this Mac (run_fast.sh): what it reads from memory, the GPU cannot read. But the GPU
             writes down how long it had to wait for it, and if other programs need the processor, or it is hot, it gets less for a while
"""
import ctypes, os, subprocess, sys

import mlx.core as mx
import numpy as np

import five

HERE = os.path.dirname(os.path.abspath(__file__))
SLOTS, FLAGS, ROWS = 4, 1024, 12                                         # as in rt/share.c
INPUTS = SLOTS * ROWS * 32                                               # numbers that say an input is ready, 32 places from one to the next; then one for the outputs of every slot
KINDS = ("z", "q", "out", "up", "down")                                  # whose last outputs: of the layers with a memory, of those that look back, of both
LOST, WAITED = (INPUTS + SLOTS) * 32, (INPUTS + SLOTS + 1) * 32          # in what the GPU writes: a product that was not done in time; how often it looked, for every product
# how many of a matrix's blocks of 32 outputs the processor computes, up to so many rows: a part of what the matrices with the same input have together
TAKE = five.measured("share", [[1, 0, 0, 0, 0, 0], [2, 0, 0, 0, 0, 0], [4, 0.234, 0.125, 0, 0.14, 0.15], [12, 0.225, 0.112, 0.131, 0.165, 0.15]])


def fast_cores():
    """how many this Mac has. The others would only keep them waiting"""
    n, size = ctypes.c_int(0), ctypes.c_size_t(ctypes.sizeof(ctypes.c_int))
    try:
        ctypes.CDLL(None).sysctlbyname(b"hw.perflevel0.physicalcpu", ctypes.byref(n), ctypes.byref(size), None, ctypes.c_size_t(0))
    except AttributeError:
        pass
    return n.value or 8


# 6 were the best with 8 fast cores; one is for whoever tells the GPU what to do. run_fast.sh finds out what is best on this Mac
THREADS = int(os.environ.get("TRIO_THREADS") or five.measured("threads", max(2, min(6, fast_cores() - 1))))

HEAD = """
#pragma METAL internals : enable
#ifndef __METAL_MEMORY_SCOPE_SYSTEM__
#define __METAL_MEMORY_SCOPE_SYSTEM__ 3
#endif
#include <metal_atomic>
constexpr constant metal::thread_scope everywhere = static_cast<metal::thread_scope>(__METAL_MEMORY_SCOPE_SYSTEM__);
#define SYSTEM volatile coherent(system) device
#define FENCE metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, everywhere)
"""
# in programs with `lane` and `sg`. job: product, first output that is the processor's, where inputs and outputs are, slot. Not all threadgroups run at once:
# those that come later do not have to wait, and do not say so
WAIT = ("#define WAIT(needed) if (needed) { if (lane == 0u && sg == 0u) { SYSTEM uint *p_ = (SYSTEM uint *)post; const uint w_ = turn[0] + job[0]; uint n_ = 0u; "
        f"for (; n_ < PATIENCE; ++n_) {{ FENCE; if (p_[({INPUTS}u + job[4]) * 32u] == w_ || p_[{LOST}u] != 0u) break; }} if (n_ == PATIENCE) p_[{LOST}u] = w_; if (n_ > 0u) p_[{WAITED}u + (job[0] & 255u)] = n_; }} "
        "threadgroup_barrier(mem_flags::mem_device); }\n"
        "#define THEIRS(i) float(((SYSTEM half *)box)[job[3] + (i)])\n")
TELL = ("#define SEND(i, a) ((SYSTEM half *)box)[next[2] + (i)] = a\n"
        "#define SENT(who, row, block) { FENCE; threadgroup_barrier(mem_flags::mem_device); if (who) { FENCE; ((SYSTEM uint *)post)[((next[4] * %du + (row)) * 32u + (block)) * 32u] = turn[0] + next[0]; FENCE; } }\n" % ROWS)
NO_WAIT = "#define WAIT(needed)\n"
NO_TELL = "#define SEND(i, a)\n#define SENT(who, row, block)\n"


class CProduct(ctypes.Structure):
    _fields_ = [("w", ctypes.c_void_p), ("s", ctypes.c_void_p), ("K", ctypes.c_uint32), ("N", ctypes.c_uint32), ("slot", ctypes.c_uint32), ("kind", ctypes.c_uint32), ("apart", ctypes.c_uint32)]


class CNote(ctypes.Structure):
    _fields_ = [("seen", ctypes.c_uint64), ("done", ctypes.c_uint64), ("number", ctypes.c_uint32), ("rows", ctypes.c_uint32)]


def library():
    """compiles rt/share.c if that was not done yet"""
    rt, mac = os.path.join(HERE, "rt"), sys.platform == "darwin"
    out = os.path.join(HERE, "build", "libshare" + (".dylib" if mac else ".so"))
    parts = [os.path.join(rt, "share.c")] + [os.path.join(rt, "share.S")] * (os.uname().machine in ("arm64", "aarch64"))
    if not os.path.exists(out) or any(os.path.getmtime(p) > os.path.getmtime(out) for p in parts):
        os.makedirs(os.path.dirname(out), exist_ok=True)
        subprocess.run([*(["clang", "-mcpu=apple-m1", "-dynamiclib"] if mac else ["gcc", "-march=native", "-shared"]), "-O3", "-fPIC", *parts, "-lpthread", "-lm", "-o", out], check=True)
    lib = ctypes.CDLL(out)
    lib.share_start.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_uint32, ctypes.c_int]
    lib.share_turn.argtypes, lib.share_turn.restype = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p], None
    lib.share_notes.argtypes, lib.share_notes.restype = [ctypes.c_void_p, ctypes.c_uint32], ctypes.c_uint32
    lib.share_state.argtypes, lib.share_state.restype = [ctypes.c_void_p], ctypes.c_int
    return lib


def address(a):
    return np.asarray(memoryview(a)).ctypes.data


class Share:
    now = None                                                           # whose products the threads compute: there is only one set of threads

    def __init__(self, products, threads=None, patience=None):
        """products: (matrix, slot, kind, outputs of all matrices with the same input), in the order they come in a step"""
        self.products, self.threads = products, threads or THREADS
        self.lib, self.base, self.jobs, self.take = library(), 0, {}, {}
        X, Y, at = [0] * SLOTS, [0] * SLOTS, 0
        for s in range(SLOTS):
            mine = [m for m, slot, _, _ in products if slot == s]
            if mine:
                X[s], Y[s] = at, at + ROWS * max(m.K for m in mine)
                at = Y[s] + ROWS * max(m.N for m in mine)
        self.x, self.y = X, Y
        self.post, self.box = mx.zeros((WAITED + 256,), mx.uint32), mx.zeros((at,), mx.float16)
        mx.eval(self.post, self.box, [(m.weight, m.scales) for m, _, _, _ in products])
        self.said = np.asarray(memoryview(self.post))                    # the same memory
        self.patience, self.part, self.steps, self.waited = patience or self.measure_patience(), {}, 0, {}
        self.total = {k: next((n for _, _, kind, n in products if kind == k), 0) / 32 for k in KINDS}      # blocks of 32 outputs of all matrices with the same input
        self.most = {k: max((m.N // 32 for m, _, kind, _ in products if kind == k), default=0) for k in KINDS}
        self.where = {k: np.array([i for i, p in enumerate(products[:256]) if p[2] == k], int) for k in KINDS}
        self.start()

    def start(self, threads=None):
        self.threads = threads or self.threads
        u32 = lambda v: (ctypes.c_uint32 * len(v))(*v)
        all_ = (CProduct * len(self.products))(*[CProduct(address(m.weight), address(m.scales), m.K, m.N, slot, KINDS.index(kind), m.apart) for m, slot, kind, _ in self.products])
        if self.lib.share_start(address(self.post), address(self.box), u32(self.x), u32(self.y), all_, len(all_), self.threads):
            raise OSError("the processor's threads did not start")
        Share.now = self

    def stop(self):
        if Share.now is self:
            self.lib.share_stop()
            Share.now = None

    def measure_patience(self, seconds=1.0):
        """how often can a GPU program look before so much time is over?"""
        import time
        look = five.kernel("patience", "const uint lane = thread_index_in_simdgroup, sg = 0u; WAIT(sg == 0u) if (lane == 0u) y[sg] = 0u;", ["turn", "post", "job"], ["y"],
                           before="#define PATIENCE 20000u\n" + WAIT, first=HEAD)
        times = []
        for _ in range(3):
            s = time.perf_counter()
            mx.eval(look(inputs=[mx.array([77], mx.uint32), self.post, mx.array([0, 0, 0, 0, 0], mx.uint32)], grid=(32, 1, 1), threadgroup=(32, 1, 1), output_shapes=[(1,)], output_dtypes=[mx.uint32]))
            times.append(time.perf_counter() - s)
            self.said[:] = 0
        self.look = min(times) / 20000                                   # seconds
        return max(1000, min(2 ** 31, int(seconds / self.look)))

    @staticmethod
    def best(rows):
        return list(next((w for w in TAKE if rows <= w[0]), TAKE[-1])[1:])

    def blocks(self, rows):
        """for every kind of product: how many blocks of 32 outputs are the processor's"""
        if rows > ROWS:
            return (0,) * len(KINDS)
        if rows not in self.take:
            if rows not in self.part:
                self.part[rows] = self.best(rows)
            self.take[rows] = tuple(max(0, min(self.most[k], round(p * self.total[k]))) for k, p in zip(KINDS, self.part[rows]))
        return self.take[rows]

    def learn(self, rows, every=3):
        """after some steps with so many rows: did the GPU wait, or could the processor do more? With parts s and 1 - s they need c s and g (1 - s) seconds;
        the GPU waited for the difference, so s should be smaller by that / (c + g). If it did not wait, s grows a little, up to what was measured as the best"""
        self.steps += 1
        take = self.blocks(rows)
        if self.steps % 256 == 0 and rows <= ROWS:                       # where it was too slow: is it still?
            self.part[rows] = [p or min(0.04, most) * (self.most[k] > 0) for k, p, most in zip(KINDS, self.part[rows], self.best(rows))]
            self.take.pop(rows)
        if self.steps % every or not any(take):
            return
        notes, waited = self.notes(len(self.products)), self.said[WAITED:WAITED + 256] * self.look
        self.said[WAITED:WAITED + 256] = 0
        took = np.zeros(len(self.products))
        for i, r, a, b in notes:
            if r == rows:
                took[i] = b - a
        part = self.part[rows]
        for n, k in enumerate(KINDS):
            i = self.where[k]
            if not len(i) or not take[n]:
                continue
            t, w, s = np.median(took[i]), np.median(waited[i]), take[n] / self.total[k]
            self.waited[k] = 1e6 * w
            if t <= 0:
                continue
            if w > 0.02 * t:
                part[n] = s - 0.6 * w / (t / s + max(t - w, 0.2 * t) / max(1 - s, 0.05))
                part[n] *= part[n] > 0.025                               # not worth the trouble
            else:
                part[n] = min(self.most[k] / self.total[k], 1.02 * s + 0.5 / self.total[k], max(self.best(rows)[n], 0.0))
        self.take.pop(rows, None)

    def turn(self, rows):
        """a step with so many rows will come: its number"""
        if Share.now is not self:
            self.start()
        self.base = (self.base + FLAGS) % 2 ** 31 or FLAGS
        self.lib.share_turn(self.base, rows, (ctypes.c_uint32 * 8)(*self.blocks(rows)))
        return mx.array([self.base], mx.uint32)

    def job(self, i, rows):
        """what the GPU has to know about product i, and how many blocks are left for it"""
        m, slot, kind, _ = self.products[i]
        n = m.N // 32 - self.blocks(rows)[KINDS.index(kind)]
        if (i, n) not in self.jobs:
            self.jobs[i, n] = mx.array([i, n * 32, self.x[slot], self.y[slot], slot], mx.uint32)
        return self.jobs[i, n], n

    def honest(self, rounds=24, rows=4):
        """does everybody see what the others wrote, every time? New inputs again and again, all on their way at once as in a step, and the GPU checks what
        the processor made of them. Returns how far the worst row is off; 0.001 is what tables of 12 bits cost"""
        last, seen = mx.zeros((1,)), []
        for r in range(rounds):
            turn = self.turn(rows)
            for i, (m, _, _, _) in enumerate(self.products[:SLOTS]):
                job, left = self.job(i, rows)
                tail = m.N - left * 32
                if not tail:
                    continue
                more = dict(turn=turn, post=self.post, box=self.box)
                names = ["last", "seed", *more, "next"]
                x = five.kernel("tells", """
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, block = threadgroup_position_in_grid.x, row = threadgroup_position_in_grid.y;
    for (uint i = 0; i < 4u; ++i) {
        const uint c = block * 1024u + i * 256u + sg * 32u + lane;
        uint a = (c * 2654435761u) ^ (row * 40503u + seed[0] * 69069u);
        a = (a ^ (a >> 15u)) * 2246822519u;
        const half e = half(float((a >> 12u) & 4095u) * 0.001f - 2.0f + 0.0f * last[0]);
        x[row * K + c] = e;
        SEND(row * K + c, e);
    }
    SENT(lane == 0u && sg == 0u, row, block)
""", names, ["x"], before=TELL, first=HEAD, K=m.K)(inputs=[last, mx.array([r * SLOTS + i + 1], mx.uint32), *more.values(), job], grid=(m.K // 1024 * 256, rows, 1), threadgroup=(256, 1, 1),
                                                      output_shapes=[(rows, m.K)], output_dtypes=[mx.float16])[0]
                y = five.kernel("waits", """
    const uint lane = thread_index_in_simdgroup, sg = 0u, n = threadgroup_position_in_grid.x * 32u + lane, row = threadgroup_position_in_grid.y;
    WAIT(sg == 0u)
    y[row * TAIL + n] = THEIRS(row * N + job[1] + n) + 0.0f * float(x[0]);
""", ["x", *more, "job"], ["y"], before=f"#define PATIENCE {self.patience}u\n" + WAIT, first=HEAD, N=m.N, TAIL=tail)(inputs=[x, *more.values(), job], grid=(tail, rows, 1), threadgroup=(32, 1, 1),
                                                                                                          output_shapes=[(rows, tail)], output_dtypes=[mx.float32])[0]
                last = y[0, :1]
                seen.append((m, tail, x, y))
        mx.eval([a for _, _, x, y in seen for a in (x, y)])
        if self.lost() or not seen:
            return float("inf")
        off, how = [], five.way(rows)
        for m, tail, x, y in seen:
            want = five.look(five.Spinner.spin(x, None, how[1]), m.weight, m.scales, m.K, m.N, *how)[:rows, m.N - tail:].astype(mx.float32)
            off.append((mx.linalg.norm(y - want, axis=1) / mx.linalg.norm(want, axis=1)).max())
        return max(mx.stack(off).tolist())

    def lost(self):
        """did a GPU program have to go on without the processor's part? Then everything after it is wrong"""
        return int(self.said[LOST])

    def state(self):
        """what the threads were doing when something took too long, or what they are doing now, and what the GPU has said about the product that was not done in time"""
        v = (ctypes.c_uint32 * (16 + 16 * 3 + SLOTS + INPUTS))()
        then = self.lib.share_state(v)
        what = ("idle", "waits for the input", "makes tables", "waits for tables", "multiplies", "waits to add up", "asleep")
        name = lambda x: f"{x // FLAGS}:{x % FLAGS}"
        text = f"{f'when nothing had happened for {v[9] / 1000:.0f} ms' if then else 'now'}: newest step {v[0] // FLAGS}, last one done {v[1] // FLAGS}, {'asleep' if v[2] else 'awake'}, {v[3]} units left, job {v[4]}: {v[5]} of {v[7] >> 16} units and {v[6]} of {v[7] & 65535} tables given out; threads: "
        text += ", ".join(f"{what[v[16 + 3 * i]]} {name(v[17 + 3 * i])}/{v[18 + 3 * i] >> 16}.{v[18 + 3 * i] & 65535}" for i in range(v[8]))
        said, lost = np.array(v[64 + SLOTS:]).reshape(SLOTS, ROWS, 32), self.lost()
        text += "; done said " + ", ".join(name(x) for x in v[64:64 + SLOTS]) + "; inputs said " + "; ".join(f"{s}: " + ", ".join(f"{name(int(x))} {n}x" for x, n in zip(*np.unique(said[s][said[s] > 0], return_counts=True))) for s in range(SLOTS))
        if lost and lost % FLAGS < len(self.products):
            m, slot, kind, _ = self.products[lost % FLAGS]
            text += f"; too late: {name(lost)} ({kind}, slot {slot}), its input was there for rows " + ", ".join(f"{r}: {int((f == lost).sum())} of {len(f)}" for r, f in enumerate(said[slot][:, :m.K // 1024]) if (f == lost).any())
        return text

    def forget(self):
        """starts again: only when nothing is on its way"""
        self.stop()
        self.said[:] = 0
        self.start()

    def times(self, rows):
        """from the input of a product to the input of the next one, in us: {kind: median}. That is the time of the product and of what comes after it"""
        out, last = {k: [] for k in KINDS}, (-2, 0.0)
        for i, r, a, _ in sorted(self.notes(), key=lambda x: x[2]):
            if r == rows and i == last[0] + 1:
                out[self.products[last[0]][2]].append(1e6 * (a - last[1]))
            last = i, a
        return {k: float(np.median(v)) for k, v in out.items() if v}

    def notes(self, most=4096):
        """the last products: (number in its step, rows, when the input was there, when the outputs were), in seconds"""
        n = (CNote * most)()
        k = self.lib.share_notes(n, most)
        return [(v.number % FLAGS, v.rows, v.seen * 1e-9, v.done * 1e-9) for v in n[:k]]
