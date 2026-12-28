#!/usr/bin/env python3
"""
llm.py - language models on all three engines of an Apple chip, used like llama.cpp

    llm.py chat  MODEL                          talk to it in the terminal
    llm.py serve MODEL [--port 8080]            the same model for other programs, with OpenAI's interface
    llm.py ask   MODEL --text FILE "question"   questions about long texts
    llm.py bench MODEL [--text FILE]            what is faster than mlx_lm alone, and is it still right?

MODEL is a folder or a name on Hugging Face in MLX's format, e.g. mlx-community/Qwen3-8B-4bit. Any model mlx_lm knows works; the ones
below are read by Trio.

Three things are different from mlx_lm alone:
  reading    Qwen3 and Llama / Mistral models with 4 or 8 bits are read by the GPU, the CPU's matrix unit and the Neural Engine together.
             What a layer does is written in programs/qwen3_layer.trio and llama_layer.trio.
  memory     no text is read twice. Keys and values stay in memory for the next question, and on the SSD, in pieces of 512 tokens, for the
             next start. A piece is found by its text and all text before it, so prompts that begin the same way share it.
  writing    several words are checked at once. The guesses come from a small layer that belongs to the model, if there is one (guesser.py), or
             from the text itself where the answer repeats something (code, names, quotes). A word is only used if the model would have written
             it itself. What reads the weights once for all these words is in five.py, once.py and writer.py.
"""
import argparse, concurrent.futures, ctypes, fcntl, gc, hashlib, heapq, importlib, json, mmap, os, pathlib, re, shutil, signal, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
# MLX sends its work to the GPU in parts, and between two of them the GPU waits for 40 us. These are larger ones: with the usual ones a step takes 1.2 ms longer.
# What a part needs stays in memory until it is done; when many words are read that would be too much, so there every layer is a part (writer.one_by_one)
os.environ.setdefault("MLX_MAX_MB_PER_BUFFER", "200")
os.environ.setdefault("MLX_MAX_OPS_PER_BUFFER", "400")


SHORT = os.path.join(HERE, "build", "memory.txt")                        # written when the Mac had too little memory for the model


def largest(n=5):
    """the programs that have the most memory, for whoever has to close some"""
    size = {}
    try:
        for line in subprocess.run(["ps", "-Ao", "rss=,comm="], capture_output=True, text=True, timeout=20).stdout.splitlines():
            kb, path = line.split(None, 1)
            app = re.search(r"/([^/]+)\.app/", path)                     # all the helpers of a program count as one
            name = app[1] if app else os.path.basename(path)
            size[name] = size.get(name, 0) + int(kb) / 1e6
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return ", ".join(f"{k} {v:.1f} GB" for k, v in sorted(size.items(), key=lambda x: -x[1])[:n])


def short_of_memory():
    """says so, and for the next two minutes the model does not start again: OpenCode, for example, asks again after a few seconds"""
    say = f"== This Mac has too little memory for the model right now. The largest programs: {largest()}. Close some, then ask again in two minutes. =="
    print(say, flush=True)
    try:
        with open(SHORT, "w") as f:
            f.write(say)
    except OSError:
        pass
    return 75


def watched():
    """The server in a process of its own. If it breaks, for example because the GPU got no memory, it is started again: whoever asked tries again, and
    what was read is on the SSD"""
    p, breaks, words = None, [], sys.argv
    if os.path.exists(SHORT) and time.time() - os.path.getmtime(SHORT) < 120:
        print(open(SHORT).read(), flush=True)
        return 75

    def pass_on(n, _):
        if p and p.poll() is None:
            p.send_signal(n)
    for n in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(n, pass_on)
    signal.signal(signal.SIGINT, lambda *_: None)                        # Ctrl-C goes to both, and the server ends by itself
    while True:
        at = time.time()
        p = subprocess.Popen([sys.executable, *words], env=dict(os.environ, TRIO_SERVER="1"))
        rc = p.wait()
        if rc in (0, 1, 2, 128 + signal.SIGINT, 128 + signal.SIGTERM, -signal.SIGINT, -signal.SIGTERM, -signal.SIGHUP):
            return max(rc, 0)
        if rc == 75:
            return short_of_memory()
        breaks = [t for t in breaks if at - t < 600] + [at]
        if len(breaks) > 4:
            print(f"== the server broke five times in ten minutes (exit {rc}); that is enough ==", flush=True)
            return 1
        if len(breaks) > 1 and "--mlx" not in words:
            words = [*words, "--mlx"]
        print(f"== the server broke (exit {rc}) and starts again{', without Trio for reading' if '--mlx' in words else ''} ==", flush=True)


if __name__ == "__main__" and sys.argv[1:2] == ["serve"] and not os.environ.get("TRIO_SERVER"):
    sys.exit(watched())                                                  # before anything large is loaded

import numpy as np  # noqa: E402

import engine, few, five, guesser, models, trio, whole, writer  # noqa: E402

STORE = os.path.join(HERE, "build", "kv")


def page(shape, type_, maps=None):
    """empty memory the GPU can use where it is. maps: a list that remembers whose it is"""
    m = mmap.mmap(-1, int(np.prod(shape)) * np.dtype(type_).itemsize)
    if maps is not None:
        maps.append(m)
    return np.frombuffer(m, type_).reshape(shape)


class Claim:
    """The weights are in memory once, but two may ask the GPU to keep them ready: mlx_lm and Trio. The system counts that twice, and on a Mac with 16 GB
    it then has to push everything else out to the SSD. So only the one who works asks for them, and a few minutes after the last answer nobody does"""
    def __init__(self, seconds=300):
        import mlx.core as mx
        self.mx, self.seconds, self.lock, self.timer, self.works, self.last = mx, seconds, threading.Lock(), None, False, time.time()
        info = mx.device_info()
        self.all, self.most = info.get("memory_size", 17e9), info.get("max_recommended_working_set_size")

    def limit(self, n):
        if self.most:
            self.mx.set_wired_limit(n)

    def begin(self):
        with self.lock:
            self.works, self.last = True, time.time()
            if self.timer:
                self.timer.cancel()
            self.limit(self.most)

    def trio(self):
        """mlx_lm has nothing to do for now"""
        self.mx.synchronize()                                            # the server's thread writes on its own stream, a chat on mlx_lm's
        try:
            self.mx.synchronize(writing().generation_stream)
        except (AttributeError, TypeError, ValueError):
            pass
        self.mx.clear_cache()
        self.limit(0)

    def mlx(self):
        self.limit(self.most)

    def end(self):
        def idle():
            with self.lock:
                if not self.works:
                    self.limit(0)
        with self.lock:
            self.works, self.last, self.timer = False, time.time(), threading.Timer(self.seconds, idle)
            self.timer.daemon = True
            self.timer.start()


def gentle(most=60.0):
    """a function to call between two large pieces of work: while other programs have to wait for memory, we wait too. most: seconds, all in all"""
    care = engine.care()

    def wait():
        nonlocal most
        while care and most > 0:
            s = care.trio_wait(4 << 20)
            if s < 0.02:
                return
            s = min(max(10 * s, 0.1), 1.0)
            time.sleep(s)
            most -= s
    return wait


class Pages(ctypes.Structure):
    """the system's count of what it did with memory (vm_statistics64)"""
    _fields_ = [("now", ctypes.c_uint32 * 4), ("faults", ctypes.c_uint64 * 9), ("spare", ctypes.c_uint32 * 2), ("packed", ctypes.c_uint64 * 4), ("kinds", ctypes.c_uint32 * 4), ("inside", ctypes.c_uint64)]


def moved():
    """GB this Mac has brought back into memory so far: from the SSD, and from where it was compressed"""
    try:
        libc, v, n = ctypes.CDLL(None), Pages(), ctypes.c_uint32(ctypes.sizeof(Pages) // 4)
        libc.mach_host_self.restype = ctypes.c_uint32
        if libc.host_statistics64(ctypes.c_uint32(libc.mach_host_self()), 4, ctypes.byref(v), ctypes.byref(n)) == 0:
            page = os.sysconf("SC_PAGE_SIZE") / 1e9
            return (v.faults[2] + v.packed[2]) * page, v.packed[0] * page
    except (OSError, AttributeError):
        pass
    return 0.0, 0.0


def pressure():
    """how the Mac's memory is doing, for the log"""
    try:
        libc = ctypes.CDLL(None)

        def ask(name, n):
            v, size = ctypes.create_string_buffer(n), ctypes.c_size_t(n)
            return v.raw[:size.value] if libc.sysctlbyname(name, v, ctypes.byref(size), None, ctypes.c_size_t(0)) == 0 else None
        left, swap = ask(b"kern.memorystatus_level", 4), ask(b"vm.swapusage", 32)
        return ", ".join(["the Mac has " + f"{int.from_bytes(left, 'little')}% of its memory left"] * bool(left) + ([f"{int.from_bytes(swap[16:24], 'little') / 1e9:.1f} GB on the SSD"] if swap else []))
    except (OSError, AttributeError):
        return ""


class Store:
    """what was read, on the SSD, a file for every piece of text. Exact: the same bits come back. A piece begins where a full one ends, and its
    name says what came before it, how long it is, what it is, and if the memory of the layers that carry one is in it, as it was at its end"""
    WEEK, HOUR = 7 * 86400, 3600

    def __init__(self, folder, model, gb=None):
        """gb: how large it may get. None: 4 GB, or a quarter of what would be free without it if that is less"""
        os.makedirs(folder, exist_ok=True)
        mine = 0
        for e in os.scandir(folder):
            if e.name.endswith(".part") and e.stat().st_mtime < time.time() - 600:                 # somebody was stopped in the middle
                os.unlink(e.path)
            else:
                mine += e.stat().st_size
        if gb is None:
            gb = max(1.0, min(4.0, (shutil.disk_usage(folder).free + mine) / 4e9))
        self.folder, self.root, self.limit = folder, hashlib.blake2b(model.encode(), digest_size=16), gb * 1e9

    def files(self):
        out = {}
        for e in os.scandir(self.folder):
            parts = e.name[:-3].split("-") if e.name.endswith(".kv") else ()
            if len(parts) == 4:
                out.setdefault(parts[0], []).append((int(parts[1]), parts[2], parts[3] == "1", e.path))
        return out

    def find(self, tokens, carry):
        """the pieces that lead furthest into this text: [(path, first token, end, has a memory)]. carry: the last one needs a memory"""
        t, files, best = np.asarray(tokens, np.int64), self.files(), []

        def walk(h, at, way):
            nonlocal best
            if way and (way[-1][3] or not carry) and at > (best[-1][2] if best else 0):
                best = way
            for n, own, memory, path in files.get(h.hexdigest(), ()):
                if at + n <= len(t):
                    g = h.copy()
                    g.update(t[at:at + n].tobytes())
                    if g.hexdigest() == own:
                        walk(g, at + n, way + [(path, at, at + n, memory)])
        walk(self.root, 0, [])
        return best

    @staticmethod
    def move(f, how, parts, at=0):
        """reads or writes straight from or to the memory the engines work on"""
        if hasattr(fcntl, "F_NOCACHE"):
            fcntl.fcntl(f, fcntl.F_NOCACHE, 1)
        for i in range(0, len(parts), 1024):
            some = parts[i:i + 1024]
            want = sum(len(p) for p in some)
            if how(f, some, at) != want:
                raise OSError("a piece of the prompt store is damaged")
            at += want

    @staticmethod
    def used(path, worth=0):
        """now. A piece that will be needed again counts as if it had been used so many seconds later, so it outlives others"""
        t = time.time() + worth
        os.utime(path, (t, t))

    def load(self, path, rows, memory, skip=0, worth=0):
        """skip: so many bytes of a memory nobody wants"""
        f = os.open(path, os.O_RDONLY)
        try:
            self.move(f, os.preadv, memory + rows, skip)
        finally:
            os.close(f)
        self.used(path, worth)

    def save(self, tokens, a, b, piece, rows, memory, first=0):
        """tokens a .. b of this text. Nothing happens if they are there already, or if there is no room. first: where its first message ends"""
        t, h, way, worth = np.asarray(tokens, np.int64), self.root.copy(), [], self.WEEK if b <= first else 0
        for at in range(0, a, piece):
            h.update(t[at:at + piece].tobytes())
            way.append(h.hexdigest())
        g = h.copy()
        g.update(t[a:b].tobytes())
        name = os.path.join(self.folder, f"{h.hexdigest()}-{b - a}-{g.hexdigest()}-")
        for there in (name + "1.kv", name + "0.kv")[:1 if memory else 2]:
            if os.path.exists(there):
                return self.used(there, worth)
        old = self.ends(t[:b], piece, first) if memory and b > first else []
        if not self.room(sum(map(len, memory + rows)), time.time() + worth, set(way), old):
            return
        part = f"{name}{os.getpid()}.part"
        f = os.open(part, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            self.move(f, os.pwritev, memory + rows)
        except OSError:
            os.unlink(part)
            raise
        finally:
            os.close(f)
        os.replace(part, name + ("1.kv" if memory else "0.kv"))
        self.used(name + ("1.kv" if memory else "0.kv"), worth)
        for there in old + [name + "0.kv"] * bool(memory):
            if os.path.exists(there):
                os.unlink(there)

    def room(self, size, when, way, old):
        """makes room for a new piece. The files in `old` go first, then what was not used for the longest time, but never a piece others go on from,
        because nobody would find those without it, nor the pieces in `way`, which lead to the new one. False: only what will be needed more is left,
        or a piece of the way is gone, or the disk is nearly full"""
        own, after, total = {}, {}, size
        for e in os.scandir(self.folder):
            parts = e.name[:-3].split("-") if e.name.endswith(".kv") else ()
            if len(parts) == 4:
                s = e.stat()
                own.setdefault(parts[2], []).append((0 if e.path in old else s.st_mtime, s.st_size, e.path, parts[0]))
                after[parts[0]] = after.get(parts[0], 0) + 1
                total += s.st_size
        if not way <= own.keys():
            return False
        last, gone = [(*f, h) for h, some in own.items() if h not in way and not after.get(h) for f in some], []
        heapq.heapify(last)
        while total > self.limit and last and last[0][0] <= when:
            _, n, path, before, _ = heapq.heappop(last)
            gone.append(path)
            total -= n
            after[before] -= 1
            if not after[before] and before not in way:
                for f in own.get(before, ()):
                    heapq.heappush(last, (*f, before))
        if total > self.limit or shutil.disk_usage(self.folder).free < size + 2e9:
            return False
        for path in gone:
            os.unlink(path)
        return True

    def goes_on(self, tokens, carry, first):
        """a tool was called: as soon as it has answered, this text comes back. What leads to it stays longer than what others left behind"""
        for path, _, b, _ in self.find(tokens, carry):
            if b > first:
                self.used(path, self.HOUR)

    def ends(self, t, piece, first):
        """earlier ends of this text: they are not needed any more when it has a new one. But others may begin with its first message, too"""
        h, files, out = self.root.copy(), self.files(), []
        for at in range(0, len(t), piece):
            for n, own, _, path in files.get(h.hexdigest(), ()):
                if n < piece and at + n != first and at + n < len(t):
                    g = h.copy()
                    g.update(t[at:at + n].tobytes())
                    if g.hexdigest() == own:
                        out.append(path)
            h.update(t[at:at + piece].tobytes())
        return out


class Reader:
    """reads prompts for a loaded mlx_lm model"""
    def __init__(self, model, room=4096, rows=2048, store=None, library=None, tight=False, keeps=True, also=(), small=None):
        """tight: memory is short. The engines get less of their own, and what the layers remember goes back to the system after mlx_lm has it.
        keeps: after reading, the weights stay ready for a while; otherwise somebody else sees to that. also: models whose weights have to stay in memory
        while we read, because the first word comes from them. small: writer.Steps with a small layer that guesses words: it reads along, as one more layer"""
        import mlx.core as mx
        from mlx.utils import tree_flatten
        self.mx, self.model, self.store, self.rows, self.jobs, self.trouble, self.timer, self.tight, self.keeps = mx, model, store, rows, [], None, None, tight, keeps
        self.hurry, self.maps, self.saved, self.first = threading.Event(), [], 0, 0
        self.m = models.describe(model)
        self.small, self.last, self.heard, self.deaf = small, None, 0, 1               # last: what the model made of word number heard - 1; deaf: before this place the small layer knows nothing
        if small:
            a = small.guesser.layers[0].self_attn
            self.m.shapes, self.m.carries = [*self.m.shapes, (a.num_key_value_heads, a.head_dim)], [*self.m.carries, False]
        self.carry = any(self.m.carries)                                 # some layers hand on a memory: it cannot go back, so what is known can only be continued at its end
        # tokens on the SSD in one file; the last one may be shorter if there is a memory, but not shorter than `tail`. A text longer than `far` is
        # also kept without its last words, which are often a question: the next one is about the same text
        self.piece, self.tail, self.far = 2048 if self.carry else 512, 256, 1024
        self.near = 768                                                  # so many words are read again rather than kept once more
        self.engine = engine.Engine(self.m.programs, library=library, each=self.m.each, keep=True, eps=self.m.eps, **self.m.options)
        if tight:
            self.engine.set("pairs", 1)                                  # a third less memory for 5% of the speed
        self.writer = concurrent.futures.ThreadPoolExecutor(1)
        self.keep, self.job, self.tokens = None, None, np.zeros(0, np.int64)                  # what the layers remember, and of which words
        self.others = [np.array(a.view(mx.uint16) if a.dtype == mx.bfloat16 else a, copy=False) for m in also for _, a in tree_flatten(m.parameters()) if a.nbytes >= 1 << 20]
        self.grow(room)

    def grow(self, room):
        """makes room for so many tokens; what is known stays"""
        self.wait()
        mx, m, old, n = self.mx, self.m, self.keep, len(self.tokens)
        self.job = None
        self.engine.clear()                                              # nobody uses the old memory any more, so every layer gives it back as soon as it has been copied
        self.room, self.block, self.keep, self.maps = engine.up_to(room, 64), engine.rows_of_a_block(self.rows), [], []
        for i, (shape, carries) in enumerate(zip(m.shapes, m.carries)):
            if carries:                                                  # the last rows before every block, and one matrix for every head
                self.keep.append(old[i] if old else (page((-(-self.rows // self.block) + 1, *shape[:2]), np.float16), page((shape[2], 128, 128), np.float32)))
            else:                                                        # keys and values of every row: [lane][row][d]
                self.keep.append(tuple(page((shape[0], self.room, shape[1]), np.float16, self.maps) for _ in range(2)))
                if old:
                    for new, o in zip(self.keep[-1], old[i]):
                        new[:, :n] = o[:, :n]
                    old[i] = new = o = None
        # cosine and sine of every position, from the model itself: turn a row that is one in the first half and zero in the second
        half = m.turned // 2
        one = mx.concatenate([mx.ones((1, 1, self.room, half)), mx.zeros((1, 1, self.room, m.head - half))], axis=-1)
        turned = np.array(m.rope(one, offset=0)[0, 0].astype(mx.float32))
        cos, sin = np.concatenate([turned[:, :half]] * 2, 1), np.concatenate([turned[:, half:m.turned]] * 2, 1)
        self.job = self.engine.job(self.rows, dict(x=np.zeros((self.rows, m.chan), np.float32), cos=cos, sin=sin, weights=[dict(w, keep=k) for w, k in zip(m.weights, self.keep)]), layers=m.count, block=self.block, only_kept=self.small is None)
        self.engine.also(self.others)

    def close(self):
        if self.timer:
            self.timer.cancel()
        self.wait()
        self.writer.shutdown()
        self.engine.close()

    def later_rest(self, seconds=300):
        """the weights stay in memory, or the first word would have to wait for them. After so long without a question they may be moved to the SSD"""
        if self.timer:
            self.timer.cancel()
        self.timer = threading.Timer(seconds, self.engine.rest, [True])
        self.timer.daemon = True
        self.timer.start()

    def fits(self, n):
        """makes sure there is room for a text of n tokens, and not much more if memory is short"""
        if self.tight:
            need = engine.up_to(n + 1024, 2048)
            if n > self.room or self.room > 2 * need + 2048:
                self.grow(need)
        elif n > self.room:
            self.grow(max(n + 1024, 2 * self.room))

    def drop(self):
        """mlx_lm has what the layers remember, and the SSD has it too. The system may have these pages, if nothing new comes in the next two seconds"""
        if self.hurry.wait(2):
            return
        self.tokens = self.tokens[:0]
        for m in self.maps:
            try:
                m.madvise(mmap.MADV_FREE)
            except (AttributeError, OSError, ValueError):                # another system: then they stay
                return

    def later(self, f, *a):
        """on the SSD, next to whatever happens in the meantime"""
        def do():
            try:
                f(*a)
            except Exception as e:                                       # no room, for example: the answer does not depend on it
                self.trouble = f"{type(e).__name__}: {e}"
        self.jobs.append(self.writer.submit(do))

    def wait(self):
        """what is being written to the SSD must not change"""
        self.hurry.set()
        while self.jobs:
            self.jobs.pop().result()
        self.hurry.clear()

    def parts(self, a, b):
        """the memory of rows a .. b: for every layer that looks back, keys and values, and every lane a run of rows"""
        return [memoryview(x[p, a:b]).cast("B") for kept, carries in zip(self.keep, self.m.carries) if not carries for x in kept for p in range(len(x))]

    def memory(self, copy=False):
        """what the other layers hand on"""
        return [memoryview(x.copy() if copy else x).cast("B") for kept, carries in zip(self.keep, self.m.carries) if carries for x in (kept[0][0], kept[1])]

    def same(self, tokens):
        n = min(len(tokens), len(self.tokens))
        differ = np.nonzero(np.asarray(tokens[:n], np.int64) != self.tokens[:n])[0]
        return int(differ[0]) if len(differ) else n

    def known(self, tokens):
        """how many tokens from the beginning do not have to be read"""
        n = self.same(tokens)
        return n if not self.carry or n == len(self.tokens) else 0

    def adopt(self, tokens, cache):
        """what mlx_lm already knows about these tokens"""
        t = np.asarray(tokens, np.int64)
        self.wait()
        self.fits(len(t))
        a = self.same(t)
        for kept, c, carries in zip(self.keep, cache, self.m.carries):
            if carries:
                kept[0][0], kept[1][:] = (np.array(c[i][0].astype(k), copy=False) for i, k in enumerate((self.mx.float16, self.mx.float32)))
            elif a < len(t):
                for to, x in zip(kept, c.state[:2]):
                    to[:, a:len(t)] = np.array(x[0, :, a:len(t)].astype(self.mx.float16), copy=False)
        if self.small:
            past, a = writer.Past.of(cache), max(a, 1)
            if past and past.pairs == len(t) - 1:
                self.last, self.heard, self.deaf = past.last, len(t), 1
                for to, x in zip(self.keep[-1], (past.keys, past.values)):
                    to[:, a:len(t)] = np.array(x[0, :, a - 1:len(t) - 1].astype(self.mx.float16), copy=False)
            else:                                                        # somebody else has read this
                self.last, self.deaf = None, len(t) + 1
        self.tokens = t

    def hear(self, seen, at):
        """the small layer reads along: place i of its memory is about word i and what the model made of the word before. seen [n][H]: words `at` .. as the model sees them"""
        mx, n = self.mx, len(seen)
        h = self.small.body.norm(mx.array(self.job.view("x")[:n])).astype(mx.float16)
        before = self.last if self.last is not None and self.heard == at else mx.zeros_like(h[0])
        k, v = self.small.memory(mx.concatenate([before[None], h[:-1]]), None, at - 1, mx.array(seen))
        self.last, self.heard = mx.contiguous(h[-1]), at + n
        mx.eval(k, v, self.last)
        for to, x in zip(self.keep[-1], (k, v)):
            to[:, at:at + n] = np.array(x[0], copy=False)
        if self.small.listen:
            self.small.listen(h)

    def read(self, tokens, engines="all", leave=None):
        """makes the layers remember these tokens, from memory, from the SSD, or by reading. Returns seconds and tokens for each. leave: only what does not
        have to be read, and only if no more than so many tokens are missing then; otherwise None, and nothing has happened"""
        t = np.asarray(tokens, np.int64)
        self.wait()
        have, same = self.known(t), self.same(t)
        took = dict(memory=have, ssd=0, ssd_s=0.0, read=0, read_s=0.0)
        if have == len(t) and (not self.carry or have == len(self.tokens)):
            self.tokens = t
            return took
        way = self.store.find(t, self.carry) if self.store else []
        if way and way[-1][2] <= have:
            way = []
        if leave is not None and not 0 < len(t) - leave <= (way[-1][2] if way else have):
            return None
        self.tokens, self.saved, self.first = t[:same], 0, self.message(t)
        self.fits(len(t))
        if self.carry:                                                   # if somebody stops this, nothing is known
            self.tokens = t[:0]
        s = time.perf_counter()
        if way:
            took.update(ssd=way[-1][2] - have)
            for path, a, b, memory in way:
                last = b == way[-1][2]
                if b > same or (last and self.carry):
                    mine = self.memory()
                    self.store.load(path, self.parts(a, b), mine if last else [], 0 if last or not memory else sum(map(len, mine)), Store.WEEK if b <= self.first else 0)
            have = way[-1][2]
            self.saved, self.last, self.deaf = have, None, 1             # nobody wrote down what the model made of the last word: for one place the small layer does not know it
            took.update(ssd_s=time.perf_counter() - s)
        elif not have:
            self.deaf = 1
            for x in self.memory():
                np.frombuffer(x, np.uint8)[:] = 0
        if leave is not None:
            self.tokens = t[:have]
            return took
        s, at, stops = time.perf_counter(), have, []
        if self.carry and self.store:                                    # where the memory is written down: it is only there right now
            far = len(t) - self.tail if len(t) - have >= self.far else len(t)
            ends = [self.first] * (have < self.first < len(t)) + [far] * (have < far < len(t) and far - self.first > self.near - self.tail)
            stops = {*range((have // self.piece + 1) * self.piece, max(far, *ends, 0) + 1, self.piece), *ends}
            # besides the ends: at the last full piece before one, and after 1, 2, 4, 8 .. pieces, for texts that are only nearly the same
            often = {k for k in stops if k > self.first and k // self.piece & (k // self.piece - 1) == 0} | {k // self.piece * self.piece for k in ends}
            for k in range(0, have - self.piece + 1, self.piece) if stops else ():
                self.put(t, k, k + self.piece, False)                    # what mlx_lm wrote in the meantime: the new pieces go on from there
        while at < len(t):
            n = min(self.rows, min((k for k in stops if k > at), default=len(t)) - at)
            x = self.job.view("x")
            with self.mx.stream(self.mx.cpu):                            # the GPU would have to get this one matrix ready for mlx_lm, in the middle of our work
                x[:n] = np.array(self.m.embed(self.mx.array(t[at:at + n])).astype(self.mx.float32), copy=False)
            x[n:engine.up_to(n, 64)] = 0
            seen = x[:n].astype(np.float16) if self.small else None
            self.job.run(engines, past=at, rows=n)
            if self.small:
                self.hear(seen, at)
            for kept, carries in zip(self.keep, self.m.carries):
                if carries:
                    kept[0][0] = kept[0][-(-n // self.block)]
            at += n
            if at in stops:
                self.put(t, (at - 1) // self.piece * self.piece, at, at % self.piece > 0 or at in often)
        took.update(read=len(t) - have, read_s=time.perf_counter() - s)
        self.engine.rest(not self.keeps)                                 # mlx_lm goes on with the weights
        if self.keeps:
            self.later_rest()
        self.tokens = t
        return took

    def put(self, tokens, a, b, memory):
        self.saved = b if memory else self.saved                         # so far the SSD knows this text well enough to go on from there
        self.later(self.store.save, tokens, a, b, self.piece, self.parts(a, b), self.memory(copy=True) if memory else [], self.first)

    def message(self, t):
        """Where the first message of a talk ends, or 0. These are the instructions: a program begins all its talks with them, and they are long. A template
        opens every message with the same mark, at the very beginning or after the token all texts begin with"""
        for mark in t[:2]:
            at = np.flatnonzero(t == mark)
            if len(at) > 1:
                return int(at[1]) if at[1] >= self.far else 0
        return 0

    def goes_on(self, tokens):
        """this text comes back soon"""
        if self.store:
            t = np.asarray(tokens, np.int64)
            self.later(self.store.goes_on, t, self.carry, self.message(t))

    def save(self):
        """to the SSD: all full pieces and, with a memory, the rest"""
        if self.store:
            n = len(self.tokens)
            for a in range(0, n, self.piece):
                b = min(a + self.piece, n)
                if b == n and self.carry and b - a >= self.tail and n >= self.far:
                    if not n - self.near <= self.saved <= n:
                        self.put(self.tokens, a, b, True)
                elif b - a == self.piece:
                    self.put(self.tokens, a, b, False)

    def cache(self):
        """for mlx_lm, which goes on from here"""
        from mlx_lm.models.cache import make_prompt_cache
        mx, out, n = self.mx, make_prompt_cache(self.model), len(self.tokens)
        m = min(engine.up_to(n + 512, 256), self.room)                   # with room for the answer, so it does not have to be copied again

        def give(x):
            return x if self.m.type is None or self.m.type == mx.float16 else x.astype(self.m.type)
        for c, kept, carries in zip(out, self.keep, self.m.carries):
            if carries:
                c[0], c[1] = give(mx.array(kept[0][:1])), mx.array(kept[1][None])
            else:
                c.state = (*(give(mx.array(a[None, :, :m])) for a in kept), n)
        mx.eval([c.state[:2] for c in out])
        if self.small and n > 1:
            first = min(self.deaf, n)
            out[0].small = writer.Past(*(mx.array(a[None, :, first:n]) for a in self.keep[-1]), n - first, self.last if self.heard == n else None)
        return out


def fingerprint(folder):
    """tells models apart: the settings, and size and place of every weight"""
    h = hashlib.blake2b(digest_size=12)
    for n in sorted(os.listdir(folder)):
        p = os.path.join(folder, n)
        if n == "config.json":
            h.update(open(p, "rb").read())
        elif n.endswith(".safetensors"):
            with open(p, "rb") as f:
                size = int.from_bytes(f.read(8), "little")
                h.update(f.read(size))
                f.seek(-4096, os.SEEK_END)
                h.update(f.read(4096))
    return "trio 3 " + h.hexdigest()


def words_of(folder, text):
    from mlx_lm.utils import load_tokenizer
    return list(load_tokenizer(pathlib.Path(folder)).encode(text))


def taste(folder):
    """how the makers of a model want its words to be chosen: temperature, top_p, top_k"""
    try:
        g = json.load(open(os.path.join(folder, "generation_config.json")))
        if g.get("do_sample", True):
            return dict(temp=float(g.get("temperature", 1.0)), top_p=float(g.get("top_p", 1.0)), top_k=int(g.get("top_k", 0)))
    except (OSError, ValueError, TypeError):
        pass
    return dict(temp=0.0)


class Undo:
    """takes words back that were only tried. Keys and values are cut off. A memory that goes from word to word cannot go back, but it is only ever
    replaced, never changed: the old one is remembered, and the words that were right are seen once more"""
    def __init__(self, model, cache):
        self.model, self.cache, self.cut = model, cache, all(c.is_trimmable() for c in cache)

    @staticmethod
    def possible(cache):
        return cache is not None and all(c.is_trimmable() or (type(c).__name__ == "ArraysCache" and c.lengths is None and c.left_padding is None) for c in cache)

    def mark(self, words):
        """these come next"""
        self.words, self.old = words, [None if c.is_trimmable() else list(c.cache) for c in self.cache]

    def keep(self, n):
        """only the first n of them were right"""
        for c, old in zip(self.cache, self.old):
            if old is None:
                c.trim(len(self.words) - (n if self.cut else 0))
            else:
                c.cache = list(old)
        if not self.cut:
            self.model(self.words[:n][None], cache=self.cache)
        self.words = self.words[:n]


def write(prompt, model, stream=None, *, steps=None, before=(), max_tokens=256, sampler=None, prompt_cache=None, count=None, light=False, **more):
    """like mlx_lm's generate_step, but several words are checked at once: with steps as writer.py does it, otherwise where the text repeats itself.
    before: the words of the prompt that are already in the cache. The words are the same as without, up to rounding"""
    import mlx.core as mx
    if more.get("logits_processors") or more.get("kv_bits") or more.get("max_kv_size") or more.get("input_embeddings") is not None or not Undo.possible(prompt_cache):
        yield from PLAIN(prompt, model, stream, max_tokens=max_tokens, sampler=sampler, prompt_cache=prompt_cache, **more)
        return
    if steps is not None:
        yield from writer.write(prompt, model, stream, steps=steps, before=before, max_tokens=max_tokens, sampler=sampler, prompt_cache=prompt_cache, count=count, light=light, **more)
        return
    MOST, count, undo = 15, count if count is not None else {}, Undo(model, prompt_cache)
    count.update(steps=0, words=0)
    tell, sampler = more.get("prompt_progress_callback") or (lambda *_: None), sampler or (lambda x: mx.argmax(x, axis=-1))
    seen, over, depth, n, size, step = writer.Repeats(list(before) + prompt.tolist()), 0, 4, 0, len(prompt), more.get("prefill_step_size", 2048)

    def run(words, k):
        """the next word after each of the last k of these"""
        y = model(words[None], cache=prompt_cache)[0, -k:]
        y = y - mx.logsumexp(y, axis=-1, keepdims=True)
        count["steps"] += 1
        return sampler(y), y

    with mx.stream(stream or mx.default_stream(mx.default_device())):
        try:
            tell(0, size)
            while len(prompt) > 1:
                some = prompt[:min(step, len(prompt) - 1)]
                model(some[None], cache=prompt_cache)
                mx.eval([c.state[:2] for c in prompt_cache])
                prompt = prompt[len(some):]
                tell(size - len(prompt), size)
                mx.clear_cache()
            y, p = run(prompt, 1)
            mx.async_eval(y, p)
            while n != max_tokens:
                # word by word: the next one is computed while this one is handed out
                y2, p2 = run(y, 1)
                mx.async_eval(y2, p2)
                t = y.item()
                if n == 0:
                    tell(size, size)
                n += 1
                count["words"] += 1
                seen.add([t])
                yield t, p[0]
                if n % 256 == 0:
                    mx.clear_cache()
                y, p = y2, p2
                guess = seen.next(depth + 1)                             # begins with the word that is being computed right now
                while len(guess) > 2 and n != max_tokens and y.item() == guess[0]:
                    d = guess[1:]
                    undo.mark(mx.concatenate([y, mx.array(d, y.dtype)]))
                    y2, p2 = run(undo.words, len(d) + 1)
                    got = y2.tolist()
                    right = next((i for i in range(len(d)) if got[i] != d[i]), len(d))
                    if right < len(d):
                        undo.keep(right + 1)
                    depth = min(2 * depth, MOST) if right == len(d) else max(right + 1, 3)
                    words, scores = [guess[0]] + d[:right], [p[0]] + [p2[i] for i in range(right)]
                    for i, (t, q) in enumerate(zip(words, scores)):
                        over = right - i                                 # so many words are in the cache that have not been handed out
                        n += 1
                        count["words"] += 1
                        seen.add([t])
                        yield t, q
                        if n == max_tokens:
                            return
                    over = 0
                    y, p = y2[right:right + 1], p2[right:right + 1]
                    guess = seen.next(depth + 1)
        finally:
            if over:
                undo.keep(len(undo.words) - over)


def sampler(temp=0.0, **k):
    """mlx_lm's way to choose words, with its settings written on it: whoever knows them can use guesses more often"""
    from mlx_lm.sample_utils import make_sampler
    f = make_sampler(temp, **k)
    if temp and not k.get("xtc_probability"):
        f.choose = dict(temp=temp, **{n: k[n] for n in ("top_p", "min_p", "top_k") if k.get(n)})
    return f


PLAIN = None                                                             # mlx_lm's own generate_step
PIECE = 512                                                              # what mlx_lm reads in one go, if Trio does not. Its own setting, 2048, is too much for a 27B model on a Mac with 16 GB


def writing():
    """mlx_lm's module that writes; the package hides it behind a function of the same name"""
    global PLAIN
    g = importlib.import_module("mlx_lm.generate")
    PLAIN = PLAIN or g.generate_step
    return g


def memory():
    """what mlx_lm remembers, with everything else read by Trio"""
    from mlx_lm.models.cache import KVCache, LRUPromptCache, can_trim_prompt_cache, trim_prompt_cache

    class Prompts(LRUPromptCache):
        LEAST = 144                                                      # shorter ones are read by mlx_lm or writer.py, in less time than Trio's reader needs to get going

        def __init__(self, load, folder=None, gb=None, size=8, say=print, look_up=True, reads=True, guesses=None):
            """load: gives the model and its folder, as soon as there is one. look_up: matrices of -1, 0 and 1 get a faster and smaller format.
            guesses: where the small layer that guesses words comes from; False: no guesses at all"""
            super().__init__(max_size=size)
            self.load, self.folder, self.gb, self.say, self.look_up, self.reads, self.guesses = load, folder, gb, say, look_up, reads, guesses
            self.reader = self.model = self.steps = None
            self.last, self.took, self.claim, self.tight, self.most = [], {}, Claim(), False, 3e9
            self.called = ()                                             # how a call for a tool ends, in tokens

        def get(self):
            """the reader for the model that is loaded now, or None if Trio cannot read it"""
            model, folder = self.load()
            if model is not self.model:
                if self.reader:
                    self.reader.close()
                self.model, self.reader, self.steps = model, None, None
                gc.collect()
                import mlx.core as mx
                wait = gentle()                                          # 7 GB in a few seconds are too much for a Mac with other programs open
                if self.look_up:
                    s = time.perf_counter()
                    n, saved = five.shrink(model, wait)
                    if n:
                        self.say(f"{n} matrices of -1, 0 and 1 now take {saved / 1e9:.1f} GB less ({time.perf_counter() - s:.1f} s)")
                for part in getattr(getattr(model, "language_model", model), "layers", []):
                    mx.eval(part.parameters())                           # what was not read from the SSD yet
                    wait()
                mx.eval(model.parameters())
                mx.clear_cache()
                # 8 GB for the system, other programs and what we work in. Of the rest, half is for texts that may go on
                left = self.claim.all - mx.get_active_memory() - 8e9
                self.tight, self.most = left < 4e9 if not os.environ.get("TRIO_TIGHT") else os.environ["TRIO_TIGHT"] == "1", max(5e8, min(6e9, left / 2))
                if self.tight:
                    mx.set_cache_limit(int(2.5e8))
                if self.guesses is not False and writer.Steps.possible(model):
                    try:
                        s = time.perf_counter()
                        self.steps = writer.Steps(model, guesser.load(model, self.guesses, self.say, folder))
                        self.steps.few = few.Few.load(guesser.taught(folder, ".words.safetensors"), self.steps.head, self.steps.usual(self.steps.guesser.norm)) if self.steps.guesser is not None else None
                        path = os.path.join(whole.FOLDER, fingerprint(folder).split()[-1] + ".safetensors")
                        if self.steps.fused and not os.path.exists(path):
                            self.say("measures how large the numbers in this model get; only this once, half a minute")
                        self.steps.measure(path, lambda: words_of(folder, whole.TEXT))
                        off = self.steps.check()
                        if not off < 0.05:
                            raise ValueError(f"the scores are {100 * off:.0f}% off")
                        if self.steps.fused:
                            self.steps.warm()
                        self.say(f"writing checks up to {self.steps.pace.most if self.steps.guesser is not None else 12} words in one step{'' if self.steps.guesser is not None else ' where the text repeats itself'} ({time.perf_counter() - s:.1f} s to get ready, scores {100 * off:.1f}% off){'; the processor helps' if self.steps.fused and self.steps.fused.share else ''}")
                    except Exception as e:                               # then as before
                        self.steps = None
                        self.say(f"writing goes one word at a time: {e}")
                if not self.reads:
                    return None
                try:
                    s = time.perf_counter()
                    small = self.steps.guesser if self.steps else None
                    mark = f"{fingerprint(folder)} {guesser.mark(folder)}" if small is not None else fingerprint(folder)
                    self.reader = Reader(model, store=Store(self.folder, mark, self.gb) if self.folder else None, tight=self.tight, keeps=False, also=[model] + [small] * (small is not None), small=self.steps if small is not None else None)
                    self.say(f"Trio reads prompts for this model ({time.perf_counter() - s:.1f} s to get ready, {self.reader.engine.lib.trio_copied(self.reader.engine.h) / 1e6:.0f} MB copied)" + ("" if self.reader.engine.lib.trio_matrix_unit() else "; this chip has no AMX, so without it"))
                except (trio.TrioError, subprocess.CalledProcessError, OSError, AttributeError) as e:                # no program for this model, or no compiler on this Mac
                    self.say(f"mlx_lm reads prompts for this model: {e}")
            return self.reader

        def nearest(self, model, tokens):
            """like mlx_lm's own, but a text that goes on is not copied: it is taken out and comes back longer, so it is in memory only once"""
            r = self._trie.search(model, tokens)
            whole = r.exact if r.exact is not None else r.shorter
            if whole is None or (r.longer is not None and r.common_prefix > len(whole) and can_trim_prompt_cache(self._trie.get(model, r.longer).prompt_cache)):
                return super().fetch_nearest_cache(model, tokens)
            e = self._trie.pop(model, whole)
            self._lru.remove(model, whole)
            self._n_bytes -= e.nbytes
            self._n_bytes_by_type[e.cache_type] -= e.nbytes
            return e.prompt_cache, tokens[len(whole):]

        def insert_cache(self, model, tokens, cache, **k):
            """the newest text stays, however long it is"""
            if min((c.offset for c in cache if isinstance(c, KVCache)), default=len(tokens)) < min(len(tokens), len(self.last)):
                return self.claim.end()                                  # somebody stopped it while the question was read: it does not know all of these words
            self.max_bytes = int(max(self.most, sum(c.nbytes for c in cache)))
            super().insert_cache(model, tokens, cache, **k)
            if self.tight:
                self.claim.mx.clear_cache()
            c, last = tuple(self.called), tuple(tokens[-len(self.called) - 4:])
            if c and self.reader and any(last[i:i + len(c)] == c for i in range(5)):
                self.reader.goes_on(tokens)
            self.claim.end()

        def reading(self, tokens):
            """what Trio makes of these; while it reads, the weights are its own"""
            self.claim.trio()
            try:
                return self.reader.read(tokens)
            finally:
                self.claim.mlx()

        def fetch_nearest_cache(self, model, tokens):
            s, was = time.perf_counter(), moved()
            self.claim.begin()
            reader = self.get()
            cache, rest = self.nearest(model, tokens)
            if cache is not None and not rest:                           # all of it is known, but the last word has to be seen again
                cache, rest = (cache, tokens[-1:]) if trim_prompt_cache(cache, 1) else (None, tokens)      # some models cannot forget one word
            have, n = len(tokens) - len(rest), len(tokens) - 1
            self.last, self.took = list(tokens), dict(known=have, ssd=0, read=0, read_s=0.0, by="mlx_lm")
            if reader and n - have >= (writer.BY_STEPS + 1 if self.steps and self.steps.fused else self.LEAST):
                reader.wait()
                if cache is not None and have > reader.known(tokens):
                    reader.adopt(tokens[:have], cache)
                cache, rest = None, tokens
                try:                                                     # what is known may be enough: a few words more are read faster while writing
                    r = reader.read(tokens[:n], leave=writer.BY_STEPS) if self.steps and self.steps.fused else None
                    r = r or self.reading(tokens[:n])
                    if r["read"] >= 512:
                        reader.save()
                    cache, rest = reader.cache(), tokens[len(reader.tokens):]
                    if reader.tight:
                        reader.later(reader.drop)
                    self.took = dict(known=r["memory"], ssd=r["ssd"], read=r["read"], read_s=r["read_s"], by="Trio")
                except (trio.TrioError, MemoryError, OSError) as e:      # then the slow way
                    self.say(f"mlx_lm reads prompts from now on: {e or type(e).__name__}")
                    self.reader = None
                    reader.close()
                    self.took = dict(known=0, ssd=0, read=0, read_s=0.0, by="mlx_lm")
            self.took["all_s"] = time.perf_counter() - s
            self.back = [was, moved()]
            return cache, rest

    return Prompts


class Model:
    """a loaded model that answers"""
    def __init__(self, name, store=STORE, gb=None, ahead=True, think=False, trio_reads=True, look_up=True, guesses=None, say=lambda s: print(f"[{s}]", file=sys.stderr)):
        import mlx.core as mx
        from mlx_lm.utils import _download, load
        self.mx, self.name, self.think, self.ahead, self.count = mx, name, think, ahead, {}
        self.folder = str(name if os.path.isdir(name) else _download(name))
        self.model, self.tok = load(self.folder, lazy=True)              # matrices that get another format never lie in memory in the old one, all at once
        self.prompts = memory()(lambda: (self.model, self.folder), store or None, gb, say=say, look_up=look_up, reads=trio_reads, guesses=guesses if ahead else False)
        self.prompts.claim.begin()                                       # or macOS moves the first layers out to the SSD again while the last ones come in
        self.prompts.get()
        self.prompts.claim.end()

    def tokens(self, messages):
        try:
            return list(self.tok.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=self.think))
        except Exception:                                                # a model without a template
            return list(self.tok.encode("\n\n".join(m["content"] for m in messages)))

    def answer(self, tokens, words=2048, **choose):
        """the answer piece by piece; choose: temp, top_p, top_k, otherwise always the most likely word. Afterwards: self.stats"""
        from mlx_lm.models.cache import make_prompt_cache
        g = writing()
        s, key, first, n = time.perf_counter(), list(tokens), None, 0
        cache, rest = self.prompts.fetch_nearest_cache(self.folder, key)
        cache = cache or make_prompt_cache(self.model)
        self.count.clear()
        g.generate_step = (lambda *a, **k: write(*a, steps=self.prompts.steps, before=key[:len(tokens) - len(rest)], count=self.count, **k)) if self.ahead else PLAIN
        try:
            for r in g.stream_generate(self.model, self.tok, rest, max_tokens=words, sampler=sampler(**(choose or dict(temp=0.0))), prompt_cache=cache, prefill_step_size=PIECE):
                first = first or time.perf_counter() - s
                n += 1
                key.append(r.token)
                yield r.text
        finally:
            g.generate_step = PLAIN
            self.prompts.insert_cache(self.folder, key, cache)
            t = self.prompts.took
            self.stats = dict(t, tokens=len(tokens), first_s=first or 0.0, words=n, words_s=(n - 1) / max(time.perf_counter() - s - (first or 0), 1e-9), steps=self.count.get("steps"))

    def told(self):
        return tell(self.stats)


def tell(t):
    """an answer in numbers"""
    parts = [f"{t['known']} known"] * (t["known"] > 0) + [f"{t['ssd']} from the SSD"] * (t["ssd"] > 0) + [f"{t['read']} read by Trio at {t['read'] / max(t['read_s'], 1e-9):.0f}/s"] * (t["read"] > 0)
    return f"{t['tokens']} tokens" + (": " + ", ".join(parts) if parts else "") + f"; first word after {t['first_s']:.2f} s; {t['words']} words at {t['words_s']:.0f}/s" + (f", {t['words'] / t['steps']:.1f} a step" if t["steps"] else "")


def chat(a):
    m = Model(a.model, a.store, a.gb, not a.plain, a.think, not a.mlx, not a.as_is, a.guesser)
    try:
        import readline  # noqa: F401
    except ImportError:
        pass
    choose = taste(m.folder) if a.temp is None else dict(temp=a.temp)
    print(f"\n{os.path.basename(a.model.rstrip('/'))}. /file PATH adds a text, /new starts over, /quit ends.\n")
    talk = []
    texts = []
    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if line in ("/quit", "/exit", "/q"):
            break
        if line == "/new":
            talk, texts = [], []
            continue
        if line.startswith("/file"):
            path = os.path.expanduser(line[5:].strip().strip("'\"").replace("\\ ", " "))
            try:
                texts.append(open(path, errors="replace").read())
                print(f"[{path}: {len(m.tok.encode(texts[-1]))} tokens. Now ask something.]\n")
            except OSError as e:
                print(f"[{e}]\n")
            continue
        if not line:
            continue
        talk.append(dict(role="user", content="\n\n".join(texts + [line])))
        texts, said = [], ""
        try:
            for x in m.answer(m.tokens(talk), a.words, **choose):
                said += x
                print(x, end="", flush=True)
        except KeyboardInterrupt:
            pass
        thought, _, rest = said.rpartition("</think>")                   # as the model wrote it, so the next question goes on from there
        talk.append(dict(role="assistant", content=rest.strip(), **(dict(reasoning_content=thought.replace("<think>", "").strip()) if thought else {})))
        print(f"\n\033[2m[{m.told()}]\033[0m\n")
    if m.prompts.reader:
        m.prompts.reader.wait()


def ask(a):
    m = Model(a.model, a.store, a.gb, not a.plain, a.think, not a.mlx, not a.as_is, a.guesser)
    text = "\n\n".join(open(f, errors="replace").read() for f in a.text)
    for q in a.question or ["What is this text about? Answer in two sentences."]:
        if len(a.question) > 1:
            print(f"\n> {q}")
        for x in m.answer(m.tokens([dict(role="user", content=(text + "\n\n" if text else "") + q)]), a.words, temp=a.temp or 0.0):
            print(x, end="", flush=True)
        print(f"\n[{m.told()}]", file=sys.stderr)
    if m.prompts.reader:
        m.prompts.reader.wait()


def serve(a, more):
    """mlx_lm's server with Trio inside: it asks its memory for the beginning of a prompt, and our memory knows nearly everything"""
    import mlx.core as mx
    import mlx_lm.server as s
    g, load = writing(), s.load
    s.load = lambda *b, **k: load(*b, **{**k, "lazy": True})             # as in Model
    s.maybe_set_recommended_wired_limit = lambda: None                   # who may ask the GPU for the weights is up to Claim

    class Answers(s.ResponseGenerator):
        def _is_batchable(self, args):                                   # several at once: no looking ahead, but nobody has to wait
            return a.agents > 1 and super()._is_batchable(args)

    def run(host, port, provider, **_):
        from mlx_lm.utils import _download

        where = {}

        def loaded():
            path = provider.model_key[0]
            if path not in where:                                        # once, not for every question
                where[path] = str(path if os.path.isdir(path) else _download(path))
                prompts.called = getattr(provider.tokenizer, "tool_call_end_tokens", None) or ()
            return provider.model, where[path]

        ahead = not a.plain and a.agents <= 1
        prompts = memory()(loaded, a.store or None, a.gb, say=lambda t: print(t, flush=True), look_up=not a.as_is, reads=not a.mlx, guesses=a.guesser if ahead else False)

        def enough(e):
            """the GPU got no memory: the same as if the Mac were stuck"""
            if "Insufficient Memory" in str(e):
                print(f"  {e}", flush=True)
                os._exit(75)

        ask = prompts.fetch_nearest_cache

        def known(*b, **k):
            try:
                return ask(*b, **k)
            except RuntimeError as e:
                enough(e)
                raise
        prompts.fetch_nearest_cache = known

        def steps(prompt, *b, **k):
            n, words, count, first, s = len(prompt), 0, {}, None, time.perf_counter()
            before = prompts.last[:-n] if n and prompts.last[-n:] == prompt.tolist() else []
            try:
                for x in write(prompt, *b, steps=prompts.steps, before=before, light=True, count=count, **k):
                    if first is None:
                        first = time.perf_counter()
                        prompts.back.append(moved())
                    words += 1
                    yield x
            except RuntimeError as e:
                enough(e)
                raise
            finally:                                                     # for the log
                t = time.perf_counter()
                print("  " + tell(dict(prompts.took, tokens=len(prompts.last), first_s=prompts.took.get("all_s", 0.0) + (first or t) - s, words=words, words_s=(words - 1) / max(t - (first or t), 1e-9) if words > 1 else 0.0, steps=count.get("steps"))), flush=True)
                print(f"  {mx.get_active_memory() / 1e9:.1f} GB in use here, {mx.get_peak_memory() / 1e9:.1f} at most" + (f", {prompts.reader.engine.memory() / 1e9:.1f} for Trio" if prompts.reader else "") + "; " + pressure(), flush=True)
                if len(prompts.back) == 3 and prompts.back[2][1]:
                    a0, a1, a2 = prompts.back
                    print(f"  first word {first - s:.1f} s after reading. The Mac brought back from the SSD and from compressed memory: {a1[0] - a0[0]:.1f} + {a1[1] - a0[1]:.1f} GB while reading, {a2[0] - a1[0]:.1f} + {a2[1] - a1[1]:.1f} GB before that word", flush=True)
                if care := engine.care():
                    v = (ctypes.c_double * 2)()
                    care.trio_waited(v)
                    print(f"  other programs waited for memory {100 * v[0]:.0f}% of the time, {v[1]:.1f} s at most", flush=True)
                if prompts.reader and prompts.reader.trouble:
                    print(f"  not kept on the SSD: {prompts.reader.trouble}", flush=True)
                    prompts.reader.trouble = None
                mx.reset_peak_memory()

        def quiet():
            """nobody asks any more: the memory goes back to the Mac"""
            while time.time() - prompts.claim.last < 60 * (a.idle if not prompts.claim.works else max(a.idle, 60)):
                time.sleep(min(10, 6 * a.idle))
            print(f"no question for {a.idle:g} minutes: the end", flush=True)
            os._exit(0)
        if a.idle:
            threading.Thread(target=quiet, daemon=True).start()
        if ahead:
            g.generate_step, s.make_sampler = steps, sampler
        s._run_http_server(host, port, Answers(provider, prompts))
        if prompts.reader:
            prompts.reader.wait()

    s.run = run
    folder = a.model if os.path.isdir(a.model) else str(importlib.import_module("mlx_lm.utils")._download(a.model))
    choose = taste(folder) if a.temp is None else dict(temp=a.temp)
    sys.argv = ["mlx_lm.server", "--model", a.model, *[str(v) for k, x in choose.items() for v in ("--" + k.replace("_", "-"), x)], "--port", str(a.port), "--max-tokens", str(a.words), "--decode-concurrency", str(max(a.agents, 1)), "--prefill-step-size", str(PIECE)] + \
               ([] if a.think else ["--chat-template-args", '{"enable_thinking": false}']) + more
    print(f"http://127.0.0.1:{a.port}/v1 is the address for programs that know OpenAI's interface. Ctrl-C ends it.", flush=True)
    s.main()


def bench(a):
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache
    m = Model(a.model, a.store, a.gb, True, a.think, look_up=not a.as_is, guesses=a.guesser)
    if not m.prompts.reader:
        sys.exit(1)
    text = "\n\n".join(open(f, errors="replace").read() for f in a.text) if a.text else "\n\n".join(open(os.path.join(HERE, f)).read() for f in ("trio.py", "README.md"))
    if a.tokens:
        text = m.tok.decode(list(m.tok.encode(text))[:a.tokens])
    t = m.tokens([dict(role="user", content=text + "\n\nWhat is this text about? Answer in two sentences.")])
    r, store = m.prompts.reader, m.prompts.reader.store

    def by_mlx(t):
        cache, ids, s = make_prompt_cache(m.model), mx.array(t)[None], time.perf_counter()
        for at in range(0, len(t), 2048):
            m.model(ids[:, at:at + 2048], cache=cache)
            mx.eval([c.state[:2] for c in cache])
            mx.clear_cache()
        return cache, time.perf_counter() - s

    def scores(cache):
        return np.array(m.model(mx.array(t[-1:])[None], cache=cache)[0, -1].astype(mx.float32), np.float64)

    print(f"{len(t)} tokens")
    m.prompts.claim.begin()
    by_mlx(t[:-1][:2048])
    cache, theirs = by_mlx(t[:-1])
    want = scores(cache)
    del cache
    r.store = None
    for _ in range(2):
        r.tokens = r.tokens[:0]
        took = m.prompts.reading(t[:-1])
    got = scores(r.cache())
    print(f"reading: mlx_lm {theirs:.2f} s ({len(t) / theirs:.0f} tokens/s), Trio {took['read_s']:.2f} s ({len(t) / took['read_s']:.0f} tokens/s): {theirs / took['read_s']:.2f}x")
    print(f"  the next word's scores differ by {100 * np.linalg.norm(got - want) / np.linalg.norm(want):.2f}%; {'the same' if got.argmax() == want.argmax() else 'NOT the same'} first choice")
    r.store = store
    if store:
        r.save()
        r.wait()
        r.tokens = r.tokens[:0]
        again = m.prompts.reading(t[:-1])
        print(f"the same text again, from the SSD: {again['ssd']} tokens in {again['ssd_s']:.2f} s, the other {again['read']} read in {again['read_s']:.2f} s")
    ask = [("free text", "What is this text about? Answer in one long paragraph."), ("repeating", "Copy the first 60 lines of this text word by word.")]
    ask = [(what, m.tokens([dict(role="user", content=text + "\n\n" + q)])) for what, q in ask]
    said = {}

    def written(name):
        for what, q in ask:
            for m.ahead in (False, True):
                said[name, what, m.ahead] = "".join(m.answer(q, a.words if a.words < 2048 else 300)), m.stats["words_s"]
            (x, slow), (y, fast) = said[name, what, False], said[name, what, True]
            print(f"writing, {what}: {slow:.1f} tokens/s, with guesses {fast:.1f}: {fast / slow:.2f}x; " + ("the same answer" if x == y else f"the same answer for the first {len(os.path.commonprefix([x, y]))} of {len(x)} characters"))
    written("as it is")
    if r.m.type == mx.bfloat16:                                            # M1 and M2 have no arithmetic for this kind of number and imitate it
        r.wait()
        m.prompts.trim_to(n_sequences=0)
        m.model.set_dtype(mx.float16)
        mx.eval(m.model.parameters())
        r.m.type = mx.float16
        print("the same with float16 instead of bfloat16:")
        written("half")
        for what, _ in ask:
            x, y = said["as it is", what, False][0], said["half", what, False][0]
            print(f"  {what}: " + ("the same answer as before" if x == y else f"the same answer as before for the first {len(os.path.commonprefix([x, y]))} of {len(x)} characters"))
    r.wait()


def main():
    ap = argparse.ArgumentParser(description="Language models on the GPU, the CPU's matrix unit and the Neural Engine of an Apple chip.")
    ap.add_argument("what", choices=["chat", "serve", "ask", "bench"])
    ap.add_argument("model", help="a folder or a name on Hugging Face, e.g. mlx-community/Qwen3-8B-4bit")
    ap.add_argument("question", nargs="*", help="for ask: one or more questions")
    ap.add_argument("--text", action="append", default=[], help="a file that comes before the question; can be given several times")
    ap.add_argument("--tokens", type=int, default=0, help="bench: only so much of the text")
    ap.add_argument("--words", type=int, default=2048, help="longest answer, in tokens")
    ap.add_argument("--temp", type=float, help="0: always the most likely word; without it, chat and serve do what the model's makers recommend")
    ap.add_argument("--think", action="store_true", help="let models that can think do so")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--agents", type=int, default=1, help="serve: how many are answered at the same time")
    ap.add_argument("--idle", type=float, default=0, metavar="MINUTES", help="serve: ends after so many minutes without a question; 0: never")
    ap.add_argument("--store", default=STORE, help="where texts that were read are kept; empty: nowhere")
    ap.add_argument("--gb", type=float, help="how large that may get; 4 GB, or a quarter of what is free on the disk if that is less")
    ap.add_argument("--mlx", action="store_true", help="mlx_lm reads the prompts, to compare")
    ap.add_argument("--plain", action="store_true", help="one word at a time, to compare")
    ap.add_argument("--guesser", help="a folder or a name on Hugging Face: another small layer that guesses the next words than the one that belongs to the model. none: without it")
    ap.add_argument("--as-is", action="store_true", help="matrices of -1, 0 and 1 stay in MLX's format, to compare")
    a, more = ap.parse_known_args()
    if more and a.what != "serve":
        ap.error("unknown: " + " ".join(more))
    {"chat": chat, "ask": ask, "bench": bench}[a.what](a) if a.what != "serve" else serve(a, more)


if __name__ == "__main__":
    main()
