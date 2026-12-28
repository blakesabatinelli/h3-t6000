#!/usr/bin/env python3
"""
waits.py - what does the GPU wait for in a product with -1, 0 and 1 (five.py)? Small programs that do only a part of the work, all in the same shape:
a threadgroup of S SIMD groups goes through the weights of its blocks. Half a minute to a minute, made-up weights.

    fetch    only the weights, 4, 8 or 16 bytes a thread and load
    looks    only looking up, no weights
    both     weights, and n looks for every four bytes of them: does the one wait for the other?
    room     the same with smaller tables: more threadgroups fit into a core at the same time
    calm     lookups in small groups, so that a thread needs fewer registers and more threads fit into a core
    busy     all that while the processor multiplies too: with weights from memory, or with a few that stay in its cache
    small    programs that do nearly nothing, each waits for the one before
"""
import ctypes, json, os, re, statistics, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..")]

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402

import five, share  # noqa: E402

OUT = os.environ.get("TRIO_OUT") or os.path.normpath(os.path.join(HERE, "..", "results", "waits"))
MODEL, N, K, M = 27.0e9, 17408, 5120, 6                                  # weights of the model; a matrix; so many of them
BYTES = N // 32 * (K // 256) * 1664                                      # of a matrix


def say(*a):
    print(*a, flush=True)


def program(S, entry="half4", looks=4, tables=26, wide=4, early=False, fetch=True, sum_="float", calm=0, tied=False):
    """a threadgroup: S SIMD groups, 144 blocks of 1,664 bytes. looks: for every 4 bytes of a thread; tables: kilobytes; wide: bytes a load brings;
    calm: so many loads belong together, and nothing is looked up before the group before is done; tied: because the next places depend on the sum"""
    per = {"half": 1, "half2": 2, "half4": 4}[entry]
    size = tables * 1024 // (2 * per)
    F = sum_ + str(per) * (per > 1)
    zero = f"{F}(0)"
    s = f"""
    const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint first = threadgroup_position_in_grid.x * 144u;
"""
    if looks:
        s += f"""    threadgroup {entry} T[{size}];
    for (uint i = sg * 32u + lane; i < {size}u; i += {S * 32}u) T[i] = {entry}(half(i & 1023u) * 0.001h + half(first & 7u));
    threadgroup_barrier(mem_flags::mem_threadgroup);
"""
    s += f"    {F} a = {zero};\n    uint z = lane, t_ = 0u;\n"
    words = 1664 // (32 * wide) if 1664 % (32 * wide) == 0 else None
    blocks = {4: 1, 8: 2, 16: 4}[wide]                                   # so that a turn is 13 rows of 32 loads
    T = {4: "uint", 8: "uint2", 16: "uint4"}[wide]
    s += f"    for (uint b = first / {blocks}u + sg; b < min(first + 144u, {BYTES // 1664}u) / {blocks}u; b += {S}u) {{\n"
    if fetch:
        s += f"        device const {T} *q = reinterpret_cast<device const {T} *>(w) + b * 416u + lane;\n"
    if early and fetch:
        s += "        " + " ".join(f"const {T} e{i} = q[{32 * i}];" for i in range(13)) + "\n"
    k = 0
    for i in range(13):
        s += "        {\n"
        if fetch:
            s += f"            const {T} u_ = {f'e{i}' if early else f'q[{32 * i}]'};\n"
        for part in range(wide // 4):
            u = ("u_" + ("." + "xyzw"[part] if wide > 4 else "")) if fetch else f"(z += 0x9e3779b9u + b)"
            s += f"            {{ const uint u = {u};\n"
            if not looks:
                s += "                z ^= u;\n"
            else:
                s += "                const uchar4 c = as_type<uchar4>(u);\n"
                for j in range(looks):
                    at = (k * 243) % max(1, size - 512)
                    s += f"                a += {F}(T[{at}u{' + t_' * tied} + c.{'xyzw'[j % 4]}{f' + {128 + 32 * (j // 4)}u' if j >= 4 else ''}]);\n"
                    k += 1
            s += "            }\n"
        s += "        }\n"
        if calm and i % calm == calm - 1:
            s += f"        t_ = uint(a{'.x' * (per > 1)} > 1e30f);\n" if tied else "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    s += "    }\n"
    total = "float(z & 1023u)" if not looks else " + ".join(f"float(a{'.' + c if per > 1 else ''})" for c in "xyzw"[:per])
    return s + f"    const float all = simd_sum({total});\n    if (lane == 0u) y[threadgroup_position_in_grid.x * {S}u + sg] = all;\n"


def main():
    os.makedirs(OUT, exist_ok=True)
    say(f"  MLX {mx.__version__}, {mx.device_info().get('device_name', '') if hasattr(mx, 'device_info') else ''}")
    rng, result, allowed = np.random.default_rng(1), {}, {}
    one = mx.array(rng.integers(0, 2 ** 32, BYTES // 4, np.uint32))
    W = [one + 0 for _ in range(M)]
    mx.eval(W)

    def ms(name, S=16, turns=3, least=0.08, **how):
        """ms for as many weights as the model has"""
        groups = -(-(BYTES // 1664) // 144)
        run = five.kernel(f"waits_{name}", program(S, **how), ["w", "before"], ["y"])
        times = []
        try:
            while len(times) < 4 or sum(times[1:]) < least:
                q, last = time.perf_counter(), mx.zeros((1,))
                for w in W * turns:
                    last = run(inputs=[w, last[:1]], grid=(groups * S * 32, 1, 1), threadgroup=(S * 32, 1, 1), output_shapes=[(groups * S,)], output_dtypes=[mx.float32])[0]
                mx.eval(last)
                times.append(time.perf_counter() - q)
        except Exception as e:
            result[name] = str(e)[:200]
            return str(e)[-60:]
        result[name] = 1000 * min(times[1:]) / (M * turns) * MODEL / (N * K)
        if mx.metal.is_available():
            try:                                                         # how many threads could it have? The GPU only says so if one asks for too many
                run(inputs=[W[0], mx.zeros((1,))], grid=(8192, 1, 1), threadgroup=(8192, 1, 1), output_shapes=[(8192,)], output_dtypes=[mx.float32])
            except Exception as e:
                m = re.search(r"threadgroup \((\d+)\)", str(e))
                allowed[name] = int(m[1]) if m else 0
        return result[name]

    def line(title, items):
        """items: {what: settings}"""
        names = {k: "".join(c if c.isalnum() else "_" for c in f"{title}_{k}") for k in items}
        got = {k: ms(names[k], **v) for k, v in items.items()}
        say(f"  {title}: " + ", ".join(f"{k} {v:.1f} ({allowed.get(names[k], '?')} threads)" if isinstance(v, float) else f"{k} ({v})" for k, v in got.items()))
        save()

    def save():
        with open(os.path.join(OUT, "waits.json"), "w") as f:
            json.dump([result, allowed], f)

    say(f"  ms for all weights of the model ({BYTES * MODEL / (N * K) / 1e9:.1f} GB); in brackets: so many threads can a threadgroup have")
    for wide in (4, 8, 16):
        line(f"fetch, {wide} bytes a load", {f"S={S}": dict(S=S, looks=0, wide=wide) for S in (8, 16, 24, 32)})
    line("fetch, all 13 loads first", {f"{w} bytes, S={S}": dict(S=S, looks=0, wide=w, early=True) for w in (4, 16) for S in (16, 32)})
    for entry in ("half4", "half2", "half"):
        line(f"looks only, 4 for 4 bytes, {entry}", {f"S={S}": dict(S=S, entry=entry, fetch=False) for S in (8, 16, 24)})
    line("looks only, 4 for 4 bytes, calm", {f"{c}, S={S}": dict(S=S, fetch=False, calm=c) for c in (1, 3) for S in (16, 24, 32)})
    for S in (16, 24):
        line(f"both, half4, S={S}, looks for 4 bytes", {f"{n}": dict(S=S, looks=n) for n in (1, 2, 3, 4, 6, 8)})
    line("both, 4 looks, 16 bytes a load", {f"S={S}": dict(S=S, wide=16) for S in (8, 16, 24)})
    line("both, 4 looks, all loads first", {f"{w} bytes, S={S}": dict(S=S, wide=w, early=True) for w in (4, 16) for S in (16, 24)})
    line("both, 4 looks, all loads first, calm", {f"{c}, S={S}": dict(S=S, early=True, calm=c) for c in (1, 2, 4) for S in (16, 24, 32)})
    line("both, 4 looks, all loads first, tied", {f"{c}, S={S}": dict(S=S, early=True, calm=c, tied=True) for c in (1, 2, 4) for S in (16, 24, 32)})
    line("both, 4 looks, tied", {f"{c}, S={S}": dict(S=S, calm=c, tied=True) for c in (4,) for S in (16, 24, 32)})
    for tables in (4, 13):
        line(f"both, 4 looks, tables of {tables} KB", {f"S={S}": dict(S=S, tables=tables) for S in (8, 16, 24, 32)})
        line(f"both, 4 looks, tables of {tables} KB, all loads first, tied", {f"{c}, S={S}": dict(S=S, tables=tables, early=True, calm=c, tied=True) for c in (1, 2) for S in (8, 16, 32)})
    line("both, 4 looks, sums in half", {f"S={S}": dict(S=S, sum_="half") for S in (16, 24)})
    line("both, 4 looks, half2", {f"S={S}": dict(S=S, entry="half2") for S in (16, 24)})
    line("both, 4 looks, half", {f"S={S}": dict(S=S, entry="half") for S in (16, 24)})

    # ------------------------------------------------------------------------------------------ while the processor is busy
    lib, stop, done = share.library(), threading.Event(), [0] * 16
    lib.share_once.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_uint32] * 2
    raw = np.array(one)[:BYTES // 4]
    raw = (raw.view(np.uint8) % 243).astype(np.uint8)
    scales = np.full(N // 32 * (K // 256) * 64, 0.01, np.float16)
    x, how = rng.normal(0, 1, (4, K)).astype(np.float16), five.way(4)
    five_w, five_s = [mx.array(raw.view(np.uint32)) + 0 for _ in range(M)], [mx.array(scales) + 0 for _ in range(M)]
    spun = five.Spinner.spin(mx.array(x), None, how[1])
    mx.eval(five_w, five_s, spun)

    def work(i, big):
        """the same products again and again: a part of the matrix that is not in the cache, or 1,024 inputs of it that are"""
        k = K if big else 1024
        p = share.CProduct(raw.ctypes.data, scales.ctypes.data, k, N if big else 512, 0, 0, 64)
        y = np.zeros((4, p.N), np.float32)
        while not stop.is_set():
            lib.share_once(ctypes.byref(p), x[:, :k].copy().ctypes.data, y.ctypes.data, 4, 34 if big else 16)
            done[i] += k * 32 * (34 if big else 16) * 4

    def product():
        """ms for all weights: four rows, as while writing"""
        times = []
        while len(times) < 4 or sum(times[1:]) < 0.15:
            q, a, last = time.perf_counter(), spun, None
            for w, s in list(zip(five_w, five_s)) * 3:
                last = five.look(a, w, s, K, N, *how)
                a = spun + 0 * last[0, 0]
            mx.eval(last)
            times.append(time.perf_counter() - q)
        return 1000 * min(times[1:]) / (M * 3) * MODEL / (N * K)
    def beat():
        """billion products a second, and nothing but arithmetic: does the GPU's clock slow down?"""
        run, times = five.kernel("beat", """
    float a = float(thread_position_in_grid.x) * 1e-6f + x[0] * 0.0f, b = a + 1.0f, c = a + 2.0f, d = a + 3.0f;
    for (uint i = 0; i < 8000u; ++i) { a = fma(a, 0.999f, 0.5f); b = fma(b, 0.998f, 0.5f); c = fma(c, 0.997f, 0.5f); d = fma(d, 0.996f, 0.5f); }
    y[thread_position_in_grid.x] = a + b + c + d;
""", ["x"], ["y"]), []
        for _ in range(4):
            q, a = time.perf_counter(), mx.zeros((1,))
            for _ in range(6):
                a = run(inputs=[a[:1]], grid=(65536, 1, 1), threadgroup=(1024, 1, 1), output_shapes=[(65536,)], output_dtypes=[mx.float32])[0]
            mx.eval(a)
            times.append(time.perf_counter() - q)
        return 6 * 65536 * 32000 / min(times[1:]) / 1e9
    for threads, big in ((0, False), (6, False), (6, True), (3, True)):
        stop.clear()
        t = [threading.Thread(target=work, args=(i, big)) for i in range(threads)]
        [a.start() for a in t]
        time.sleep(0.05)
        before, q = sum(done), time.perf_counter()
        got = {"fetch": ms("fetch__4_bytes_a_load_S_16", S=16, looks=0), "looks": ms("looks_only__4_for_4_bytes__half4_S_16", S=16, fetch=False), "both": ms("both__half4__S_16__looks_for_4_bytes_4", S=16), "a product of 4 rows": product()}
        speed = beat()
        rate = (sum(done) - before) / (time.perf_counter() - q)
        stop.set()
        [a.join() for a in t]
        result[f"busy {threads} {big}"] = [got, rate, speed]
        say(f"  {threads} threads of the processor multiply" + (f", weights from {'memory' if big else 'their caches'} ({rate / 1e9:.0f} billion a second)" if threads else "") + ": " + ", ".join(f"{k} {v:.1f} ms" for k, v in got.items() if isinstance(v, float)) + f"; {speed:.0f} billion plain products a second on the GPU")
        save()

    # ------------------------------------------------------------------------------------------ small programs
    for threads, groups in ((32, 1), (256, 4), (256, 64)):
        run = five.kernel(f"tiny{threads}", "y[thread_position_in_grid.x] = x[thread_position_in_grid.x] + 1.0f;", ["x"], ["y"])
        for both in (False, True):
            times = []
            for _ in range(5):
                q, a = time.perf_counter(), mx.zeros((threads * groups,))
                for _ in range(400):
                    f = lambda: run(inputs=[a], grid=(threads * groups, 1, 1), threadgroup=(threads, 1, 1), output_shapes=[(threads * groups,)], output_dtypes=[mx.float32])[0]
                    if both:                                             # two at the same time
                        b = f()
                        a = five.kernel(f"tiny_two{threads}", "y[thread_position_in_grid.x] = x[thread_position_in_grid.x] + z[thread_position_in_grid.x];", ["x", "z"], ["y"])(
                            inputs=[b, f()], grid=(threads * groups, 1, 1), threadgroup=(threads, 1, 1), output_shapes=[(threads * groups,)], output_dtypes=[mx.float32])[0]
                    else:
                        a = f()
                mx.eval(a)
                times.append(time.perf_counter() - q)
            result[f"tiny {threads} {groups} {both}"] = us = 1e6 * min(times) / 400
            say(f"  {'two programs at once and one that needs both' if both else 'a program that does nearly nothing'}, {groups} x {threads} threads: {us:.1f} us")
    save()


if __name__ == "__main__":
    main()
