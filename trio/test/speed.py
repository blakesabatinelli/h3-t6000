#!/usr/bin/env python3
"""
speed.py - two questions about this Mac. Made-up numbers, no model; at most 1 GB of memory, 3 minutes

    products    is it faster to multiply with half the tables (signed.py)? For 1 to 64 rows
    flags       how long does it take until the CPU sees what the GPU wrote, and back, without ending the GPU's work?
"""
import ctypes, json, os, re, statistics, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), HERE]
sys.dont_write_bytecode = True

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402

import five, signed  # noqa: E402

OUT = os.environ.get("TRIO_OUT") or os.path.normpath(os.path.join(HERE, "..", "results", "speed"))
MODEL = 26.3e9                                                           # weights of the big matrices of a 27B model
SHAPES = {(17408, 5120): 0.48, (5120, 17408): 0.24, (10240, 5120): 0.28}      # outputs, inputs: how much of the model looks like this
UP = next(iter(SHAPES))
CHECK = "--check" in sys.argv


def say(*a):
    print(*a, flush=True)


def save(name, what):
    with open(os.path.join(OUT, name + ".json"), "w") as f:
        json.dump(what, f)


def middle(times):
    return statistics.median(times[len(times) // 2:])


# ---------------------------------------------------------------------------------------------------------------------- products
def make(rng, N, K, half=False):
    """weights of -1, 0 and 1 as digits, scales, and the format. half: as signed.py wants it"""
    t, s = rng.integers(0, 3, (N, K), np.uint8), (0.01 * (1 + rng.random((N, K // 128)))).astype(np.float16)
    u = np.ones((N, K // 128, 130), np.uint8)
    u[..., :128] = t.reshape(N, K // 128, 128)
    c = (u.reshape(N, K // 256, 52, 5) * np.array([1, 3, 9, 27, 81], np.uint8)).sum(-1).astype(np.uint8)
    if half:
        c = c.astype(np.int16) - 121
        c = (np.abs(c) | (c < 0) << 7).astype(np.uint8)
    w = np.ascontiguousarray(c).view(np.uint32).reshape(N // 32, 32, -1, 13).transpose(2, 0, 3, 1)
    return t, s, (mx.array(np.ascontiguousarray(w).reshape(-1)), mx.array(np.ascontiguousarray(s.reshape(N // 32, 32, -1, 2).transpose(2, 0, 3, 1)).reshape(-1)))


def label(way):
    kind, wide, sets, S, blocks, ahead = way
    return f"{'half tables' if kind == 'half' else '8-bit tables'}, {wide} row{'s' * (wide > 1)} a look, {S} x {blocks}{', sets first' * sets}{', ahead' * ahead}"


def products():
    rng, bad, result = np.random.default_rng(1), 0, {}
    N, K = 640, 1280
    t, s, W = make(rng, N, K, True)
    x = rng.normal(0, 1, (15, K)).astype(np.float16)
    want = x.astype(np.float64) @ ((t.astype(np.float64) - 1) * np.repeat(s.astype(np.float64), 128, 1)).T
    broken = set()
    for kind, wide in signed.WAYS:
        for way in ((kind, wide, False, 16, 9, False), (kind, wide, True, 8, 3, True)):
            try:
                got = np.array(signed.look(five, mx, five.Spinner.spin(mx.array(x), None, wide), *W, K, N, *way)[:15].astype(mx.float32), np.float64)
            except Exception as e:
                say(f"  {label(way)}: {str(e)[:900]}")
                broken.add((kind, wide))
                continue
            off = float(np.linalg.norm(got - want) / np.linalg.norm(want))
            ok = off < (2e-3 if kind == "half" else 2e-2)
            bad += not ok
            if not ok:
                broken.add((kind, wide))
            say(f"  {label(way):62} {100 * off:.3f}% from exact{'' if ok else '   NOT OK'}")
    if CHECK:
        return bad
    M, big, most, tried = 5, {}, {}, {}

    def matrices(shape, half):
        if (shape, half) not in big:
            one = make(rng, *shape, half)[2]
            big[shape, half] = [tuple(a + 0 for a in one) for _ in range(M)], mx.array(rng.normal(0, 1, (64, shape[1])).astype(np.float16))      # each with memory of its own
            mx.eval(big[shape, half])
        return big[shape, half]

    def measure(way, rows, shape, least=0.12):
        """ms for all weights of the model, one matrix after the other as in the model, each waits for the one before. way None: what the models use now"""
        W, x = matrices(shape, way is not None)
        old = next((w for w in five.WAYS if rows <= w[0]), five.WAYS[-1])[1:]
        a, times, turns = five.Spinner.spin(x[:rows], None, way[1] if way else old[1]), [], 4 if rows <= 16 else 1
        mx.eval(a)
        while len(times) < 5 or sum(times[1:]) < least:
            q = time.perf_counter()
            b, last = a, None
            for v in W * turns:
                last = signed.look(five, mx, b, *v, shape[1], shape[0], *way) if way else five.look(b, *v, shape[1], shape[0], *old)
                b = a + 0 * last[0, 0]
            mx.eval(last)
            times.append(time.perf_counter() - q)
        return 1000 * middle(times) / (M * turns) * MODEL / (shape[0] * shape[1])

    def look(way, rows, shape=UP):
        key, limit = (way, rows, shape), (way[0], way[1], way[5])
        if way[3] > most.get(limit, 99):
            return float("inf")
        if key not in tried:
            try:
                tried[key] = measure(way, rows, shape)
            except Exception as e:
                tried[key], m = float("inf"), re.search(r"threadgroup \((\d+)\)", str(e))
                if m:
                    most[limit] = int(m[1]) // 32
                else:
                    say(f"    {label(way)}: {str(e)[:300]}")
        return tried[key]

    for rows, kinds in ((4, (("half", 2), ("half", 4), ("byte", 4))), (2, (("half", 2),)), (1, (("half", 1), ("half", 2))), (3, (("half", 2), ("half", 4))), (8, (("half", 2), ("half", 4), ("byte", 4), ("byte", 8))),
                        (16, (("half", 2), ("half", 4), ("byte", 8))), (64, (("half", 2), ("half", 4), ("byte", 8)))):
        now = {z: measure(None, rows, z) for z in (SHAPES if rows < 16 else (UP,))}
        total = sum(SHAPES[z] * v for z, v in now.items()) / sum(SHAPES[z] for z in now)
        say(f"  {rows} row{'s' * (rows > 1)}: now {total:.1f} ms for all weights of the model ({', '.join(f'{v:.1f}' for v in now.values())})")
        result[rows] = dict(now=list(now.values()))
        for kind, wide in kinds:
            if (kind, wide) in broken:
                continue
            many = rows > wide
            here = min(((kind, wide, sets, S, 9, ahead) for sets in ((False, True) if many else (False,)) for S, ahead in ((16, False), (8, True), (16, True))), key=lambda w: look(w, rows))
            for i, values in ((4, (3, 5, 13, 17)), (3, (6, 8, 12, 24)), (5, (False, True)), (4, (2, 7, 9, 25)), (2, (False, True) if many else (False,))):
                here = min((here[:i] + (v,) + here[i + 1:] for v in (*values, here[i])), key=lambda w: look(w, rows))
            ms = {z: look(here, rows, z) for z in now}
            say(f"    {sum(SHAPES[z] * v for z, v in ms.items()) / sum(SHAPES[z] for z in now):6.1f}  {label(here)}   ({', '.join(f'{v:.1f}' for v in ms.values())})")
            result[rows][f"{kind} {wide}"] = dict(way=list(here), ms=list(ms.values()))
        result["tried"] = [[list(k[0]), k[1], list(k[2]), v] for k, v in tried.items() if v < float("inf")]
        save("products", result)
    return bad


# ---------------------------------------------------------------------------------------------------------------------- flags
CPU = r"""
#include <stdatomic.h>
#include <stdint.h>
#include <mach/mach_time.h>
#include <pthread/qos.h>
static double now(void) { static mach_timebase_info_data_t b; if (!b.denom) mach_timebase_info(&b); return 1e-9 * (double)mach_absolute_time() * b.numer / b.denom; }
// answers `count` flags; words: so many numbers are looked at and answered every time. Returns the seconds from the first to the last, or less than 0
double answer(volatile uint32_t *f, uint32_t *there, uint32_t *back, uint32_t count, uint32_t words, uint32_t *wrong)
{
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
    const double start = now();
    double first = 0;
    for (uint32_t i = 1; i <= count; ++i) {
        while (atomic_load_explicit((_Atomic uint32_t *)f, memory_order_acquire) < i) if (now() - start > 3.0) return -(double)i;
        if (i == 1) first = now();
        for (uint32_t k = 0; k < words; ++k) { if (there[k] != i + k) ++*wrong; back[k] = 3u * i + k; }
        atomic_store_explicit((_Atomic uint32_t *)(f + 64), i, memory_order_release);
    }
    return now() - first;
}
"""
GPU_HEAD = """
#pragma METAL internals : enable
#ifndef __METAL_MEMORY_SCOPE_SYSTEM__
#define __METAL_MEMORY_SCOPE_SYSTEM__ 3
#endif
#include <metal_atomic>
constexpr constant metal::thread_scope everywhere = static_cast<metal::thread_scope>(__METAL_MEMORY_SCOPE_SYSTEM__);
"""
GPU = """
    volatile coherent(system) device uint *f = (volatile coherent(system) device uint *)flags;
    device uint *to = (device uint *)there;
    device const volatile uint *from = back;
    uint wrong = 0u, late = 0u;
    for (uint i = 1u; i <= COUNT; ++i) {
        for (uint k = 0u; k < WORDS; ++k) to[k] = i + k;
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, everywhere);
        f[0] = i;
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, everywhere);
        uint n = 0u;
        for (; n < 300000u; ++n) {
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, everywhere);
            if (f[64] >= i) break;
        }
        if (n == 300000u) { late = i; break; }
        for (uint k = 0u; k < WORDS; ++k) if (from[k] != 3u * i + k) ++wrong;
    }
    y[0] = late; y[1] = wrong;
"""


def flags():
    lib = os.path.join(HERE, "..", "build", "flags.dylib")
    with open(lib[:-6] + ".c", "w") as f:
        f.write(CPU)
    subprocess.run(["clang", "-O2", "-dynamiclib", lib[:-6] + ".c", "-o", lib], check=True)
    answer, result = ctypes.CDLL(lib).answer, {}
    answer.restype = ctypes.c_double
    for words, count in ((0, 2000), (0, 2000), (16, 1000), (512, 200)):
        f, there, back = (mx.zeros(n, mx.uint32) for n in (4096, 4096, 4096))
        mx.eval(f, there, back)
        at = [np.asarray(memoryview(a)).ctypes.data for a in (f, there, back)]
        k = mx.fast.metal_kernel(name=f"flags_{words}_{count}", input_names=["flags", "there", "back"], output_names=["y"], header=GPU_HEAD + f"using namespace metal;\n#define COUNT {count}u\n#define WORDS {words}u\n", source=GPU)
        wrong, got = ctypes.c_uint32(0), []
        t = threading.Thread(target=lambda: got.append(answer(ctypes.c_void_p(at[0]), ctypes.c_void_p(at[1]), ctypes.c_void_p(at[2]), count, words, ctypes.byref(wrong))))
        t.start()
        y = k(inputs=[f, there, back], grid=(1, 1, 1), threadgroup=(1, 1, 1), output_shapes=[(2,)], output_dtypes=[mx.uint32])[0]
        mx.eval(y)
        t.join()
        late, bad = y.tolist()
        result[f"{words} {count}"] = dict(us=1e6 * got[0] / (count - 1), late=late, wrong_gpu=bad, wrong_cpu=wrong.value)
        say(f"  {count} times there and back, {words} numbers each way: " + (f"{1e6 * got[0] / (count - 1):.2f} us" if got[0] > 0 and not late else f"no answer after {late or -got[0]:.0f}") + f"; wrong numbers: {wrong.value} for the CPU, {bad} for the GPU")
        save("flags", result)
    return 0


def main():
    os.makedirs(OUT, exist_ok=True)
    mx.random.seed(1)
    if hasattr(mx, "device_info"):
        say(f"  MLX {mx.__version__}, {mx.device_info().get('device_name', '')}")
        mx.set_cache_limit(64 << 20)
    which = [a for a in sys.argv[1:] if not a.startswith("-")] or ["products", "flags"]
    bad = 0
    for a in which:
        try:
            bad += dict(products=products, flags=flags)[a]()
        except Exception as e:
            bad += 1
            say(f"  {a}: {type(e).__name__}: {str(e)[:1500]}")
    return bad


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
