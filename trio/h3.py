"""
h3.py - the video model for Trio: layers straight from the .h3m1 container (8-bit weights), and states the engine really went through

This part needs h3-t6000 with its models: https://github.com/blakesabatinelli/h3-t6000. It is the folder above this one, or H3_T6000 says where it is.
"""
import os, sys

import numpy as np

import engine

ROOT = os.path.abspath(os.environ.get("H3_T6000") or os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
MODEL = os.path.join(ROOT, "models", "minimax_h3_dit_w8_8step.h3m1")
NAMES = dict(Q="to_q", K="to_k", V="to_v", O="to_out", G="ff_gate", U="ff_up", D="ff_down")


def reader():
    """the container reader of the parity test"""
    if not os.path.exists(os.path.join(ROOT, "tools", "parity", "parity_real_block.py")):
        raise SystemExit(f"The video model needs h3-t6000, and {ROOT} is something else. H3_T6000=its folder")
    for p in (os.path.join(ROOT, "tools"), os.path.join(ROOT, "tools", "parity")):
        if p not in sys.path:
            sys.path.insert(0, p)
    sys.dont_write_bytecode = True
    import parity_real_block
    return parity_real_block


class Model:
    def __init__(self, path=MODEL):
        self.R = reader()
        self.C = self.R.Container(path)
        if self.C.quant_name != "W8-SYM" or self.C.hadamard:
            raise SystemExit(f"{path}: Trio reads the model with 8-bit weights")

    def layer(self, i):
        """one layer's weights by their names in h3_layer.trio, as they lie in the file"""
        C, L = self.C, self.C.L
        raw = np.fromfile(C.path, np.uint8, count=C.stride, offset=C.off_blocks + i * C.stride)
        out = {}
        for n, m in NAMES.items():
            K, N = next((self.R._dim(k), self.R._dim(o)) for name, k, o, _ in self.R.MATRICES if name == m)
            w, s = L[m + "_w4"], L[m + "_sc"]
            out[n] = engine.Packed(engine.H3W8, raw[w:w + K * N], raw[s:s + K * N // 32 * 2], None, K, N, 32, 0)
        for n, m, k in (("n1", "norm1_w", 5376), ("n2", "norm2_w", 5376), ("nq", "norm_q", 128), ("nk", "norm_k", 128)):
            out[n] = np.frombuffer(raw, "<f2", k, L[m]).copy()
        return out

    def exact(self, i):
        """the same layer as 32-bit numbers, for the exact interpreter"""
        B = self.R.ContBlock(self.C, i)
        n = B.norms()
        shape = dict(Q=(5376, 56, 128), K=(5376, 56, 128), V=(5376, 56, 128), O=(56, 128, 5376))
        W = {a: B.matrix(m).reshape(shape.get(a, (5376, 14336) if a in "GU" else (14336, 5376))) for a, m in NAMES.items()}
        return {**W, "n1": n["norm1"], "n2": n["norm2"], "nq": n["norm_q"], "nk": n["norm_k"]}

    def state(self, step, layer, rows=None):
        """what went into this layer in a real clip; rows: the first ones, or the first ones again at the end if more are asked for"""
        d = self.R.load_dump(os.path.join(ROOT, "models", "_parity", "spectrum", f"step{step}", "tri"), step, layer)
        v = dict(x=np.asarray(d["h_in"]), tag=np.asarray(d["tags"]).astype(np.uint32), mod=np.asarray(d["mod"]), cos=np.asarray(d["cos"]), sin=np.asarray(d["sin"]))
        T = len(v["x"])
        if rows and rows != T:
            at = np.arange(rows) % T
            v = {n: a if n == "mod" else np.ascontiguousarray(a[at]) for n, a in v.items()}
        return v, np.asarray(d["h_out"])
