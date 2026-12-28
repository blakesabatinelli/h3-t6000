"""
models.py - which Trio programs the layers of an mlx_lm model are, and where its weights lie.

    m = describe(model)      m.programs, m.each, m.options   what engine.Engine wants
                             m.weights                       a dict for every layer: the weights by name, "program" says which program
                             m.carries                       for every layer: does it hand a memory from row to row instead of looking back?
"""
import math, os
from types import SimpleNamespace

import numpy as np

import engine, trio

HERE = os.path.dirname(os.path.abspath(__file__))


def program(name, **sizes):
    return trio.Program.load(os.path.join(HERE, "programs", name + ".trio"), **sizes)


def vector(x):
    import mlx.core as mx
    return np.array(x.astype(mx.float32))


def packed(q, bits=(4, 8)):
    """an mlx_lm matrix, where it lies"""
    import mlx.core as mx
    if getattr(q, "three", False):                                       # -1, 0 and 1, five in a byte: five.py
        s = np.array(q.scales, copy=False)
        if q.apart == 32:                                                # the engine wants one for every 128 inputs
            s = np.repeat(s.reshape(-1, 1, 32), 2, axis=1).reshape(-1)
        return engine.Packed(engine.THREE, np.array(q.weight, copy=False), s, None, q.K, q.N, 128, 0, signs=np.array(q.signs) if q.block else None, block=q.block)
    if not hasattr(q, "scales") or q.bits not in bits or "bias" in q:
        raise trio.TrioError(f"only matrices with {' or '.join(map(str, bits))} bits and without a bias are supported")
    w, s, b = np.array(q.weight, copy=False), *(np.array(x.view(mx.uint16), copy=False) for x in (q.scales, q.biases))
    if w.shape[1] * 32 // q.bits % 128 or q.group_size not in (32, 64, 128):
        raise trio.TrioError("only matrices with a multiple of 128 inputs, in groups of 32, 64 or 128 weights, are supported")
    block = getattr(q, "block", 0)
    return engine.Packed({2: engine.MLX2, 4: engine.MLX4, 8: engine.MLX8}[q.bits], w, s, b, w.shape[1] * 32 // q.bits, w.shape[0], q.group_size, int(q.scales.dtype == mx.bfloat16),
                         signs=np.array(q.signs).astype(np.float16) if block else None, block=block)


def hadamard(x, block):
    """Walsh-Hadamard along the last axis in blocks, normalized; it is its own inverse"""
    y = x.reshape(-1, block).astype(np.float64)
    h = 1
    while h < block:
        z = y.reshape(-1, block // (2 * h), 2, h)
        y = np.stack([z[:, :, 0] + z[:, :, 1], z[:, :, 0] - z[:, :, 1]], 2).reshape(-1, block)
        h *= 2
    return (y / math.sqrt(block)).reshape(x.shape)


def dense(q, like):
    """a small matrix as 16-bit numbers, with 64 outputs; like: spun as this one is, because both get the same rows"""
    import mlx.core as mx
    w = mx.dequantize(q.weight, q.scales, q.biases, group_size=q.group_size, bits=q.bits) if hasattr(q, "scales") else q.weight
    w = vector(w)
    if like.block:
        w = hadamard(w * like.signs, like.block)
    out = np.zeros((engine.up_to(len(w), 64), w.shape[1]), np.float16)
    out[:len(w)] = w
    return engine.Packed(engine.HALF, out, None, None, w.shape[1], len(out), 0, 0, signs=like.signs, block=like.block)


def basis(p, layers):
    """matrices of a program with the same signs in all of its layers get the same number. If none are spun, the program should know"""
    spun, numbers = [w for w, v in p.values.items() if v.spun], {}
    blocks = {w: {y[w].block for y in layers} for w in spun}
    if any(len(b) > 1 for b in blocks.values()) or len({0 in b for b in blocks.values()}) > 1:
        raise trio.TrioError("the matrices of this model are spun in different ways")
    if all(0 in b for b in blocks.values()):
        for w in spun:
            p.values[w].spun = False
        return {}
    return {w: (numbers.setdefault((*blocks[w], *(y[w].signs.tobytes() for y in layers)), len(numbers)), *blocks[w]) for w in spun}


def describe(model):
    inner = getattr(model, "language_model", None)
    if inner is not None and type(inner).__module__.endswith(".qwen3_5"):
        return qwen35(inner)
    body, a = getattr(model, "model", None), getattr(model, "args", None)
    layers = getattr(body, "layers", None) or getattr(model, "layers", [None])
    first = getattr(layers[0], "self_attn", None)
    if type(first).__module__.split(".")[-1] not in ("qwen3", "llama", "mistral"):
        raise trio.TrioError(f"no Trio program for this kind of model yet ({type(model).__module__.split('.')[-1]})")
    return qwen3_or_llama(body, a, layers, first)


def common(body, a, layers):
    return SimpleNamespace(embed=body.embed_tokens, chan=a.hidden_size, eps=a.rms_norm_eps, count=len(layers), programs=[], each=[], options={}, weights=[], carries=[False] * len(layers), shapes=[])


def qwen3_or_llama(body, a, layers, first):
    lanes, heads = a.num_key_value_heads or a.num_attention_heads, a.num_attention_heads
    head = getattr(a, "head_dim", None) or a.hidden_size // heads
    if head != 128:
        raise trio.TrioError(f"heads are {head} wide, Trio needs 128 for this kind of model")
    if any(getattr(y, "use_sliding", False) for y in layers):
        raise trio.TrioError("some layers only look back a short way, which Trio does not do yet")
    m, norms = common(body, a, layers), hasattr(first, "q_norm")
    m.rope, m.turned, m.head = first.rope, 128, 128
    m.type = first.q_proj.scales.dtype if hasattr(first.q_proj, "scales") else None
    for y in layers:
        s, f = y.self_attn, y.mlp
        w = dict(Q=packed(s.q_proj), K=packed(s.k_proj), V=packed(s.v_proj), O=packed(s.o_proj), G=packed(f.gate_proj), U=packed(f.up_proj), D=packed(f.down_proj),
                 n1=vector(y.input_layernorm.weight), n2=vector(y.post_attention_layernorm.weight))
        if norms:
            w.update(nq=vector(s.q_norm.weight), nk=vector(s.k_norm.weight))
        m.weights.append(w)
        m.shapes.append((lanes, 128))
    m.programs, m.each = [program("qwen3_layer" if norms else "llama_layer", chan=a.hidden_size, pair=lanes, head=heads, unit=a.intermediate_size)], [{}]
    return m


def qwen35(lm):
    """Qwen 3.5 to 3.8 and what is made of them, with 4 or 8 bits, or as a ternary pack whose matrices are stored spun"""
    a, body, layers = lm.args, lm.model, lm.model.layers
    if a.num_experts:
        raise trio.TrioError("no Trio program for layers with experts yet")
    if a.linear_key_head_dim != 128 or a.linear_value_head_dim != 128 or a.linear_conv_kernel_dim < 2:
        raise trio.TrioError("heads that carry have to be 128 wide")
    m = common(body, a, layers)
    m.carries = [y.is_linear for y in layers]
    full = next((y.self_attn for y in layers if not y.is_linear), None)
    m.head = d = a.head_dim
    m.rope, m.turned = full and full.rope, int(d * a.partial_rotary_factor)
    keys, heads, near = a.linear_num_key_heads, a.linear_num_value_heads, a.linear_conv_kernel_dim
    e, bits = keys * 128, (2, 4, 8)
    m.type = getattr(getattr(layers[0].mlp.gate_proj, "scales", None), "dtype", None)
    for y in layers:
        f = y.mlp
        w = dict(G=packed(f.gate_proj, bits), U=packed(f.up_proj, bits), D=packed(f.down_proj, bits), n1=vector(y.input_layernorm.weight), n2=vector(y.post_attention_layernorm.weight), program=int(not y.is_linear))
        if y.is_linear:
            s = y.linear_attn
            q, c = packed(s.in_proj_qkv, bits), vector(s.conv1d.weight)[:, :, 0]
            w.update(Q=q, K=q._replace(first=e), V=q._replace(first=2 * e), Z=packed(s.in_proj_z, bits), O=packed(s.out_proj, bits), al=vector(s.A_log), ab=vector(s.dt_bias), no=vector(s.norm.weight),
                     cq=c[:e].reshape(keys, 128, near), ck=c[e:2 * e].reshape(keys, 128, near), cv=c[2 * e:].reshape(heads, 128, near), A=dense(s.in_proj_a, q), B=dense(s.in_proj_b, q))
            m.shapes.append((near - 1, 2 * e + heads * 128, heads))
        else:
            s = y.self_attn
            q = packed(s.q_proj, bits)
            w.update(Q=q._replace(wide=d, step=2 * d), Z=q._replace(first=d, wide=d, step=2 * d), K=packed(s.k_proj, bits), V=packed(s.v_proj, bits), O=packed(s.o_proj, bits), nq=vector(s.q_norm.weight), nk=vector(s.k_norm.weight))
            m.shapes.append((a.num_key_value_heads, d))
        m.weights.append(w)
    sizes = dict(chan=a.hidden_size, unit=a.intermediate_size)
    m.programs = [program("qwen35_linear", key=keys, head=heads, near=near, **sizes), program("qwen35_full", pair=a.num_key_value_heads, head=a.num_attention_heads, d=d, turned=m.turned, **sizes)]
    m.each = [dict(basis=basis(p, [w for w in m.weights if w["program"] == i])) for i, p in enumerate(m.programs)]
    m.options = dict(slab=2048)
    return m
