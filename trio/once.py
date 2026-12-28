"""
once.py - two or three rows times a matrix with 4 or 8 bits a weight, and the weights are read once

MLX multiplies two or three rows one after the other and reads the whole matrix again for each of them; from four rows on it does not. But reading is
what takes the time: 0.7 GB for the matrix that chooses among the 248,320 words of a 27B model, 4.1 ms on an M1 Pro, and the arithmetic waits. Here
every weight is used for all rows as soon as it is there: 4.5 ms for two rows instead of 6.0, 5.8 for three instead of 7.3.
"""
import functools

import mlx.core as mx
import mlx.nn as nn

import five

MOST = 3
FOUR = (3, 4)                                                            # so many rows with 4 bits: multiply4
# up to so many rows: outputs a SIMD group works on, weights a thread takes at a time, SIMD groups of a threadgroup. test/search.py measures it
WAYS = [[2, 4, 16, 4], [3, 4, 16, 4]]
WAYS = five.measured("once", WAYS)


@functools.lru_cache(None)
def program(bits, each):
    """w [N][K] weights with 4 or 8 bits, s, b [N][K / G]: a weight means w * s + b. each: 8 or 16 weights a thread"""
    fours = each // 4                                                    # four weights with 4 bits are a ushort
    scaled = "float4(1.0f, 0.0625f, 0.00390625f, 0.000244140625f)" if bits == 4 else "1.0f"      # the weights stay where they are in their ushort, 16, 256 or 4096 times too large
    code = f"""
    const uint lane = thread_index_in_simdgroup, first = (threadgroup_position_in_grid.x * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup) * OUTS;
    if (first >= N) return;
    device const {'ushort' if bits == 4 else 'uchar4'} *q = reinterpret_cast<device const {'ushort' if bits == 4 else 'uchar4'} *>(w) + first * (K / 4u) + lane * {fours}u;
    uint group = first * (K / G) + lane * {each}u / G;
    float a[OUTS][ROWS], sum[ROWS];
    float4 v[ROWS][{fours}];
    #pragma unroll
    for (uint o = 0; o < OUTS; ++o) {{
        #pragma unroll
        for (uint r = 0; r < ROWS; ++r) a[o][r] = 0.0f;
    }}
    for (uint k = lane * {each}u; k < K; k += {32 * each}u) {{
        #pragma unroll
        for (uint r = 0; r < ROWS; ++r) {{
            sum[r] = 0.0f;
            #pragma unroll
            for (uint j = 0; j < {fours}u; ++j) {{
                const float4 t = float4(reinterpret_cast<device const half4 *>(x)[(r * K + k) / 4u + j]);
                sum[r] += t.x + t.y + t.z + t.w;
                v[r][j] = t * {scaled};
            }}
        }}
        #pragma unroll
        for (uint o = 0; o < OUTS; ++o) {{
            float c[ROWS];
            #pragma unroll
            for (uint r = 0; r < ROWS; ++r) c[r] = 0.0f;
            #pragma unroll
            for (uint j = 0; j < {fours}u; ++j) {{
"""
    code += """                const uint u = q[o * (K / 4u) + j];
                const float4 d = float4(float(u & 0x000fu), float(u & 0x00f0u), float(u & 0x0f00u), float(u & 0xf000u));
""" if bits == 4 else """                const float4 d = float4(q[o * (K / 4u) + j]);
"""
    code += f"""                #pragma unroll
                for (uint r = 0; r < ROWS; ++r) c[r] += dot(d, v[r][j]);
            }}
            const float f = float(s[group + o * (K / G)]), z = float(b[group + o * (K / G)]);
            #pragma unroll
            for (uint r = 0; r < ROWS; ++r) a[o][r] += c[r] * f + sum[r] * z;
        }}
        q += {32 * fours}u;
        group += {32 * each}u / G;
    }}
    #pragma unroll
    for (uint o = 0; o < OUTS; ++o) {{
        #pragma unroll
        for (uint r = 0; r < ROWS; ++r) {{
            const float t = simd_sum(a[o][r]);
            if (lane == 0u) y[r * N + first + o] = TYPE(t);
        }}
    }}
"""
    return code


def multiply(x, w, s, b, K, N, bits, group, outs, each, S):
    """x [rows][K] times the first N outputs of a matrix -> [rows][N]"""
    kind = mx.float32 if s.dtype == mx.float32 else mx.float16
    return five.kernel(f"once{bits}_{each}", program(bits, each), ["x", "w", "s", "b"], ["y"], K=K, N=N, G=group, ROWS=len(x), OUTS=outs, TYPE="float" if kind == mx.float32 else "half")(
        inputs=[x, w, s, b], grid=(-(-N // (outs * S)) * S * 32, 1, 1), threadgroup=(S * 32, 1, 1), output_shapes=[(len(x), N)], output_dtypes=[kind])[0]


@functools.lru_cache(None)
def program4(group):
    """the same for four rows that lie next to each other in x [K][4]: a load brings all of them. A SIMD group has eight outputs, a thread takes eight weights"""
    names = [("d", c, 1 / 16 ** i) for i, c in enumerate("xyzw")] + [("e", c, 1 / 16 ** i) for i, c in enumerate("xyzw")]
    return f"""
    const uint lane = thread_index_in_simdgroup, first = (threadgroup_position_in_grid.x * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup) * 8u;
    if (first >= N) return;
    float4 a[8];
    #pragma unroll
    for (uint o = 0; o < 8u; ++o) a[o] = float4(0.0f);
    for (uint k = lane * 8u; k < K; k += 256u) {{
        device const half4 *X = reinterpret_cast<device const half4 *>(x) + k;
        const float4 {", ".join(f"x{i} = float4(X[{i}])" for i in range(8))}, sum = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
        #pragma unroll
        for (uint o = 0; o < 8u; ++o) {{
            const uint u = w[(first + o) * (K / 8u) + k / 8u], v = u >> 16u, g = (first + o) * (K / G) + k / G;
            const float4 d = float4(float(u & 15u), float(u & 240u), float(u & 3840u), float(u & 61440u)), e = float4(float(v & 15u), float(v & 240u), float(v & 3840u), float(v & 61440u));
            float4 c = float4(0.0f);
            {" ".join(f"c += x{i} * ({n}.{c} * {f}f);" for i, (n, c, f) in enumerate(names))}
            a[o] += c * float(s[g]) + sum * float(b[g]);
        }}
    }}
    #pragma unroll
    for (uint o = 0; o < 8u; ++o) {{
        const float4 t = float4(simd_sum(a[o].x), simd_sum(a[o].y), simd_sum(a[o].z), simd_sum(a[o].w));
        if (lane == 0u) for (uint r = 0; r < ROWS; ++r) y[r * N + first + o] = TYPE(t[r]);
    }}
"""


def multiply4(x, w, s, b, K, N, group):
    """x [3 or 4][K] times the first N outputs of a matrix with 4 bits"""
    rows, kind = len(x), mx.float32 if s.dtype == mx.float32 else mx.float16
    if rows < 4:
        x = mx.concatenate([x, mx.zeros((4 - rows, K), x.dtype)])
    return five.kernel("once_four", program4(group), ["x", "w", "s", "b"], ["y"], K=K, N=N, G=group, ROWS=rows, TYPE="float" if kind == mx.float32 else "half")(
        inputs=[mx.contiguous(x.T), w, s, b], grid=(-(-N // 8) * 32, 1, 1), threadgroup=(32, 1, 1), output_shapes=[(rows, N)], output_dtypes=[kind])[0]


class Once(nn.Module):
    """does what MLX's quantized layer does, for all inputs or only for the first `words` outputs"""
    def __init__(self, q, words=None):
        super().__init__()
        self.K, self.N, self.group, self.bits = q.scales.shape[1] * q.group_size, words or q.scales.shape[0], q.group_size, q.bits
        self.arrays = [a[:words] if words else a for a in (q.weight, q.scales, q.biases)]
        mx.eval(self.arrays)
        self.freeze()

    @staticmethod
    def possible(q):
        """only what is made for it: whole blocks, a scale and a shift for every group"""
        return isinstance(q, (nn.QuantizedLinear, nn.QuantizedEmbedding)) and q.bits in (4, 8) and getattr(q, "mode", "affine") == "affine" and q.group_size in (32, 64, 128) and \
            q.scales.shape[1] * q.group_size % 512 == 0 and q.scales.shape[0] % 16 == 0 and "bias" not in q

    def __call__(self, x):
        rows = x.size // self.K
        if five.READY and rows in FOUR and self.bits == 4 and x.dtype in (mx.float16, mx.bfloat16):
            return multiply4(x.reshape(rows, self.K).astype(mx.float16), *self.arrays, self.K, self.N, self.group).reshape(*x.shape[:-1], self.N).astype(mx.result_type(x, self.arrays[1]))
        if five.READY and 1 < rows <= MOST and x.dtype in (mx.float16, mx.bfloat16):
            way = next(w for w in WAYS if rows <= w[0])
            return multiply(x.reshape(rows, self.K).astype(mx.float16), *self.arrays, self.K, self.N, self.bits, self.group, *way[1:]).reshape(*x.shape[:-1], self.N).astype(mx.result_type(x, self.arrays[1]))
        return mx.quantized_matmul(x, *self.arrays, transpose=True, group_size=self.group, bits=self.bits)


def upgrade(module):
    """every matrix inside that can be. Returns how many"""
    from mlx.utils import tree_unflatten
    new = [(name, Once(q)) for name, q in module.named_modules() if name and isinstance(q, nn.QuantizedLinear) and Once.possible(q)]
    module.update_modules(tree_unflatten(new))
    return len(new)
