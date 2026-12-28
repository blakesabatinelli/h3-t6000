"""
step.py - one step of a big hybrid model with weights of -1, 0 and 1 (five.py), in as few GPU programs as there can be

A layer is ten products with big matrices and some sixty small things around them: norms, gates, turns, sums. MLX does each small thing for all rows,
writes the result to memory and lets the next one wait for it. The waiting takes longer than the work. Here everything between two products is one
program: it adds up the pieces of the product before, does what has to be done, and hands the next product its input, spun and in the order it wants.

    enter    the stream + what the layer before made of it, normalized                          -> spun, for the next products
    few      the two numbers a head needs to know how much to forget and how much to take in    (at the same time as the products)
    mix      four words next to each other, gates, the length of queries and keys
    leave    the answers of the memory (owed.py), normalized, times their gate                  -> spun
    heads    queries and keys, normalized and turned; keys and values go where the conversation is kept
    answer   what looking back has found (recall.py, or MLX: gated), times its gate              -> spun
    act      the two halves of the feed-forward part, one times the other                       -> spun

Same numbers as writer.py's own steps up to rounding, and it rounds less often. Keys and values are written in place: whoever copies or hands on these
arrays has to wait for the last step first (Steps.settle).

The last outputs of a matrix can come from the processor (share.py). Then the program that makes the input of a product also hands it over there, and the
one that adds up the pieces waits for these outputs.
"""
import math

import mlx.core as mx

import five, owed, recall, share, whole

EXACT = 3                                                                # so many times at the beginning of a step a row is divided by its own length, not by the one before
FEW_PIECES = 8                                                           # more pieces of a product than that are added up by a program of their own

# row `row` of a product, output c: the sum of its pieces
SUM = "float {name}(device const half *y, uint row, uint c) {{ float a = 0.0f; for (uint p = 0; p < {P}; ++p) a += float(y[((row / WIDE * {P} + p) * {N} + c) * WIDE + row % WIDE]); return a; }}\n"
# the same where the last outputs are the processor's
MIXED = "#define mixed(y, row, c) ((c) < job[1] ? ours(y, row, c) : THEIRS((row) * {N}u + (c)))\n"

# signs, then Walsh-Hadamard in blocks of 1024: 256 threads, each with four numbers v[i], places i * 256 + c
SPIN = """
    { const float a = v[0] + v[1], b = v[0] - v[1], e = v[2] + v[3], f = v[2] - v[3]; v[0] = a + e; v[1] = b + f; v[2] = a - e; v[3] = b - f; }
    for (uint i = 0; i < 4u; ++i) {
        float a = v[i];
        #pragma unroll
        for (uint k = 0; k < 5u; ++k) { const float b = simd_shuffle_xor(a, ushort(1u << k)); a = (lane >> k & 1u) ? b - a : a + b; }
        all[i][sg][lane] = a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < 4u; ++i) {
        float a = 0.0f;
        #pragma unroll
        for (uint k = 0; k < 8u; ++k) { const float b = all[i][k][lane]; a += popcount(k & sg) & 1u ? -b : b; }
        const half e = half(a * 0.03125f);
        x[((row / WIDE) * K + block * 1024u + i * 256u + c) * WIDE + row % WIDE] = e;
        SEND(row * K + block * 1024u + i * 256u + c, e);
    }
    SENT(lane == 0u && sg == 0u, row, block)
"""
PLACE = """
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, c = sg * 32u + lane, block = threadgroup_position_in_grid.x, row = threadgroup_position_in_grid.y;
    threadgroup float all[4][8][32];
    float v[4];
    if (row >= ROWS) {                                                   // a set that is not full
        for (uint i = 0; i < 4u; ++i) x[((row / WIDE) * K + block * 1024u + i * 256u + c) * WIDE + row % WIDE] = 0.0h;
        return;
    }
"""

# A program costs 3 us if there are many small threadgroups in it, and 25 if a few have to do everything. But a norm needs all of a row. So every threadgroup
# divides by how long the row was one addition earlier, and writes down how long its 1,024 numbers are now; what is wrong with the first number is put right
# where the products are added up (FAIR): they are linear. In real answers a row is at most 2.7 times as long after an addition, and nearly always less than 1.1
# times. Only the first two make it much longer: they are done in two programs (GROW, FIRST), and all is right at once. norm [rows][16]: the squares, and last what was divided by; 0: nothing has to be put right
FAIR = ("float fair(device const float *norm, uint row) { float s = 0.0f; for (uint b = 0; b < SIDE; ++b) s += norm[row * 16u + b]; "
        "const float used = norm[row * 16u + 15u]; return used == 0.0f ? 1.0f : rsqrt(s / float(SIDE * 1024u) + NORM_EPS) / used; }\n")
GROW = """
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, c = sg * 32u + lane, block = threadgroup_position_in_grid.x, row = threadgroup_position_in_grid.y;
    threadgroup float sums[8];
    WAIT(block * 1024u + 1024u > job[1])
    float v[4], s = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) { const uint at = block * 1024u + i * 256u + c; v[i] = h[row * K + at] + mixed(y, row, at); }
    NOTE()
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) { h2[row * K + block * 1024u + i * 256u + c] = v[i]; s += v[i] * v[i]; }
    s = simd_sum(s);
    if (lane == 0u) sums[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u && sg == 0u) { s = 0.0f; for (uint g = 0; g < 8u; ++g) s += sums[g]; norm[row * 16u + block] = s; if (block == 0u) norm[row * 16u + 15u] = 0.0f; }
"""
FIRST = PLACE + """
    float s = 0.0f;
    #pragma unroll
    for (uint b = 0; b < K / 1024u; ++b) s += norm[row * 16u + b];
    s = rsqrt(s / float(K) + EPS);
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) {
        const uint at = block * 1024u + i * 256u + c;
        v[i] = h[row * K + at] * s * w[at];
        KEEP
        v[i] *= signs[at];
    }
""" + SPIN
ENTER = PLACE + """
    threadgroup float squares[8];
    WAIT(block * 1024u + 1024u > job[1])
    float s = 0.0f, z = 0.0f;
    #pragma unroll
    for (uint b = 0; b < K / 1024u; ++b) s += before_[row * 16u + b];
    s = rsqrt(s / float(K) + EPS);
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) { const uint at = block * 1024u + i * 256u + c; v[i] = h[row * K + at] + mixed(y, row, at); }
    NOTE()
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) {
        const uint at = block * 1024u + i * 256u + c;
        h2[row * K + at] = v[i];
        z += v[i] * v[i];
        v[i] *= s * w[at];
        KEEP
        v[i] *= signs[at];
    }
    z = simd_sum(z);
    if (lane == 0u) squares[sg] = z;
""" + SPIN.replace("""    threadgroup_barrier(mem_flags::mem_threadgroup);
""", """    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u && sg == 0u) {
        z = 0.0f;
        for (uint g = 0; g < 8u; ++g) z += squares[g];
        norm[row * 16u + block] = z;
        if (block == 0u) norm[row * 16u + 15u] = s;
    }
""")
FEW = """
    const uint lane = thread_index_in_simdgroup, n = threadgroup_position_in_grid.x;
    float a[ROWS];
    #pragma unroll
    for (uint r = 0; r < ROWS; ++r) a[r] = 0.0f;
    for (uint k = lane; k < K / 4u; k += 32u) {
        const float4 t = float4(reinterpret_cast<device const half4 *>(w)[n * (K / 4u) + k]);
        #pragma unroll
        for (uint r = 0; r < ROWS; ++r) a[r] += dot(t, float4(reinterpret_cast<device const half4 *>(u)[r * (K / 4u) + k]));
    }
    #pragma unroll
    for (uint r = 0; r < ROWS; ++r) { const float s = simd_sum(a[r]); if (lane == 0u) y[r * N + n] = s; }
"""
# a threadgroup has the 128 channels of a head: queries, then keys, then values
MIX = """
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, head = threadgroup_position_in_grid.x, d = sg * 32u + lane, c = head * 128u + d;
    threadgroup float sums[4][ROWS];
    float s[3 + ROWS], z[ROWS], right[ROWS];
    #pragma unroll
    for (uint j = 0; j < 3u; ++j) s[j] = float(before[(count[0] + j) * N + c]);
    #pragma unroll
    for (uint r = 0; r < ROWS; ++r) { right[r] = fair(norm, r); s[3u + r] = total(y, r, c) * right[r]; }
    NOTE()
    #pragma unroll
    for (uint j = 0; j < 3u + ROWS; ++j) after[j * N + c] = half(s[j]);
    #pragma unroll
    for (uint r = 0; r < ROWS; ++r) {
        const float a = dot(reinterpret_cast<device const float4 *>(conv)[c], float4(s[r], s[r + 1u], s[r + 2u], s[r + 3u]));
        z[r] = a / (1.0f + exp(-a));
    }
    if (head >= 2u * HK) {
        const uint hv = head - 2u * HK;
        for (uint r = 0; r < ROWS; ++r) v[(r * HV + hv) * 128u + d] = half(z[r]);
        if (d == 0u) for (uint r = 0; r < ROWS; ++r) {
            const float a = ab[r * 2u * HV + hv] * right[r] + gates[HV + hv];
            g[r * HV + hv] = -gates[hv] * (max(a, 0.0f) + log(1.0f + exp(-fabs(a))));      // owed.py wants the logarithm
            beta[r * HV + hv] = 1.0f / (1.0f + exp(-ab[r * 2u * HV + HV + hv] * right[r]));
        }
        return;
    }
    for (uint r = 0; r < ROWS; ++r) { const float t = simd_sum(z[r] * z[r]); if (lane == 0u) sums[sg][r] = t; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0; r < ROWS; ++r) {
        const float f = rsqrt((sums[0][r] + sums[1][r] + sums[2][r] + sums[3][r]) * 0.0078125f + 7.8125e-9f);
        if (head < HK) q[(r * HK + head) * 128u + d] = half(z[r] * f * 0.0078125f);
        else k[(r * HK + head - HK) * 128u + d] = half(z[r] * f * 0.08838834764831845f);
    }
"""
LEAVE = PLACE + """
    WAIT(block * 1024u + 1024u > job[1])
    threadgroup float sums[4][8];
    float gate[4];
    const float right = fair(norm, row);
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) { const float t = mixed(z, row, block * 1024u + i * 256u + c) * right; gate[i] = t / (1.0f + exp(-t)); }
    NOTE()
    for (uint i = 0; i < 4u; ++i) {
        v[i] = float(y[row * K + block * 1024u + i * 256u + c]);
        const float s = simd_sum(v[i] * v[i]);
        if (lane == 0u) sums[i][sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < 4u; ++i) {
        const uint at = block * 1024u + i * 256u + c, first = sg / 4u * 4u;
        const float s = sums[i][first] + sums[i][first + 1u] + sums[i][first + 2u] + sums[i][first + 3u];
        v[i] *= rsqrt(s * 0.0078125f + EPS) * w[c % 128u] * gate[i] * signs[at];
    }
""" + SPIN
ACT = PLACE + """
    WAIT(block * 1024u + 1024u > job[1])
    float g[4];
    const float right = fair(norm, row);
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) { const uint at = block * 1024u + i * 256u + c; g[i] = total(gate, row, at) * right; v[i] = mixed(up, row, at) * right; }
    NOTE()
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) v[i] *= g[i] / (1.0f + exp(-g[i])) * signs[block * 1024u + i * 256u + c];
""" + SPIN
# a threadgroup has one head of one row: queries with their gates, then keys, then values
HEADS = """
    const uint lane = thread_index_in_simdgroup, sg = 0u, what = threadgroup_position_in_grid.x, row = threadgroup_position_in_grid.y;
    WAIT(sg == 0u && what < H && (what + 1u) * 2u * D > job[1])
    float v[D / 32];
    const float right = fair(norm, row);
    #pragma unroll
    for (uint j = 0; j < D / 32u; ++j) {
        const uint d = j * 32u + lane;
        v[j] = (what < H ? mixed(yq, row, what * 2u * D + d) : what < H + G ? total(yk, row, (what - H) * D + d) : total(yv, row, (what - H - G) * D + d)) * right;
        if (what < H) { const float t = mixed(yq, row, (what * 2u + 1u) * D + d) * right; gate[(row * H + what) * D + d] = half(1.0f / (1.0f + exp(-t))); }
    }
    NOTE()
    const uint place = uint(at[0]) + row;
    if (what >= H + G) {
        device half *to = (device half *)values + ((what - H - G) * ROOM + place) * D;
        for (uint j = 0; j < D / 32u; ++j) to[j * 32u + lane] = half(v[j]);
        COPY(1u, what - H - G)
        return;
    }
    float s = 0.0f;
    #pragma unroll
    for (uint j = 0; j < D / 32u; ++j) s += v[j] * v[j];
    s = rsqrt(simd_sum(s) / float(D) + EPS);
    #pragma unroll
    for (uint j = 0; j < D / 32u; ++j) v[j] *= s * (what < H ? nq[j * 32u + lane] : nk[j * 32u + lane]);
    #pragma unroll
    for (uint j = 0; j < TURNED / 64u; ++j) {                            // channel d is turned together with channel d + TURNED / 2
        const float angle = float(place) * exp2(-float(j * 32u + lane) * STEP), co = cos(angle), si = sin(angle), a = v[j], b = v[j + TURNED / 64u];
        v[j] = a * co - b * si;
        v[j + TURNED / 64u] = a * si + b * co;
    }
    if (what < H) for (uint j = 0; j < D / 32u; ++j) q[(what * ROWS + row) * D + j * 32u + lane] = half(v[j]);
    else {
        device half *to = (device half *)keys + ((what - H) * ROOM + place) * D;
        for (uint j = 0; j < D / 32u; ++j) to[j * 32u + lane] = half(v[j]);
        COPY(0u, what - H)
    }
"""
ANSWER = PLACE + """
    threadgroup float w[1024 / D][64];
    if (sg < 1024u / D) {                                                // how much every piece of the memory has to say
        const uint first = ((block * (1024u / D) + sg) * ROWS + row) * PIECES;
        float best = -1e20f, sum = 0.0f, m[2];
        for (uint i = 0; i < 2u; ++i) { const uint p = i * 32u + lane; m[i] = p < PIECES ? weight[(first + p) * 2u] : -1e20f; best = max(best, m[i]); }
        best = simd_max(best);
        for (uint i = 0; i < 2u; ++i) { const uint p = i * 32u + lane; m[i] = p < PIECES && m[i] > -1e19f ? exp2(m[i] - best) * weight[(first + p) * 2u + 1u] : 0.0f; sum += m[i]; }
        sum = simd_sum(sum);
        for (uint i = 0; i < 2u; ++i) w[sg][i * 32u + lane] = m[i] / sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < 4u; ++i) {
        const uint at = block * 1024u + i * 256u + c, mine = (i * 256u + c) / D;
        device const half *from = part + ((at / D) * ROWS + row) * PIECES * D + at % D;
        float a = 0.0f;
        for (uint p = 0; p < PIECES; ++p) if (w[mine][p] > 0.0f) a += float(from[p * D]) * w[mine][p];
        v[i] = a * float(gate[row * K + at]) * signs[at];
    }
""" + SPIN
GATED = PLACE + """
    for (uint i = 0; i < 4u; ++i) {
        const uint at = block * 1024u + i * 256u + c;
        v[i] = float(y[((at / D) * ROWS + row) * D + at % D]) * float(gate[row * K + at]) * signs[at];
    }
""" + SPIN
LAST = """
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, row = threadgroup_position_in_grid.x;
    threadgroup float sums[K / 512];
    WAIT(true)
    float v[16], s = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 16u; ++i) { const uint c = sg * 512u + i * 32u + lane; v[i] = h[row * K + c] + mixed(y, row, c); s += v[i] * v[i]; }
    NOTE()
    s = simd_sum(s);
    if (lane == 0u) sums[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s = 0.0f;
    for (uint g = 0; g < K / 512u; ++g) s += sums[g];
    s = rsqrt(s / float(K) + EPS);
    #pragma unroll
    for (uint i = 0; i < 16u; ++i) { const uint c = sg * 512u + i * 32u + lane; x[row * K + c] = half(v[i] * s * w[c]); }
"""


class Layer:
    """what the programs need of one layer, as arrays"""
    def __init__(self, layer):
        f32, m = lambda a: a.astype(mx.float32), layer.mlp
        self.linear, self.n1, self.n2, self.eps = layer.is_linear, f32(layer.input_layernorm.weight), f32(layer.post_attention_layernorm.weight), layer.input_layernorm.eps
        self.gate, self.up, self.down = m.gate_proj, m.up_proj, m.down_proj
        if self.linear:
            a = layer.linear_attn
            self.first, self.out, self.HK, self.HV, self.keep = (a.in_proj_qkv, a.in_proj_z), a.out_proj, a.num_k_heads, a.num_v_heads, a
            few = [mx.dequantize(p.weight, p.scales, p.biases, group_size=p.group_size, bits=p.bits) if hasattr(p, "scales") else p.weight for p in (a.in_proj_a, a.in_proj_b)]
            self.few = mx.contiguous(mx.concatenate(few).astype(mx.float16))
            self.conv = mx.contiguous(f32(a.conv1d.weight).reshape(-1, 4))
            self.gates, self.norm, self.out_eps = mx.concatenate([mx.exp(f32(a.A_log)), f32(a.dt_bias)]), f32(a.norm.weight), a.norm.eps
            mx.eval(self.few, self.conv, self.gates, self.norm)
        else:
            a = layer.self_attn
            self.first, self.out, self.H, self.G, self.D = (a.q_proj, a.k_proj, a.v_proj), a.o_proj, a.num_attention_heads, a.num_key_value_heads, a.head_dim
            self.nq, self.nk, self.scale, self.turned, self.base, self.keep = f32(a.q_norm.weight), f32(a.k_norm.weight), a.scale, a.rope.dims, a.rope.base, a
            mx.eval(self.nq, self.nk)
        mx.eval(self.n1, self.n2)

    @staticmethod
    def possible(layer):
        """only what these programs are made for"""
        import mlx.nn as nn
        m = layer.mlp
        three = lambda *q: all(isinstance(p, five.Ternary) and p.block == 1024 and p.signs is not None and p.K % 1024 == 0 for p in q)
        same = lambda *q: all(p.signs is q[0].signs for p in q)
        if not three(m.gate_proj, m.up_proj, m.down_proj) or not same(m.gate_proj, m.up_proj) or m.gate_proj.K > 8192:
            return False
        if layer.is_linear:
            a = layer.linear_attn
            return three(a.in_proj_qkv, a.in_proj_z, a.out_proj) and same(a.in_proj_qkv, a.in_proj_z) and (a.head_k_dim, a.head_v_dim, a.conv_kernel_size) == (128, 128, 4) and a.out_proj.K == a.num_v_heads * 128 and \
                "bias" not in a.in_proj_a and "bias" not in a.in_proj_b and "bias" not in a.conv1d
        a = layer.self_attn
        return three(a.q_proj, a.k_proj, a.v_proj, a.o_proj) and same(a.q_proj, a.k_proj, a.v_proj) and a.head_dim in (128, 256) and type(a.rope) is nn.RoPE and not a.rope.traditional and a.rope.scale == 1.0 and a.rope.dims % 64 == 0


class Step:
    """the layers of a model. run() does what writer.Steps.step does"""
    def __init__(self, body):
        self.layers = [Layer(l) for l in body.layers]
        self.norm, self.eps = body.norm.weight.astype(mx.float32), body.norm.eps
        mx.eval(self.norm)
        self.share = self.turn = None                                    # share.Share: the processor takes part; the number of this step
        self.before = None                                               # what the last step came to, if the processor took part
        self.units, self.danger, self.whose = None, mx.zeros((64,), mx.uint32), 0          # whole.Units: products are added up in whole numbers; where the GPU says that there is not enough room, and in which product
        self.looks, self.middle = (), []                                 # after so many layers somebody wants to see how far it is (guesser.py): [rows][K] for each

    @staticmethod
    def possible(body):
        return five.READY and recall.prepare() and all(Layer.possible(l) for l in body.layers)

    def products(self):
        """for share.Share: the matrices whose last outputs can be the processor's, four a layer"""
        p = []
        for l in self.layers:
            all_ = sum(m.N for m in l.first)
            p += [(l.first[1], 0, "z", all_) if l.linear else (l.first[0], 0, "q", all_), (l.out, 1, "out", l.out.N), (l.up, 2, "up", 2 * l.up.N), (l.down, 3, "down", l.down.N)]
        return p

    def matrices(self):
        """for whole.Units: all of them, always in the same order"""
        return [q for l in self.layers for q in (*l.first, l.out, l.gate, l.up, l.down)]

    def trouble(self):
        """was there not enough room for a sum? Then what this step says is wrong; from now on there is more"""
        d = memoryview(self.danger)
        if not self.units or not d[0]:
            return False
        l, stage = self.layers[(d[0] - 1) // 4], (d[0] - 1) % 4
        for q in (l.first, (l.out,), (l.gate, l.up), (l.down,))[stage]:
            self.units.widen(q)
        self.danger = mx.zeros((64,), mx.uint32)
        mx.eval(self.danger)
        return True

    # ------------------------------------------------------------------ programs
    def program(self, name, source, inputs, outputs, grid, group, ys=None, sums=(), mixed=None, wait=None, tell=None, **sizes):
        """inputs: {name: array}, outputs: {name: (shape, type)}. ys: {name: (array, pieces or whole.Sums)}: the products it needs. sums: (name, outputs of the
        product, pieces or whole.Sums) for every function that adds up a product. mixed: (outputs, pieces or whole.Sums) of the product whose last outputs can be
        the processor's; wait: this product's number, tell: the number of the one whose input this program makes"""
        job, next_ = (self.shared[i] if self.shared and i is not None else None for i in (wait, tell))
        add = lambda n, N, P: whole.reading(n, P.N, P.copies) if isinstance(P, whole.Sums) else SUM.format(name=n, N=f"{N}u", P=f"{P}u")
        head, inputs = "".join(add(*s) for s in sums), dict(inputs)
        if "norm" in inputs and not name.startswith("first"):
            head = FAIR.replace("SIDE", f"{self.norm.size // 1024}u").replace("NORM_EPS", f"{self.eps_now:.9g}f") + head
        for y, (a, P) in (ys or {}).items():
            inputs[y] = a
            if isinstance(P, whole.Sums):
                inputs.update({y + "_one": P.one, "danger": self.danger, "whose": five.limits(self.whose)})
                head = f"#define {y}_from {P.first}u\n" + head
                name += f"_{P.first}"
        if "danger" in inputs:
            head, source = whole.NOTE + head, whole.BEGIN + source
        else:
            head = whole.NOTHING + head
        if mixed:
            name += "_{}_{}".format(*mixed)
            head += add("ours" if job is not None else "mixed", *mixed) + (MIXED.format(N=mixed[0]) if job is not None else "")
        if job is not None or next_ is not None:
            if tell == 0 and self.before is not None:                    # the first product of a step: nothing else says that the step before has to be over, and both would use the same places
                inputs.update(before=self.before)
                name += "_next"
            inputs.update(turn=self.turn, post=self.share.post, box=self.share.box, **(dict(job=job) if job is not None else {}), **(dict(next=next_) if next_ is not None else {}))
            name += "_waits" * (job is not None) + "_tells" * (next_ is not None)
            head = f"#define PATIENCE {self.share.patience}u\n" + head
        head = (share.WAIT if job is not None else share.NO_WAIT) + (share.TELL if next_ is not None else share.NO_TELL) + head
        out = five.kernel(name + "".join(f"_{N}_{P}" for _, N, P in sums), source, list(inputs), list(outputs), before=head, first=share.HEAD if job is not None or next_ is not None else "", **sizes)(
            inputs=list(inputs.values()), grid=grid, threadgroup=group, output_shapes=[s for s, _ in outputs.values()], output_dtypes=[t for _, t in outputs.values()])
        return out[0] if len(out) == 1 else out

    def times(self, x, q, i=None):
        """the pieces of a product, and how many they are, or whole.Sums. i: the number of the product: some outputs are the processor's"""
        left = self.left[i] if self.shared and i is not None else None
        if left == 0:
            return x, 1
        y, P = five.parts(x, q.weight, q.scales, q.K, q.N, *self.way, do=left)
        # the next program looks at one row at a time, and would fetch the pieces, in which the rows lie next to each other, once for each of them
        return (five.gather(y, self.wide, P, q.N, left and left * 32), 1) if P > FEW_PIECES else (y, P)

    def together(self, x, matrices, i=None):
        """the same for some products with the same input. i: the number of the last one"""
        if not self.whole:
            return [self.times(x, q, i if q is matrices[-1] else None) for q in matrices]
        left, N, first = self.left[i] if self.shared and i is not None else None, sum(q.N for q in matrices), 0
        y, out = whole.parts(x, matrices, self.units.units(matrices), *self.whole, do=None if left is None else left + (N - matrices[-1].N) // 32), []
        for q in matrices:
            out.append((y, whole.Sums(whole.copies(q.K), self.units.ready[id(q)][1], N, first)))
            first += q.N
        return out

    def enter(self, h, more, w, eps, signs, tell, keep=False):
        """h [rows][K], more: (pieces, how many, number) of a product to add, or None. Afterwards self.norm_ is for the programs that add up the next products"""
        R, K = h.shape
        sets, B = -(-R // self.wide), K // 1024
        grown = dict(h2=((R, K), mx.float32), norm=((R, 16), mx.float32))
        out = dict(x=((sets, K, self.wide), mx.float16), **(dict(u=((R, K), mx.float16)) if keep else {}))
        kept, self.eps_now = lambda s: s.replace("KEEP", "u[row * K + at] = half(v[i]);" if keep else ""), eps
        self.entered += 1
        if self.entered > EXACT:
            h, self.norm_, *x = self.program("enter" + "_u" * keep, kept(ENTER), dict(h=h, before_=self.norm_, w=w, signs=signs), {**grown, **out}, (B * 256, sets * self.wide, 1), (256, 1, 1),
                                             dict(y=more[:2]), mixed=(K, more[1]), wait=more[2], tell=tell, K=K, ROWS=R, WIDE=self.wide, EPS=f"{eps:.9g}f")
            return (h, *x)
        h, self.norm_ = self.program("grow", GROW if more else GROW.replace(" + mixed(y, row, at)", ""), dict(h=h), grown, (B * 256, R, 1), (256, 1, 1),
                                     dict(y=more[:2]) if more else None, mixed=(K, more[1]) if more else None, wait=more[2] if more else None, K=K, WIDE=self.wide)
        x = self.program("first" + "_u" * keep, kept(FIRST), dict(h=h, norm=self.norm_, w=w, signs=signs), out, (B * 256, sets * self.wide, 1), (256, 1, 1), tell=tell, K=K, ROWS=R, WIDE=self.wide, EPS=f"{eps:.9g}f")
        return (h, *x) if keep else (h, x)

    def spun(self, name, source, inputs, K, signs, tell, ys=None, sums=(), mixed=None, wait=None, **sizes):
        sets = -(-self.rows // self.wide)
        return self.program(name, source, dict(inputs, signs=signs), dict(x=((sets, K, self.wide), mx.float16)), (K // 1024 * 256, sets * self.wide, 1), (256, 1, 1), ys, sums, mixed, wait, tell,
                            K=K, ROWS=self.rows, WIDE=self.wide, **sizes)

    def linear(self, l, i, x, u, before, memory, at, count):
        R, C, HK, HV = self.rows, (2 * l.HK + l.HV) * 128, l.HK, l.HV
        (y, P), (z, Pz) = self.together(x, l.first, i)
        ab = self.program("few", FEW, dict(u=u, w=l.few), dict(y=((R, 2 * HV), mx.float32)), (2 * HV * 32, 1, 1), (32, 1, 1), K=u.shape[1], N=2 * HV, ROWS=R)
        half, full = mx.float16, mx.float32
        after, q, k, v, g, beta = self.program("mix", MIX, dict(before=before.astype(half), count=count.reshape(1).astype(mx.uint32), conv=l.conv, ab=ab, gates=l.gates, norm=self.norm_),
                                               dict(after=((1, 3 + R, C), half), q=((R, HK, 128), half), k=((R, HK, 128), half), v=((R, HV, 128), half), g=((R, HV), full), beta=((R, HV), full)),
                                               ((2 * HK + HV) * 128, 1, 1), (128, 1, 1), dict(y=(y, P)), [("total", C, P)], N=C, HK=HK, HV=HV, ROWS=R, WIDE=self.wide)
        y, memory = owed.answer(q, k, v, g, beta, memory, at)
        x = self.spun("leave", LEAVE, dict(y=y, w=l.norm, norm=self.norm_), HV * 128, l.out.signs, i + 1, dict(z=(z, Pz)), mixed=(HV * 128, Pz), wait=i, EPS=f"{l.out_eps:.9g}f")
        return x, (after, memory)

    def full(self, l, i, x, keys, at, known, eight=None):
        R, H, G, D = self.rows, l.H, l.G, l.D
        n = recall.way(R, known) if recall.possible(H, G, D) else 0      # numbers that change from talk to talk are not part of the programs, or they would be compiled again
        (yk, P), (yv, Pv), (yq, Pq) = self.together(x, (*l.first[1:], l.first[0]), i)
        copy, more = ("\n#define COPY(what, head)\n", {}) if not eight else ("\n" + recall.PLACE + recall.KEEP + "#define COPY(what, head) KEEP8(what, head, place, v)\n", dict(eight=eight[0], sizes=eight[1]))      # its keys and values with 8 bits, too
        q, gate = self.program("heads" + "_eight" * bool(eight), copy + HEADS, dict(more, nq=l.nq, nk=l.nk, at=at.reshape(1).astype(mx.int32), keys=keys[0], values=keys[1], size=five.limits(keys[0].shape[2], n), norm=self.norm_), dict(q=((1, H, R, D), mx.float16), gate=((R, H * D), mx.float16)),
                               ((H + 2 * G) * 32, R, 1), (32, 1, 1), dict(yq=(yq, Pq), yk=(yk, P), yv=(yv, Pv)), [("total", G * D, P)], (2 * H * D, Pq), i, H=H, G=G, SHARED=G, D=D, ROWS=R, ROOM="size[0]", TURNED=l.turned, WIDE=self.wide,
                               STEP=f"{2 * math.log2(l.base) / l.turned:.9g}f", EPS=f"{l.keep.q_norm.eps:.9g}f")
        if n:
            part, weight = recall.pieces(q, *keys, at, l.scale, n, eight)
            return self.spun("answer", ANSWER, dict(part=part, weight=weight, gate=gate, size=five.limits(keys[0].shape[2], n)), H * D, l.out.signs, i + 1, D=D, PIECES="size[1]")
        y = mx.fast.scaled_dot_product_attention(q, *keys, scale=l.scale, mask=self.mask)
        return self.spun("gated", GATED, dict(y=y, gate=gate), H * D, l.out.signs, i + 1, D=D)

    def run(self, h, state, keys, known, eights=None):
        """h [rows][K]: the words as the model sees them -> what it makes of each [1][rows][K], normalized, and for every layer with a memory what waits. keys: keys and values of every other layer;
        eights: their copies with 8 bits, or None (recall.eighth)"""
        self.rows, more, i, j, waits, self.middle = len(h), None, 0, 0, [], []
        self.whole = whole.way(self.rows) if self.units and self.units.ready else None
        self.way = self.whole or five.way(self.rows)
        self.wide = self.way[1]
        self.mask = recall.sees(state.at, self.rows, keys[0][0].shape[2]) if keys else None
        self.shared, self.left = None, None
        if self.share and any(self.share.blocks(self.rows)):
            jobs = [self.share.job(n, self.rows) for n in range(4 * len(self.layers))]
            self.left = [m if m < self.share.products[n][0].N // 32 else None for n, (_, m) in enumerate(jobs)]
            self.shared = [a if m is not None else None for (a, _), m in zip(jobs, self.left)]
            self.turn = self.share.turn(self.rows)
        h, self.norm_, self.entered = h.astype(mx.float32), None, 0
        for n, l in enumerate(self.layers):
            n *= 4                                                       # the number of its first product
            self.whose = n                                               # what the programs from here on read, until the next one: the last product of the layer before
            h, x, *u = self.enter(h, more, l.n1, l.eps, l.first[0].signs, n, l.linear)
            if n // 4 in self.looks:
                self.middle.append(h)
            self.whose = n + 1
            if l.linear:
                x, new = self.linear(l, n, x, u[0], *state.linear[i], state.at, state.count)
                waits.append(new)
                i += 1
            else:
                x = self.full(l, n, x, keys[j], state.at, known, eights and eights[j])
                j += 1
            self.whose = n + 2
            h, x = self.enter(h, (*self.together(x, (l.out,), n + 1)[0], n + 1), l.n2, l.eps, l.gate.signs, n + 2)
            self.whose = n + 3
            (gate, P), (up, Pu) = self.together(x, (l.gate, l.up), n + 2)
            x = self.spun("act", ACT, dict(norm=self.norm_), l.gate.N, l.down.signs, n + 3, dict(gate=(gate, P), up=(up, Pu)), [("total", l.gate.N, P)], (l.up.N, Pu), n + 2)
            more = (*self.together(x, (l.down,), n + 3)[0], n + 3)
        K, self.whose = h.shape[1], 4 * len(self.layers)
        x = self.program("last", LAST, dict(h=h, w=self.norm), dict(x=((1, self.rows, K), mx.float16)), (self.rows * K // 512 * 32, 1, 1), (K // 512 * 32, 1, 1), dict(y=more[:2]), mixed=(K, more[1]), wait=more[2],
                         K=K, WIDE=self.wide, EPS=f"{self.eps:.9g}f")
        self.before = x if self.shared else None
        return x, waits
