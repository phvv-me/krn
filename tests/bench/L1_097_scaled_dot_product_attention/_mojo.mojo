"""KernelBench level 1, problem 97 in Mojo: scaled dot-product attention softmax(q k^T / sqrt(E)) v, in three kernels. One thread per
score takes a dot product over the embedding, scaled by 1 / sqrt(E). A row softmax normalizes each row in place with block.max and
block.sum, the two-pass form of L1_023. One thread per output element takes the dot product of its probabilities with the values, a
straightforward product rather than a tiled matrix unit (Vaswani et al., "Attention Is All You Need", 2017). Float32 throughout."""

from max.gpu import block_idx, global_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.primitives import block
from std.math import ceildiv, exp, sqrt
from std.sys import size_of

comptime BLOCK = 256
comptime FLOOR = Float32(-3.0e38)  # below every score, so the first score of the row always replaces it


def attention_scores(
    seq: Int64, emb: Int64, outputs: Int64, scale: Float32, q: Pointer[Float32, MutAnyOrigin], k: Pointer[Float32, MutAnyOrigin], s: Pointer[Float32, MutAnyOrigin]
):
    var t = Int(global_idx.x)
    if t < Int(outputs):
        var n = Int(seq)
        var d = Int(emb)
        var head = t // (n * n)
        var rest = t % (n * n)
        var qi = (head * n + rest // n) * d
        var kj = (head * n + rest % n) * d
        var acc = Float32(0)
        for e in range(d):
            acc += q[unsafe_offset=qi + e] * k[unsafe_offset=kj + e]
        s[unsafe_offset=t] = acc * scale


def softmax_rows(cols: Int64, s: Pointer[Float32, MutAnyOrigin]):
    var n = Int(cols)
    var base = Int(block_idx.x) * n
    var m = FLOOR
    for j in range(Int(thread_idx.x), n, BLOCK):
        m = max(m, s[unsafe_offset=base + j])
    var row_max = block.max[block_size=BLOCK, broadcast=True](m)
    var acc = Float32(0)
    for j in range(Int(thread_idx.x), n, BLOCK):
        acc += exp(s[unsafe_offset=base + j] - row_max)
    var row_sum = block.sum[block_size=BLOCK, broadcast=True](acc)
    for j in range(Int(thread_idx.x), n, BLOCK):
        s[unsafe_offset=base + j] = exp(s[unsafe_offset=base + j] - row_max) / row_sum


def attention_context(
    seq: Int64, emb: Int64, outputs: Int64, p: Pointer[Float32, MutAnyOrigin], v: Pointer[Float32, MutAnyOrigin], o: Pointer[Float32, MutAnyOrigin]
):
    var t = Int(global_idx.x)
    if t < Int(outputs):
        var n = Int(seq)
        var d = Int(emb)
        var head = t // (n * d)
        var rest = t % (n * d)
        var i = rest // d
        var e = rest % d
        var acc = Float32(0)
        for j in range(n):
            acc += p[unsafe_offset=(head * n + i) * n + j] * v[unsafe_offset=(head * n + j) * d + e]
        o[unsafe_offset=t] = acc


def load[dtype: DType](path: String, count: Int) raises -> List[Scalar[dtype]]:
    var values = List[Scalar[dtype]](length=count, fill=Scalar[dtype](0))
    comptime CHUNK = 1 << 26  # elements per read: macOS refuses a single read of 2 GiB or more
    with open(path, "r") as file:
        var start = 0
        while start < count:
            var stop = min(start + CHUNK, count)
            _ = file.read(Span(values)[start:stop])
            start = stop
    return values^


def store[dtype: DType](path: String, values: List[Scalar[dtype]]) raises:
    var bytes = Span[UInt8](unsafe_ptr=values.unsafe_ptr().unsafe_bitcast[UInt8](), length=len(values) * size_of[dtype]())
    comptime CHUNK = 1 << 30  # bytes per write: macOS refuses a single write of 2 GiB or more
    with open(path, "w") as file:
        var start = 0
        while start < len(bytes):
            var stop = min(start + CHUNK, len(bytes))
            file.write_bytes(bytes[start:stop])
            start = stop


struct Job:
    var ctx: DeviceContext
    var heads: Int
    var seq: Int
    var emb: Int
    var y: List[Float32]
    var dev_q: DeviceBuffer[DType.float32]
    var dev_k: DeviceBuffer[DType.float32]
    var dev_v: DeviceBuffer[DType.float32]
    var dev_s: DeviceBuffer[DType.float32]
    var dev_y: DeviceBuffer[DType.float32]

    def __init__(out self, work: String, constants: Dict[String, String]) raises:
        self.ctx = DeviceContext()
        self.heads = Int(String(constants["batch"])) * Int(String(constants["heads"]))
        self.seq = Int(String(constants["seq"]))
        self.emb = Int(String(constants["emb"]))
        var qkv = self.heads * self.seq * self.emb
        self.dev_q = self.ctx.enqueue_create_buffer[DType.float32](qkv)
        self.dev_k = self.ctx.enqueue_create_buffer[DType.float32](qkv)
        self.dev_v = self.ctx.enqueue_create_buffer[DType.float32](qkv)
        self.dev_s = self.ctx.enqueue_create_buffer[DType.float32](self.heads * self.seq * self.seq)
        self.dev_y = self.ctx.enqueue_create_buffer[DType.float32](qkv)
        self.y = List[Float32](length=qkv, fill=Float32(0))
        var q = load[DType.float32](work + "/in/q.bin", qkv)
        self.ctx.enqueue_copy(dst_buf=self.dev_q, src_ptr=q.unsafe_ptr())
        var k = load[DType.float32](work + "/in/k.bin", qkv)
        self.ctx.enqueue_copy(dst_buf=self.dev_k, src_ptr=k.unsafe_ptr())
        var v = load[DType.float32](work + "/in/v.bin", qkv)
        self.ctx.enqueue_copy(dst_buf=self.dev_v, src_ptr=v.unsafe_ptr())
        self.ctx.synchronize()
        _ = q^
        _ = k^
        _ = v^

    def launch(mut self) raises:
        var scores = self.heads * self.seq * self.seq
        var values = self.heads * self.seq * self.emb
        var scale = Float32(1) / sqrt(Float32(self.emb))
        self.ctx.enqueue_function[attention_scores](
            Int64(self.seq), Int64(self.emb), Int64(scores), scale, self.dev_q, self.dev_k, self.dev_s,
            grid_dim=ceildiv(scores, BLOCK), block_dim=BLOCK,
        )
        self.ctx.enqueue_function[softmax_rows](
            Int64(self.seq), self.dev_s, grid_dim=self.heads * self.seq, block_dim=BLOCK
        )
        self.ctx.enqueue_function[attention_context](
            Int64(self.seq), Int64(self.emb), Int64(values), self.dev_s, self.dev_v, self.dev_y,
            grid_dim=ceildiv(values, BLOCK), block_dim=BLOCK,
        )

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.bin", self.y)
