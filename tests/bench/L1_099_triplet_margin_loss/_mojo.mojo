"""KernelBench level 1, problem 99 in Mojo: the triplet margin loss with margin 1, the mean over rows of max(0, d(a, p) - d(a, n) + 1), where d is
the Euclidean norm of (a - x + 1e-6) as torch's pairwise distance computes it. One block of 256 threads per row sums the two squared
distances with block.sum and writes the row's loss, and a second kernel, one block, averages the rows in a fixed order. Float32
throughout."""

from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.primitives import block
from std.math import sqrt
from std.sys import size_of

comptime BLOCK = 256
comptime MARGIN = Float32(1.0)
comptime EPS = Float32(0.000001)


def triplet_rows(
    dim: Int64,
    anchor: Pointer[Float32, MutAnyOrigin],
    positive: Pointer[Float32, MutAnyOrigin],
    negative: Pointer[Float32, MutAnyOrigin],
    rows: Pointer[Float32, MutAnyOrigin],
):
    var b = Int(block_idx.x)
    var n = Int(dim)
    var base = b * n
    var pos_sq = Float32(0)
    var neg_sq = Float32(0)
    for j in range(Int(thread_idx.x), n, BLOCK):
        var a = anchor[unsafe_offset=base + j]
        var dp = a - positive[unsafe_offset=base + j] + EPS
        var dn = a - negative[unsafe_offset=base + j] + EPS
        pos_sq += dp * dp
        neg_sq += dn * dn
    var d_pos = sqrt(block.sum[block_size=BLOCK, broadcast=True](pos_sq))
    var d_neg = sqrt(block.sum[block_size=BLOCK, broadcast=True](neg_sq))
    if thread_idx.x == 0:
        rows[unsafe_offset=b] = max(d_pos - d_neg + MARGIN, Float32(0))


def mean_of_rows(batch: Int64, rows: Pointer[Float32, MutAnyOrigin], y: Pointer[Float32, MutAnyOrigin]):
    var s = Float32(0)
    for i in range(Int(thread_idx.x), Int(batch), BLOCK):
        s += rows[unsafe_offset=i]
    var total = block.sum[block_size=BLOCK, broadcast=False](s)
    if thread_idx.x == 0:
        y[unsafe_offset=0] = total / Float32(Int(batch))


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
    var batch: Int
    var dim: Int
    var y: List[Float32]
    var dev_a: DeviceBuffer[DType.float32]
    var dev_p: DeviceBuffer[DType.float32]
    var dev_n: DeviceBuffer[DType.float32]
    var dev_rows: DeviceBuffer[DType.float32]
    var dev_y: DeviceBuffer[DType.float32]

    def __init__(out self, work: String, constants: Dict[String, String]) raises:
        self.ctx = DeviceContext()
        self.batch = Int(String(constants["batch"]))
        self.dim = Int(String(constants["dim"]))
        var n = self.batch * self.dim
        self.dev_a = self.ctx.enqueue_create_buffer[DType.float32](n)
        self.dev_p = self.ctx.enqueue_create_buffer[DType.float32](n)
        self.dev_n = self.ctx.enqueue_create_buffer[DType.float32](n)
        self.dev_rows = self.ctx.enqueue_create_buffer[DType.float32](self.batch)
        self.dev_y = self.ctx.enqueue_create_buffer[DType.float32](1)
        self.y = List[Float32](length=1, fill=Float32(0))
        var a = load[DType.float32](work + "/in/anchor.bin", n)
        self.ctx.enqueue_copy(dst_buf=self.dev_a, src_ptr=a.unsafe_ptr())
        var p = load[DType.float32](work + "/in/positive.bin", n)
        self.ctx.enqueue_copy(dst_buf=self.dev_p, src_ptr=p.unsafe_ptr())
        var neg = load[DType.float32](work + "/in/negative.bin", n)
        self.ctx.enqueue_copy(dst_buf=self.dev_n, src_ptr=neg.unsafe_ptr())
        self.ctx.synchronize()
        _ = a^
        _ = p^
        _ = neg^

    def launch(mut self) raises:
        self.ctx.enqueue_function[triplet_rows](
            Int64(self.dim), self.dev_a, self.dev_p, self.dev_n, self.dev_rows, grid_dim=self.batch, block_dim=BLOCK
        )
        self.ctx.enqueue_function[mean_of_rows](
            Int64(self.batch), self.dev_rows, self.dev_y, grid_dim=1, block_dim=BLOCK
        )

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.bin", self.y)
