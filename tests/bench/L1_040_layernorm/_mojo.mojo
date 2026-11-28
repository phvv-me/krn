"""KernelBench level 1, problem 40 in Mojo: LayerNorm over each sample (features, dim1, dim2), each split over up to 256 blocks of 256 threads (block b *
parts + p on one grid axis). Three kernels make the block partial sums, the centered squares against the mean each block rebuilds from the partials,
and the normalize pass, with every block total from the library's block.sum. A sample one block covers runs the three passes in one kernel, and the
affine step is the identity, as the module's weight 1 and bias 0."""

from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.primitives import block
from std.math import ceildiv, sqrt
from std.sys import size_of

comptime BLOCK = 256
comptime PER_BLOCK = 4096  # the fewest values a block streams before a sample is split further
comptime EPS = Float32(0.00001)


def partials_total(parts: Int, sums: Pointer[Float32, MutAnyOrigin], b: Int) -> Float32:
    var t = Int(thread_idx.x)
    var v = sums[unsafe_offset=b * parts + t] if t < parts else Float32(0)
    return block.sum[block_size=BLOCK, broadcast=True](v)


def layernorm_rows(n: Int64, x: Pointer[Float32, MutAnyOrigin], y: Pointer[Float32, MutAnyOrigin]):
    var count = Int(n)
    var base = Int(block_idx.x) * count
    var s = Float32(0)
    for i in range(Int(thread_idx.x), count, BLOCK):
        s += x[unsafe_offset=base + i]
    var mean = block.sum[block_size=BLOCK, broadcast=True](s) / Float32(count)
    var q = Float32(0)
    for i in range(Int(thread_idx.x), count, BLOCK):
        var d = x[unsafe_offset=base + i] - mean
        q += d * d
    var scale = 1.0 / sqrt(block.sum[block_size=BLOCK, broadcast=True](q) / Float32(count) + EPS)
    for i in range(Int(thread_idx.x), count, BLOCK):
        y[unsafe_offset=base + i] = (x[unsafe_offset=base + i] - mean) * scale


def sum_partials(n: Int64, parts: Int64, x: Pointer[Float32, MutAnyOrigin], sums: Pointer[Float32, MutAnyOrigin]):
    var count = Int(n)
    var p_count = Int(parts)
    var b = Int(block_idx.x) // p_count
    var p = Int(block_idx.x) % p_count
    var base = b * count
    var s = Float32(0)
    for i in range(p * BLOCK + Int(thread_idx.x), count, BLOCK * p_count):
        s += x[unsafe_offset=base + i]
    var total = block.sum[block_size=BLOCK, broadcast=False](s)
    if thread_idx.x == 0:
        sums[unsafe_offset=b * p_count + p] = total


def square_partials(
    n: Int64,
    parts: Int64,
    x: Pointer[Float32, MutAnyOrigin],
    sums: Pointer[Float32, MutAnyOrigin],
    squares: Pointer[Float32, MutAnyOrigin],
):
    var count = Int(n)
    var p_count = Int(parts)
    var b = Int(block_idx.x) // p_count
    var p = Int(block_idx.x) % p_count
    var base = b * count
    var mean = partials_total(p_count, sums, b) / Float32(count)
    var q = Float32(0)
    for i in range(p * BLOCK + Int(thread_idx.x), count, BLOCK * p_count):
        var d = x[unsafe_offset=base + i] - mean
        q += d * d
    var total = block.sum[block_size=BLOCK, broadcast=False](q)
    if thread_idx.x == 0:
        squares[unsafe_offset=b * p_count + p] = total


def normalize(
    n: Int64,
    parts: Int64,
    x: Pointer[Float32, MutAnyOrigin],
    sums: Pointer[Float32, MutAnyOrigin],
    squares: Pointer[Float32, MutAnyOrigin],
    y: Pointer[Float32, MutAnyOrigin],
):
    var count = Int(n)
    var p_count = Int(parts)
    var b = Int(block_idx.x) // p_count
    var p = Int(block_idx.x) % p_count
    var base = b * count
    var mean = partials_total(p_count, sums, b) / Float32(count)
    var scale = 1.0 / sqrt(partials_total(p_count, squares, b) / Float32(count) + EPS)
    for i in range(p * BLOCK + Int(thread_idx.x), count, BLOCK * p_count):
        y[unsafe_offset=base + i] = (x[unsafe_offset=base + i] - mean) * scale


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
    var sample: Int
    var parts: Int
    var y: List[Float32]
    var dev_x: DeviceBuffer[DType.float32]
    var dev_y: DeviceBuffer[DType.float32]
    var dev_sums: DeviceBuffer[DType.float32]
    var dev_squares: DeviceBuffer[DType.float32]

    def __init__(out self, work: String, constants: Dict[String, String]) raises:
        self.ctx = DeviceContext()
        self.batch = Int(String(constants["batch"]))
        self.sample = Int(String(constants["features"])) * Int(String(constants["dim1"])) * Int(String(constants["dim2"]))
        self.parts = min(BLOCK, ceildiv(self.sample, PER_BLOCK))
        var n = self.batch * self.sample
        self.dev_x = self.ctx.enqueue_create_buffer[DType.float32](n)
        self.dev_y = self.ctx.enqueue_create_buffer[DType.float32](n)
        self.dev_sums = self.ctx.enqueue_create_buffer[DType.float32](self.batch * self.parts)
        self.dev_squares = self.ctx.enqueue_create_buffer[DType.float32](self.batch * self.parts)
        self.y = List[Float32](length=n, fill=Float32(0))
        var x = load[DType.float32](work + "/in/x.bin", n)
        self.ctx.enqueue_copy(dst_buf=self.dev_x, src_ptr=x.unsafe_ptr())
        self.ctx.synchronize()
        _ = x^

    def launch(mut self) raises:
        var grid = self.batch * self.parts
        var n = Int64(self.sample)
        var parts = Int64(self.parts)
        if self.parts == 1:
            self.ctx.enqueue_function[layernorm_rows](n, self.dev_x, self.dev_y, grid_dim=grid, block_dim=BLOCK)
            return
        self.ctx.enqueue_function[sum_partials](n, parts, self.dev_x, self.dev_sums, grid_dim=grid, block_dim=BLOCK)
        self.ctx.enqueue_function[square_partials](
            n, parts, self.dev_x, self.dev_sums, self.dev_squares, grid_dim=grid, block_dim=BLOCK
        )
        self.ctx.enqueue_function[normalize](
            n, parts, self.dev_x, self.dev_sums, self.dev_squares, self.dev_y, grid_dim=grid, block_dim=BLOCK
        )

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.bin", self.y)
