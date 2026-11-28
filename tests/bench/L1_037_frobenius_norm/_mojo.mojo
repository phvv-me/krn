"""KernelBench level 1, problem 37 in Mojo: the Frobenius norm normalization of the whole tensor, in a fixed order. A first kernel of
256 blocks of 256 threads reduces each block's strided sum of squares with the library's block.sum and writes one partial. A second
kernel has every block sum the 256 partials the same way, so each forms the same norm, and divides its elements by it. No atomics,
so the order is fixed. Float32 throughout."""

from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.primitives import block
from std.math import sqrt
from std.sys import size_of

comptime BLOCK = 256
comptime PARTS = 256  # blocks per kernel, and partials joined by one block: one per thread


def sum_squares_partials(n: Int64, x: Pointer[Float32, MutAnyOrigin], partials: Pointer[Float32, MutAnyOrigin]):
    var count = Int(n)
    var s = Float32(0)
    for i in range(Int(block_idx.x) * BLOCK + Int(thread_idx.x), count, PARTS * BLOCK):
        var v = x[unsafe_offset=i]
        s += v * v
    var total = block.sum[block_size=BLOCK, broadcast=False](s)
    if thread_idx.x == 0:
        partials[unsafe_offset=Int(block_idx.x)] = total


def divide_by_norm(n: Int64, x: Pointer[Float32, MutAnyOrigin], partials: Pointer[Float32, MutAnyOrigin], y: Pointer[Float32, MutAnyOrigin]):
    var count = Int(n)
    var root = sqrt(block.sum[block_size=BLOCK, broadcast=True](partials[unsafe_offset=Int(thread_idx.x)]))
    for i in range(Int(block_idx.x) * BLOCK + Int(thread_idx.x), count, PARTS * BLOCK):
        y[unsafe_offset=i] = x[unsafe_offset=i] / root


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
    var n: Int
    var y: List[Float32]
    var dev_x: DeviceBuffer[DType.float32]
    var dev_y: DeviceBuffer[DType.float32]
    var dev_partials: DeviceBuffer[DType.float32]

    def __init__(out self, work: String, constants: Dict[String, String]) raises:
        self.ctx = DeviceContext()
        self.n = (
            Int(String(constants["batch"])) * Int(String(constants["features"])) * Int(String(constants["dim1"])) * Int(String(constants["dim2"]))
        )
        self.dev_x = self.ctx.enqueue_create_buffer[DType.float32](self.n)
        self.dev_y = self.ctx.enqueue_create_buffer[DType.float32](self.n)
        self.dev_partials = self.ctx.enqueue_create_buffer[DType.float32](PARTS)
        self.y = List[Float32](length=self.n, fill=Float32(0))
        var x = load[DType.float32](work + "/in/x.bin", self.n)
        self.ctx.enqueue_copy(dst_buf=self.dev_x, src_ptr=x.unsafe_ptr())
        self.ctx.synchronize()
        _ = x^

    def launch(mut self) raises:
        var count = Int64(self.n)
        self.ctx.enqueue_function[sum_squares_partials](
            count, self.dev_x, self.dev_partials, grid_dim=PARTS, block_dim=BLOCK
        )
        self.ctx.enqueue_function[divide_by_norm](
            count, self.dev_x, self.dev_partials, self.dev_y, grid_dim=PARTS, block_dim=BLOCK
        )

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.bin", self.y)
