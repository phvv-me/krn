"""Correctness folder N3 (reduction repeatability) in Mojo: the float32 sum of each row, one block of THREADS lanes per row, each lane summing its
columns in a fixed order with a stride of the block, and the library's block.sum merging the lane partials in a fixed tree of warp shuffles and one
shared-memory pass, so every launch adds the terms in the same order and repeats the same bits. The row sums are float32 accumulations within the
folder's bound."""

from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.primitives import block
from std.sys import size_of

comptime THREADS = 32


def row_sums(cols: Int64, x: Pointer[Float32, MutAnyOrigin], y: Pointer[Float32, MutAnyOrigin]):
    var row = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    var n = Int(cols)
    var partial = Float32(0)
    for c in range(lane, n, THREADS):
        partial += x[unsafe_offset=row * n + c]
    var total = block.sum[block_size=THREADS, broadcast=True](partial)
    if lane == 0:
        y[unsafe_offset=row] = total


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
    var rows: Int
    var cols: Int
    var y: List[Float32]
    var dev_x: DeviceBuffer[DType.float32]
    var dev_y: DeviceBuffer[DType.float32]

    def __init__(out self, work: String, constants: Dict[String, String]) raises:
        self.ctx = DeviceContext()
        self.rows = Int(String(constants["rows"]))
        self.cols = Int(String(constants["cols"]))
        self.dev_x = self.ctx.enqueue_create_buffer[DType.float32](self.rows * self.cols)
        self.dev_y = self.ctx.enqueue_create_buffer[DType.float32](self.rows)
        self.y = List[Float32](length=self.rows, fill=Float32(0))
        var x = load[DType.float32](work + "/in/x.bin", self.rows * self.cols)
        self.ctx.enqueue_copy(dst_buf=self.dev_x, src_ptr=x.unsafe_ptr())
        self.ctx.synchronize()
        _ = x^

    def launch(mut self) raises:
        self.ctx.enqueue_function[row_sums](
            Int64(self.cols), self.dev_x, self.dev_y, grid_dim=self.rows, block_dim=THREADS
        )

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.bin", self.y)
