"""GPU MODE problem 7 in Mojo: the transpose of an m by n matrix through a 16 by 16 tile in shared memory. Each block loads its tile with
rows of x contiguous along the threads, synchronizes, and stores the transposed tile with rows of the output contiguous along the threads,
so both the reads and the writes coalesce. A copy has no rounding, so the result is exact. Float32 throughout."""

from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.sync import barrier
from layout import row_major
from layout.tile_tensor import stack_allocation
from std.math import ceildiv
from std.sys import size_of

comptime TILE = 16


def transpose_tiles(m: Int64, n: Int64, x: Pointer[Float32, MutAnyOrigin], y: Pointer[Float32, MutAnyOrigin]):
    var tile = stack_allocation[dtype=DType.float32, address_space=.SHARED](row_major[TILE * TILE]())
    var rows = Int(m)
    var cols = Int(n)
    var tx = Int(thread_idx.x)
    var ty = Int(thread_idx.y)
    var row = Int(block_idx.y) * TILE + ty
    var col = Int(block_idx.x) * TILE + tx
    if row < rows and col < cols:
        tile[ty * TILE + tx] = x[unsafe_offset=row * cols + col]
    barrier()
    var out_row = Int(block_idx.x) * TILE + ty
    var out_col = Int(block_idx.y) * TILE + tx
    if out_row < cols and out_col < rows:
        y[unsafe_offset=out_row * rows + out_col] = tile[tx * TILE + ty]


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
    var m: Int
    var n: Int
    var y: List[Float32]
    var dev_x: DeviceBuffer[DType.float32]
    var dev_y: DeviceBuffer[DType.float32]

    def __init__(out self, work: String, constants: Dict[String, String]) raises:
        self.ctx = DeviceContext()
        self.m = Int(String(constants["m"]))
        self.n = Int(String(constants["n"]))
        self.dev_x = self.ctx.enqueue_create_buffer[DType.float32](self.m * self.n)
        self.dev_y = self.ctx.enqueue_create_buffer[DType.float32](self.m * self.n)
        self.y = List[Float32](length=self.m * self.n, fill=Float32(0))
        var x = load[DType.float32](work + "/in/x.bin", self.m * self.n)
        self.ctx.enqueue_copy(dst_buf=self.dev_x, src_ptr=x.unsafe_ptr())
        self.ctx.synchronize()
        _ = x^

    def launch(mut self) raises:
        self.ctx.enqueue_function[transpose_tiles](
            Int64(self.m), Int64(self.n), self.dev_x, self.dev_y,
            grid_dim=(ceildiv(self.n, TILE), ceildiv(self.m, TILE)), block_dim=(TILE, TILE),
        )

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.bin", self.y)
