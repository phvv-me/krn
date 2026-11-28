"""GPU MODE problem 3 in Mojo: the histogram of 256 byte codes, a block-local histogram per tile and a join. Each block of 256 threads clears
a 256-bin histogram in shared memory, adds its 16384 codes into it with shared atomics (each float32 value truncated to its byte), and
writes the histogram as its partial. A second kernel, one block, sums each bin's partials over the blocks in a fixed order. Counts are
integers, and float32 holds every count up to 2^24, so the result is exact."""

from std.atomic import Atomic
from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.sync import barrier
from layout import row_major
from layout.tile_tensor import stack_allocation
from std.math import ceildiv
from std.sys import size_of

comptime BLOCK = 256
comptime BINS = 256
comptime TILE = 16384


def bin_partials(n: Int64, codes: Pointer[Float32, MutAnyOrigin], partials: Pointer[Float32, MutAnyOrigin]):
    var hist = stack_allocation[dtype=DType.int32, address_space=.SHARED](row_major[BINS]())
    var count = Int(n)
    var base = Int(block_idx.x) * TILE
    var lane = Int(thread_idx.x)
    hist[lane] = 0
    barrier()
    comptime for j in range(TILE // BLOCK):
        var i = base + j * BLOCK + lane
        if i < count:
            var bucket = Int(codes[unsafe_offset=i])
            _ = Atomic.fetch_add(Pointer(to=hist.ptr[unsafe_offset=bucket]), Int32(1))
    barrier()
    partials[unsafe_offset=Int(block_idx.x) * BINS + lane] = Float32(hist[lane])


def bin_totals(blocks: Int64, partials: Pointer[Float32, MutAnyOrigin], counts: Pointer[Float32, MutAnyOrigin]):
    var bucket = Int(thread_idx.x)
    var s = Float32(0)
    for b in range(Int(blocks)):
        s += partials[unsafe_offset=b * BINS + bucket]
    counts[unsafe_offset=bucket] = s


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
    var blocks: Int
    var y: List[Float32]
    var dev_x: DeviceBuffer[DType.float32]
    var dev_partials: DeviceBuffer[DType.float32]
    var dev_y: DeviceBuffer[DType.float32]

    def __init__(out self, work: String, constants: Dict[String, String]) raises:
        self.ctx = DeviceContext()
        self.n = Int(String(constants["n"]))
        self.blocks = ceildiv(self.n, TILE)
        self.dev_x = self.ctx.enqueue_create_buffer[DType.float32](self.n)
        self.dev_partials = self.ctx.enqueue_create_buffer[DType.float32](self.blocks * BINS)
        self.dev_y = self.ctx.enqueue_create_buffer[DType.float32](BINS)
        self.y = List[Float32](length=BINS, fill=Float32(0))
        var x = load[DType.float32](work + "/in/codes.bin", self.n)
        self.ctx.enqueue_copy(dst_buf=self.dev_x, src_ptr=x.unsafe_ptr())
        self.ctx.synchronize()
        _ = x^

    def launch(mut self) raises:
        self.ctx.enqueue_function[bin_partials](
            Int64(self.n), self.dev_x, self.dev_partials, grid_dim=self.blocks, block_dim=BLOCK
        )
        self.ctx.enqueue_function[bin_totals](
            Int64(self.blocks), self.dev_partials, self.dev_y, grid_dim=1, block_dim=BINS
        )

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.bin", self.y)
