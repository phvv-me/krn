"""Correctness folder A1 in Mojo: the histogram of the low byte of each 16-bit pattern, one atomic add per pattern. Each thread
adds one to its bin with Atomic.fetch_add on device memory, so every block collides on every bin (the global scatter-add of
tl.atomic_add). A memset zeroes the bins before each call, and a last kernel writes the counts as float32,
one column per bin type. Every count (256) is exact in float32, float16 and bfloat16."""

from std.atomic import Atomic
from max.gpu import global_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from std.math import ceildiv
from host_files import load, store

comptime BLOCK = 256
comptime BINS = 256
comptime BIN_TYPES = 3


def add_codes(n: Int64, codes: Pointer[Float32, MutAnyOrigin], counts: Pointer[Int32, MutAnyOrigin]):
    var i = Int(global_idx.x)
    if i < Int(n):
        var bin = Int(codes[unsafe_offset=i]) & 0xFF
        _ = Atomic.fetch_add(Pointer(to=counts[unsafe_offset=bin]), Int32(1))


def write_bins(counts: Pointer[Int32, MutAnyOrigin], y: Pointer[Float32, MutAnyOrigin]):
    var bin = Int(thread_idx.x)
    for c in range(BIN_TYPES):
        y[unsafe_offset=bin * BIN_TYPES + c] = Float32(counts[unsafe_offset=bin])


struct Job:
    var ctx: DeviceContext
    var n: Int
    var y: List[Float32]
    var dev_codes: DeviceBuffer[DType.float32]
    var dev_counts: DeviceBuffer[DType.int32]
    var dev_y: DeviceBuffer[DType.float32]

    def __init__(out self, work: String, constants: Dict[String, String]) raises:
        self.ctx = DeviceContext()
        self.n = Int(String(constants["codes"]))
        self.dev_codes = self.ctx.enqueue_create_buffer[DType.float32](self.n)
        self.dev_counts = self.ctx.enqueue_create_buffer[DType.int32](BINS)
        self.dev_y = self.ctx.enqueue_create_buffer[DType.float32](BINS * BIN_TYPES)
        self.y = List[Float32](length=BINS * BIN_TYPES, fill=Float32(0))
        var codes = load[DType.float32](work + "/in/codes.bin", self.n)
        self.ctx.enqueue_copy(dst_buf=self.dev_codes, src_ptr=codes.unsafe_ptr())
        self.ctx.synchronize()
        _ = codes^

    def launch(mut self) raises:
        self.ctx.enqueue_memset(self.dev_counts, Int32(0))
        self.ctx.enqueue_function[add_codes](
            Int64(self.n), self.dev_codes, self.dev_counts, grid_dim=ceildiv(self.n, BLOCK), block_dim=BLOCK
        )
        self.ctx.enqueue_function[write_bins](self.dev_counts, self.dev_y, grid_dim=1, block_dim=BINS)

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.bin", self.y)
