"""Correctness folder A1 in Mojo: the histogram of the low byte of each 16-bit pattern, one atomic add per pattern. Each thread
adds one to its bin with Atomic.fetch_add on device memory, so every block collides on every bin (the global scatter-add of
tl.atomic_add). A memset zeroes the bins before each call, and a last kernel writes the counts as float32,
one column per bin type. Every count (256) is exact in float32, float16 and bfloat16."""

from std.atomic import Atomic
from max.gpu import global_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from std.math import ceildiv
from std.sys import size_of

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
