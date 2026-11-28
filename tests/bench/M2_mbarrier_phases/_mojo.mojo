"""Correctness folder M2 (mbarrier phases) in Mojo: each integer part doubled, then plus one, as two phases of kernels in stream order. Metal
has no mbarrier, so the two phases are two launches on one stream, the first storing the doubled values and the second adding one, which
is how the folder's torch version stands in for the barrier. The values are integers below 2^12, exact in float32."""

from std.math import ceildiv
from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from std.sys import size_of

comptime BLOCK = 256


def double_phase(n: Int64, x: Pointer[Float32, MutAnyOrigin], doubled: Pointer[Float32, MutAnyOrigin]):
    var i = Int(global_idx.x)
    if i < Int(n):
        doubled[unsafe_offset=i] = 2 * Float32(Int(x[unsafe_offset=i]))


def add_phase(n: Int64, doubled: Pointer[Float32, MutAnyOrigin], y: Pointer[Float32, MutAnyOrigin]):
    var i = Int(global_idx.x)
    if i < Int(n):
        y[unsafe_offset=i] = doubled[unsafe_offset=i] + 1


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
    var dev_doubled: DeviceBuffer[DType.float32]
    var dev_y: DeviceBuffer[DType.float32]

    def __init__(out self, work: String, constants: Dict[String, String]) raises:
        self.ctx = DeviceContext()
        self.n = Int(String(constants["items"]))
        self.dev_x = self.ctx.enqueue_create_buffer[DType.float32](self.n)
        self.dev_doubled = self.ctx.enqueue_create_buffer[DType.float32](self.n)
        self.dev_y = self.ctx.enqueue_create_buffer[DType.float32](self.n)
        self.y = List[Float32](length=self.n, fill=Float32(0))
        var x = load[DType.float32](work + "/in/values.bin", self.n)
        self.ctx.enqueue_copy(dst_buf=self.dev_x, src_ptr=x.unsafe_ptr())
        self.ctx.synchronize()
        _ = x^

    def launch(mut self) raises:
        var grid = ceildiv(self.n, BLOCK)
        self.ctx.enqueue_function[double_phase](Int64(self.n), self.dev_x, self.dev_doubled, grid_dim=grid, block_dim=BLOCK)
        self.ctx.enqueue_function[add_phase](Int64(self.n), self.dev_doubled, self.dev_y, grid_dim=grid, block_dim=BLOCK)

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.bin", self.y)
