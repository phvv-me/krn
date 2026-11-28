"""Correctness folder C3 (grid sync) in Mojo: every item stores its integer part plus one, then every item sums what each block stored at
its position. Metal has no grid barrier and no cooperative launch, so the boundary between the two launches stands in for grid.sync,
as the folder's Triton version does: the second launch starts after every store of the first has completed. The sums are integers
below 2^24, exact in float32."""

from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from std.math import ceildiv
from std.sys import size_of

comptime BLOCK = 256


def stamp(n: Int64, values: Pointer[Float32, MutAnyOrigin], stored: Pointer[Float32, MutAnyOrigin]):
    var i = Int(global_idx.x)
    if i < Int(n):
        stored[unsafe_offset=i] = Float32(Int(values[unsafe_offset=i]) + 1)


def sum_blocks(n: Int64, stored: Pointer[Float32, MutAnyOrigin], y: Pointer[Float32, MutAnyOrigin]):
    var i = Int(global_idx.x)
    if i < Int(n):
        var position = i % BLOCK
        var total = Float32(0)
        for b in range(Int(n) // BLOCK):
            total += stored[unsafe_offset=b * BLOCK + position]
        y[unsafe_offset=i] = total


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
    var dev_values: DeviceBuffer[DType.float32]
    var dev_stored: DeviceBuffer[DType.float32]
    var dev_y: DeviceBuffer[DType.float32]

    def __init__(out self, work: String, constants: Dict[String, String]) raises:
        self.ctx = DeviceContext()
        self.n = Int(String(constants["items"]))
        self.dev_values = self.ctx.enqueue_create_buffer[DType.float32](self.n)
        self.dev_stored = self.ctx.enqueue_create_buffer[DType.float32](self.n)
        self.dev_y = self.ctx.enqueue_create_buffer[DType.float32](self.n)
        self.y = List[Float32](length=self.n, fill=Float32(0))
        var values = load[DType.float32](work + "/in/values.bin", self.n)
        self.ctx.enqueue_copy(dst_buf=self.dev_values, src_ptr=values.unsafe_ptr())
        self.ctx.synchronize()
        _ = values^

    def launch(mut self) raises:
        var grid = ceildiv(self.n, BLOCK)
        self.ctx.enqueue_function[stamp](Int64(self.n), self.dev_values, self.dev_stored, grid_dim=grid, block_dim=BLOCK)
        self.ctx.enqueue_function[sum_blocks](Int64(self.n), self.dev_stored, self.dev_y, grid_dim=grid, block_dim=BLOCK)

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.bin", self.y)
