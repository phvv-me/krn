"""Correctness folder C3 (grid sync) in Mojo: every item stores its integer part plus one, then every item sums what each block stored at
its position. Metal has no grid barrier and no cooperative launch, so the boundary between the two launches stands in for grid.sync,
as the folder's Triton version does: the second launch starts after every store of the first has completed. The sums are integers
below 2^24, exact in float32."""

from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from std.math import ceildiv
from host_files import load, store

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
