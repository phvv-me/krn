"""Correctness folder C2 (block hand-off) in Mojo: the inclusive scan of each block's 256 values through shared memory, in eight Hillis-Steele steps with
a stride of 1, 2, 4 up to 128. Each step reads its neighbor's slot into a register, a barrier orders every read before any store, the store refills
the thread's own slot, and a second barrier orders it before the next step. The integer parts are summed in float32, exact below 2^24, which every
block total (below 2^18) stays within."""

from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.sync import barrier
from layout import row_major
from layout.tile_tensor import stack_allocation
from host_files import load, store

comptime BLOCK = 256


def block_scan(values: Pointer[Float32, MutAnyOrigin], y: Pointer[Float32, MutAnyOrigin]):
    var slots = stack_allocation[dtype=DType.float32, address_space=.SHARED](row_major[BLOCK]())
    var lane = Int(thread_idx.x)
    var base = Int(block_idx.x) * BLOCK
    slots[lane] = Float32(Int(values[unsafe_offset=base + lane]))
    barrier()
    for step in range(8):
        var offset = 1 << step
        var neighbour = Float32(0)
        if lane >= offset:
            neighbour = slots[lane - offset]
        barrier()
        slots[lane] = slots[lane] + neighbour
        barrier()
    y[unsafe_offset=base + lane] = slots[lane]


struct Job:
    var ctx: DeviceContext
    var blocks: Int
    var count: Int
    var y: List[Float32]
    var dev_values: DeviceBuffer[DType.float32]
    var dev_y: DeviceBuffer[DType.float32]

    def __init__(out self, work: String, constants: Dict[String, String]) raises:
        self.ctx = DeviceContext()
        self.blocks = Int(String(constants["blocks"]))
        self.count = self.blocks * BLOCK
        self.dev_values = self.ctx.enqueue_create_buffer[DType.float32](self.count)
        self.dev_y = self.ctx.enqueue_create_buffer[DType.float32](self.count)
        self.y = List[Float32](length=self.count, fill=Float32(0))
        var values = load[DType.float32](work + "/in/values.bin", self.count)
        self.ctx.enqueue_copy(dst_buf=self.dev_values, src_ptr=values.unsafe_ptr())
        self.ctx.synchronize()
        _ = values^

    def launch(mut self) raises:
        self.ctx.enqueue_function[block_scan](self.dev_values, self.dev_y, grid_dim=self.blocks, block_dim=BLOCK)

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.bin", self.y)
