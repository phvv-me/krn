"""KernelBench level 1, problem 96 in Mojo: the smooth L1 (Huber) loss with beta 1, the mean over all elements of 0.5 d^2 where |d| < 1 and
|d| - 0.5 elsewhere, in a fixed order. A first kernel of 256 blocks of 256 threads, each thread strided over the elements, sums the
loss terms of its block and writes one partial with the library's block.sum. A second kernel, one block, sums the 256 partials and
divides by the element count. No atomics, so the order is fixed, as the block partials of GM_05. Float32 throughout."""

from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.primitives import block
from host_files import load, store

comptime BLOCK = 256
comptime PARTS = 256  # blocks in the first kernel, and partials joined by the second: one per thread


def huber_partials(
    n: Int64, predictions: Pointer[Float32, MutAnyOrigin], targets: Pointer[Float32, MutAnyOrigin], partials: Pointer[Float32, MutAnyOrigin]
):
    var count = Int(n)
    var s = Float32(0)
    for i in range(Int(block_idx.x) * BLOCK + Int(thread_idx.x), count, PARTS * BLOCK):
        var d = abs(predictions[unsafe_offset=i] - targets[unsafe_offset=i])
        if d < 1:
            s += 0.5 * d * d
        else:
            s += d - 0.5
    var total = block.sum[block_size=BLOCK, broadcast=False](s)
    if thread_idx.x == 0:
        partials[unsafe_offset=Int(block_idx.x)] = total


def mean_of_partials(n: Int64, partials: Pointer[Float32, MutAnyOrigin], y: Pointer[Float32, MutAnyOrigin]):
    var total = block.sum[block_size=BLOCK, broadcast=False](partials[unsafe_offset=Int(thread_idx.x)])
    if thread_idx.x == 0:
        y[unsafe_offset=0] = total / Float32(Int(n))


struct Job:
    var ctx: DeviceContext
    var n: Int
    var y: List[Float32]
    var dev_p: DeviceBuffer[DType.float32]
    var dev_t: DeviceBuffer[DType.float32]
    var dev_partials: DeviceBuffer[DType.float32]
    var dev_y: DeviceBuffer[DType.float32]

    def __init__(out self, work: String, constants: Dict[String, String]) raises:
        self.ctx = DeviceContext()
        self.n = Int(String(constants["batch"])) * Int(String(constants["dim"]))
        self.dev_p = self.ctx.enqueue_create_buffer[DType.float32](self.n)
        self.dev_t = self.ctx.enqueue_create_buffer[DType.float32](self.n)
        self.dev_partials = self.ctx.enqueue_create_buffer[DType.float32](PARTS)
        self.dev_y = self.ctx.enqueue_create_buffer[DType.float32](1)
        self.y = List[Float32](length=1, fill=Float32(0))
        var p = load[DType.float32](work + "/in/predictions.bin", self.n)
        self.ctx.enqueue_copy(dst_buf=self.dev_p, src_ptr=p.unsafe_ptr())
        var t = load[DType.float32](work + "/in/targets.bin", self.n)
        self.ctx.enqueue_copy(dst_buf=self.dev_t, src_ptr=t.unsafe_ptr())
        self.ctx.synchronize()
        _ = p^
        _ = t^

    def launch(mut self) raises:
        var count = Int64(self.n)
        self.ctx.enqueue_function[huber_partials](
            count, self.dev_p, self.dev_t, self.dev_partials, grid_dim=PARTS, block_dim=BLOCK
        )
        self.ctx.enqueue_function[mean_of_partials](
            count, self.dev_partials, self.dev_y, grid_dim=1, block_dim=BLOCK
        )

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.bin", self.y)
