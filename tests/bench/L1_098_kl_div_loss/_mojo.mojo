"""KernelBench level 1, problem 98 in Mojo: the Kullback-Leibler divergence with batchmean, the sum of t (log t - log p) over each row
divided by the batch size. Setup scales each row of p and t to sum to one on the device, outside the timed call, as the torch version
does. One block of 256 threads per row forms its term with block.sum, a zero target adds nothing, and a second kernel, one block,
averages the rows in a fixed order. Float32 throughout."""

from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.primitives import block
from std.math import log
from std.sys import size_of

comptime BLOCK = 256


def normalize_rows(dim: Int64, x: Pointer[Float32, MutAnyOrigin]):
    var n = Int(dim)
    var base = Int(block_idx.x) * n
    var s = Float32(0)
    for j in range(Int(thread_idx.x), n, BLOCK):
        s += x[unsafe_offset=base + j]
    var total = block.sum[block_size=BLOCK, broadcast=True](s)
    for j in range(Int(thread_idx.x), n, BLOCK):
        x[unsafe_offset=base + j] = x[unsafe_offset=base + j] / total


def kl_rows(
    dim: Int64,
    predictions: Pointer[Float32, MutAnyOrigin],
    targets: Pointer[Float32, MutAnyOrigin],
    rows: Pointer[Float32, MutAnyOrigin],
):
    var b = Int(block_idx.x)
    var n = Int(dim)
    var base = b * n
    var term = Float32(0)
    for j in range(Int(thread_idx.x), n, BLOCK):
        var p = predictions[unsafe_offset=base + j]
        var t = targets[unsafe_offset=base + j]
        term += t * (log(t) - log(p)) if t > 0 else Float32(0)
    var row = block.sum[block_size=BLOCK, broadcast=False](term)
    if thread_idx.x == 0:
        rows[unsafe_offset=b] = row


def mean_of_rows(batch: Int64, rows: Pointer[Float32, MutAnyOrigin], y: Pointer[Float32, MutAnyOrigin]):
    var s = Float32(0)
    for i in range(Int(thread_idx.x), Int(batch), BLOCK):
        s += rows[unsafe_offset=i]
    var total = block.sum[block_size=BLOCK, broadcast=False](s)
    if thread_idx.x == 0:
        y[unsafe_offset=0] = total / Float32(Int(batch))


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
    var batch: Int
    var dim: Int
    var y: List[Float32]
    var dev_p: DeviceBuffer[DType.float32]
    var dev_t: DeviceBuffer[DType.float32]
    var dev_rows: DeviceBuffer[DType.float32]
    var dev_y: DeviceBuffer[DType.float32]

    def __init__(out self, work: String, constants: Dict[String, String]) raises:
        self.ctx = DeviceContext()
        self.batch = Int(String(constants["batch"]))
        self.dim = Int(String(constants["dim"]))
        self.dev_p = self.ctx.enqueue_create_buffer[DType.float32](self.batch * self.dim)
        self.dev_t = self.ctx.enqueue_create_buffer[DType.float32](self.batch * self.dim)
        self.dev_rows = self.ctx.enqueue_create_buffer[DType.float32](self.batch)
        self.dev_y = self.ctx.enqueue_create_buffer[DType.float32](1)
        self.y = List[Float32](length=1, fill=Float32(0))
        var p = load[DType.float32](work + "/in/predictions.bin", self.batch * self.dim)
        self.ctx.enqueue_copy(dst_buf=self.dev_p, src_ptr=p.unsafe_ptr())
        var t = load[DType.float32](work + "/in/targets.bin", self.batch * self.dim)
        self.ctx.enqueue_copy(dst_buf=self.dev_t, src_ptr=t.unsafe_ptr())
        self.ctx.synchronize()
        self.ctx.enqueue_function[normalize_rows](Int64(self.dim), self.dev_p, grid_dim=self.batch, block_dim=BLOCK)
        self.ctx.enqueue_function[normalize_rows](Int64(self.dim), self.dev_t, grid_dim=self.batch, block_dim=BLOCK)
        self.ctx.synchronize()
        _ = p^
        _ = t^

    def launch(mut self) raises:
        self.ctx.enqueue_function[kl_rows](
            Int64(self.dim), self.dev_p, self.dev_t, self.dev_rows, grid_dim=self.batch, block_dim=BLOCK
        )
        self.ctx.enqueue_function[mean_of_rows](
            Int64(self.batch), self.dev_rows, self.dev_y, grid_dim=1, block_dim=BLOCK
        )

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.bin", self.y)
