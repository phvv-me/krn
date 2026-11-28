"""KernelBench level 1, problem 95 in Mojo: the cross entropy loss, the mean over rows of logsumexp(logits) minus the target's logit. One block
of 256 threads per row finds the row maximum with the library's block.max, sums the shifted exponentials with block.sum, and thread 0
writes the row's loss with the class the target draws. A second kernel, one block, averages the rows in a fixed order. Float32
throughout."""

from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.primitives import block
from std.math import exp, floor, log
from std.sys import size_of

comptime BLOCK = 256
comptime FLOOR = Float32(-3.0e38)  # below every logit, so the first logit of the row always replaces it


def cross_entropy_rows(
    classes: Int64,
    logits: Pointer[Float32, MutAnyOrigin],
    targets: Pointer[Float32, MutAnyOrigin],
    rows: Pointer[Float32, MutAnyOrigin],
):
    var b = Int(block_idx.x)
    var c = Int(classes)
    var base = b * c
    var m = FLOOR
    for j in range(Int(thread_idx.x), c, BLOCK):
        m = max(m, logits[unsafe_offset=base + j])
    var row_max = block.max[block_size=BLOCK, broadcast=True](m)
    var s = Float32(0)
    for j in range(Int(thread_idx.x), c, BLOCK):
        s += exp(logits[unsafe_offset=base + j] - row_max)
    var total = block.sum[block_size=BLOCK, broadcast=True](s)
    if thread_idx.x == 0:
        var label = min(Int(floor(targets[unsafe_offset=b] * Float32(c))), c - 1)
        rows[unsafe_offset=b] = row_max + log(total) - logits[unsafe_offset=base + label]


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
    var classes: Int
    var y: List[Float32]
    var dev_logits: DeviceBuffer[DType.float32]
    var dev_targets: DeviceBuffer[DType.float32]
    var dev_rows: DeviceBuffer[DType.float32]
    var dev_y: DeviceBuffer[DType.float32]

    def __init__(out self, work: String, constants: Dict[String, String]) raises:
        self.ctx = DeviceContext()
        self.batch = Int(String(constants["batch"]))
        self.classes = Int(String(constants["classes"]))
        self.dev_logits = self.ctx.enqueue_create_buffer[DType.float32](self.batch * self.classes)
        self.dev_targets = self.ctx.enqueue_create_buffer[DType.float32](self.batch)
        self.dev_rows = self.ctx.enqueue_create_buffer[DType.float32](self.batch)
        self.dev_y = self.ctx.enqueue_create_buffer[DType.float32](1)
        self.y = List[Float32](length=1, fill=Float32(0))
        var logits = load[DType.float32](work + "/in/logits.bin", self.batch * self.classes)
        self.ctx.enqueue_copy(dst_buf=self.dev_logits, src_ptr=logits.unsafe_ptr())
        var targets = load[DType.float32](work + "/in/targets.bin", self.batch)
        self.ctx.enqueue_copy(dst_buf=self.dev_targets, src_ptr=targets.unsafe_ptr())
        self.ctx.synchronize()
        _ = logits^
        _ = targets^

    def launch(mut self) raises:
        self.ctx.enqueue_function[cross_entropy_rows](
            Int64(self.classes), self.dev_logits, self.dev_targets, self.dev_rows, grid_dim=self.batch, block_dim=BLOCK
        )
        self.ctx.enqueue_function[mean_of_rows](
            Int64(self.batch), self.dev_rows, self.dev_y, grid_dim=1, block_dim=BLOCK
        )

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.bin", self.y)
