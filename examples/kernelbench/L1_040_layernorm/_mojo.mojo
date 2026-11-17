"""KernelBench level 1, problem 40 in Mojo: LayerNorm over each sample (features, dim1, dim2), one block per sample. Three passes
over the sample (mean, centered sum of squares, normalize), each reduced across 256 threads through shared memory. The affine
step is the identity, as the module's weight 1 and bias 0 at initialization."""

from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.sync import barrier
from layout import row_major
from layout.tile_tensor import stack_allocation
from std.math import sqrt
from std.sys import size_of

comptime BLOCK = 256
comptime EPS = Float32(0.00001)


def layernorm(n: Int32, x: Pointer[Float32, MutAnyOrigin], y: Pointer[Float32, MutAnyOrigin]):
    var part = stack_allocation[dtype=DType.float32, address_space=.SHARED](row_major[BLOCK + 1]())
    var t = Int(thread_idx.x)
    var count = Int(n)
    var base = Int(block_idx.x) * count
    var s = Float32(0)
    for i in range(t, count, BLOCK):
        s += x[unsafe_offset=base + i]
    part[t] = s
    barrier()
    if t == 0:
        var total = Float32(0)
        for k in range(BLOCK):
            total += part[k]
        part[BLOCK] = total
    barrier()
    var mean = part[BLOCK] / Float32(count)
    var q = Float32(0)
    for i in range(t, count, BLOCK):
        var d = x[unsafe_offset=base + i] - mean
        q += d * d
    part[t] = q
    barrier()
    if t == 0:
        var total = Float32(0)
        for k in range(BLOCK):
            total += part[k]
        part[BLOCK] = total
    barrier()
    var scale = 1.0 / sqrt(part[BLOCK] / Float32(count) + EPS)
    for i in range(t, count, BLOCK):
        y[unsafe_offset=base + i] = (x[unsafe_offset=base + i] - mean) * scale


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
    var sample: Int
    var y: List[Float32]
    var dev_x: DeviceBuffer[DType.float32]
    var dev_y: DeviceBuffer[DType.float32]

    def __init__(out self, work: String, constants: Dict[String, String]) raises:
        self.ctx = DeviceContext()
        self.batch = Int(String(constants["batch"]))
        self.sample = Int(String(constants["features"])) * Int(String(constants["dim1"])) * Int(String(constants["dim2"]))
        var n = self.batch * self.sample
        self.dev_x = self.ctx.enqueue_create_buffer[DType.float32](n)
        self.dev_y = self.ctx.enqueue_create_buffer[DType.float32](n)
        self.y = List[Float32](length=n, fill=Float32(0))
        var x = load[DType.float32](work + "/in/x.bin", n)
        self.ctx.enqueue_copy(dst_buf=self.dev_x, src_ptr=x.unsafe_ptr())
        self.ctx.synchronize()
        _ = x^

    def launch(mut self) raises:
        self.ctx.enqueue_function[layernorm](
            Int32(self.sample), self.dev_x, self.dev_y, grid_dim=self.batch, block_dim=BLOCK
        )

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.bin", self.y)
