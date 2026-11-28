"""KernelBench level 1, problem 33 in Mojo: training-mode batch normalization, one block of 256 threads per channel. Each block
sums its channel over the batch and plane axes, forms the mean from the library's block.sum, sums the centered squares for the
biased variance, and writes the normalized values in a third pass (Ioffe and Szegedy, "Batch Normalization: Accelerating Deep
Network Training by Reducing Internal Covariate Shift", 2015). Unit scale and zero shift, in float32."""

from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.primitives import block
from std.math import sqrt
from std.sys import size_of

comptime BLOCK = 256
comptime EPS = Float32(0.00001)


def batch_norm_channels(
    batch: Int64, channels: Int64, plane: Int64, x: Pointer[Float32, MutAnyOrigin], y: Pointer[Float32, MutAnyOrigin]
):
    var n_batch = Int(batch)
    var n_channels = Int(channels)
    var n_plane = Int(plane)
    var c = Int(block_idx.x)
    var count = Float32(n_batch * n_plane)
    var s = Float32(0)
    for n in range(n_batch):
        var base = (n * n_channels + c) * n_plane
        for p in range(Int(thread_idx.x), n_plane, BLOCK):
            s += x[unsafe_offset=base + p]
    var mean = block.sum[block_size=BLOCK, broadcast=True](s) / count
    var q = Float32(0)
    for n in range(n_batch):
        var base = (n * n_channels + c) * n_plane
        for p in range(Int(thread_idx.x), n_plane, BLOCK):
            var d = x[unsafe_offset=base + p] - mean
            q += d * d
    var scale = 1.0 / sqrt(block.sum[block_size=BLOCK, broadcast=True](q) / count + EPS)
    for n in range(n_batch):
        var base = (n * n_channels + c) * n_plane
        for p in range(Int(thread_idx.x), n_plane, BLOCK):
            y[unsafe_offset=base + p] = (x[unsafe_offset=base + p] - mean) * scale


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
    var channels: Int
    var plane: Int
    var y: List[Float32]
    var dev_x: DeviceBuffer[DType.float32]
    var dev_y: DeviceBuffer[DType.float32]

    def __init__(out self, work: String, constants: Dict[String, String]) raises:
        self.ctx = DeviceContext()
        self.batch = Int(String(constants["batch"]))
        self.channels = Int(String(constants["features"]))
        self.plane = Int(String(constants["dim1"])) * Int(String(constants["dim2"]))
        var n = self.batch * self.channels * self.plane
        self.dev_x = self.ctx.enqueue_create_buffer[DType.float32](n)
        self.dev_y = self.ctx.enqueue_create_buffer[DType.float32](n)
        self.y = List[Float32](length=n, fill=Float32(0))
        var x = load[DType.float32](work + "/in/x.bin", n)
        self.ctx.enqueue_copy(dst_buf=self.dev_x, src_ptr=x.unsafe_ptr())
        self.ctx.synchronize()
        _ = x^

    def launch(mut self) raises:
        self.ctx.enqueue_function[batch_norm_channels](
            Int64(self.batch), Int64(self.channels), Int64(self.plane), self.dev_x, self.dev_y,
            grid_dim=self.channels, block_dim=BLOCK,
        )

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.bin", self.y)
