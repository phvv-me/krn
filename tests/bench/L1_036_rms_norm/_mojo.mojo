"""KernelBench level 1, problem 36 in Mojo: RMS normalization over the channel axis, one thread per (sample, pixel). The channels of a
pixel lie a plane apart, so the thread walks them twice, once for the sum of squares and once to write the quotient, while
neighboring threads read neighboring pixels and the reads coalesce (the strided-axis form of L1_047). Follows Zhang and
Sennrich, "Root Mean Square Layer Normalization", 2019, with eps 1e-5 and no affine step, in float32."""

from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from std.math import ceildiv, sqrt
from std.sys import size_of

comptime BLOCK = 256
comptime EPS = Float32(0.00001)


def rms_norm_pixels(
    batch: Int64, channels: Int64, plane: Int64, x: Pointer[Float32, MutAnyOrigin], y: Pointer[Float32, MutAnyOrigin]
):
    var t = Int(global_idx.x)
    var n_plane = Int(plane)
    var n_channels = Int(channels)
    if t < Int(batch) * n_plane:
        var base = (t // n_plane) * n_channels * n_plane + t % n_plane
        var s = Float32(0)
        for c in range(n_channels):
            var v = x[unsafe_offset=base + c * n_plane]
            s += v * v
        var root = sqrt(s / Float32(n_channels) + EPS)
        for c in range(n_channels):
            y[unsafe_offset=base + c * n_plane] = x[unsafe_offset=base + c * n_plane] / root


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
        var pixels = self.batch * self.plane
        self.ctx.enqueue_function[rms_norm_pixels](
            Int64(self.batch), Int64(self.channels), Int64(self.plane), self.dev_x, self.dev_y,
            grid_dim=ceildiv(pixels, BLOCK), block_dim=BLOCK,
        )

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.bin", self.y)
