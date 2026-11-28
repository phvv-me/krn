"""KernelBench special function E2 in Mojo: exponentially scaled modified Bessel function of order 0 of each float32 element, one
thread per element, SciPy's definition. For |x| < 20 it is exp(-|x|) times the power series of i0. From 20 on it is the asymptotic
series of Abramowitz and Stegun 9.7.1, whose 12 terms reach 1e-10 there and need no exponential, so the large arguments keep their
relative accuracy. The folder's _torch.py makes the library call torch.special.i0e, and no paper or library source applies."""

from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from std.math import ceildiv, exp, sqrt
from std.sys import size_of

comptime BLOCK = 256
comptime TAU = Float32(6.28318530717958647692)


def i0_series(x: Float32) -> Float32:
    var y = 0.25 * x * x
    var term = Float32(1)
    var total = Float32(1)
    comptime for k in range(1, 31):
        term *= y * Float32(1.0 / Float64(k * k))
        total += term
    return total


def i0e_f32(x: Float32) -> Float32:
    var ax = abs(x)
    if ax < 20.0:
        return i0_series(ax) * exp(-ax)
    var r = 1.0 / (8.0 * ax)
    var term = Float32(1)
    var total = Float32(1)
    comptime for k in range(1, 13):
        term *= Float32((2 * k - 1) * (2 * k - 1)) * r / Float32(k)
        total += term
    return total / sqrt(TAU * ax)


def elementwise(n: Int64, x: Pointer[Float32, MutAnyOrigin], y: Pointer[Float32, MutAnyOrigin]):
    var i = Int(global_idx.x)
    if i < Int(n):
        y[unsafe_offset=i] = i0e_f32(x[unsafe_offset=i])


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
    var dev_y: DeviceBuffer[DType.float32]

    def __init__(out self, work: String, constants: Dict[String, String]) raises:
        self.ctx = DeviceContext()
        self.n = Int(String(constants["n"]))
        self.dev_x = self.ctx.enqueue_create_buffer[DType.float32](self.n)
        self.dev_y = self.ctx.enqueue_create_buffer[DType.float32](self.n)
        self.y = List[Float32](length=self.n, fill=Float32(0))
        var x = load[DType.float32](work + "/in/x.bin", self.n)
        self.ctx.enqueue_copy(dst_buf=self.dev_x, src_ptr=x.unsafe_ptr())
        self.ctx.synchronize()
        _ = x^

    def launch(mut self) raises:
        self.ctx.enqueue_function[elementwise](
            Int64(self.n), self.dev_x, self.dev_y, grid_dim=ceildiv(self.n, BLOCK), block_dim=BLOCK
        )

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.bin", self.y)
