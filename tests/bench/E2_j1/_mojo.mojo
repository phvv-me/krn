"""KernelBench special function E2 in Mojo: Bessel J1 of each float32 element, one thread per element. For |x| < 8 the periodic trapezoidal rule of J1(x)
= (1/2pi) int sin t sin(x sin t) dt on 24 points, whose sines group into five magnitudes, so 6 sines do the work, with aliasing below 1e-8. From 8
on, Hankel's asymptotic series (Abramowitz and Stegun 9.2.5) of 16 terms, whose error sits near e^(-2x). J1 is odd, so the sign of x is restored last.
The folder's _torch.py calls torch.special.bessel_j1, and no paper or library source applies."""

from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from std.math import ceildiv, cos, sin, sqrt
from std.sys import size_of

comptime BLOCK = 256
comptime PI = Float32(3.14159265358979323846)
comptime S1 = Float32(0.25881904510252074)  # sin(k pi / 12) for k = 1 to 5, the sines of the 24 grid points
comptime S2 = Float32(0.5)
comptime S3 = Float32(0.70710678118654752)
comptime S4 = Float32(0.86602540378443865)
comptime S5 = Float32(0.96592582628906829)


def hankel(x: Float32, mu: Float32, phase: Float32) -> Float32:
    """J of order nu at x >= 8, with mu = 4 nu^2 and phase = (nu / 2 + 1 / 4) pi."""
    var t = Float32(1)
    var p = Float32(0)
    var q = Float32(0)
    var sgn = Float32(1)
    for k in range(16):
        if k % 2 == 0:
            p += sgn * t
        else:
            q += sgn * t
            sgn = -sgn
        t *= (mu - Float32((2 * k + 1) * (2 * k + 1))) / (8.0 * Float32(k + 1) * x)
    var chi = x - phase
    return sqrt(2.0 / (PI * x)) * (p * cos(chi) - q * sin(chi))


def j1_magnitude(ax: Float32) -> Float32:
    if ax >= 8.0:
        return hankel(ax, 4.0, 0.75 * PI)
    var total = 4.0 * (S1 * sin(ax * S1) + S2 * sin(ax * S2) + S3 * sin(ax * S3) + S4 * sin(ax * S4) + S5 * sin(ax * S5))
    return (total + 2.0 * sin(ax)) / 24.0


def j1_f32(x: Float32) -> Float32:
    var value = j1_magnitude(abs(x))
    return value if x >= 0.0 else -value


def elementwise(n: Int64, x: Pointer[Float32, MutAnyOrigin], y: Pointer[Float32, MutAnyOrigin]):
    var i = Int(global_idx.x)
    if i < Int(n):
        y[unsafe_offset=i] = j1_f32(x[unsafe_offset=i])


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
