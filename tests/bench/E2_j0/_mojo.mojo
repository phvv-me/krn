"""KernelBench special function E2 in Mojo: Bessel J0 of each float32 element, one thread per element. For |x| < 8 the periodic trapezoidal rule of J0(x)
= (1/2pi) int cos(x sin t) dt on 24 points, whose sines group into five magnitudes, so 6 cosines do the work, with aliasing below 1e-8. From 8 on,
Hankel's asymptotic series (Abramowitz and Stegun 9.2.5) of 16 terms, whose error sits near e^(-2x). The folder's _torch.py calls
torch.special.bessel_j0, and no paper or library source applies."""

from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from std.math import ceildiv, cos, sin, sqrt
from host_files import load, store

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


def j0_f32(x: Float32) -> Float32:
    var ax = abs(x)
    if ax >= 8.0:
        return hankel(ax, 0.0, 0.25 * PI)
    var total = 2.0 + 2.0 * cos(ax) + 4.0 * (cos(ax * S1) + cos(ax * S2) + cos(ax * S3) + cos(ax * S4) + cos(ax * S5))
    return total / 24.0


def elementwise(n: Int64, x: Pointer[Float32, MutAnyOrigin], y: Pointer[Float32, MutAnyOrigin]):
    var i = Int(global_idx.x)
    if i < Int(n):
        y[unsafe_offset=i] = j0_f32(x[unsafe_offset=i])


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
