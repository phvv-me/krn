"""KernelBench special function E2 in Mojo: modified Bessel function of order 1 of each float32 element, one thread per element.
Its power series I1(x) = (x/2) sum_k (x/2)^(2k) / (k! (k+1)!) has positive terms, so float32 keeps it to a few units of the last
place. On |x| <= 20 the 30 terms reach below 1e-12 of the sum, and the reciprocals of k (k+1) fold to constants. The folder's
_torch.py makes the library call torch.special.i1, and no paper or library source applies."""

from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from std.math import ceildiv
from host_files import load, store

comptime BLOCK = 256


def i1_f32(x: Float32) -> Float32:
    var y = 0.25 * x * x
    var term = Float32(1)
    var total = Float32(1)
    comptime for k in range(1, 31):
        term *= y * Float32(1.0 / Float64(k * (k + 1)))
        total += term
    return 0.5 * x * total


def elementwise(n: Int64, x: Pointer[Float32, MutAnyOrigin], y: Pointer[Float32, MutAnyOrigin]):
    var i = Int(global_idx.x)
    if i < Int(n):
        y[unsafe_offset=i] = i1_f32(x[unsafe_offset=i])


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
