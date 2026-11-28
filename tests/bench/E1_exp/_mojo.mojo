"""KernelBench elementary function E1 in Mojo: exponential of each float32 element, one thread per element. The argument is reduced
as x = n ln 2 + r with ln 2 split into two float32 parts (Cody and Waite, Software Manual for the Elementary Functions, 1980), exp
of r is taken on |r| <= ln 2 / 2, and the result is scaled by 2^n exactly, so the largest arguments keep their last bits.
The folder's _torch.py makes the library call torch.exp, and no paper or library source applies beyond that reduction."""

from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from std.math import ceildiv, exp, ldexp
from host_files import load, store

comptime BLOCK = 256
comptime LOG2E = Float32(1.44269504088896341)
comptime LN2_HI = Float32(0.693145751953125)  # 12 significant bits, so n * LN2_HI is exact for every |n| < 2^12
comptime LN2_LO = Float32(1.428606765330187e-06)


def exp_reduced(x: Float32) -> Float32:
    var n = round(x * LOG2E)
    var r = (x - n * LN2_HI) - n * LN2_LO
    return ldexp(exp(r), Int32(n))


def elementwise(n: Int64, x: Pointer[Float32, MutAnyOrigin], y: Pointer[Float32, MutAnyOrigin]):
    var i = Int(global_idx.x)
    if i < Int(n):
        y[unsafe_offset=i] = exp_reduced(x[unsafe_offset=i])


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
