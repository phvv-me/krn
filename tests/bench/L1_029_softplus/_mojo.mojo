"""KernelBench level 1, problem 29 in Mojo: Softplus, max(x, 0) + log(1 + exp(-|x|)), of each float32 element, one thread per element,
with std.math's float32 exp and log1p, so the tail never rounds 1 + exp(-|x|) away. The folder's _torch.py makes the library call
F.softplus, and no paper or library source applies."""

from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from std.math import ceildiv, exp, log1p
from host_files import load, store

comptime BLOCK = 256


def elementwise(n: Int64, x: Pointer[Float32, MutAnyOrigin], y: Pointer[Float32, MutAnyOrigin]):
    var i = Int(global_idx.x)
    if i < Int(n):
        var v = x[unsafe_offset=i]
        y[unsafe_offset=i] = max(v, 0.0) + log1p(exp(-abs(v)))


struct Job:
    var ctx: DeviceContext
    var n: Int
    var y: List[Float32]
    var dev_x: DeviceBuffer[DType.float32]
    var dev_y: DeviceBuffer[DType.float32]

    def __init__(out self, work: String, constants: Dict[String, String]) raises:
        self.ctx = DeviceContext()
        self.n = Int(String(constants["batch"])) * Int(String(constants["dim"]))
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
