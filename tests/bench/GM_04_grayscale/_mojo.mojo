"""GPU MODE problem 4 in Mojo: BT.601 luma 0.299 r + 0.587 g + 0.114 b of each interleaved RGB pixel, one thread per pixel, with the
three channels read at stride three. The folder's _torch.py makes the library call rgb @ weights, and no paper or library source applies."""

from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from std.math import ceildiv
from host_files import load, store

comptime BLOCK = 256


def luma(n: Int64, rgb: Pointer[Float32, MutAnyOrigin], y: Pointer[Float32, MutAnyOrigin]):
    var i = Int(global_idx.x)
    if i < Int(n):
        y[unsafe_offset=i] = (
            0.299 * rgb[unsafe_offset=3 * i] + 0.587 * rgb[unsafe_offset=3 * i + 1] + 0.114 * rgb[unsafe_offset=3 * i + 2]
        )


struct Job:
    var ctx: DeviceContext
    var n: Int
    var y: List[Float32]
    var dev_rgb: DeviceBuffer[DType.float32]
    var dev_y: DeviceBuffer[DType.float32]

    def __init__(out self, work: String, constants: Dict[String, String]) raises:
        self.ctx = DeviceContext()
        self.n = Int(String(constants["n"]))
        self.dev_rgb = self.ctx.enqueue_create_buffer[DType.float32](3 * self.n)
        self.dev_y = self.ctx.enqueue_create_buffer[DType.float32](self.n)
        self.y = List[Float32](length=self.n, fill=Float32(0))
        var rgb = load[DType.float32](work + "/in/rgb.bin", 3 * self.n)
        self.ctx.enqueue_copy(dst_buf=self.dev_rgb, src_ptr=rgb.unsafe_ptr())
        self.ctx.synchronize()
        _ = rgb^

    def launch(mut self) raises:
        self.ctx.enqueue_function[luma](
            Int64(self.n), self.dev_rgb, self.dev_y, grid_dim=ceildiv(self.n, BLOCK), block_dim=BLOCK
        )

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.bin", self.y)
