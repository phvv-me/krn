"""KernelBench level 1, problem 41 in Mojo: 1D max pooling, one threadgroup per plane, its threads walking the plane's outputs. Each output takes the maximum of its eight
dilated taps, unrolled at compile time, and a tap that falls in the padding is skipped, so the padding never wins. Output lengths
follow Dumoulin and Visin, "A guide to convolution arithmetic for deep learning", 2016. Float32 throughout."""

from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from host_files import load, store

comptime BLOCK = 256
comptime KERNEL = 8
comptime STRIDE = 1
comptime PADDING = 4
comptime DILATION = 3
comptime FLOOR = -inf[DType.float32]()  # the identity of max, so the first in-range tap always replaces it


def max_pool_1d(length: Int64, out_length: Int64, x: Pointer[Float32, MutAnyOrigin], y: Pointer[Float32, MutAnyOrigin]):
    var n_in = Int(length)
    var n_out = Int(out_length)
    var row = Int(block_idx.x)
    for o in range(Int(thread_idx.x), n_out, BLOCK):
        var m = FLOOR
        comptime for j in range(KERNEL):
            var pos = o * STRIDE - PADDING + j * DILATION
            if pos >= 0 and pos < n_in:
                m = max(m, x[unsafe_offset=row * n_in + pos])
        y[unsafe_offset=row * n_out + o] = m


struct Job:
    var ctx: DeviceContext
    var rows: Int
    var length: Int
    var out_length: Int
    var y: List[Float32]
    var dev_x: DeviceBuffer[DType.float32]
    var dev_y: DeviceBuffer[DType.float32]

    def __init__(out self, work: String, constants: Dict[String, String]) raises:
        self.ctx = DeviceContext()
        self.rows = Int(String(constants["batch"])) * Int(String(constants["features"]))
        self.length = Int(String(constants["length"]))
        self.out_length = (self.length + 2 * PADDING - DILATION * (KERNEL - 1) - 1) // STRIDE + 1
        var n_in = self.rows * self.length
        var n_out = self.rows * self.out_length
        self.dev_x = self.ctx.enqueue_create_buffer[DType.float32](n_in)
        self.dev_y = self.ctx.enqueue_create_buffer[DType.float32](n_out)
        self.y = List[Float32](length=n_out, fill=Float32(0))
        var x = load[DType.float32](work + "/in/x.bin", n_in)
        self.ctx.enqueue_copy(dst_buf=self.dev_x, src_ptr=x.unsafe_ptr())
        self.ctx.synchronize()
        _ = x^

    def launch(mut self) raises:
        self.ctx.enqueue_function[max_pool_1d](
            Int64(self.length), Int64(self.out_length), self.dev_x, self.dev_y,
            grid_dim=self.rows, block_dim=BLOCK,
        )

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.bin", self.y)
