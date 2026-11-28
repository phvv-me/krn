"""KernelBench level 1, problem 46 in Mojo: 3D average pooling, one thread per output element. Each output sums its 27 taps, unrolled at
compile time, a tap in the zero padding adds nothing, and the sum is divided by 27, as torch counts the padding (count_include_pad).
Output sizes follow Dumoulin and Visin, "A guide to convolution arithmetic for deep learning", 2016. Float32 throughout."""

from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from std.math import ceildiv
from host_files import load, store

comptime BLOCK = 256
comptime KERNEL = 3
comptime STRIDE = 2
comptime PADDING = 1


def avg_pool_3d(
    depth: Int64,
    height: Int64,
    width: Int64,
    out_depth: Int64,
    out_height: Int64,
    out_width: Int64,
    outputs: Int64,
    x: Pointer[Float32, MutAnyOrigin],
    y: Pointer[Float32, MutAnyOrigin],
):
    var t = Int(global_idx.x)
    if t < Int(outputs):
        var n_d = Int(depth)
        var n_h = Int(height)
        var n_w = Int(width)
        var n_oh = Int(out_height)
        var n_ow = Int(out_width)
        var volume_out = Int(out_depth) * n_oh * n_ow
        var base = (t // volume_out) * n_d * n_h * n_w
        var rest = t % volume_out
        var od = rest // (n_oh * n_ow)
        var oh = (rest // n_ow) % n_oh
        var ow = rest % n_ow
        var s = Float32(0)
        comptime for a in range(KERNEL):
            var iz = od * STRIDE - PADDING + a
            comptime for b in range(KERNEL):
                var ih = oh * STRIDE - PADDING + b
                comptime for c in range(KERNEL):
                    var iw = ow * STRIDE - PADDING + c
                    if iz >= 0 and iz < n_d and ih >= 0 and ih < n_h and iw >= 0 and iw < n_w:
                        s += x[unsafe_offset=base + (iz * n_h + ih) * n_w + iw]
        y[unsafe_offset=t] = s / Float32(KERNEL * KERNEL * KERNEL)


def out_size(n: Int) -> Int:
    return (n + 2 * PADDING - KERNEL) // STRIDE + 1


struct Job:
    var ctx: DeviceContext
    var planes: Int
    var depth: Int
    var height: Int
    var width: Int
    var out_depth: Int
    var out_height: Int
    var out_width: Int
    var y: List[Float32]
    var dev_x: DeviceBuffer[DType.float32]
    var dev_y: DeviceBuffer[DType.float32]

    def __init__(out self, work: String, constants: Dict[String, String]) raises:
        self.ctx = DeviceContext()
        self.planes = Int(String(constants["batch"])) * Int(String(constants["channels"]))
        self.depth = Int(String(constants["depth"]))
        self.height = Int(String(constants["height"]))
        self.width = Int(String(constants["width"]))
        self.out_depth = out_size(self.depth)
        self.out_height = out_size(self.height)
        self.out_width = out_size(self.width)
        var n_in = self.planes * self.depth * self.height * self.width
        var n_out = self.planes * self.out_depth * self.out_height * self.out_width
        self.dev_x = self.ctx.enqueue_create_buffer[DType.float32](n_in)
        self.dev_y = self.ctx.enqueue_create_buffer[DType.float32](n_out)
        self.y = List[Float32](length=n_out, fill=Float32(0))
        var x = load[DType.float32](work + "/in/x.bin", n_in)
        self.ctx.enqueue_copy(dst_buf=self.dev_x, src_ptr=x.unsafe_ptr())
        self.ctx.synchronize()
        _ = x^

    def launch(mut self) raises:
        var outputs = self.planes * self.out_depth * self.out_height * self.out_width
        self.ctx.enqueue_function[avg_pool_3d](
            Int64(self.depth), Int64(self.height), Int64(self.width),
            Int64(self.out_depth), Int64(self.out_height), Int64(self.out_width), Int64(outputs),
            self.dev_x, self.dev_y, grid_dim=ceildiv(outputs, BLOCK), block_dim=BLOCK,
        )

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.bin", self.y)
