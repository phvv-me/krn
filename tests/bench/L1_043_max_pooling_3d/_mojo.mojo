"""KernelBench level 1, problem 43 in Mojo: 3D max pooling, one thread per output element. Each output takes the maximum of its 27 dilated
taps, unrolled at compile time, and a tap that falls in the padding is skipped, so the padding never wins. Output sizes follow
Dumoulin and Visin, "A guide to convolution arithmetic for deep learning", 2016. Float32 throughout."""

from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from std.math import ceildiv, inf
from std.sys import size_of

comptime BLOCK = 256
comptime KERNEL = 3
comptime STRIDE = 2
comptime PADDING = 1
comptime DILATION = 3
comptime FLOOR = -inf[DType.float32]()  # the identity of max, so the first in-range tap always replaces it


def max_pool_3d(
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
        var n_od = Int(out_depth)
        var n_oh = Int(out_height)
        var n_ow = Int(out_width)
        var volume_out = n_od * n_oh * n_ow
        var base = (t // volume_out) * n_d * n_h * n_w
        var rest = t % volume_out
        var od = rest // (n_oh * n_ow)
        var oh = (rest // n_ow) % n_oh
        var ow = rest % n_ow
        var m = FLOOR
        comptime for a in range(KERNEL):
            var iz = od * STRIDE - PADDING + a * DILATION
            comptime for b in range(KERNEL):
                var ih = oh * STRIDE - PADDING + b * DILATION
                comptime for c in range(KERNEL):
                    var iw = ow * STRIDE - PADDING + c * DILATION
                    if iz >= 0 and iz < n_d and ih >= 0 and ih < n_h and iw >= 0 and iw < n_w:
                        m = max(m, x[unsafe_offset=base + (iz * n_h + ih) * n_w + iw])
        y[unsafe_offset=t] = m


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


def out_size(n: Int) -> Int:
    return (n + 2 * PADDING - DILATION * (KERNEL - 1) - 1) // STRIDE + 1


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
        self.depth = Int(String(constants["dim1"]))
        self.height = Int(String(constants["dim2"]))
        self.width = Int(String(constants["dim3"]))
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
        self.ctx.enqueue_function[max_pool_3d](
            Int64(self.depth), Int64(self.height), Int64(self.width),
            Int64(self.out_depth), Int64(self.out_height), Int64(self.out_width), Int64(outputs),
            self.dev_x, self.dev_y, grid_dim=ceildiv(outputs, BLOCK), block_dim=BLOCK,
        )

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.bin", self.y)
