"""KernelBench level 1, problem 85 in Mojo: a depthwise 2D convolution with stride 1, no padding, dilation 1 and one filter per channel, of
NCHW inputs and weights of shape channels by 1 by kernel_h by kernel_w, over a non-square plane with an asymmetric 3 by 7 kernel. One
thread per output element sums the kernel taps of its own channel, a direct stencil with no reduction over channels."""

from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from std.math import ceildiv
from std.sys import size_of

comptime BLOCK = 256
comptime STRIDE_H = 1
comptime STRIDE_W = 1
comptime PAD_H = 0
comptime PAD_W = 0
comptime DIL_H = 1
comptime DIL_W = 1


def out_extent(size: Int, kernel: Int, stride: Int, pad: Int, dil: Int) -> Int:
    return (size + 2 * pad - dil * (kernel - 1) - 1) // stride + 1


def depthwise2d(
    n: Int64, c: Int64, mult: Int64, h: Int64, w: Int64, kh: Int64, kw: Int64,
    x: Pointer[Float32, MutAnyOrigin], wt: Pointer[Float32, MutAnyOrigin], y: Pointer[Float32, MutAnyOrigin],
):
    var big_c = Int(c)
    var big_m = Int(mult)
    var out_c = big_c * big_m
    var big_h = Int(h)
    var big_w = Int(w)
    var big_kh = Int(kh)
    var big_kw = Int(kw)
    var oh = out_extent(big_h, big_kh, STRIDE_H, PAD_H, DIL_H)
    var ow = out_extent(big_w, big_kw, STRIDE_W, PAD_W, DIL_W)
    var idx = Int(global_idx.x)
    if idx < Int(n) * out_c * oh * ow:
        var ox = idx % ow
        var oy = (idx // ow) % oh
        var oc = (idx // (ow * oh)) % out_c
        var ch = oc // big_m
        var img = idx // (ow * oh * out_c)
        var acc = Float32(0)
        for u in range(big_kh):
            var iy = oy * STRIDE_H - PAD_H + u * DIL_H
            if iy >= 0 and iy < big_h:
                for v in range(big_kw):
                    var ix = ox * STRIDE_W - PAD_W + v * DIL_W
                    if ix >= 0 and ix < big_w:
                        acc += x[unsafe_offset=((img * big_c + ch) * big_h + iy) * big_w + ix] * wt[unsafe_offset=(oc * big_kh + u) * big_kw + v]
        y[unsafe_offset=idx] = acc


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
    var c: Int
    var mult: Int
    var h: Int
    var w: Int
    var kh: Int
    var kw: Int
    var total: Int
    var y: List[Float32]
    var dev_x: DeviceBuffer[DType.float32]
    var dev_w: DeviceBuffer[DType.float32]
    var dev_y: DeviceBuffer[DType.float32]

    def __init__(out self, work: String, constants: Dict[String, String]) raises:
        self.ctx = DeviceContext()
        self.n = Int(String(constants["batch"]))
        self.c = Int(String(constants["channels"]))
        self.mult = Int(String(constants["multiplier"]))
        self.h = Int(String(constants["height"]))
        self.w = Int(String(constants["width"]))
        self.kh = Int(String(constants["kernel_h"]))
        self.kw = Int(String(constants["kernel_w"]))
        var oh = out_extent(self.h, self.kh, STRIDE_H, PAD_H, DIL_H)
        var ow = out_extent(self.w, self.kw, STRIDE_W, PAD_W, DIL_W)
        self.total = self.n * self.c * self.mult * oh * ow
        var count_x = self.n * self.c * self.h * self.w
        var count_w = self.c * self.mult * self.kh * self.kw
        self.dev_x = self.ctx.enqueue_create_buffer[DType.float32](count_x)
        self.dev_w = self.ctx.enqueue_create_buffer[DType.float32](count_w)
        self.dev_y = self.ctx.enqueue_create_buffer[DType.float32](self.total)
        self.y = List[Float32](length=self.total, fill=Float32(0))
        var x = load[DType.float32](work + "/in/x.bin", count_x)
        var w = load[DType.float32](work + "/in/w.bin", count_w)
        self.ctx.enqueue_copy(dst_buf=self.dev_x, src_ptr=x.unsafe_ptr())
        self.ctx.enqueue_copy(dst_buf=self.dev_w, src_ptr=w.unsafe_ptr())
        self.ctx.synchronize()
        _ = x^
        _ = w^

    def launch(mut self) raises:
        self.ctx.enqueue_function[depthwise2d](
            Int64(self.n), Int64(self.c), Int64(self.mult), Int64(self.h), Int64(self.w), Int64(self.kh), Int64(self.kw),
            self.dev_x, self.dev_w, self.dev_y, grid_dim=ceildiv(self.total, BLOCK), block_dim=BLOCK,
        )

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.bin", self.y)
