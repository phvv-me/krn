"""KernelBench level 1, problem 86 in Mojo: a depthwise separable 2D convolution, a depthwise 3 by 3 stage with stride 1 and padding 1, then a
pointwise 1 by 1 stage to the output channels. The depthwise stage is a direct stencil with one thread per element, and the pointwise
stage is the tiled GEMM of problem 87, one 16 by 16 tile per image of the output channels by the pixels, both written as two kernels
on one stream."""

from max.gpu import block_idx, global_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.sync import barrier
from layout import row_major
from layout.tile_tensor import stack_allocation
from std.math import ceildiv
from std.sys import size_of

comptime BLOCK = 256
comptime TILE = 16
comptime STRIDE_H = 1
comptime STRIDE_W = 1
comptime PAD_H = 1
comptime PAD_W = 1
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


def pointwise(
    cout: Int64, cin: Int64, hw: Int64,
    wt: Pointer[Float32, MutAnyOrigin], x: Pointer[Float32, MutAnyOrigin], y: Pointer[Float32, MutAnyOrigin],
):
    var big_cout = Int(cout)
    var big_cin = Int(cin)
    var big_hw = Int(hw)
    var img = Int(block_idx.z)
    var x_base = img * big_cin * big_hw
    var y_base = img * big_cout * big_hw
    var a_tile = stack_allocation[dtype=DType.float32, address_space=.SHARED](row_major[TILE, TILE]())
    var b_tile = stack_allocation[dtype=DType.float32, address_space=.SHARED](row_major[TILE, TILE]())
    var ty = Int(thread_idx.y)
    var tx = Int(thread_idx.x)
    var row = Int(block_idx.y) * TILE + ty
    var col = Int(block_idx.x) * TILE + tx
    var acc = Float32(0)
    for k0 in range(0, big_cin, TILE):
        a_tile[ty, tx] = wt[unsafe_offset=row * big_cin + k0 + tx] if row < big_cout and k0 + tx < big_cin else Float32(0)
        b_tile[ty, tx] = x[unsafe_offset=x_base + (k0 + ty) * big_hw + col] if k0 + ty < big_cin and col < big_hw else Float32(0)
        barrier()
        for kk in range(TILE):
            acc += a_tile[ty, kk] * b_tile[kk, tx]
        barrier()
    if row < big_cout and col < big_hw:
        y[unsafe_offset=y_base + row * big_hw + col] = acc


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
    var cout: Int
    var h: Int
    var w: Int
    var k: Int
    var total: Int
    var y: List[Float32]
    var dev_x: DeviceBuffer[DType.float32]
    var dev_dw: DeviceBuffer[DType.float32]
    var dev_pw: DeviceBuffer[DType.float32]
    var dev_mid: DeviceBuffer[DType.float32]
    var dev_y: DeviceBuffer[DType.float32]

    def __init__(out self, work: String, constants: Dict[String, String]) raises:
        self.ctx = DeviceContext()
        self.n = Int(String(constants["batch"]))
        self.c = Int(String(constants["channels"]))
        self.mult = Int(String(constants["multiplier"]))
        self.cout = Int(String(constants["out_channels"]))
        self.h = Int(String(constants["height"]))
        self.w = Int(String(constants["width"]))
        self.k = Int(String(constants["kernel"]))
        var oh = out_extent(self.h, self.k, STRIDE_H, PAD_H, DIL_H)
        var ow = out_extent(self.w, self.k, STRIDE_W, PAD_W, DIL_W)
        self.total = self.n * self.cout * oh * ow
        var count_x = self.n * self.c * self.h * self.w
        var count_dw = self.c * self.mult * self.k * self.k
        var count_pw = self.cout * self.c * self.mult
        self.dev_x = self.ctx.enqueue_create_buffer[DType.float32](count_x)
        self.dev_dw = self.ctx.enqueue_create_buffer[DType.float32](count_dw)
        self.dev_pw = self.ctx.enqueue_create_buffer[DType.float32](count_pw)
        self.dev_mid = self.ctx.enqueue_create_buffer[DType.float32](self.n * self.c * self.mult * oh * ow)
        self.dev_y = self.ctx.enqueue_create_buffer[DType.float32](self.total)
        self.y = List[Float32](length=self.total, fill=Float32(0))
        var x = load[DType.float32](work + "/in/x.bin", count_x)
        var dw = load[DType.float32](work + "/in/depthwise.bin", count_dw)
        var pw = load[DType.float32](work + "/in/pointwise.bin", count_pw)
        self.ctx.enqueue_copy(dst_buf=self.dev_x, src_ptr=x.unsafe_ptr())
        self.ctx.enqueue_copy(dst_buf=self.dev_dw, src_ptr=dw.unsafe_ptr())
        self.ctx.enqueue_copy(dst_buf=self.dev_pw, src_ptr=pw.unsafe_ptr())
        self.ctx.synchronize()
        _ = x^
        _ = dw^
        _ = pw^

    def launch(mut self) raises:
        var oh = out_extent(self.h, self.k, STRIDE_H, PAD_H, DIL_H)
        var ow = out_extent(self.w, self.k, STRIDE_W, PAD_W, DIL_W)
        self.ctx.enqueue_function[depthwise2d](
            Int64(self.n), Int64(self.c), Int64(self.mult), Int64(self.h), Int64(self.w), Int64(self.k), Int64(self.k),
            self.dev_x, self.dev_dw, self.dev_mid, grid_dim=ceildiv(self.n * self.c * self.mult * oh * ow, BLOCK), block_dim=BLOCK,
        )
        var hw = oh * ow
        self.ctx.enqueue_function[pointwise](
            Int64(self.cout), Int64(self.c * self.mult), Int64(hw), self.dev_pw, self.dev_mid, self.dev_y,
            grid_dim=(ceildiv(hw, TILE), ceildiv(self.cout, TILE), self.n), block_dim=(TILE, TILE),
        )

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.bin", self.y)
