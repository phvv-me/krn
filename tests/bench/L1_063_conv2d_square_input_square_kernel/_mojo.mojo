"""KernelBench level 1, problem 63 in Mojo: a 2D convolution with stride 1, no padding, dilation 1 and one group, of NCHW inputs over a
square plane and OIHW weights with a square 3 by 3 kernel, as an implicit GEMM. The output channels are the rows and the output pixels
(image, row, column) the columns of a matrix product whose reduction runs over (input channel, kernel row, kernel column). A threadgroup of
16 by 16 threads computes a 64 by 64 block, each thread 4 by 4 outputs in registers; each 16-wide step of the reduction stages the weight
tile and the input tile in threadgroup memory. The host builds a table over the reduction index holding each tap's input offset and its
row and column displacement, so the gather reads the table instead of dividing per element. Float32, no im2col buffer."""

from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.sync import barrier
from layout import row_major
from layout.tile_tensor import stack_allocation
from std.math import ceildiv, fma
from std.sys import size_of

comptime TILE = 16  # threads per side of the threadgroup
comptime BLOCK = TILE * TILE  # threads per threadgroup
comptime BM = 64  # output channels per threadgroup
comptime BN = 64  # output pixels per threadgroup
comptime BK = 16  # reduction walked per step through threadgroup tiles
comptime TM = 4  # output channels per thread
comptime TN = 4  # output pixels per thread
comptime STRIDE_H = 1
comptime STRIDE_W = 1
comptime PAD_H = 0
comptime PAD_W = 0
comptime DIL_H = 1
comptime DIL_W = 1


def out_extent(size: Int, kernel: Int, stride: Int, pad: Int, dil: Int) -> Int:
    return (size + 2 * pad - dil * (kernel - 1) - 1) // stride + 1


def conv2d(
    n: Int64, cin: Int64, cout: Int64, h: Int64, w: Int64, kh: Int64, kw: Int64,
    x: Pointer[Float32, MutAnyOrigin], wt: Pointer[Float32, MutAnyOrigin], tap: Pointer[Int32, MutAnyOrigin],
    y: Pointer[Float32, MutAnyOrigin],
):
    var big_cin = Int(cin)
    var big_cout = Int(cout)
    var big_h = Int(h)
    var big_w = Int(w)
    var oh = out_extent(big_h, Int(kh), STRIDE_H, PAD_H, DIL_H)
    var ow = out_extent(big_w, Int(kw), STRIDE_W, PAD_W, DIL_W)
    var plane = oh * ow
    var pixels = Int(n) * plane
    var depth = big_cin * Int(kh) * Int(kw)
    var a_tile = stack_allocation[dtype=DType.float32, address_space=.SHARED](row_major[BK, BM]())
    var b_tile = stack_allocation[dtype=DType.float32, address_space=.SHARED](row_major[BK, BN]())
    var ty = Int(thread_idx.y)
    var tx = Int(thread_idx.x)
    var t = ty * TILE + tx
    var m0 = Int(block_idx.y) * BM
    var p0 = Int(block_idx.x) * BN
    # The 256 threads step through whole pixel columns, so this thread's column is the same in every tile row it fills; its
    # window origin is split once, outside the reduction loop.
    var bn = t % BN
    var p = p0 + bn
    var pix = Int32(p)
    var plane32 = Int32(plane)
    var ow32 = Int32(ow)
    var img = Int(pix // plane32)
    var oy = Int(pix % plane32 // ow32) * STRIDE_H - PAD_H
    var ox = Int(pix % ow32) * STRIDE_W - PAD_W
    var base = img * big_cin * big_h * big_w + oy * big_w + ox
    var acc = SIMD[DType.float32, TM * TN](0)
    var a_frag = SIMD[DType.float32, TM](0)
    var b_frag = SIMD[DType.float32, TN](0)
    for k0 in range(0, depth, BK):
        comptime for r in range(BM * BK // BLOCK):
            var e = r * BLOCK + t
            var am = e // BK
            var ak = e % BK
            var co = m0 + am
            var kr = k0 + ak
            a_tile[ak, am] = wt[unsafe_offset=co * depth + kr] if co < big_cout and kr < depth else Float32(0)
            var bk = e // BN
            var kg = k0 + bk
            var value = Float32(0)
            if p < pixels and kg < depth:
                var iy = oy + Int(tap[unsafe_offset=3 * kg + 1])
                var ix = ox + Int(tap[unsafe_offset=3 * kg + 2])
                if iy >= 0 and iy < big_h and ix >= 0 and ix < big_w:
                    value = x[unsafe_offset=base + Int(tap[unsafe_offset=3 * kg])]
            b_tile[bk, bn] = value
        barrier()
        comptime for kk in range(BK):
            comptime for i in range(TM):
                a_frag[i] = a_tile[kk, ty * TM + i]
            comptime for j in range(TN):
                b_frag[j] = b_tile[kk, tx * TN + j]
            comptime for i in range(TM):
                comptime for j in range(TN):
                    acc[i * TN + j] = fma(a_frag[i], b_frag[j], acc[i * TN + j])
        barrier()
    comptime for i in range(TM):
        comptime for j in range(TN):
            var out_co = m0 + ty * TM + i
            var out_p = p0 + tx * TN + j
            if out_co < big_cout and out_p < pixels:
                var out_pix = Int32(out_p)
                var out_img = Int(out_pix // plane32)
                var q = Int(out_pix % plane32)
                y[unsafe_offset=(out_img * big_cout + out_co) * plane + q] = acc[i * TN + j]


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
    var cin: Int
    var cout: Int
    var h: Int
    var w: Int
    var kh: Int
    var kw: Int
    var total: Int
    var y: List[Float32]
    var dev_x: DeviceBuffer[DType.float32]
    var dev_w: DeviceBuffer[DType.float32]
    var dev_tap: DeviceBuffer[DType.int32]
    var dev_y: DeviceBuffer[DType.float32]

    def __init__(out self, work: String, constants: Dict[String, String]) raises:
        self.ctx = DeviceContext()
        self.n = Int(String(constants["batch"]))
        self.cin = Int(String(constants["in_channels"]))
        self.cout = Int(String(constants["out_channels"]))
        self.h = Int(String(constants["height"]))
        self.w = Int(String(constants["width"]))
        self.kh = Int(String(constants["kernel"]))
        self.kw = self.kh
        var oh = out_extent(self.h, self.kh, STRIDE_H, PAD_H, DIL_H)
        var ow = out_extent(self.w, self.kw, STRIDE_W, PAD_W, DIL_W)
        self.total = self.n * self.cout * oh * ow
        var count_x = self.n * self.cin * self.h * self.w
        var count_w = self.cout * self.cin * self.kh * self.kw
        var depth = self.cin * self.kh * self.kw
        self.dev_x = self.ctx.enqueue_create_buffer[DType.float32](count_x)
        self.dev_w = self.ctx.enqueue_create_buffer[DType.float32](count_w)
        self.dev_tap = self.ctx.enqueue_create_buffer[DType.int32](3 * depth)
        self.dev_y = self.ctx.enqueue_create_buffer[DType.float32](self.total)
        self.y = List[Float32](length=self.total, fill=Float32(0))
        var tap = List[Int32](length=3 * depth, fill=Int32(0))
        for c in range(self.cin):
            for r in range(self.kh):
                for s in range(self.kw):
                    var k = (c * self.kh + r) * self.kw + s
                    tap[3 * k] = Int32(c * self.h * self.w + r * DIL_H * self.w + s * DIL_W)
                    tap[3 * k + 1] = Int32(r * DIL_H)
                    tap[3 * k + 2] = Int32(s * DIL_W)
        var x = load[DType.float32](work + "/in/x.bin", count_x)
        var w = load[DType.float32](work + "/in/w.bin", count_w)
        self.ctx.enqueue_copy(dst_buf=self.dev_x, src_ptr=x.unsafe_ptr())
        self.ctx.enqueue_copy(dst_buf=self.dev_w, src_ptr=w.unsafe_ptr())
        self.ctx.enqueue_copy(dst_buf=self.dev_tap, src_ptr=tap.unsafe_ptr())
        self.ctx.synchronize()
        _ = x^
        _ = w^
        _ = tap^

    def launch(mut self) raises:
        var oh = out_extent(self.h, self.kh, STRIDE_H, PAD_H, DIL_H)
        var ow = out_extent(self.w, self.kw, STRIDE_W, PAD_W, DIL_W)
        self.ctx.enqueue_function[conv2d](
            Int64(self.n), Int64(self.cin), Int64(self.cout), Int64(self.h), Int64(self.w), Int64(self.kh), Int64(self.kw),
            self.dev_x, self.dev_w, self.dev_tap, self.dev_y,
            grid_dim=(ceildiv(self.n * oh * ow, BN), ceildiv(self.cout, BM), 1), block_dim=(TILE, TILE),
        )

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.bin", self.y)
