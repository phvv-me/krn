"""KernelBench level 1, problem 66 in Mojo: a 3D convolution with stride 1, no padding, dilation 1 and one group, of NCDHW inputs and OIDHW weights, as
an implicit GEMM of output voxels by output channels over the reduction (input channel, kernel depth, row and column). On Apple GPUs four simdgroups
compute 64 by 64 blocks, each 16-row reduction step gathered into threadgroup memory through a table built in setup and multiplied as 8 by 8 simdgroup
matrices. Other targets run the direct kernel."""

from std.ffi import external_call
from std.math import ceildiv
from std.memory import AddressSpace
from std.sys import size_of
from max.gpu import block_idx, global_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.host.info import get_gpu_target
from max.gpu.sync import barrier
from layout import row_major
from layout.tile_tensor import stack_allocation

comptime BLOCK = 256


def conv3d(
    n: Int64, cin: Int64, cout: Int64, d: Int64, h: Int64, w: Int64, kd: Int64, kh: Int64, kw: Int64,
    x: Pointer[Float32, MutAnyOrigin], wt: Pointer[Float32, MutAnyOrigin], y: Pointer[Float32, MutAnyOrigin],
):
    var big_cin = Int(cin)
    var big_cout = Int(cout)
    var big_d = Int(d)
    var big_h = Int(h)
    var big_w = Int(w)
    var big_kd = Int(kd)
    var big_kh = Int(kh)
    var big_kw = Int(kw)
    var od = big_d - big_kd + 1
    var oh = big_h - big_kh + 1
    var ow = big_w - big_kw + 1
    var idx = Int(global_idx.x)
    if idx < Int(n) * big_cout * od * oh * ow:
        var ox = idx % ow
        var oy = (idx // ow) % oh
        var oz = (idx // (ow * oh)) % od
        var co = (idx // (ow * oh * od)) % big_cout
        var img = idx // (ow * oh * od * big_cout)
        var acc = Float32(0)
        for ci in range(big_cin):
            for p in range(big_kd):
                for u in range(big_kh):
                    for v in range(big_kw):
                        acc += x[unsafe_offset=(((img * big_cin + ci) * big_d + oz + p) * big_h + oy + u) * big_w + ox + v] * wt[unsafe_offset=(((co * big_cin + ci) * big_kd + p) * big_kh + u) * big_kw + v]
        y[unsafe_offset=idx] = acc


comptime PIXELS = 64
comptime CHANNELS = 64
comptime STEP = 16
comptime STAGE = 68
comptime SUB = 32
comptime FRAG_T = SIMD[DType.float32, 64]


def fragment(src: Pointer[Float32, MutAnyOrigin], ld: Int, x: Int, y: Int) -> FRAG_T:
    var device = src.address_space_cast[AddressSpace.GLOBAL]()
    return external_call["air.simdgroup_matrix_8x8_load.v64f32.p1f32", FRAG_T](
        device, SIMD[DType.int64, 2](Int64(8), Int64(ld)), SIMD[DType.int64, 2](Int64(ld), Int64(1)),
        SIMD[DType.int64, 2](Int64(x), Int64(y))
    )


def fragment_shared(src: Pointer[Float32, MutUntrackedOrigin, address_space=AddressSpace.SHARED], ld: Int, x: Int, y: Int) -> FRAG_T:
    return external_call["air.simdgroup_matrix_8x8_load.v64f32.p3f32", FRAG_T](
        src, SIMD[DType.int64, 2](Int64(ld), Int64(8)), SIMD[DType.int64, 2](Int64(1), Int64(ld)),
        SIMD[DType.int64, 2](Int64(x), Int64(y))
    )


def store_shared(frag: FRAG_T, dst: Pointer[Float32, MutUntrackedOrigin, address_space=AddressSpace.SHARED], ld: Int, x: Int, y: Int):
    external_call["air.simdgroup_matrix_8x8_store.v64f32.p3f32", NoneType](
        frag, dst, SIMD[DType.int64, 2](Int64(8), Int64(ld)), SIMD[DType.int64, 2](Int64(ld), Int64(1)),
        SIMD[DType.int64, 2](Int64(x), Int64(y))
    )


def multiply_accumulate(a: FRAG_T, b: FRAG_T, c: FRAG_T) -> FRAG_T:
    return external_call["air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32", FRAG_T](a, b, c)


def conv_gemm(
    pixels: Int64, plane: Int64, oh: Int64, ow: Int64, depth: Int64, height: Int64, width: Int64,
    cin: Int64, cout: Int64, stride_d: Int64, stride_h: Int64, stride_w: Int64,
    reduce: Int64, kpad: Int64, cpad: Int64,
    x: Pointer[Float32, MutAnyOrigin], wp: Pointer[Float32, MutAnyOrigin], tab: Pointer[Int32, MutAnyOrigin],
    y: Pointer[Float32, MutAnyOrigin],
):
    var t = Int(thread_idx.x)
    var sg = t // 32
    var lane = t % 32
    var r0 = SUB * (sg % 2)
    var c0 = SUB * (sg // 2)
    var p0 = Int(block_idx.x) * PIXELS
    var m0 = Int(block_idx.y) * CHANNELS
    var n_pix = Int(pixels)
    var n_plane = Int(plane)
    var n_oh = Int(oh)
    var n_ow = Int(ow)
    var n_d = Int(depth)
    var n_h = Int(height)
    var n_w = Int(width)
    var n_cin = Int(cin)
    var n_cout = Int(cout)
    var n_red = Int(reduce)
    var n_kpad = Int(kpad)
    var n_cpad = Int(cpad)
    var bn = t % PIXELS
    var p = p0 + bn
    var img = p // n_plane
    var q = p % n_plane
    var z = q // (n_oh * n_ow)
    var rest = q % (n_oh * n_ow)
    var base = img * n_cin * n_d * n_h * n_w + z * Int(stride_d) * n_h * n_w
    base += (rest // n_ow) * Int(stride_h) * n_w + (rest % n_ow) * Int(stride_w)
    var stage = stack_allocation[dtype=DType.float32, address_space=.SHARED](row_major[STEP * STAGE]())
    var sp = stage.ptr
    var c00 = FRAG_T(0)
    var c01 = FRAG_T(0)
    var c02 = FRAG_T(0)
    var c03 = FRAG_T(0)
    var c10 = FRAG_T(0)
    var c11 = FRAG_T(0)
    var c12 = FRAG_T(0)
    var c13 = FRAG_T(0)
    var c20 = FRAG_T(0)
    var c21 = FRAG_T(0)
    var c22 = FRAG_T(0)
    var c23 = FRAG_T(0)
    var c30 = FRAG_T(0)
    var c31 = FRAG_T(0)
    var c32 = FRAG_T(0)
    var c33 = FRAG_T(0)
    for k0 in range(0, n_kpad, STEP):
        for r in range(8):
            var e = t + 128 * r
            var bk = e // PIXELS
            var kg = k0 + bk
            var v = Float32(0)
            if p < n_pix and kg < n_red:
                v = x[unsafe_offset=base + Int(tab[unsafe_offset=kg])]
            sp[bn + bk * STAGE] = v
        barrier()
        var px0_0 = fragment_shared(sp, STAGE, r0 + 0, 0)
        var px1_0 = fragment_shared(sp, STAGE, r0 + 8, 0)
        var px2_0 = fragment_shared(sp, STAGE, r0 + 16, 0)
        var px3_0 = fragment_shared(sp, STAGE, r0 + 24, 0)
        var wt0_0 = fragment(wp, n_cpad, k0 + 0, m0 + c0 + 0)
        var wt1_0 = fragment(wp, n_cpad, k0 + 0, m0 + c0 + 8)
        var wt2_0 = fragment(wp, n_cpad, k0 + 0, m0 + c0 + 16)
        var wt3_0 = fragment(wp, n_cpad, k0 + 0, m0 + c0 + 24)
        c00 = multiply_accumulate(wt0_0, px0_0, c00)
        c01 = multiply_accumulate(wt1_0, px0_0, c01)
        c02 = multiply_accumulate(wt2_0, px0_0, c02)
        c03 = multiply_accumulate(wt3_0, px0_0, c03)
        c10 = multiply_accumulate(wt0_0, px1_0, c10)
        c11 = multiply_accumulate(wt1_0, px1_0, c11)
        c12 = multiply_accumulate(wt2_0, px1_0, c12)
        c13 = multiply_accumulate(wt3_0, px1_0, c13)
        c20 = multiply_accumulate(wt0_0, px2_0, c20)
        c21 = multiply_accumulate(wt1_0, px2_0, c21)
        c22 = multiply_accumulate(wt2_0, px2_0, c22)
        c23 = multiply_accumulate(wt3_0, px2_0, c23)
        c30 = multiply_accumulate(wt0_0, px3_0, c30)
        c31 = multiply_accumulate(wt1_0, px3_0, c31)
        c32 = multiply_accumulate(wt2_0, px3_0, c32)
        c33 = multiply_accumulate(wt3_0, px3_0, c33)
        var px0_8 = fragment_shared(sp, STAGE, r0 + 0, 8)
        var px1_8 = fragment_shared(sp, STAGE, r0 + 8, 8)
        var px2_8 = fragment_shared(sp, STAGE, r0 + 16, 8)
        var px3_8 = fragment_shared(sp, STAGE, r0 + 24, 8)
        var wt0_8 = fragment(wp, n_cpad, k0 + 8, m0 + c0 + 0)
        var wt1_8 = fragment(wp, n_cpad, k0 + 8, m0 + c0 + 8)
        var wt2_8 = fragment(wp, n_cpad, k0 + 8, m0 + c0 + 16)
        var wt3_8 = fragment(wp, n_cpad, k0 + 8, m0 + c0 + 24)
        c00 = multiply_accumulate(wt0_8, px0_8, c00)
        c01 = multiply_accumulate(wt1_8, px0_8, c01)
        c02 = multiply_accumulate(wt2_8, px0_8, c02)
        c03 = multiply_accumulate(wt3_8, px0_8, c03)
        c10 = multiply_accumulate(wt0_8, px1_8, c10)
        c11 = multiply_accumulate(wt1_8, px1_8, c11)
        c12 = multiply_accumulate(wt2_8, px1_8, c12)
        c13 = multiply_accumulate(wt3_8, px1_8, c13)
        c20 = multiply_accumulate(wt0_8, px2_8, c20)
        c21 = multiply_accumulate(wt1_8, px2_8, c21)
        c22 = multiply_accumulate(wt2_8, px2_8, c22)
        c23 = multiply_accumulate(wt3_8, px2_8, c23)
        c30 = multiply_accumulate(wt0_8, px3_8, c30)
        c31 = multiply_accumulate(wt1_8, px3_8, c31)
        c32 = multiply_accumulate(wt2_8, px3_8, c32)
        c33 = multiply_accumulate(wt3_8, px3_8, c33)
        barrier()
    store_shared(c00, sp, 32, 0, 8 * sg)
    barrier()
    for r in range(2):
        var e = lane + 32 * r
        var ii = e // 8
        var jj = e % 8
        var pix = p0 + r0 + 0 + jj
        var co = m0 + c0 + 0 + ii
        if pix < n_pix and co < n_cout:
            var img2 = pix // n_plane
            var q2 = pix % n_plane
            y[unsafe_offset=q2 + n_plane * (co + n_cout * img2)] = sp[jj * 32 + 8 * sg + ii]
    barrier()
    store_shared(c01, sp, 32, 0, 8 * sg)
    barrier()
    for r in range(2):
        var e = lane + 32 * r
        var ii = e // 8
        var jj = e % 8
        var pix = p0 + r0 + 0 + jj
        var co = m0 + c0 + 8 + ii
        if pix < n_pix and co < n_cout:
            var img2 = pix // n_plane
            var q2 = pix % n_plane
            y[unsafe_offset=q2 + n_plane * (co + n_cout * img2)] = sp[jj * 32 + 8 * sg + ii]
    barrier()
    store_shared(c02, sp, 32, 0, 8 * sg)
    barrier()
    for r in range(2):
        var e = lane + 32 * r
        var ii = e // 8
        var jj = e % 8
        var pix = p0 + r0 + 0 + jj
        var co = m0 + c0 + 16 + ii
        if pix < n_pix and co < n_cout:
            var img2 = pix // n_plane
            var q2 = pix % n_plane
            y[unsafe_offset=q2 + n_plane * (co + n_cout * img2)] = sp[jj * 32 + 8 * sg + ii]
    barrier()
    store_shared(c03, sp, 32, 0, 8 * sg)
    barrier()
    for r in range(2):
        var e = lane + 32 * r
        var ii = e // 8
        var jj = e % 8
        var pix = p0 + r0 + 0 + jj
        var co = m0 + c0 + 24 + ii
        if pix < n_pix and co < n_cout:
            var img2 = pix // n_plane
            var q2 = pix % n_plane
            y[unsafe_offset=q2 + n_plane * (co + n_cout * img2)] = sp[jj * 32 + 8 * sg + ii]
    barrier()
    store_shared(c10, sp, 32, 0, 8 * sg)
    barrier()
    for r in range(2):
        var e = lane + 32 * r
        var ii = e // 8
        var jj = e % 8
        var pix = p0 + r0 + 8 + jj
        var co = m0 + c0 + 0 + ii
        if pix < n_pix and co < n_cout:
            var img2 = pix // n_plane
            var q2 = pix % n_plane
            y[unsafe_offset=q2 + n_plane * (co + n_cout * img2)] = sp[jj * 32 + 8 * sg + ii]
    barrier()
    store_shared(c11, sp, 32, 0, 8 * sg)
    barrier()
    for r in range(2):
        var e = lane + 32 * r
        var ii = e // 8
        var jj = e % 8
        var pix = p0 + r0 + 8 + jj
        var co = m0 + c0 + 8 + ii
        if pix < n_pix and co < n_cout:
            var img2 = pix // n_plane
            var q2 = pix % n_plane
            y[unsafe_offset=q2 + n_plane * (co + n_cout * img2)] = sp[jj * 32 + 8 * sg + ii]
    barrier()
    store_shared(c12, sp, 32, 0, 8 * sg)
    barrier()
    for r in range(2):
        var e = lane + 32 * r
        var ii = e // 8
        var jj = e % 8
        var pix = p0 + r0 + 8 + jj
        var co = m0 + c0 + 16 + ii
        if pix < n_pix and co < n_cout:
            var img2 = pix // n_plane
            var q2 = pix % n_plane
            y[unsafe_offset=q2 + n_plane * (co + n_cout * img2)] = sp[jj * 32 + 8 * sg + ii]
    barrier()
    store_shared(c13, sp, 32, 0, 8 * sg)
    barrier()
    for r in range(2):
        var e = lane + 32 * r
        var ii = e // 8
        var jj = e % 8
        var pix = p0 + r0 + 8 + jj
        var co = m0 + c0 + 24 + ii
        if pix < n_pix and co < n_cout:
            var img2 = pix // n_plane
            var q2 = pix % n_plane
            y[unsafe_offset=q2 + n_plane * (co + n_cout * img2)] = sp[jj * 32 + 8 * sg + ii]
    barrier()
    store_shared(c20, sp, 32, 0, 8 * sg)
    barrier()
    for r in range(2):
        var e = lane + 32 * r
        var ii = e // 8
        var jj = e % 8
        var pix = p0 + r0 + 16 + jj
        var co = m0 + c0 + 0 + ii
        if pix < n_pix and co < n_cout:
            var img2 = pix // n_plane
            var q2 = pix % n_plane
            y[unsafe_offset=q2 + n_plane * (co + n_cout * img2)] = sp[jj * 32 + 8 * sg + ii]
    barrier()
    store_shared(c21, sp, 32, 0, 8 * sg)
    barrier()
    for r in range(2):
        var e = lane + 32 * r
        var ii = e // 8
        var jj = e % 8
        var pix = p0 + r0 + 16 + jj
        var co = m0 + c0 + 8 + ii
        if pix < n_pix and co < n_cout:
            var img2 = pix // n_plane
            var q2 = pix % n_plane
            y[unsafe_offset=q2 + n_plane * (co + n_cout * img2)] = sp[jj * 32 + 8 * sg + ii]
    barrier()
    store_shared(c22, sp, 32, 0, 8 * sg)
    barrier()
    for r in range(2):
        var e = lane + 32 * r
        var ii = e // 8
        var jj = e % 8
        var pix = p0 + r0 + 16 + jj
        var co = m0 + c0 + 16 + ii
        if pix < n_pix and co < n_cout:
            var img2 = pix // n_plane
            var q2 = pix % n_plane
            y[unsafe_offset=q2 + n_plane * (co + n_cout * img2)] = sp[jj * 32 + 8 * sg + ii]
    barrier()
    store_shared(c23, sp, 32, 0, 8 * sg)
    barrier()
    for r in range(2):
        var e = lane + 32 * r
        var ii = e // 8
        var jj = e % 8
        var pix = p0 + r0 + 16 + jj
        var co = m0 + c0 + 24 + ii
        if pix < n_pix and co < n_cout:
            var img2 = pix // n_plane
            var q2 = pix % n_plane
            y[unsafe_offset=q2 + n_plane * (co + n_cout * img2)] = sp[jj * 32 + 8 * sg + ii]
    barrier()
    store_shared(c30, sp, 32, 0, 8 * sg)
    barrier()
    for r in range(2):
        var e = lane + 32 * r
        var ii = e // 8
        var jj = e % 8
        var pix = p0 + r0 + 24 + jj
        var co = m0 + c0 + 0 + ii
        if pix < n_pix and co < n_cout:
            var img2 = pix // n_plane
            var q2 = pix % n_plane
            y[unsafe_offset=q2 + n_plane * (co + n_cout * img2)] = sp[jj * 32 + 8 * sg + ii]
    barrier()
    store_shared(c31, sp, 32, 0, 8 * sg)
    barrier()
    for r in range(2):
        var e = lane + 32 * r
        var ii = e // 8
        var jj = e % 8
        var pix = p0 + r0 + 24 + jj
        var co = m0 + c0 + 8 + ii
        if pix < n_pix and co < n_cout:
            var img2 = pix // n_plane
            var q2 = pix % n_plane
            y[unsafe_offset=q2 + n_plane * (co + n_cout * img2)] = sp[jj * 32 + 8 * sg + ii]
    barrier()
    store_shared(c32, sp, 32, 0, 8 * sg)
    barrier()
    for r in range(2):
        var e = lane + 32 * r
        var ii = e // 8
        var jj = e % 8
        var pix = p0 + r0 + 24 + jj
        var co = m0 + c0 + 16 + ii
        if pix < n_pix and co < n_cout:
            var img2 = pix // n_plane
            var q2 = pix % n_plane
            y[unsafe_offset=q2 + n_plane * (co + n_cout * img2)] = sp[jj * 32 + 8 * sg + ii]
    barrier()
    store_shared(c33, sp, 32, 0, 8 * sg)
    barrier()
    for r in range(2):
        var e = lane + 32 * r
        var ii = e // 8
        var jj = e % 8
        var pix = p0 + r0 + 24 + jj
        var co = m0 + c0 + 24 + ii
        if pix < n_pix and co < n_cout:
            var img2 = pix // n_plane
            var q2 = pix % n_plane
            y[unsafe_offset=q2 + n_plane * (co + n_cout * img2)] = sp[jj * 32 + 8 * sg + ii]
    barrier()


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
    var d: Int
    var h: Int
    var w: Int
    var kd: Int
    var kh: Int
    var kw: Int
    var total: Int
    var y: List[Float32]
    var dev_x: DeviceBuffer[DType.float32]
    var dev_w: DeviceBuffer[DType.float32]
    var dev_y: DeviceBuffer[DType.float32]

    var g_depth: Int
    var g_height: Int
    var g_width: Int
    var g_sd: Int
    var g_sh: Int
    var g_sw: Int
    var g_oh: Int
    var g_ow: Int
    var g_plane: Int
    var g_pixels: Int
    var g_kg: Int
    var g_kpad: Int
    var g_cpad: Int
    var dev_wp: DeviceBuffer[DType.float32]
    var dev_tab: DeviceBuffer[DType.int32]
    def __init__(out self, work: String, constants: Dict[String, String]) raises:
        self.ctx = DeviceContext()
        self.n = Int(String(constants["batch"]))
        self.cin = Int(String(constants["in_channels"]))
        self.cout = Int(String(constants["out_channels"]))
        self.d = Int(String(constants["depth"]))
        self.h = Int(String(constants["height"]))
        self.w = Int(String(constants["width"]))
        self.kd = Int(String(constants["kernel_d"]))
        self.kh = Int(String(constants["kernel_h"]))
        self.kw = Int(String(constants["kernel_w"]))
        self.total = self.n * self.cout * (self.d - self.kd + 1) * (self.h - self.kh + 1) * (self.w - self.kw + 1)
        var count_x = self.n * self.cin * self.d * self.h * self.w
        var count_w = self.cout * self.cin * self.kd * self.kh * self.kw
        self.dev_x = self.ctx.enqueue_create_buffer[DType.float32](count_x)
        self.dev_w = self.ctx.enqueue_create_buffer[DType.float32](count_w)
        self.dev_y = self.ctx.enqueue_create_buffer[DType.float32](self.total)
        self.y = List[Float32](length=self.total, fill=Float32(0))
        var x = load[DType.float32](work + "/in/x.bin", count_x)
        var w = load[DType.float32](work + "/in/w.bin", count_w)
        self.ctx.enqueue_copy(dst_buf=self.dev_x, src_ptr=x.unsafe_ptr())
        self.ctx.enqueue_copy(dst_buf=self.dev_w, src_ptr=w.unsafe_ptr())
        self.ctx.synchronize()
        var g_d = self.d
        var g_h = self.h
        var g_w = self.w
        var g_kd = self.kd
        var g_kh = self.kh
        var g_kw = self.kw
        var g_od = (g_d - 1 * (g_kd - 1) - 1) // 1 + 1
        var g_oh = (g_h - 1 * (g_kh - 1) - 1) // 1 + 1
        var g_ow = (g_w - 1 * (g_kw - 1) - 1) // 1 + 1
        self.g_depth = g_d
        self.g_height = g_h
        self.g_width = g_w
        self.g_sd = 1
        self.g_sh = 1
        self.g_sw = 1
        self.g_oh = g_oh
        self.g_ow = g_ow
        self.g_plane = g_od * g_oh * g_ow
        self.g_pixels = self.n * self.g_plane
        self.g_kg = self.cin * g_kd * g_kh * g_kw
        self.g_kpad = ceildiv(self.g_kg, 16) * 16
        self.g_cpad = ceildiv(self.cout, 64) * 64
        self.dev_wp = self.ctx.enqueue_create_buffer[DType.float32](self.g_kpad * self.g_cpad)
        self.dev_tab = self.ctx.enqueue_create_buffer[DType.int32](self.g_kpad)
        var wp = List[Float32](length=self.g_kpad * self.g_cpad, fill=Float32(0))
        for co in range(self.cout):
            for kg in range(self.g_kg):
                wp[kg * self.g_cpad + co] = w[co * self.g_kg + kg]
        var tab = List[Int32](length=self.g_kpad, fill=Int32(0))
        for kg in range(self.g_kg):
            var ch = kg // (g_kd * g_kh * g_kw)
            var rest = kg % (g_kd * g_kh * g_kw)
            var uz = rest // (g_kh * g_kw)
            var rest2 = rest % (g_kh * g_kw)
            var uy = rest2 // g_kw
            var ux = rest2 % g_kw
            tab[kg] = Int32(ch * g_d * g_h * g_w + uz * 1 * g_h * g_w + uy * 1 * g_w + ux * 1)
        self.ctx.enqueue_copy(dst_buf=self.dev_wp, src_ptr=wp.unsafe_ptr())
        self.ctx.enqueue_copy(dst_buf=self.dev_tab, src_ptr=tab.unsafe_ptr())
        self.ctx.synchronize()
        _ = x^
        _ = w^

    def launch(mut self) raises:
        comptime if get_gpu_target().is_apple_gpu():
            self.ctx.enqueue_function[conv_gemm](
                Int64(self.g_pixels), Int64(self.g_plane), Int64(self.g_oh), Int64(self.g_ow),
                Int64(self.g_depth), Int64(self.g_height), Int64(self.g_width), Int64(self.cin), Int64(self.cout),
                Int64(self.g_sd), Int64(self.g_sh), Int64(self.g_sw), Int64(self.g_kg), Int64(self.g_kpad),
                Int64(self.g_cpad), self.dev_x, self.dev_wp, self.dev_tab, self.dev_y,
                grid_dim=(ceildiv(self.g_pixels, PIXELS), ceildiv(self.cout, CHANNELS)), block_dim=128,
            )
        else:
            self.ctx.enqueue_function[conv3d](
                Int64(self.n), Int64(self.cin), Int64(self.cout), Int64(self.d), Int64(self.h), Int64(self.w),
                Int64(self.kd), Int64(self.kh), Int64(self.kw), self.dev_x, self.dev_w, self.dev_y,
                grid_dim=ceildiv(self.total, BLOCK), block_dim=BLOCK,
            )

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.bin", self.y)
