"""KernelBench level 1, problem 80 in Mojo: a 2D convolution with stride 1, padding 2 by 4, dilation 2 by 3 and one group, of NCHW inputs and OIHW
weights, as an implicit GEMM of output pixels by output channels over the reduction (input channel, kernel row, kernel column). On Apple GPUs the
input is zero-padded in setup and four simdgroups compute 64 by 64 blocks, each 16-row reduction step gathered into threadgroup memory through a table
built in setup. Other targets run the direct kernel."""

from std.ffi import external_call
from std.math import ceildiv, fma
from std.memory import AddressSpace
from std.sys import size_of
from max.gpu import block_idx, global_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.host.info import get_gpu_target
from max.gpu.sync import barrier
from layout import row_major
from layout.tile_tensor import stack_allocation

comptime TILE = 16  # threads per side of the threadgroup
comptime BLOCK = TILE * TILE  # threads per threadgroup
comptime BM = 64  # output channels per threadgroup
comptime BN = 64  # output pixels per threadgroup
comptime BK = 16  # reduction walked per step through threadgroup tiles
comptime TM = 4  # output channels per thread
comptime TN = 4  # output pixels per thread
comptime STRIDE_H = 1
comptime STRIDE_W = 1
comptime PAD_H = 2
comptime PAD_W = 4
comptime DIL_H = 2
comptime DIL_W = 3


comptime PIXELS = 64
comptime CHANNELS = 64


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


def conv_fwd(
    pixels: Int64, plane: Int64, oh: Int64, ow: Int64, x_img: Int64, x_c0: Int64, xs_d: Int64, xs_h: Int64, xs_w: Int64,
    reduce: Int64, kpad: Int64, cpad: Int64, y_img: Int64, y_c: Int64, y_base: Int64, y_d: Int64, y_h: Int64, y_w: Int64,
    co_count: Int64, co0: Int64, wp_off: Int64, tab_off: Int64,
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
    var n_cpad = Int(cpad)
    var n_red = Int(reduce)
    var n_kpad = Int(kpad)
    var n_co = Int(co_count)
    var bn = t % PIXELS
    var p = p0 + bn
    var img = p // n_plane
    var q = p % n_plane
    var jd = q // (n_oh * n_ow)
    var rest = q % (n_oh * n_ow)
    var base = img * Int(x_img) + Int(x_c0) + jd * Int(xs_d) + (rest // n_ow) * Int(xs_h) + (rest % n_ow) * Int(xs_w)
    var wpp = wp + Int(wp_off)
    var tabp = tab + Int(tab_off)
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
                v = x[unsafe_offset=base + Int(tabp[unsafe_offset=kg])]
            sp[bn + bk * STAGE] = v
        barrier()
        var px0_0 = fragment_shared(sp, STAGE, r0 + 0, 0)
        var px1_0 = fragment_shared(sp, STAGE, r0 + 8, 0)
        var px2_0 = fragment_shared(sp, STAGE, r0 + 16, 0)
        var px3_0 = fragment_shared(sp, STAGE, r0 + 24, 0)
        var wt0_0 = fragment(wpp, n_cpad, k0 + 0, m0 + c0 + 0)
        var wt1_0 = fragment(wpp, n_cpad, k0 + 0, m0 + c0 + 8)
        var wt2_0 = fragment(wpp, n_cpad, k0 + 0, m0 + c0 + 16)
        var wt3_0 = fragment(wpp, n_cpad, k0 + 0, m0 + c0 + 24)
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
        var wt0_8 = fragment(wpp, n_cpad, k0 + 8, m0 + c0 + 0)
        var wt1_8 = fragment(wpp, n_cpad, k0 + 8, m0 + c0 + 8)
        var wt2_8 = fragment(wpp, n_cpad, k0 + 8, m0 + c0 + 16)
        var wt3_8 = fragment(wpp, n_cpad, k0 + 8, m0 + c0 + 24)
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
        if pix < n_pix and co < n_co:
            var img2 = pix // n_plane
            var q2 = pix % n_plane
            var jd2 = q2 // (n_oh * n_ow)
            var rest2 = q2 % (n_oh * n_ow)
            y[unsafe_offset=img2 * Int(y_img) + (co + Int(co0)) * Int(y_c) + Int(y_base) + jd2 * Int(y_d) + (rest2 // n_ow) * Int(y_h) + (rest2 % n_ow) * Int(y_w)] = sp[jj * 32 + 8 * sg + ii]
    barrier()
    store_shared(c01, sp, 32, 0, 8 * sg)
    barrier()
    for r in range(2):
        var e = lane + 32 * r
        var ii = e // 8
        var jj = e % 8
        var pix = p0 + r0 + 0 + jj
        var co = m0 + c0 + 8 + ii
        if pix < n_pix and co < n_co:
            var img2 = pix // n_plane
            var q2 = pix % n_plane
            var jd2 = q2 // (n_oh * n_ow)
            var rest2 = q2 % (n_oh * n_ow)
            y[unsafe_offset=img2 * Int(y_img) + (co + Int(co0)) * Int(y_c) + Int(y_base) + jd2 * Int(y_d) + (rest2 // n_ow) * Int(y_h) + (rest2 % n_ow) * Int(y_w)] = sp[jj * 32 + 8 * sg + ii]
    barrier()
    store_shared(c02, sp, 32, 0, 8 * sg)
    barrier()
    for r in range(2):
        var e = lane + 32 * r
        var ii = e // 8
        var jj = e % 8
        var pix = p0 + r0 + 0 + jj
        var co = m0 + c0 + 16 + ii
        if pix < n_pix and co < n_co:
            var img2 = pix // n_plane
            var q2 = pix % n_plane
            var jd2 = q2 // (n_oh * n_ow)
            var rest2 = q2 % (n_oh * n_ow)
            y[unsafe_offset=img2 * Int(y_img) + (co + Int(co0)) * Int(y_c) + Int(y_base) + jd2 * Int(y_d) + (rest2 // n_ow) * Int(y_h) + (rest2 % n_ow) * Int(y_w)] = sp[jj * 32 + 8 * sg + ii]
    barrier()
    store_shared(c03, sp, 32, 0, 8 * sg)
    barrier()
    for r in range(2):
        var e = lane + 32 * r
        var ii = e // 8
        var jj = e % 8
        var pix = p0 + r0 + 0 + jj
        var co = m0 + c0 + 24 + ii
        if pix < n_pix and co < n_co:
            var img2 = pix // n_plane
            var q2 = pix % n_plane
            var jd2 = q2 // (n_oh * n_ow)
            var rest2 = q2 % (n_oh * n_ow)
            y[unsafe_offset=img2 * Int(y_img) + (co + Int(co0)) * Int(y_c) + Int(y_base) + jd2 * Int(y_d) + (rest2 // n_ow) * Int(y_h) + (rest2 % n_ow) * Int(y_w)] = sp[jj * 32 + 8 * sg + ii]
    barrier()
    store_shared(c10, sp, 32, 0, 8 * sg)
    barrier()
    for r in range(2):
        var e = lane + 32 * r
        var ii = e // 8
        var jj = e % 8
        var pix = p0 + r0 + 8 + jj
        var co = m0 + c0 + 0 + ii
        if pix < n_pix and co < n_co:
            var img2 = pix // n_plane
            var q2 = pix % n_plane
            var jd2 = q2 // (n_oh * n_ow)
            var rest2 = q2 % (n_oh * n_ow)
            y[unsafe_offset=img2 * Int(y_img) + (co + Int(co0)) * Int(y_c) + Int(y_base) + jd2 * Int(y_d) + (rest2 // n_ow) * Int(y_h) + (rest2 % n_ow) * Int(y_w)] = sp[jj * 32 + 8 * sg + ii]
    barrier()
    store_shared(c11, sp, 32, 0, 8 * sg)
    barrier()
    for r in range(2):
        var e = lane + 32 * r
        var ii = e // 8
        var jj = e % 8
        var pix = p0 + r0 + 8 + jj
        var co = m0 + c0 + 8 + ii
        if pix < n_pix and co < n_co:
            var img2 = pix // n_plane
            var q2 = pix % n_plane
            var jd2 = q2 // (n_oh * n_ow)
            var rest2 = q2 % (n_oh * n_ow)
            y[unsafe_offset=img2 * Int(y_img) + (co + Int(co0)) * Int(y_c) + Int(y_base) + jd2 * Int(y_d) + (rest2 // n_ow) * Int(y_h) + (rest2 % n_ow) * Int(y_w)] = sp[jj * 32 + 8 * sg + ii]
    barrier()
    store_shared(c12, sp, 32, 0, 8 * sg)
    barrier()
    for r in range(2):
        var e = lane + 32 * r
        var ii = e // 8
        var jj = e % 8
        var pix = p0 + r0 + 8 + jj
        var co = m0 + c0 + 16 + ii
        if pix < n_pix and co < n_co:
            var img2 = pix // n_plane
            var q2 = pix % n_plane
            var jd2 = q2 // (n_oh * n_ow)
            var rest2 = q2 % (n_oh * n_ow)
            y[unsafe_offset=img2 * Int(y_img) + (co + Int(co0)) * Int(y_c) + Int(y_base) + jd2 * Int(y_d) + (rest2 // n_ow) * Int(y_h) + (rest2 % n_ow) * Int(y_w)] = sp[jj * 32 + 8 * sg + ii]
    barrier()
    store_shared(c13, sp, 32, 0, 8 * sg)
    barrier()
    for r in range(2):
        var e = lane + 32 * r
        var ii = e // 8
        var jj = e % 8
        var pix = p0 + r0 + 8 + jj
        var co = m0 + c0 + 24 + ii
        if pix < n_pix and co < n_co:
            var img2 = pix // n_plane
            var q2 = pix % n_plane
            var jd2 = q2 // (n_oh * n_ow)
            var rest2 = q2 % (n_oh * n_ow)
            y[unsafe_offset=img2 * Int(y_img) + (co + Int(co0)) * Int(y_c) + Int(y_base) + jd2 * Int(y_d) + (rest2 // n_ow) * Int(y_h) + (rest2 % n_ow) * Int(y_w)] = sp[jj * 32 + 8 * sg + ii]
    barrier()
    store_shared(c20, sp, 32, 0, 8 * sg)
    barrier()
    for r in range(2):
        var e = lane + 32 * r
        var ii = e // 8
        var jj = e % 8
        var pix = p0 + r0 + 16 + jj
        var co = m0 + c0 + 0 + ii
        if pix < n_pix and co < n_co:
            var img2 = pix // n_plane
            var q2 = pix % n_plane
            var jd2 = q2 // (n_oh * n_ow)
            var rest2 = q2 % (n_oh * n_ow)
            y[unsafe_offset=img2 * Int(y_img) + (co + Int(co0)) * Int(y_c) + Int(y_base) + jd2 * Int(y_d) + (rest2 // n_ow) * Int(y_h) + (rest2 % n_ow) * Int(y_w)] = sp[jj * 32 + 8 * sg + ii]
    barrier()
    store_shared(c21, sp, 32, 0, 8 * sg)
    barrier()
    for r in range(2):
        var e = lane + 32 * r
        var ii = e // 8
        var jj = e % 8
        var pix = p0 + r0 + 16 + jj
        var co = m0 + c0 + 8 + ii
        if pix < n_pix and co < n_co:
            var img2 = pix // n_plane
            var q2 = pix % n_plane
            var jd2 = q2 // (n_oh * n_ow)
            var rest2 = q2 % (n_oh * n_ow)
            y[unsafe_offset=img2 * Int(y_img) + (co + Int(co0)) * Int(y_c) + Int(y_base) + jd2 * Int(y_d) + (rest2 // n_ow) * Int(y_h) + (rest2 % n_ow) * Int(y_w)] = sp[jj * 32 + 8 * sg + ii]
    barrier()
    store_shared(c22, sp, 32, 0, 8 * sg)
    barrier()
    for r in range(2):
        var e = lane + 32 * r
        var ii = e // 8
        var jj = e % 8
        var pix = p0 + r0 + 16 + jj
        var co = m0 + c0 + 16 + ii
        if pix < n_pix and co < n_co:
            var img2 = pix // n_plane
            var q2 = pix % n_plane
            var jd2 = q2 // (n_oh * n_ow)
            var rest2 = q2 % (n_oh * n_ow)
            y[unsafe_offset=img2 * Int(y_img) + (co + Int(co0)) * Int(y_c) + Int(y_base) + jd2 * Int(y_d) + (rest2 // n_ow) * Int(y_h) + (rest2 % n_ow) * Int(y_w)] = sp[jj * 32 + 8 * sg + ii]
    barrier()
    store_shared(c23, sp, 32, 0, 8 * sg)
    barrier()
    for r in range(2):
        var e = lane + 32 * r
        var ii = e // 8
        var jj = e % 8
        var pix = p0 + r0 + 16 + jj
        var co = m0 + c0 + 24 + ii
        if pix < n_pix and co < n_co:
            var img2 = pix // n_plane
            var q2 = pix % n_plane
            var jd2 = q2 // (n_oh * n_ow)
            var rest2 = q2 % (n_oh * n_ow)
            y[unsafe_offset=img2 * Int(y_img) + (co + Int(co0)) * Int(y_c) + Int(y_base) + jd2 * Int(y_d) + (rest2 // n_ow) * Int(y_h) + (rest2 % n_ow) * Int(y_w)] = sp[jj * 32 + 8 * sg + ii]
    barrier()
    store_shared(c30, sp, 32, 0, 8 * sg)
    barrier()
    for r in range(2):
        var e = lane + 32 * r
        var ii = e // 8
        var jj = e % 8
        var pix = p0 + r0 + 24 + jj
        var co = m0 + c0 + 0 + ii
        if pix < n_pix and co < n_co:
            var img2 = pix // n_plane
            var q2 = pix % n_plane
            var jd2 = q2 // (n_oh * n_ow)
            var rest2 = q2 % (n_oh * n_ow)
            y[unsafe_offset=img2 * Int(y_img) + (co + Int(co0)) * Int(y_c) + Int(y_base) + jd2 * Int(y_d) + (rest2 // n_ow) * Int(y_h) + (rest2 % n_ow) * Int(y_w)] = sp[jj * 32 + 8 * sg + ii]
    barrier()
    store_shared(c31, sp, 32, 0, 8 * sg)
    barrier()
    for r in range(2):
        var e = lane + 32 * r
        var ii = e // 8
        var jj = e % 8
        var pix = p0 + r0 + 24 + jj
        var co = m0 + c0 + 8 + ii
        if pix < n_pix and co < n_co:
            var img2 = pix // n_plane
            var q2 = pix % n_plane
            var jd2 = q2 // (n_oh * n_ow)
            var rest2 = q2 % (n_oh * n_ow)
            y[unsafe_offset=img2 * Int(y_img) + (co + Int(co0)) * Int(y_c) + Int(y_base) + jd2 * Int(y_d) + (rest2 // n_ow) * Int(y_h) + (rest2 % n_ow) * Int(y_w)] = sp[jj * 32 + 8 * sg + ii]
    barrier()
    store_shared(c32, sp, 32, 0, 8 * sg)
    barrier()
    for r in range(2):
        var e = lane + 32 * r
        var ii = e // 8
        var jj = e % 8
        var pix = p0 + r0 + 24 + jj
        var co = m0 + c0 + 16 + ii
        if pix < n_pix and co < n_co:
            var img2 = pix // n_plane
            var q2 = pix % n_plane
            var jd2 = q2 // (n_oh * n_ow)
            var rest2 = q2 % (n_oh * n_ow)
            y[unsafe_offset=img2 * Int(y_img) + (co + Int(co0)) * Int(y_c) + Int(y_base) + jd2 * Int(y_d) + (rest2 // n_ow) * Int(y_h) + (rest2 % n_ow) * Int(y_w)] = sp[jj * 32 + 8 * sg + ii]
    barrier()
    store_shared(c33, sp, 32, 0, 8 * sg)
    barrier()
    for r in range(2):
        var e = lane + 32 * r
        var ii = e // 8
        var jj = e % 8
        var pix = p0 + r0 + 24 + jj
        var co = m0 + c0 + 24 + ii
        if pix < n_pix and co < n_co:
            var img2 = pix // n_plane
            var q2 = pix % n_plane
            var jd2 = q2 // (n_oh * n_ow)
            var rest2 = q2 % (n_oh * n_ow)
            y[unsafe_offset=img2 * Int(y_img) + (co + Int(co0)) * Int(y_c) + Int(y_base) + jd2 * Int(y_d) + (rest2 // n_ow) * Int(y_h) + (rest2 % n_ow) * Int(y_w)] = sp[jj * 32 + 8 * sg + ii]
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
    var meta: List[Int]
    var dev_xp: DeviceBuffer[DType.float32]
    var dev_wf: DeviceBuffer[DType.float32]
    var dev_tabf: DeviceBuffer[DType.int32]

    def __init__(out self, work: String, constants: Dict[String, String]) raises:
        self.ctx = DeviceContext()
        self.n = Int(String(constants["batch"]))
        self.cin = Int(String(constants["in_channels"]))
        self.cout = Int(String(constants["out_channels"]))
        self.h = Int(String(constants["height"]))
        self.w = Int(String(constants["width"]))
        self.kh = Int(String(constants["kernel_h"]))
        self.kw = Int(String(constants["kernel_w"]))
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
        var fh = out_extent(self.h, self.kh, STRIDE_H, PAD_H, DIL_H)
        var fw = out_extent(self.w, self.kw, STRIDE_W, PAD_W, DIL_W)
        var hp = self.h + 2 * PAD_H
        var wpd = self.w + 2 * PAD_W
        var plane_p = hp * wpd
        var reduce = self.cin * self.kh * self.kw
        var kpad = ceildiv(reduce, 16) * 16
        var cpad = ceildiv(self.cout, 64) * 64
        var xp = List[Float32](length=self.n * self.cin * plane_p, fill=Float32(0))
        for img in range(self.n):
            for c in range(self.cin):
                for yy in range(self.h):
                    for xx in range(self.w):
                        xp[((img * self.cin + c) * hp + yy + PAD_H) * wpd + xx + PAD_W] = x[((img * self.cin + c) * self.h + yy) * self.w + xx]
        var wf = List[Float32](length=kpad * cpad, fill=Float32(0))
        var tabf = List[Int32](length=kpad, fill=Int32(0))
        for c in range(self.cin):
            for r in range(self.kh):
                for s in range(self.kw):
                    var kg = (c * self.kh + r) * self.kw + s
                    tabf[kg] = Int32(c * plane_p + r * DIL_H * wpd + s * DIL_W)
                    for co in range(self.cout):
                        wf[kg * cpad + co] = w[((co * self.cin + c) * self.kh + r) * self.kw + s]
        # The conv_fwd scalar arguments, in signature order.
        var meta = List[Int]()
        meta.append(self.n * fh * fw)
        meta.append(fh * fw)
        meta.append(fh)
        meta.append(fw)
        meta.append(self.cin * plane_p)
        meta.append(0)
        meta.append(0)
        meta.append(STRIDE_H * wpd)
        meta.append(STRIDE_W)
        meta.append(reduce)
        meta.append(kpad)
        meta.append(cpad)
        meta.append(self.cout * fh * fw)
        meta.append(fh * fw)
        meta.append(0)
        meta.append(0)
        meta.append(fw)
        meta.append(1)
        meta.append(self.cout)
        meta.append(0)
        meta.append(0)
        meta.append(0)
        self.meta = meta^
        self.dev_xp = self.ctx.enqueue_create_buffer[DType.float32](len(xp))
        self.dev_wf = self.ctx.enqueue_create_buffer[DType.float32](len(wf))
        self.dev_tabf = self.ctx.enqueue_create_buffer[DType.int32](len(tabf))
        self.ctx.enqueue_copy(dst_buf=self.dev_xp, src_ptr=xp.unsafe_ptr())
        self.ctx.enqueue_copy(dst_buf=self.dev_wf, src_ptr=wf.unsafe_ptr())
        self.ctx.enqueue_copy(dst_buf=self.dev_tabf, src_ptr=tabf.unsafe_ptr())
        self.ctx.synchronize()
        _ = x^
        _ = w^
        _ = tap^

    def launch(mut self) raises:
        comptime if get_gpu_target().is_apple_gpu():
            self.ctx.enqueue_function[conv_fwd](
                Int64(self.meta[0]), Int64(self.meta[1]), Int64(self.meta[2]), Int64(self.meta[3]), Int64(self.meta[4]), Int64(self.meta[5]),
                Int64(self.meta[6]), Int64(self.meta[7]), Int64(self.meta[8]), Int64(self.meta[9]), Int64(self.meta[10]), Int64(self.meta[11]),
                Int64(self.meta[12]), Int64(self.meta[13]), Int64(self.meta[14]), Int64(self.meta[15]), Int64(self.meta[16]), Int64(self.meta[17]),
                Int64(self.meta[18]), Int64(self.meta[19]), Int64(self.meta[20]), Int64(self.meta[21]),
                self.dev_xp, self.dev_wf, self.dev_tabf, self.dev_y,
                grid_dim=(ceildiv(self.meta[0], PIXELS), ceildiv(self.meta[18], CHANNELS)), block_dim=128,
            )
        else:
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
