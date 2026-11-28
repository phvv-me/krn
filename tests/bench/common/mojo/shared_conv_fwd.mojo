"""Shared by 5 Mojo versions of the leaderboard: conv_fwd."""

from layout import row_major
from layout.tile_tensor import stack_allocation
from max.gpu import block_idx, thread_idx
from max.gpu.sync import barrier
from shared_fragment import fragment, fragment_shared, store_shared
from shared_multiply_accumulate import multiply_accumulate

comptime PIXELS = 64
comptime CHANNELS = 64
comptime STEP = 16
comptime STAGE = 68
comptime SUB = 32
comptime FRAG_T = SIMD[DType.float32, 64]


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
