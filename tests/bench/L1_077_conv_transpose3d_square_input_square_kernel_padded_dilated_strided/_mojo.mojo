"""KernelBench level 1, problem 77 in Mojo: a transposed 3D convolution, as forward implicit GEMMs of output positions by output channels, one per stride
phase and group over the taps that reach it, with the input zero-padded in setup. On Apple GPUs each part runs the 64 by 64 simdgroup block. Other
targets run the direct kernel."""

from std.ffi import external_call
from std.math import ceildiv
from std.memory import AddressSpace
from max.gpu import block_idx, global_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.host.info import get_gpu_target
from max.gpu.sync import barrier
from layout import row_major
from layout.tile_tensor import stack_allocation
from host_files import load, store
from shared_axis_taps import CHANNELS, PIXELS, axis_taps, out_extent, tap_source
from shared_conv_part import conv_part

comptime BLOCK = 256
comptime GROUPS = 1
comptime STRIDE_D = 2
comptime STRIDE_H = 2
comptime STRIDE_W = 2
comptime PAD_D = 1
comptime PAD_H = 1
comptime PAD_W = 1
comptime OUT_PAD_D = 0
comptime OUT_PAD_H = 0
comptime OUT_PAD_W = 0
comptime DIL_D = 2
comptime DIL_H = 2
comptime DIL_W = 2


def conv_transpose3d(
    n: Int64, cin: Int64, cout_per_group: Int64, d: Int64, h: Int64, w: Int64, kd: Int64, kh: Int64, kw: Int64,
    x: Pointer[Float32, MutAnyOrigin], wt: Pointer[Float32, MutAnyOrigin], y: Pointer[Float32, MutAnyOrigin],
):
    var big_cin = Int(cin)
    var big_opg = Int(cout_per_group)
    var big_cout = big_opg * GROUPS
    var big_d = Int(d)
    var big_h = Int(h)
    var big_w = Int(w)
    var big_kd = Int(kd)
    var big_kh = Int(kh)
    var big_kw = Int(kw)
    var od = out_extent(big_d, big_kd, STRIDE_D, PAD_D, DIL_D, OUT_PAD_D)
    var oh = out_extent(big_h, big_kh, STRIDE_H, PAD_H, DIL_H, OUT_PAD_H)
    var ow = out_extent(big_w, big_kw, STRIDE_W, PAD_W, DIL_W, OUT_PAD_W)
    var idx = Int(global_idx.x)
    if idx < Int(n) * big_cout * od * oh * ow:
        var ox = idx % ow
        var oy = (idx // ow) % oh
        var oz = (idx // (ow * oh)) % od
        var co = (idx // (ow * oh * od)) % big_cout
        var img = idx // (ow * oh * od * big_cout)
        var group = co // big_opg
        var cl = co % big_opg
        var ipg = big_cin // GROUPS
        var acc = Float32(0)
        for ci in range(ipg):
            var ic = group * ipg + ci
            for a in range(big_kd):
                var iz = tap_source(oz, PAD_D, STRIDE_D, DIL_D, a, big_d)
                for b in range(big_kh):
                    var iy = tap_source(oy, PAD_H, STRIDE_H, DIL_H, b, big_h)
                    for c in range(big_kw):
                        var ix = tap_source(ox, PAD_W, STRIDE_W, DIL_W, c, big_w)
                        if iz >= 0 and iy >= 0 and ix >= 0:
                            acc += x[unsafe_offset=((img * big_cin + ic) * big_d + iz) * big_h * big_w + iy * big_w + ix] * wt[unsafe_offset=(((ic * big_opg + cl) * big_kd + a) * big_kh + b) * big_kw + c]
        y[unsafe_offset=idx] = acc


comptime STEP = 16
comptime STAGE = 68
comptime SUB = 32
comptime FRAG_T = SIMD[DType.float32, 64]


struct Job:
    var ctx: DeviceContext
    var n: Int
    var cin: Int
    var cout_per_group: Int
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

    var meta: List[Int]
    var nparts: Int
    var dev_xp: DeviceBuffer[DType.float32]
    var dev_wp: DeviceBuffer[DType.float32]
    var dev_tab: DeviceBuffer[DType.int32]
    def __init__(out self, work: String, constants: Dict[String, String]) raises:
        self.ctx = DeviceContext()
        self.n = Int(String(constants["batch"]))
        self.cin = Int(String(constants["in_channels"]))
        self.cout_per_group = Int(String(constants["out_channels"])) // GROUPS
        self.d = Int(String(constants["depth"]))
        self.h = Int(String(constants["height"]))
        self.w = Int(String(constants["width"]))
        self.kd = Int(String(constants["kernel_d"]))
        self.kh = Int(String(constants["kernel_h"]))
        self.kw = Int(String(constants["kernel_w"]))
        var od = out_extent(self.d, self.kd, STRIDE_D, PAD_D, DIL_D, OUT_PAD_D)
        var oh = out_extent(self.h, self.kh, STRIDE_H, PAD_H, DIL_H, OUT_PAD_H)
        var ow = out_extent(self.w, self.kw, STRIDE_W, PAD_W, DIL_W, OUT_PAD_W)
        self.total = self.n * self.cout_per_group * GROUPS * od * oh * ow
        var count_x = self.n * self.cin * self.d * self.h * self.w
        var count_w = self.cin * self.cout_per_group * self.kd * self.kh * self.kw
        self.dev_x = self.ctx.enqueue_create_buffer[DType.float32](count_x)
        self.dev_w = self.ctx.enqueue_create_buffer[DType.float32](count_w)
        self.dev_y = self.ctx.enqueue_create_buffer[DType.float32](self.total)
        self.y = List[Float32](length=self.total, fill=Float32(0))
        var x = load[DType.float32](work + "/in/x.bin", count_x)
        var w = load[DType.float32](work + "/in/w.bin", count_w)
        self.ctx.enqueue_copy(dst_buf=self.dev_x, src_ptr=x.unsafe_ptr())
        self.ctx.enqueue_copy(dst_buf=self.dev_w, src_ptr=w.unsafe_ptr())
        self.ctx.synchronize()
        var ax_din = List[Int]()
        ax_din.append(self.d)
        ax_din.append(self.h)
        ax_din.append(self.w)
        var ax_dout = List[Int]()
        var ax_s = List[Int]()
        ax_s.append(STRIDE_D)
        ax_s.append(STRIDE_H)
        ax_s.append(STRIDE_W)
        var ax_p = List[Int]()
        ax_p.append(PAD_D)
        ax_p.append(PAD_H)
        ax_p.append(PAD_W)
        var ax_dl = List[Int]()
        ax_dl.append(DIL_D)
        ax_dl.append(DIL_H)
        ax_dl.append(DIL_W)
        var ax_k = List[Int]()
        ax_k.append(self.kd)
        ax_k.append(self.kh)
        ax_k.append(self.kw)
        for a in range(3):
            ax_dout.append((ax_din[a] - 1) * ax_s[a] - 2 * ax_p[a] + ax_dl[a] * (ax_k[a] - 1) + (OUT_PAD_D if a == 0 else (OUT_PAD_H if a == 1 else OUT_PAD_W)) + 1)
        var cin_g = self.cin // GROUPS
        var cout_g = self.cout_per_group
        var lo = List[Int](length=3, fill=0)
        var hi = List[Int](length=3, fill=0)
        for a in range(3):
            for r in range(ax_s[a]):
                var info = axis_taps(ax_din[a], ax_dout[a], ax_s[a], ax_p[a], ax_dl[a], ax_k[a], r)
                var j0 = info[0]
                var jn = info[1]
                if jn == 0:
                    continue
                for t in range(info[2]):
                    var av = info[4 + 2 * t]
                    lo[a] = max(lo[a], -(j0 + av))
                    hi[a] = max(hi[a], j0 + jn - 1 + av - (ax_din[a] - 1))
        var pd = self.d + lo[0] + hi[0]
        var ph = self.h + lo[1] + hi[1]
        var pw = self.w + lo[2] + hi[2]
        var plane_p = pd * ph * pw
        var plane_out = ax_dout[0] * ax_dout[1] * ax_dout[2]
        var xp = List[Float32](length=self.n * self.cin * plane_p, fill=Float32(0))
        for img in range(self.n):
            for c in range(self.cin):
                for z in range(self.d):
                    for yy in range(self.h):
                        for xx in range(self.w):
                            xp[(((img * self.cin + c) * pd + z + lo[0]) * ph + yy + lo[1]) * pw + xx + lo[2]] = x[(((img * self.cin + c) * self.d + z) * self.h + yy) * self.w + xx]
        var kk = self.kd * self.kh * self.kw
        var meta = List[Int]()
        var wp_all = List[Float32]()
        var tab_all = List[Int32]()
        var nparts = 0
        for g in range(GROUPS):
            for rd in range(STRIDE_D):
                for rh in range(STRIDE_H):
                    for rw in range(STRIDE_W):
                        var rr = List[Int]()
                        rr.append(rd)
                        rr.append(rh)
                        rr.append(rw)
                        var infos = List[List[Int]]()
                        var skip = False
                        for a in range(3):
                            var info = axis_taps(ax_din[a], ax_dout[a], ax_s[a], ax_p[a], ax_dl[a], ax_k[a], rr[a])
                            if info[1] == 0 or info[2] == 0:
                                skip = True
                            infos.append(info^)
                        if skip:
                            continue
                        var jn_d = infos[0][1]
                        var jn_h = infos[1][1]
                        var jn_w = infos[2][1]
                        var nt = infos[0][2] * infos[1][2] * infos[2][2]
                        var reduce = cin_g * nt
                        var kpad = ((reduce + 15) // 16) * 16
                        var cpad = ((cout_g + 63) // 64) * 64
                        var wp_off = len(wp_all)
                        var tab_off = len(tab_all)
                        for _ in range(kpad * cpad):
                            wp_all.append(Float32(0))
                        for _ in range(kpad):
                            tab_all.append(Int32(0))
                        for ch in range(cin_g):
                            var t = 0
                            for ia in range(infos[0][2]):
                                for ib in range(infos[1][2]):
                                    for ic in range(infos[2][2]):
                                        var kg = ch * nt + t
                                        var ud = infos[0][3 + 2 * ia]
                                        var ad = infos[0][4 + 2 * ia]
                                        var uh = infos[1][3 + 2 * ib]
                                        var ah = infos[1][4 + 2 * ib]
                                        var uw = infos[2][3 + 2 * ic]
                                        var aw = infos[2][4 + 2 * ic]
                                        tab_all[tab_off + kg] = Int32(ch * plane_p + (infos[0][0] + lo[0] + ad) * ph * pw + (infos[1][0] + lo[1] + ah) * pw + (infos[2][0] + lo[2] + aw))
                                        for co in range(cout_g):
                                            wp_all[wp_off + kg * cpad + co] = w[((g * cin_g + ch) * cout_g + co) * kk + (ud * self.kh + uh) * self.kw + uw]
                                        t += 1
                        var base_d = ax_s[0] * infos[0][0] + rd - PAD_D
                        var base_h = ax_s[1] * infos[1][0] + rh - PAD_H
                        var base_w = ax_s[2] * infos[2][0] + rw - PAD_W
                        var y_base = base_d * ax_dout[1] * ax_dout[2] + base_h * ax_dout[2] + base_w
                        meta.append(self.n * jn_d * jn_h * jn_w)
                        meta.append(jn_d * jn_h * jn_w)
                        meta.append(jn_h)
                        meta.append(jn_w)
                        meta.append(self.cin * plane_p)
                        meta.append(g * cin_g * plane_p)
                        meta.append(ph * pw)
                        meta.append(pw)
                        meta.append(reduce)
                        meta.append(kpad)
                        meta.append(cpad)
                        meta.append(self.cout_per_group * GROUPS * plane_out)
                        meta.append(plane_out)
                        meta.append(y_base)
                        meta.append(STRIDE_D * ax_dout[1] * ax_dout[2])
                        meta.append(STRIDE_H * ax_dout[2])
                        meta.append(STRIDE_W)
                        meta.append(cout_g)
                        meta.append(g * cout_g)
                        meta.append(wp_off)
                        meta.append(tab_off)
                        nparts += 1
        self.meta = meta^
        self.nparts = nparts
        self.dev_xp = self.ctx.enqueue_create_buffer[DType.float32](len(xp))
        self.dev_wp = self.ctx.enqueue_create_buffer[DType.float32](len(wp_all))
        self.dev_tab = self.ctx.enqueue_create_buffer[DType.int32](len(tab_all))
        self.ctx.enqueue_copy(dst_buf=self.dev_xp, src_ptr=xp.unsafe_ptr())
        self.ctx.enqueue_copy(dst_buf=self.dev_wp, src_ptr=wp_all.unsafe_ptr())
        self.ctx.enqueue_copy(dst_buf=self.dev_tab, src_ptr=tab_all.unsafe_ptr())
        self.ctx.synchronize()
        _ = x^
        _ = w^

    def launch(mut self) raises:
        comptime if get_gpu_target().is_apple_gpu():
            self.ctx.enqueue_memset(self.dev_y, Float32(0))
            for part in range(self.nparts):
                var b = part * 21
                self.ctx.enqueue_function[conv_part](
                    Int64(self.meta[b]), Int64(self.meta[b + 1]), Int64(self.meta[b + 2]), Int64(self.meta[b + 3]), Int64(self.meta[b + 4]), Int64(self.meta[b + 5]),
                    Int64(self.meta[b + 6]), Int64(self.meta[b + 7]), Int64(self.meta[b + 8]), Int64(self.meta[b + 9]), Int64(self.meta[b + 10]),
                    Int64(self.meta[b + 11]), Int64(self.meta[b + 12]), Int64(self.meta[b + 13]), Int64(self.meta[b + 14]), Int64(self.meta[b + 15]),
                    Int64(self.meta[b + 16]), Int64(self.meta[b + 17]), Int64(self.meta[b + 18]), Int64(self.meta[b + 19]), Int64(self.meta[b + 20]),
                    self.dev_xp, self.dev_wp, self.dev_tab, self.dev_y,
                    grid_dim=(ceildiv(self.meta[b], PIXELS), ceildiv(self.meta[b + 17], CHANNELS)), block_dim=128,
                )
        else:
            self.ctx.enqueue_function[conv_transpose3d](
                Int64(self.n), Int64(self.cin), Int64(self.cout_per_group), Int64(self.d), Int64(self.h), Int64(self.w),
                Int64(self.kd), Int64(self.kh), Int64(self.kw), self.dev_x, self.dev_w, self.dev_y,
                grid_dim=ceildiv(self.total, BLOCK), block_dim=BLOCK,
            )

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.bin", self.y)
