"""KernelBench level 1, problem 87 in Mojo: a pointwise 2D convolution, a 1 by 1 kernel with stride 1, no padding and one group, as an implicit GEMM of
pixels by output channels over the input channels. On Apple GPUs four simdgroups compute 64 by 64 blocks, each 16-row reduction step gathered into
threadgroup memory and multiplied as 8 by 8 simdgroup matrices. Other targets run the direct kernel."""

from std.ffi import external_call
from std.math import ceildiv
from std.memory import AddressSpace
from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.host.info import get_gpu_target
from max.gpu.sync import barrier
from layout import row_major
from layout.tile_tensor import stack_allocation
from host_files import load, store
from shared_conv_gemm import conv_gemm

comptime TILE = 16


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


comptime PIXELS = 64
comptime CHANNELS = 64
comptime STEP = 16
comptime STAGE = 68
comptime SUB = 32
comptime FRAG_T = SIMD[DType.float32, 64]


struct Job:
    var ctx: DeviceContext
    var n: Int
    var cin: Int
    var cout: Int
    var hw: Int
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
        self.hw = Int(String(constants["height"])) * Int(String(constants["width"]))
        var count_x = self.n * self.cin * self.hw
        var count_w = self.cout * self.cin
        self.total = self.n * self.cout * self.hw
        self.dev_x = self.ctx.enqueue_create_buffer[DType.float32](count_x)
        self.dev_w = self.ctx.enqueue_create_buffer[DType.float32](count_w)
        self.dev_y = self.ctx.enqueue_create_buffer[DType.float32](self.total)
        self.y = List[Float32](length=self.total, fill=Float32(0))
        var x = load[DType.float32](work + "/in/x.bin", count_x)
        var w = load[DType.float32](work + "/in/w.bin", count_w)
        self.ctx.enqueue_copy(dst_buf=self.dev_x, src_ptr=x.unsafe_ptr())
        self.ctx.enqueue_copy(dst_buf=self.dev_w, src_ptr=w.unsafe_ptr())
        self.ctx.synchronize()
        var g_d = 1
        var g_h = Int(String(constants["height"]))
        var g_w = Int(String(constants["width"]))
        var g_kd = 1
        var g_kh = 1
        var g_kw = 1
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
            self.ctx.enqueue_function[pointwise](
                Int64(self.cout), Int64(self.cin), Int64(self.hw), self.dev_w, self.dev_x, self.dev_y,
                grid_dim=(ceildiv(self.hw, TILE), ceildiv(self.cout, TILE), self.n), block_dim=(TILE, TILE),
            )

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.bin", self.y)
