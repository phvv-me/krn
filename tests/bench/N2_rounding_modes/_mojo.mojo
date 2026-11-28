"""Correctness folder N2 (rounding modes) in Mojo: the five rounding functions of each float16 pattern, widened to float32 (exact), by the
library's floor, ceil and trunc, a round to nearest with ties to even (floor, then the gap to the next integer decides, ties to the even
one), and a round half away from zero as copysign(floor(|x| + 1/2), x). Each result takes the sign of its input, so a zero result keeps
the sign the pattern carries, as IEEE 754 rounds it. NaN and the infinities pass through."""

from std.math import ceildiv, ceil, copysign, floor, trunc
from std.memory import bitcast
from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from host_files import load, store

comptime BLOCK = 256
comptime COLUMNS = 5


def round_half_even(x: Float32) -> Float32:
    var low = floor(x)
    var gap = x - low
    var up = gap > 0.5 or (gap == 0.5 and Int(low) & 1 == 1)
    return low + 1 if up else low


def round_all(n: Int64, codes: Pointer[Float32, MutAnyOrigin], y: Pointer[Float32, MutAnyOrigin]):
    var i = Int(global_idx.x)
    if i < Int(n):
        var v = Float32(bitcast[DType.float16](UInt16(Int(codes[unsafe_offset=i]))))
        var row = i * COLUMNS
        y[unsafe_offset=row] = copysign(floor(v), v)
        y[unsafe_offset=row + 1] = copysign(ceil(v), v)
        y[unsafe_offset=row + 2] = copysign(trunc(v), v)
        y[unsafe_offset=row + 3] = copysign(round_half_even(v), v)
        y[unsafe_offset=row + 4] = copysign(floor(abs(v) + 0.5), v)


struct Job:
    var ctx: DeviceContext
    var n: Int
    var y: List[Float32]
    var dev_codes: DeviceBuffer[DType.float32]
    var dev_y: DeviceBuffer[DType.float32]

    def __init__(out self, work: String, constants: Dict[String, String]) raises:
        self.ctx = DeviceContext()
        self.n = Int(String(constants["codes"]))
        self.dev_codes = self.ctx.enqueue_create_buffer[DType.float32](self.n)
        self.dev_y = self.ctx.enqueue_create_buffer[DType.float32](self.n * COLUMNS)
        self.y = List[Float32](length=self.n * COLUMNS, fill=Float32(0))
        var codes = load[DType.float32](work + "/in/codes.bin", self.n)
        self.ctx.enqueue_copy(dst_buf=self.dev_codes, src_ptr=codes.unsafe_ptr())
        self.ctx.synchronize()
        _ = codes^

    def launch(mut self) raises:
        self.ctx.enqueue_function[round_all](
            Int64(self.n), self.dev_codes, self.dev_y, grid_dim=ceildiv(self.n, BLOCK), block_dim=BLOCK
        )

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.bin", self.y)
