"""Correctness folder F8 in Mojo: each fp8 code of the 256 byte patterns read as the four fp8 types (e4m3fn, e4m3fnuz, e5m2 and e5m2fnuz,
the language's own float8 dtypes) and widened to float32 by the language's conversion. Every fp8 value is a normal float32, so no
subnormal is flushed. The NaN and infinity codes of each family follow the family's own rules, as the folder's closed form does."""

from std.math import ceildiv
from std.memory import bitcast
from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from host_files import load, store

comptime BLOCK = 256
comptime FAMILIES = 4


def decode(n: Int64, codes: Pointer[Float32, MutAnyOrigin], y: Pointer[Float32, MutAnyOrigin]):
    var i = Int(global_idx.x)
    if i < Int(n):
        var byte = UInt8(Int(codes[unsafe_offset=i]))
        y[unsafe_offset=i * FAMILIES] = Float32(bitcast[DType.float8_e4m3fn](byte))
        y[unsafe_offset=i * FAMILIES + 1] = Float32(bitcast[DType.float8_e4m3fnuz](byte))
        y[unsafe_offset=i * FAMILIES + 2] = Float32(bitcast[DType.float8_e5m2](byte))
        y[unsafe_offset=i * FAMILIES + 3] = Float32(bitcast[DType.float8_e5m2fnuz](byte))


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
        self.dev_y = self.ctx.enqueue_create_buffer[DType.float32](self.n * FAMILIES)
        self.y = List[Float32](length=self.n * FAMILIES, fill=Float32(0))
        var codes = load[DType.float32](work + "/in/codes.bin", self.n)
        self.ctx.enqueue_copy(dst_buf=self.dev_codes, src_ptr=codes.unsafe_ptr())
        self.ctx.synchronize()
        _ = codes^

    def launch(mut self) raises:
        self.ctx.enqueue_function[decode](
            Int64(self.n), self.dev_codes, self.dev_y, grid_dim=ceildiv(self.n, BLOCK), block_dim=BLOCK
        )

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.bin", self.y)
