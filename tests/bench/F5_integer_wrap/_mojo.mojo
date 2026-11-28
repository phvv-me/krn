"""Correctness folder F5 (wrap) in Mojo: the wrapping int8 sum, difference and product of each pair of int8 operands, the high byte of a
pattern the first operand and the low byte the second. Each exact result is reduced into int8 by two's complement, the low eight bits
read as signed, so the plain operators' wrap is the one the folder checks. The results are written as float32, which holds every int8."""

from std.math import ceildiv
from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from host_files import load, store

comptime BLOCK = 256
comptime COLUMNS = 3


def wrap8(value: Int) -> Int:
    return ((value + 128) & 0xFF) - 128


def wrap_ops(n: Int64, codes: Pointer[Float32, MutAnyOrigin], y: Pointer[Float32, MutAnyOrigin]):
    var i = Int(global_idx.x)
    if i < Int(n):
        var pattern = Int(codes[unsafe_offset=i])
        var high = pattern >> 8
        var low = pattern & 0xFF
        var a = high - 256 if high >= 128 else high
        var b = low - 256 if low >= 128 else low
        y[unsafe_offset=i * COLUMNS] = Float32(wrap8(a + b))
        y[unsafe_offset=i * COLUMNS + 1] = Float32(wrap8(a - b))
        y[unsafe_offset=i * COLUMNS + 2] = Float32(wrap8(a * b))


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
        self.ctx.enqueue_function[wrap_ops](
            Int64(self.n), self.dev_codes, self.dev_y, grid_dim=ceildiv(self.n, BLOCK), block_dim=BLOCK
        )

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.bin", self.y)
