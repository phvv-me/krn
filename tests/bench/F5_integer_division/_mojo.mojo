"""Correctness folder F5 (division) in Mojo: the floor quotient and remainder of each int8 pair, the high byte of a pattern the dividend and
the low byte the divisor, with the language's own floor division and remainder on Int32. The two refused pairs, a zero divisor and the
signed minimum over -1, are not divided: the divisor is replaced by one so no lane faults, and their row is NaN, as the folder states."""

from std.math import ceildiv
from std.memory import bitcast
from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from std.sys import size_of

comptime BLOCK = 256
comptime COLUMNS = 2


def divide(n: Int64, codes: Pointer[Float32, MutAnyOrigin], y: Pointer[Float32, MutAnyOrigin]):
    var i = Int(global_idx.x)
    if i < Int(n):
        var pattern = Int(codes[unsafe_offset=i])
        var high = pattern >> 8
        var low = pattern & 0xFF
        var dividend = Int32(high - 256 if high >= 128 else high)
        var divisor = Int32(low - 256 if low >= 128 else low)
        var refused = divisor == 0 or (dividend == -128 and divisor == -1)
        var safe = Int32(1) if refused else divisor
        var unknown = bitcast[DType.float32](UInt32(0x7FC00000))
        y[unsafe_offset=i * COLUMNS] = unknown if refused else Float32(dividend // safe)
        y[unsafe_offset=i * COLUMNS + 1] = unknown if refused else Float32(dividend % safe)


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
        self.ctx.enqueue_function[divide](
            Int64(self.n), self.dev_codes, self.dev_y, grid_dim=ceildiv(self.n, BLOCK), block_dim=BLOCK
        )

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.bin", self.y)
