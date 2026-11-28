"""Correctness folder F1 in Mojo: each 16-bit pattern as float16 widened to float32 (exact), float16 narrowed to bfloat16 with ties to even and widened
back, and the bfloat16 pattern widened to float32. The widening of float16 is the hardware conversion, and the bfloat16 narrowing is the target's
cast, which rounds to nearest even. The bfloat16 widening shifts the pattern into the high half of a float32. Results are written as their float32 bit
patterns, so no float arithmetic can flush a subnormal bfloat16 value (the Apple GPU flushes float32 subnormals)."""

from std.math import ceildiv, isnan
from std.memory import bitcast
from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from std.sys import size_of

comptime BLOCK = 256
comptime COLUMNS = 3


def convert(n: Int64, codes: Pointer[Float32, MutAnyOrigin], y: Pointer[UInt32, MutAnyOrigin]):
    var i = Int(global_idx.x)
    if i < Int(n):
        var pattern = UInt16(Int(codes[unsafe_offset=i]))
        var half = bitcast[DType.float16](pattern)
        var wide = bitcast[DType.uint32](Float32(half))
        var narrow = bitcast[DType.uint32](Float32(Float32(half).cast[DType.bfloat16]()))
        if isnan(half):
            narrow = 0x7FC00000
        var brain = UInt32(pattern) << 16
        y[unsafe_offset=i * COLUMNS] = wide
        y[unsafe_offset=i * COLUMNS + 1] = narrow
        y[unsafe_offset=i * COLUMNS + 2] = brain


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
    var y: List[UInt32]
    var dev_codes: DeviceBuffer[DType.float32]
    var dev_y: DeviceBuffer[DType.uint32]

    def __init__(out self, work: String, constants: Dict[String, String]) raises:
        self.ctx = DeviceContext()
        self.n = Int(String(constants["codes"]))
        self.dev_codes = self.ctx.enqueue_create_buffer[DType.float32](self.n)
        self.dev_y = self.ctx.enqueue_create_buffer[DType.uint32](self.n * COLUMNS)
        self.y = List[UInt32](length=self.n * COLUMNS, fill=UInt32(0))
        var codes = load[DType.float32](work + "/in/codes.bin", self.n)
        self.ctx.enqueue_copy(dst_buf=self.dev_codes, src_ptr=codes.unsafe_ptr())
        self.ctx.synchronize()
        _ = codes^

    def launch(mut self) raises:
        self.ctx.enqueue_function[convert](
            Int64(self.n), self.dev_codes, self.dev_y, grid_dim=ceildiv(self.n, BLOCK), block_dim=BLOCK
        )

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.bin", self.y)
