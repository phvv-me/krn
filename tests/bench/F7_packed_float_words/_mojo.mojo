"""Correctness folder F7 (packed float words) in Mojo: each 32-bit word of two 16-bit lanes, lane 0 the code and lane 1 its partner, copied
through a packed float16 pair and a packed bfloat16 pair (SIMD of two lanes, the f16x2 and bf16x2 items). A copy is a move of the
bits, so every word returns unchanged, NaN payloads included. The words are written as uint32, which float32 cannot hold exactly."""

from std.math import ceildiv
from std.memory import bitcast
from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from std.sys import size_of

comptime BLOCK = 256
comptime COPIES = 2
comptime MULTIPLIER = 40503


def copy_words(n: Int64, codes: Pointer[Float32, MutAnyOrigin], y: Pointer[UInt32, MutAnyOrigin]):
    var i = Int(global_idx.x)
    if i < Int(n):
        var code = Int(codes[unsafe_offset=i])
        var partner = (code * MULTIPLIER) & 0xFFFF
        var word = UInt32(code | (partner << 16))
        var half = bitcast[DType.float16, 2](word)
        var brain = bitcast[DType.bfloat16, 2](word)
        y[unsafe_offset=i * COPIES] = bitcast[DType.uint32, 1](half)
        y[unsafe_offset=i * COPIES + 1] = bitcast[DType.uint32, 1](brain)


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
        self.dev_y = self.ctx.enqueue_create_buffer[DType.uint32](self.n * COPIES)
        self.y = List[UInt32](length=self.n * COPIES, fill=UInt32(0))
        var codes = load[DType.float32](work + "/in/codes.bin", self.n)
        self.ctx.enqueue_copy(dst_buf=self.dev_codes, src_ptr=codes.unsafe_ptr())
        self.ctx.synchronize()
        _ = codes^

    def launch(mut self) raises:
        self.ctx.enqueue_function[copy_words](
            Int64(self.n), self.dev_codes, self.dev_y, grid_dim=ceildiv(self.n, BLOCK), block_dim=BLOCK
        )

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.uint32.bin", self.y)
