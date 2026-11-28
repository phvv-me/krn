"""Correctness folder F7 (packed pairs) in Mojo: each word of two 16-bit lanes, lane 0 the code and lane 1 its partner under the odd
multiplier 40503, unpacked as u16x2 and as i16x2 (the same bits read as packed unsigned and signed items), then repacked by the packed
items back into a word. The unsigned lanes, the signed lanes and both repacked words are written as int64, which holds every column
exactly: the lanes of i16x2 are negative, and a repacked u16x2 word needs 32 bits."""

from std.math import ceildiv
from std.memory import bitcast
from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from std.sys import size_of

comptime BLOCK = 256
comptime COLUMNS = 6
comptime MULTIPLIER = 40503


def unpack_pairs(n: Int64, codes: Pointer[Float32, MutAnyOrigin], y: Pointer[Int64, MutAnyOrigin]):
    var i = Int(global_idx.x)
    if i < Int(n):
        var code = Int(codes[unsafe_offset=i])
        var partner = (code * MULTIPLIER) & 0xFFFF
        var word = UInt32(code | (partner << 16))
        var unsigned = bitcast[DType.uint16, 2](word)
        var signed = bitcast[DType.int16, 2](word)
        var u0 = Int64(unsigned[0])
        var u1 = Int64(unsigned[1])
        y[unsafe_offset=i * COLUMNS] = u0
        y[unsafe_offset=i * COLUMNS + 1] = u1
        y[unsafe_offset=i * COLUMNS + 2] = Int64(bitcast[DType.uint32, 1](unsigned))
        y[unsafe_offset=i * COLUMNS + 3] = Int64(signed[0])
        y[unsafe_offset=i * COLUMNS + 4] = Int64(signed[1])
        y[unsafe_offset=i * COLUMNS + 5] = Int64(bitcast[DType.uint32, 1](signed))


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
    var y: List[Int64]
    var dev_codes: DeviceBuffer[DType.float32]
    var dev_y: DeviceBuffer[DType.int64]

    def __init__(out self, work: String, constants: Dict[String, String]) raises:
        self.ctx = DeviceContext()
        self.n = Int(String(constants["codes"]))
        self.dev_codes = self.ctx.enqueue_create_buffer[DType.float32](self.n)
        self.dev_y = self.ctx.enqueue_create_buffer[DType.int64](self.n * COLUMNS)
        self.y = List[Int64](length=self.n * COLUMNS, fill=Int64(0))
        var codes = load[DType.float32](work + "/in/codes.bin", self.n)
        self.ctx.enqueue_copy(dst_buf=self.dev_codes, src_ptr=codes.unsafe_ptr())
        self.ctx.synchronize()
        _ = codes^

    def launch(mut self) raises:
        self.ctx.enqueue_function[unpack_pairs](
            Int64(self.n), self.dev_codes, self.dev_y, grid_dim=ceildiv(self.n, BLOCK), block_dim=BLOCK
        )

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.int64.bin", self.y)
