"""Correctness folder U1 (UTF-8 two-byte rows) in Mojo: the first invalid byte, validity and code-point count of each row, from the closed form of
Unicode's well-formed byte table (Table 3-7), one thread a row. A row is valid when both bytes are ASCII (two code points) or a lead byte C2 to DF
meets a continuation byte 80 to BF (one). Otherwise its first invalid byte is the second when the first is ASCII, else the first. The outputs are
uint32, since 4294967295 (no invalid byte) is past float32's exact integers."""

from std.math import ceildiv
from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from std.sys import size_of

comptime BLOCK = 256
comptime COLUMNS = 3
comptime NONE = UInt32(0xFFFFFFFF)


def utf8_rows(n: Int64, codes: Pointer[Float32, MutAnyOrigin], y: Pointer[UInt32, MutAnyOrigin]):
    var i = Int(global_idx.x)
    if i < Int(n):
        var pattern = Int(codes[unsafe_offset=i])
        var first = pattern >> 8
        var second = pattern & 0xFF
        var ascii_first = first < 0x80
        var valid = (ascii_first and (second < 0x80)) or (first >= 0xC2 and first <= 0xDF and second >= 0x80 and second <= 0xBF)
        var row = i * COLUMNS
        y[unsafe_offset=row] = NONE if valid else UInt32(1 if ascii_first else 0)
        y[unsafe_offset=row + 1] = UInt32(1) if valid else UInt32(0)
        y[unsafe_offset=row + 2] = UInt32(1 + (1 if ascii_first else 0)) if valid else UInt32(0)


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
        self.n = Int(String(constants["rows"]))
        self.dev_codes = self.ctx.enqueue_create_buffer[DType.float32](self.n)
        self.dev_y = self.ctx.enqueue_create_buffer[DType.uint32](self.n * COLUMNS)
        self.y = List[UInt32](length=self.n * COLUMNS, fill=UInt32(0))
        var codes = load[DType.float32](work + "/in/codes.bin", self.n)
        self.ctx.enqueue_copy(dst_buf=self.dev_codes, src_ptr=codes.unsafe_ptr())
        self.ctx.synchronize()
        _ = codes^

    def launch(mut self) raises:
        self.ctx.enqueue_function[utf8_rows](
            Int64(self.n), self.dev_codes, self.dev_y, grid_dim=ceildiv(self.n, BLOCK), block_dim=BLOCK
        )

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.uint32.bin", self.y)
