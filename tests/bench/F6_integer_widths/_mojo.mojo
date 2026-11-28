"""Correctness folder F6 in Mojo: the low 8, 4 and 2 bits of each byte read as signed and unsigned integers, by the plain idiom of masks and
two's complement (the value minus 2^b when the top bit of the field is set). Mojo has no sub-byte element type here, so the four
sub-byte columns are integer arithmetic on the byte, as the folder's torch version computes them. The six columns are written as float32,
which holds every value."""

from std.math import ceildiv
from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from host_files import load, store

comptime BLOCK = 256
comptime COLUMNS = 6


def widths(n: Int64, codes: Pointer[Float32, MutAnyOrigin], y: Pointer[Float32, MutAnyOrigin]):
    var i = Int(global_idx.x)
    if i < Int(n):
        var byte = Int(codes[unsafe_offset=i])
        var low4 = byte & 0xF
        var low2 = byte & 0x3
        y[unsafe_offset=i * COLUMNS] = Float32(byte - 256 if byte >= 128 else byte)
        y[unsafe_offset=i * COLUMNS + 1] = Float32(byte)
        y[unsafe_offset=i * COLUMNS + 2] = Float32(low4 - 16 if low4 >= 8 else low4)
        y[unsafe_offset=i * COLUMNS + 3] = Float32(low4)
        y[unsafe_offset=i * COLUMNS + 4] = Float32(low2 - 4 if low2 >= 2 else low2)
        y[unsafe_offset=i * COLUMNS + 5] = Float32(low2)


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
        self.ctx.enqueue_function[widths](
            Int64(self.n), self.dev_codes, self.dev_y, grid_dim=ceildiv(self.n, BLOCK), block_dim=BLOCK
        )

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.bin", self.y)
