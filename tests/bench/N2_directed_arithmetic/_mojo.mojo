"""Correctness folder N2 (directed arithmetic) in Mojo: each float32 add and multiply rounded to nearest, its exact error in float32 (Knuth's
TwoSum for the sum, and fma for the product, whose error is representable), and one nextafter step toward the named side wherever that
error points. Mojo offers no per-operation rounding mode on the Apple GPU, so the directed results are the plain idiom features.md names
for N2. Zero signs follow IEEE 754 as the folder's reference states."""

from std.math import ceildiv, copysign, fma, inf, nextafter
from std.memory import bitcast
from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from std.sys import size_of

comptime BLOCK = 256
comptime COLUMNS = 6


def negative(x: Float32) -> Bool:
    return bitcast[DType.uint32](x) >> 31 == 1


def rounded_down(nearest: Float32, error: Float32) -> Float32:
    return nextafter(nearest, -inf[DType.float32]()) if error < 0 else nearest


def rounded_up(nearest: Float32, error: Float32) -> Float32:
    return nextafter(nearest, inf[DType.float32]()) if error > 0 else nearest


def directed_pairs(n: Int64, a_in: Pointer[Float32, MutAnyOrigin], b_in: Pointer[Float32, MutAnyOrigin], y: Pointer[Float32, MutAnyOrigin]):
    var i = Int(global_idx.x)
    if i < Int(n):
        var a = a_in[unsafe_offset=i]
        var b = b_in[unsafe_offset=i]
        var total = a + b
        var virtual = total - a
        var total_error = (a - (total - virtual)) + (b - virtual)
        var product = a * b
        var product_error = fma(a, b, -product)
        var zero_sign = Float32(-1) if negative(a) or negative(b) else Float32(1)
        var total_down = copysign(Float32(0), zero_sign) if total == 0 else rounded_down(total, total_error)
        var row = i * COLUMNS
        y[unsafe_offset=row] = total_down
        y[unsafe_offset=row + 1] = rounded_up(total, total_error)
        y[unsafe_offset=row + 2] = rounded_down(total, total_error) if total > 0 else rounded_up(total, total_error)
        y[unsafe_offset=row + 3] = rounded_down(product, product_error)
        y[unsafe_offset=row + 4] = rounded_up(product, product_error)
        y[unsafe_offset=row + 5] = rounded_down(product, product_error) if product > 0 else rounded_up(product, product_error)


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
    var dev_a: DeviceBuffer[DType.float32]
    var dev_b: DeviceBuffer[DType.float32]
    var dev_y: DeviceBuffer[DType.float32]

    def __init__(out self, work: String, constants: Dict[String, String]) raises:
        self.ctx = DeviceContext()
        self.n = Int(String(constants["pairs"]))
        self.dev_a = self.ctx.enqueue_create_buffer[DType.float32](self.n)
        self.dev_b = self.ctx.enqueue_create_buffer[DType.float32](self.n)
        self.dev_y = self.ctx.enqueue_create_buffer[DType.float32](self.n * COLUMNS)
        self.y = List[Float32](length=self.n * COLUMNS, fill=Float32(0))
        var a = load[DType.float32](work + "/in/a.bin", self.n)
        var b = load[DType.float32](work + "/in/b.bin", self.n)
        self.ctx.enqueue_copy(dst_buf=self.dev_a, src_ptr=a.unsafe_ptr())
        self.ctx.enqueue_copy(dst_buf=self.dev_b, src_ptr=b.unsafe_ptr())
        self.ctx.synchronize()
        _ = a^
        _ = b^

    def launch(mut self) raises:
        self.ctx.enqueue_function[directed_pairs](
            Int64(self.n), self.dev_a, self.dev_b, self.dev_y, grid_dim=ceildiv(self.n, BLOCK), block_dim=BLOCK
        )

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.bin", self.y)
