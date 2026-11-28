"""Correctness folder F9 (fp6 codes) in Mojo: each of the 64 codes of E2M3 and E3M2 decoded by the OCP MX closed form, its significand scaled
exactly with ldexp, and re-encoded from the decoded value: the binade from the float32 exponent field, the mantissa rounded to nearest
with ties to even, and the fields rebuilt. Mojo has no 6-bit float element type, so both directions are integer and float32 arithmetic.
Each row holds the decoded value and the code of E2M3, then of E3M2, written as float32."""

from std.math import floor, ldexp
from std.memory import bitcast
from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from std.sys import size_of

comptime BLOCK = 64
comptime COLUMNS = 4


def decode(code: Int, exponent_bits: Int, mantissa_bits: Int, bias: Int) -> Float32:
    var sign = code >> (exponent_bits + mantissa_bits)
    var exponent = (code >> mantissa_bits) & ((1 << exponent_bits) - 1)
    var mantissa = code & ((1 << mantissa_bits) - 1)
    var significand = mantissa if exponent == 0 else mantissa | (1 << mantissa_bits)
    var magnitude = ldexp(Float32(significand), Int32(max(exponent, 1) - bias - mantissa_bits))
    return -magnitude if sign == 1 else magnitude


def encode(value: Float32, exponent_bits: Int, mantissa_bits: Int, bias: Int) -> Int:
    var magnitude = abs(value)
    var binade = max(Int((bitcast[DType.uint32](magnitude) >> 23)) - 127, 1 - bias)
    var scaled = ldexp(magnitude, Int32(mantissa_bits - binade))
    var whole = floor(scaled)
    var steps = Int(whole)
    var fraction = scaled - whole
    if fraction > 0.5 or (fraction == 0.5 and steps % 2 == 1):
        steps += 1
    var code = ((binade + bias - 1) << mantissa_bits) + steps
    var sign = Int(bitcast[DType.uint32](value) >> 31)
    return code | (sign << (exponent_bits + mantissa_bits))


def roundtrip(codes: Pointer[Float32, MutAnyOrigin], y: Pointer[Float32, MutAnyOrigin]):
    var code = Int(codes[unsafe_offset=Int(global_idx.x)])
    var e2m3 = decode(code, 2, 3, 1)
    var e3m2 = decode(code, 3, 2, 3)
    var row = Int(global_idx.x) * COLUMNS
    y[unsafe_offset=row] = e2m3
    y[unsafe_offset=row + 1] = Float32(encode(e2m3, 2, 3, 1))
    y[unsafe_offset=row + 2] = e3m2
    y[unsafe_offset=row + 3] = Float32(encode(e3m2, 3, 2, 3))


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
        self.ctx.enqueue_function[roundtrip](self.dev_codes, self.dev_y, grid_dim=1, block_dim=self.n)

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.bin", self.y)
