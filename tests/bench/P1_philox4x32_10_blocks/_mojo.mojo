"""Correctness folder P1 (Philox) in Mojo: Philox-4x32-10 of each counter block, one thread a block, from the Random123 definition (Salmon,
Moraes, Dror and Shaw, SC11). The counter and key words are the folder's affine maps of the pattern, built in the kernel. Each round takes
the high and low words of two 32-bit products, computed as 64-bit integers, and the key steps by the Weyl constants before every round
after the first. The four words of each block are written as uint32."""

from std.math import ceildiv
from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from std.sys import size_of

comptime BLOCK = 256
comptime WORDS = 4
comptime M0 = UInt64(0xD2511F53)
comptime M1 = UInt64(0xCD9E8D57)
comptime W0 = UInt32(0x9E3779B9)
comptime W1 = UInt32(0xBB67AE85)
comptime LOW32 = UInt64(0xFFFFFFFF)


def philox(
    c0: UInt32, c1: UInt32, c2: UInt32, c3: UInt32, k0: UInt32, k1: UInt32, y: Pointer[UInt32, MutAnyOrigin], row: Int
):
    var a = c0
    var b = c1
    var c = c2
    var d = c3
    var key0 = k0
    var key1 = k1
    for r in range(10):
        if r > 0:
            key0 = key0 + W0
            key1 = key1 + W1
        var product0 = UInt64(a) * M0
        var product1 = UInt64(c) * M1
        var next_a = UInt32((product1 >> 32) & LOW32) ^ b ^ key0
        var next_b = UInt32(product1 & LOW32)
        var next_c = UInt32((product0 >> 32) & LOW32) ^ d ^ key1
        var next_d = UInt32(product0 & LOW32)
        a = next_a
        b = next_b
        c = next_c
        d = next_d
    y[unsafe_offset=row] = a
    y[unsafe_offset=row + 1] = b
    y[unsafe_offset=row + 2] = c
    y[unsafe_offset=row + 3] = d


def philox_blocks(n: Int64, codes: Pointer[Float32, MutAnyOrigin], y: Pointer[UInt32, MutAnyOrigin]):
    var i = Int(global_idx.x)
    if i < Int(n):
        var k = UInt32(Int(codes[unsafe_offset=i]))
        philox(
            k * UInt32(0x9E3779B9) + UInt32(0x243F6A88),
            k * UInt32(0x85EBCA6B) + UInt32(0x13198A2E),
            k * UInt32(0xC2B2AE35) + UInt32(0x03707344),
            k * UInt32(0x27D4EB2F) + UInt32(0x165667B1),
            (k ^ UInt32(0xA4093822)) * UInt32(0x9E3779B1),
            (k + UInt32(0x299F31D0)) * UInt32(0x85EBCA77),
            y,
            i * WORDS,
        )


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
        self.n = Int(String(constants["blocks"]))
        self.dev_codes = self.ctx.enqueue_create_buffer[DType.float32](self.n)
        self.dev_y = self.ctx.enqueue_create_buffer[DType.uint32](self.n * WORDS)
        self.y = List[UInt32](length=self.n * WORDS, fill=UInt32(0))
        var codes = load[DType.float32](work + "/in/codes.bin", self.n)
        self.ctx.enqueue_copy(dst_buf=self.dev_codes, src_ptr=codes.unsafe_ptr())
        self.ctx.synchronize()
        _ = codes^

    def launch(mut self) raises:
        self.ctx.enqueue_function[philox_blocks](
            Int64(self.n), self.dev_codes, self.dev_y, grid_dim=ceildiv(self.n, BLOCK), block_dim=BLOCK
        )

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.uint32.bin", self.y)
