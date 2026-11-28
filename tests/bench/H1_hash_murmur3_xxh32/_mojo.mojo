"""Correctness folder H1 in Mojo: murmur3_32 and xxh32 of each 16-bit key as its four little-endian bytes, at seed 0 and at the seed
0x9E3779B1, one thread a key. The published steps of MurmurHash3_x86_32 (Austin Appleby) and XXH32 (Yann Collet) run on UInt32 values,
whose products and sums wrap to 32 bits, with rotations as two shifts and an or. Each key writes its four 32-bit hashes as uint32."""

from std.math import ceildiv
from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from std.sys import size_of

comptime BLOCK = 256
comptime HASHES = 4
comptime SEED = UInt32(0x9E3779B1)
comptime MURMUR_C1 = UInt32(0xCC9E2D51)
comptime MURMUR_C2 = UInt32(0x1B873593)
comptime PRIME32_2 = UInt32(0x85EBCA77)
comptime PRIME32_3 = UInt32(0xC2B2AE3D)
comptime PRIME32_4 = UInt32(0x27D4EB2F)
comptime PRIME32_5 = UInt32(0x165667B1)


def rotl(value: UInt32, shift: UInt32) -> UInt32:
    return (value << shift) | (value >> (32 - shift))


def murmur3_32(key: UInt32, seed: UInt32) -> UInt32:
    var k = rotl(key * MURMUR_C1, 15) * MURMUR_C2
    var h = rotl(seed ^ k, 13) * 5 + UInt32(0xE6546B64)
    h = h ^ 4
    h = h ^ (h >> 16)
    h = h * UInt32(0x85EBCA6B)
    h = h ^ (h >> 13)
    h = h * UInt32(0xC2B2AE35)
    return h ^ (h >> 16)


def xxh32(key: UInt32, seed: UInt32) -> UInt32:
    var h = seed + PRIME32_5 + 4
    h = rotl(h + key * PRIME32_3, 17) * PRIME32_4
    h = h ^ (h >> 15)
    h = h * PRIME32_2
    h = h ^ (h >> 13)
    h = h * PRIME32_3
    return h ^ (h >> 16)


def hash_keys(n: Int64, keys: Pointer[Float32, MutAnyOrigin], y: Pointer[UInt32, MutAnyOrigin]):
    var i = Int(global_idx.x)
    if i < Int(n):
        var key = UInt32(Int(keys[unsafe_offset=i]))
        y[unsafe_offset=i * HASHES] = murmur3_32(key, 0)
        y[unsafe_offset=i * HASHES + 1] = xxh32(key, 0)
        y[unsafe_offset=i * HASHES + 2] = murmur3_32(key, SEED)
        y[unsafe_offset=i * HASHES + 3] = xxh32(key, SEED)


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
    var dev_keys: DeviceBuffer[DType.float32]
    var dev_y: DeviceBuffer[DType.uint32]

    def __init__(out self, work: String, constants: Dict[String, String]) raises:
        self.ctx = DeviceContext()
        self.n = Int(String(constants["keys"]))
        self.dev_keys = self.ctx.enqueue_create_buffer[DType.float32](self.n)
        self.dev_y = self.ctx.enqueue_create_buffer[DType.uint32](self.n * HASHES)
        self.y = List[UInt32](length=self.n * HASHES, fill=UInt32(0))
        var keys = load[DType.float32](work + "/in/keys.bin", self.n)
        self.ctx.enqueue_copy(dst_buf=self.dev_keys, src_ptr=keys.unsafe_ptr())
        self.ctx.synchronize()
        _ = keys^

    def launch(mut self) raises:
        self.ctx.enqueue_function[hash_keys](
            Int64(self.n), self.dev_keys, self.dev_y, grid_dim=ceildiv(self.n, BLOCK), block_dim=BLOCK
        )

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.uint32.bin", self.y)
