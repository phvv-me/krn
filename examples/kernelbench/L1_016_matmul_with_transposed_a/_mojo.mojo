"""KernelBench level 1, problem 16 in Mojo: C = A.T @ B with A stored as (K, M), float32. The tiles of A are loaded
with M contiguous, so A is read in its stored layout and never transposed in memory. Loads outside M, N or K read zero."""

from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.sync import barrier
from layout import row_major
from layout.tile_tensor import stack_allocation
from std.math import ceildiv
from std.sys import size_of

comptime TILE = 16


def matmul_at(m: Int32, n: Int32, k: Int32, a: Pointer[Float32, MutAnyOrigin], b: Pointer[Float32, MutAnyOrigin], c: Pointer[Float32, MutAnyOrigin]):
    var big_m = Int(m)
    var big_n = Int(n)
    var big_k = Int(k)
    var a_tile = stack_allocation[dtype=DType.float32, address_space=.SHARED](row_major[TILE, TILE]())
    var b_tile = stack_allocation[dtype=DType.float32, address_space=.SHARED](row_major[TILE, TILE]())
    var ty = Int(thread_idx.y)
    var tx = Int(thread_idx.x)
    var m0 = Int(block_idx.y) * TILE
    var n0 = Int(block_idx.x) * TILE
    var row = m0 + ty
    var col = n0 + tx
    var acc = Float32(0)
    for k0 in range(0, big_k, TILE):
        a_tile[ty, tx] = a[unsafe_offset=(k0 + ty) * big_m + m0 + tx] if k0 + ty < big_k and m0 + tx < big_m else Float32(0)
        b_tile[ty, tx] = b[unsafe_offset=(k0 + ty) * big_n + col] if k0 + ty < big_k and col < big_n else Float32(0)
        barrier()
        for kk in range(TILE):
            acc += a_tile[kk, ty] * b_tile[kk, tx]
        barrier()
    if row < big_m and col < big_n:
        c[unsafe_offset=row * big_n + col] = acc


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
    var m: Int
    var n: Int
    var k: Int
    var c: List[Float32]
    var dev_a: DeviceBuffer[DType.float32]
    var dev_b: DeviceBuffer[DType.float32]
    var dev_c: DeviceBuffer[DType.float32]

    def __init__(out self, work: String, constants: Dict[String, String]) raises:
        self.ctx = DeviceContext()
        self.m = Int(String(constants["m"]))
        self.n = Int(String(constants["n"]))
        self.k = Int(String(constants["k"]))
        self.dev_a = self.ctx.enqueue_create_buffer[DType.float32](self.k * self.m)
        self.dev_b = self.ctx.enqueue_create_buffer[DType.float32](self.k * self.n)
        self.dev_c = self.ctx.enqueue_create_buffer[DType.float32](self.m * self.n)
        self.c = List[Float32](length=self.m * self.n, fill=Float32(0))
        var a = load[DType.float32](work + "/in/a.bin", self.k * self.m)
        var b = load[DType.float32](work + "/in/b.bin", self.k * self.n)
        self.ctx.enqueue_copy(dst_buf=self.dev_a, src_ptr=a.unsafe_ptr())
        self.ctx.enqueue_copy(dst_buf=self.dev_b, src_ptr=b.unsafe_ptr())
        self.ctx.synchronize()
        _ = a^
        _ = b^

    def launch(mut self) raises:
        self.ctx.enqueue_function[matmul_at](
            Int32(self.m), Int32(self.n), Int32(self.k), self.dev_a, self.dev_b, self.dev_c,
            grid_dim=(ceildiv(self.n, TILE), ceildiv(self.m, TILE)), block_dim=(TILE, TILE),
        )

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.c.unsafe_ptr(), src_buf=self.dev_c)
        self.ctx.synchronize()
        store(work + "/out/c.bin", self.c)
