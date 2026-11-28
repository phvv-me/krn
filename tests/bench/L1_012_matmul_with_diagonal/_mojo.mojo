"""KernelBench level 1, problem 12 in Mojo: C = diag(A) @ B, where A holds the diagonal of an N by N matrix and B is N by M. The product
scales row i of B by A[i], so no dot product is taken: one threadgroup per row of C, its threads walking the row, each reading the row's diagonal
entry and its own element of B. A bandwidth-bound elementwise kernel, as the matmul family prescribes for a diagonal product."""

from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from std.math import ceildiv
from std.sys import size_of

comptime BLOCK = 256


def diag_scale(row_len: Int64, a: Pointer[Float32, MutAnyOrigin], b: Pointer[Float32, MutAnyOrigin], c: Pointer[Float32, MutAnyOrigin]):
    var n = Int(row_len)
    var row = Int(block_idx.x)
    var scale = a[unsafe_offset=row]
    for j in range(Int(thread_idx.x), n, BLOCK):
        c[unsafe_offset=row * n + j] = scale * b[unsafe_offset=row * n + j]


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
    var total: Int
    var c: List[Float32]
    var dev_a: DeviceBuffer[DType.float32]
    var dev_b: DeviceBuffer[DType.float32]
    var dev_c: DeviceBuffer[DType.float32]

    def __init__(out self, work: String, constants: Dict[String, String]) raises:
        self.ctx = DeviceContext()
        var n = Int(String(constants["n"]))
        self.m = Int(String(constants["m"]))
        self.total = n * self.m
        self.dev_a = self.ctx.enqueue_create_buffer[DType.float32](n)
        self.dev_b = self.ctx.enqueue_create_buffer[DType.float32](self.total)
        self.dev_c = self.ctx.enqueue_create_buffer[DType.float32](self.total)
        self.c = List[Float32](length=self.total, fill=Float32(0))
        var a = load[DType.float32](work + "/in/a.bin", n)
        var b = load[DType.float32](work + "/in/b.bin", self.total)
        self.ctx.enqueue_copy(dst_buf=self.dev_a, src_ptr=a.unsafe_ptr())
        self.ctx.enqueue_copy(dst_buf=self.dev_b, src_ptr=b.unsafe_ptr())
        self.ctx.synchronize()
        _ = a^
        _ = b^

    def launch(mut self) raises:
        self.ctx.enqueue_function[diag_scale](
            Int64(self.m), self.dev_a, self.dev_b, self.dev_c,
            grid_dim=self.total // self.m, block_dim=BLOCK,
        )

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.c.unsafe_ptr(), src_buf=self.dev_c)
        self.ctx.synchronize()
        store(work + "/out/c.bin", self.c)
