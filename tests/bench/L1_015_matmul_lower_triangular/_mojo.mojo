"""KernelBench level 1, problem 15 in Mojo: C = tril(A @ B) of two N by N matrices. On Apple GPUs four simdgroups per threadgroup compute 64 by 64 blocks
from 8 by 8 simdgroup matrices, a block wholly above the diagonal skips its K walk, and each fragment is staged through threadgroup scratch so that
each entry is kept or zeroed by its position. Setup zero-pads the inputs to whole blocks. Other targets run the register tile."""

from std.ffi import external_call
from std.math import ceildiv
from std.memory import AddressSpace
from max.gpu import block_idx, thread_idx
from max.gpu.host.info import get_gpu_target
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.sync import barrier
from layout import row_major
from layout.tile_tensor import stack_allocation
from host_files import load, store
from shared_matmul import BM, BN, LOWER, REG_THREADS, matmul, padded
from shared_simd_triangle import simd_triangle

comptime BLOCK = 64
comptime SUB = 32
comptime FRAG = 8
comptime THREADS = 128
comptime FRAG_T = SIMD[DType.float32, 64]


struct Job:
    var ctx: DeviceContext
    var m: Int
    var n: Int
    var k: Int
    var mp: Int
    var np: Int
    var kp: Int
    var c: List[Float32]
    var dev_a: DeviceBuffer[DType.float32]
    var dev_b: DeviceBuffer[DType.float32]
    var dev_c: DeviceBuffer[DType.float32]

    def __init__(out self, work: String, constants: Dict[String, String]) raises:
        self.ctx = DeviceContext()
        self.m = Int(String(constants["n"]))
        self.n = Int(String(constants["n"]))
        self.k = Int(String(constants["n"]))
        self.mp = padded(self.m, BLOCK)
        self.np = padded(self.n, BLOCK)
        self.kp = padded(self.k, FRAG)
        self.dev_a = self.ctx.enqueue_create_buffer[DType.float32](self.mp * self.kp)
        self.dev_b = self.ctx.enqueue_create_buffer[DType.float32](self.kp * self.np)
        self.dev_c = self.ctx.enqueue_create_buffer[DType.float32](self.mp * self.np)
        self.c = List[Float32](length=self.m * self.n, fill=Float32(0))
        var a = load[DType.float32](work + "/in/a.bin", self.m * self.k)
        var b = load[DType.float32](work + "/in/b.bin", self.k * self.n)
        var pa = List[Float32](length=self.mp * self.kp, fill=Float32(0))
        for row in range(self.m):
            for col in range(self.k):
                pa[row * self.kp + col] = a[row * self.k + col]
        var pb = List[Float32](length=self.kp * self.np, fill=Float32(0))
        for row in range(self.k):
            for col in range(self.n):
                pb[row * self.np + col] = b[row * self.n + col]
        self.ctx.enqueue_copy(dst_buf=self.dev_a, src_ptr=pa.unsafe_ptr())
        self.ctx.enqueue_copy(dst_buf=self.dev_b, src_ptr=pb.unsafe_ptr())
        self.ctx.synchronize()
        _ = a^
        _ = b^
        _ = pa^
        _ = pb^

    def launch(mut self) raises:
        comptime if get_gpu_target().is_apple_gpu():
            self.ctx.enqueue_function[simd_triangle[False]](
                Int64(self.kp), Int64(self.np), Int64(self.kp),
                self.dev_a, self.dev_b, self.dev_c,
                grid_dim=(self.np // BLOCK, self.mp // BLOCK), block_dim=THREADS,
            )
        else:
            self.ctx.enqueue_function[matmul[False, LOWER]](
                Int64(self.n), Int64(self.n), Int64(self.n), Int64(self.n), Int64(1),
                self.dev_a, self.dev_b, self.dev_c,
                grid_dim=(ceildiv(self.n, BN), ceildiv(self.n, BM), 1), block_dim=(REG_THREADS, REG_THREADS),
            )

    def write_outputs(mut self, work: String) raises:
        var padded = List[Float32](length=self.mp * self.np, fill=Float32(0))
        self.ctx.enqueue_copy(dst_ptr=padded.unsafe_ptr(), src_buf=self.dev_c)
        self.ctx.synchronize()
        for row in range(self.m):
            for col in range(self.n):
                self.c[row * self.n + col] = padded[row * self.np + col]
        store(work + "/out/c.bin", self.c)
