"""KernelBench level 1, problem 11 in Mojo on Apple GPUs: C = A @ B of float32 matrices. Four simdgroups per threadgroup in a 2 by 2 arrangement, each
owning a 32 by 32 block of C as 4 by 4 accumulators of 8 by 8 simdgroup matrices, K walked in steps of 8 with the fragments loaded straight from
device memory. Setup zero-pads the inputs, so the kernel has no guards. Other targets run the register-tile form on unpadded inputs."""

from std.ffi import external_call
from std.math import ceildiv
from std.memory import AddressSpace
from max.gpu import block_idx, thread_idx
from max.gpu.host.info import get_gpu_target
from max.gpu.host import DeviceBuffer, DeviceContext
from host_files import load, store
from shared_matmul import BM, BN, FULL, REG_THREADS, matmul, padded
from shared_simd_matmul import simd_matmul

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
        self.m = Int(String(constants["b"])) * Int(String(constants["i"])) * Int(String(constants["j"]))
        self.n = Int(String(constants["k"]))
        self.k = Int(String(constants["l"]))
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
            self.ctx.enqueue_function[simd_matmul](
                Int64(self.kp), Int64(self.np), Int64(self.kp),
                self.dev_a, self.dev_b, self.dev_c,
                grid_dim=(self.np // BLOCK, self.mp // BLOCK), block_dim=THREADS,
            )
        else:
            self.ctx.enqueue_function[matmul[False, FULL]](
                Int64(self.m), Int64(self.n), Int64(self.k), Int64(self.k), Int64(1),
                self.dev_a, self.dev_b, self.dev_c,
                grid_dim=(ceildiv(self.n, BN), ceildiv(self.m, BM), 1), block_dim=(REG_THREADS, REG_THREADS),
            )

    def write_outputs(mut self, work: String) raises:
        var padded = List[Float32](length=self.mp * self.np, fill=Float32(0))
        self.ctx.enqueue_copy(dst_ptr=padded.unsafe_ptr(), src_buf=self.dev_c)
        self.ctx.synchronize()
        for row in range(self.m):
            for col in range(self.n):
                self.c[row * self.n + col] = padded[row * self.np + col]
        store(work + "/out/c.bin", self.c)
