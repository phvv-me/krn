"""KernelBench level 1, problem 4 in Mojo: y = A @ x, one block of 256 threads per row of A. Each thread sums its strided columns
of the row, and the block's sum reduces the partial sums through warp shuffles and shared memory. A bandwidth-bound row reduction,
not a GEMM, as the matmul family prescribes for matrix-vector products."""

from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.primitives import block
from host_files import load, store

comptime THREADS = 256


def matvec(k: Int32, a: Pointer[Float32, MutAnyOrigin], x: Pointer[Float32, MutAnyOrigin], y: Pointer[Float32, MutAnyOrigin]):
    var big_k = Int(k)
    var row = Int(block_idx.x)
    var acc = Float32(0)
    for c in range(Int(thread_idx.x), big_k, THREADS):
        acc += a[unsafe_offset=row * big_k + c] * x[unsafe_offset=c]
    var total = block.sum[block_size=THREADS, broadcast=True](acc)
    if thread_idx.x == 0:
        y[unsafe_offset=row] = total


struct Job:
    var ctx: DeviceContext
    var m: Int
    var k: Int
    var y: List[Float32]
    var dev_a: DeviceBuffer[DType.float32]
    var dev_x: DeviceBuffer[DType.float32]
    var dev_y: DeviceBuffer[DType.float32]

    def __init__(out self, work: String, constants: Dict[String, String]) raises:
        self.ctx = DeviceContext()
        self.m = Int(String(constants["m"]))
        self.k = Int(String(constants["k"]))
        self.dev_a = self.ctx.enqueue_create_buffer[DType.float32](self.m * self.k)
        self.dev_x = self.ctx.enqueue_create_buffer[DType.float32](self.k)
        self.dev_y = self.ctx.enqueue_create_buffer[DType.float32](self.m)
        self.y = List[Float32](length=self.m, fill=Float32(0))
        var a = load[DType.float32](work + "/in/a.bin", self.m * self.k)
        var x = load[DType.float32](work + "/in/x.bin", self.k)
        self.ctx.enqueue_copy(dst_buf=self.dev_a, src_ptr=a.unsafe_ptr())
        self.ctx.enqueue_copy(dst_buf=self.dev_x, src_ptr=x.unsafe_ptr())
        self.ctx.synchronize()
        _ = a^
        _ = x^

    def launch(mut self) raises:
        self.ctx.enqueue_function[matvec](
            Int32(self.k), self.dev_a, self.dev_x, self.dev_y, grid_dim=self.m, block_dim=THREADS,
        )

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.bin", self.y)
