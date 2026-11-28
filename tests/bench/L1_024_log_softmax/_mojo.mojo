"""KernelBench level 1, problem 24 in Mojo: the log softmax of each row, one block of 256 threads per row. Each thread streams its
strided columns with an online maximum and scaled sum (Milakov and Gimelshein, "Online normalizer calculation for softmax", 2018),
carried across the whole row. The block then merges once: block.max gives the row maximum, each thread rescales its sum to it,
and block.sum adds them. A second pass writes x - max - log(sum) in float32. The folder's _torch.py calls torch.log_softmax on dim 1."""

from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.primitives import block
from std.math import exp, log
from std.sys import size_of

comptime THREADS = 256
comptime FLOOR = Float32(-3.0e38)


def log_softmax_rows(cols: Int64, x: Pointer[Float32, MutAnyOrigin], y: Pointer[Float32, MutAnyOrigin]):
    var n = Int(cols)
    var base = Int(block_idx.x) * n
    var m = FLOOR
    var s = Float32(0)
    for c in range(Int(thread_idx.x), n, THREADS):
        var v = x[unsafe_offset=base + c]
        var m_new = max(m, v)
        s = s * exp(m - m_new) + exp(v - m_new)
        m = m_new
    var row_max = block.max[block_size=THREADS, broadcast=True](m)
    var row_log_sum = log(block.sum[block_size=THREADS, broadcast=True](s * exp(m - row_max)))
    for c in range(Int(thread_idx.x), n, THREADS):
        y[unsafe_offset=base + c] = x[unsafe_offset=base + c] - row_max - row_log_sum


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
    var rows: Int
    var cols: Int
    var y: List[Float32]
    var dev_x: DeviceBuffer[DType.float32]
    var dev_y: DeviceBuffer[DType.float32]

    def __init__(out self, work: String, constants: Dict[String, String]) raises:
        self.ctx = DeviceContext()
        self.rows = Int(String(constants["batch"]))
        self.cols = Int(String(constants["dim"]))
        var n = self.rows * self.cols
        self.dev_x = self.ctx.enqueue_create_buffer[DType.float32](n)
        self.dev_y = self.ctx.enqueue_create_buffer[DType.float32](n)
        self.y = List[Float32](length=n, fill=Float32(0))
        var x = load[DType.float32](work + "/in/x.bin", n)
        self.ctx.enqueue_copy(dst_buf=self.dev_x, src_ptr=x.unsafe_ptr())
        self.ctx.synchronize()
        _ = x^

    def launch(mut self) raises:
        self.ctx.enqueue_function[log_softmax_rows](
            Int64(self.cols), self.dev_x, self.dev_y, grid_dim=self.rows, block_dim=THREADS
        )

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.bin", self.y)
