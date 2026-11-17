"""KernelBench level 1, problem 89 in Mojo: the prefix sum of each row, one block per row. Each 256-element chunk is an
inclusive scan in shared memory (Hillis and Steele, 8 steps), and the chunk total carries into the next chunk."""

from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.sync import barrier
from layout import row_major
from layout.tile_tensor import stack_allocation
from std.sys import size_of

comptime BLOCK = 256


def cumsum_rows(length: Int32, x: Pointer[Float32, MutAnyOrigin], y: Pointer[Float32, MutAnyOrigin]):
    var buf = stack_allocation[dtype=DType.float32, address_space=.SHARED](row_major[BLOCK]())
    var t = Int(thread_idx.x)
    var n = Int(length)
    var base = Int(block_idx.x) * n
    var carry = Float32(0)
    for c0 in range(0, n, BLOCK):
        var i = c0 + t
        buf[t] = x[unsafe_offset=base + i] if i < n else Float32(0)
        barrier()
        var offset = 1
        while offset < BLOCK:
            var add = buf[t - offset] if t >= offset else Float32(0)
            barrier()
            buf[t] = buf[t] + add
            barrier()
            offset *= 2
        if i < n:
            y[unsafe_offset=base + i] = buf[t] + carry
        carry += buf[BLOCK - 1]
        barrier()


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
    var batch: Int
    var length: Int
    var y: List[Float32]
    var dev_x: DeviceBuffer[DType.float32]
    var dev_y: DeviceBuffer[DType.float32]

    def __init__(out self, work: String, constants: Dict[String, String]) raises:
        self.ctx = DeviceContext()
        self.batch = Int(String(constants["batch"]))
        self.length = Int(String(constants["length"]))
        var n = self.batch * self.length
        self.dev_x = self.ctx.enqueue_create_buffer[DType.float32](n)
        self.dev_y = self.ctx.enqueue_create_buffer[DType.float32](n)
        self.y = List[Float32](length=n, fill=Float32(0))
        var x = load[DType.float32](work + "/in/x.bin", n)
        self.ctx.enqueue_copy(dst_buf=self.dev_x, src_ptr=x.unsafe_ptr())
        self.ctx.synchronize()
        _ = x^

    def launch(mut self) raises:
        self.ctx.enqueue_function[cumsum_rows](
            Int32(self.length), self.dev_x, self.dev_y, grid_dim=self.batch, block_dim=BLOCK
        )

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.bin", self.y)
