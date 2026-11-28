"""Correctness folder C4 (cluster and distributed shared memory) in Mojo: each block takes its partner block's integer parts, the partner
of block b being b xor 1, as a cluster of two consecutive blocks pairs. Metal has no thread-block clusters and no distributed shared
memory, so the version gathers the partner block's row from global memory, the plain idiom features.md names for C4. The integer
parts are taken as Int, exact in float32 for values below 1024."""

from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from std.sys import size_of

comptime THREADS = 128


def exchange(values: Pointer[Float32, MutAnyOrigin], y: Pointer[Float32, MutAnyOrigin]):
    var block = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    var partner = block ^ 1
    y[unsafe_offset=block * THREADS + lane] = Float32(Int(values[unsafe_offset=partner * THREADS + lane]))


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
    var blocks: Int
    var count: Int
    var y: List[Float32]
    var dev_values: DeviceBuffer[DType.float32]
    var dev_y: DeviceBuffer[DType.float32]

    def __init__(out self, work: String, constants: Dict[String, String]) raises:
        self.ctx = DeviceContext()
        self.blocks = Int(String(constants["blocks"]))
        self.count = self.blocks * THREADS
        self.dev_values = self.ctx.enqueue_create_buffer[DType.float32](self.count)
        self.dev_y = self.ctx.enqueue_create_buffer[DType.float32](self.count)
        self.y = List[Float32](length=self.count, fill=Float32(0))
        var values = load[DType.float32](work + "/in/values.bin", self.count)
        self.ctx.enqueue_copy(dst_buf=self.dev_values, src_ptr=values.unsafe_ptr())
        self.ctx.synchronize()
        _ = values^

    def launch(mut self) raises:
        self.ctx.enqueue_function[exchange](self.dev_values, self.dev_y, grid_dim=self.blocks, block_dim=THREADS)

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.bin", self.y)
