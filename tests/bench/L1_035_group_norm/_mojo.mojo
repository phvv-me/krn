"""KernelBench level 1, problem 35 in Mojo: group normalization into eight groups, one block of 256 threads per (sample, group). The
channels of a group are consecutive, so each (sample, group) is one contiguous row of channels per group times dim1 times dim2
values. The block sums the row for the mean and the centered squares for the biased variance with the library's block.sum, then
writes the normalized row in one kernel (Wu and He, "Group Normalization", 2018). Unit scale and zero shift, in float32."""

from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.primitives import block
from std.math import sqrt
from std.sys import size_of

comptime BLOCK = 256
comptime GROUPS = 8
comptime EPS = Float32(0.00001)


def group_norm_rows(n: Int64, x: Pointer[Float32, MutAnyOrigin], y: Pointer[Float32, MutAnyOrigin]):
    var count = Int(n)
    var base = Int(block_idx.x) * count
    var s = Float32(0)
    for i in range(Int(thread_idx.x), count, BLOCK):
        s += x[unsafe_offset=base + i]
    var mean = block.sum[block_size=BLOCK, broadcast=True](s) / Float32(count)
    var q = Float32(0)
    for i in range(Int(thread_idx.x), count, BLOCK):
        var d = x[unsafe_offset=base + i] - mean
        q += d * d
    var scale = 1.0 / sqrt(block.sum[block_size=BLOCK, broadcast=True](q) / Float32(count) + EPS)
    for i in range(Int(thread_idx.x), count, BLOCK):
        y[unsafe_offset=base + i] = (x[unsafe_offset=base + i] - mean) * scale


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
    var groups: Int
    var group: Int
    var y: List[Float32]
    var dev_x: DeviceBuffer[DType.float32]
    var dev_y: DeviceBuffer[DType.float32]

    def __init__(out self, work: String, constants: Dict[String, String]) raises:
        self.ctx = DeviceContext()
        var batch = Int(String(constants["batch"]))
        self.groups = batch * GROUPS
        self.group = Int(String(constants["features"])) // GROUPS * Int(String(constants["dim1"])) * Int(String(constants["dim2"]))
        var n = self.groups * self.group
        self.dev_x = self.ctx.enqueue_create_buffer[DType.float32](n)
        self.dev_y = self.ctx.enqueue_create_buffer[DType.float32](n)
        self.y = List[Float32](length=n, fill=Float32(0))
        var x = load[DType.float32](work + "/in/x.bin", n)
        self.ctx.enqueue_copy(dst_buf=self.dev_x, src_ptr=x.unsafe_ptr())
        self.ctx.synchronize()
        _ = x^

    def launch(mut self) raises:
        self.ctx.enqueue_function[group_norm_rows](
            Int64(self.group), self.dev_x, self.dev_y, grid_dim=self.groups, block_dim=BLOCK
        )

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.bin", self.y)
