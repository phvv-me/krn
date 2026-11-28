"""KernelBench level 1, problem 52 in Mojo: the index of the minimum over the middle axis. One thread per output element carries the best
value and its index down the reduced axis, and replaces them only on a strictly smaller value, so a tie keeps the first index as
torch.argmin does. Neighboring threads read neighboring columns, so the reads coalesce. Indices are written as float32 values."""

from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from std.math import ceildiv
from std.sys import size_of

comptime BLOCK = 256


def argmin_dim1(dim1: Int64, dim2: Int64, outputs: Int64, x: Pointer[Float32, MutAnyOrigin], y: Pointer[Float32, MutAnyOrigin]):
    var o = Int(global_idx.x)
    if o < Int(outputs):
        var big_dim1 = Int(dim1)
        var big_dim2 = Int(dim2)
        var base = (o // big_dim2) * big_dim1 * big_dim2 + o % big_dim2
        var best = x[unsafe_offset=base]
        var arg = 0
        for i in range(1, big_dim1):
            var v = x[unsafe_offset=base + i * big_dim2]
            if v < best:
                best = v
                arg = i
        y[unsafe_offset=o] = Float32(arg)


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
    var dim1: Int
    var dim2: Int
    var y: List[Float32]
    var dev_x: DeviceBuffer[DType.float32]
    var dev_y: DeviceBuffer[DType.float32]

    def __init__(out self, work: String, constants: Dict[String, String]) raises:
        self.ctx = DeviceContext()
        self.batch = Int(String(constants["batch"]))
        self.dim1 = Int(String(constants["dim1"]))
        self.dim2 = Int(String(constants["dim2"]))
        self.dev_x = self.ctx.enqueue_create_buffer[DType.float32](self.batch * self.dim1 * self.dim2)
        self.dev_y = self.ctx.enqueue_create_buffer[DType.float32](self.batch * self.dim2)
        self.y = List[Float32](length=self.batch * self.dim2, fill=Float32(0))
        var x = load[DType.float32](work + "/in/x.bin", self.batch * self.dim1 * self.dim2)
        self.ctx.enqueue_copy(dst_buf=self.dev_x, src_ptr=x.unsafe_ptr())
        self.ctx.synchronize()
        _ = x^

    def launch(mut self) raises:
        var outputs = self.batch * self.dim2
        self.ctx.enqueue_function[argmin_dim1](
            Int64(self.dim1), Int64(self.dim2), Int64(outputs), self.dev_x, self.dev_y,
            grid_dim=ceildiv(outputs, BLOCK), block_dim=BLOCK,
        )

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.bin", self.y)
