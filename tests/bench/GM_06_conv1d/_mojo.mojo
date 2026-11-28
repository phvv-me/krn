"""GPU MODE problem 6 in Mojo: the 1D valid correlation out[i] = sum over k of x[i + k] w[k], one thread per output element walking the taps.
Neighboring threads read neighboring inputs, so the reads coalesce, and the taps are read from the cache shared by the block. Float32
throughout."""

from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from std.math import ceildiv
from std.sys import size_of

comptime BLOCK = 256


def conv1d_valid(taps: Int64, outputs: Int64, x: Pointer[Float32, MutAnyOrigin], w: Pointer[Float32, MutAnyOrigin], y: Pointer[Float32, MutAnyOrigin]):
    var i = Int(global_idx.x)
    if i < Int(outputs):
        var acc = Float32(0)
        for k in range(Int(taps)):
            acc += x[unsafe_offset=i + k] * w[unsafe_offset=k]
        y[unsafe_offset=i] = acc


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
    var n: Int
    var taps: Int
    var outputs: Int
    var y: List[Float32]
    var dev_x: DeviceBuffer[DType.float32]
    var dev_w: DeviceBuffer[DType.float32]
    var dev_y: DeviceBuffer[DType.float32]

    def __init__(out self, work: String, constants: Dict[String, String]) raises:
        self.ctx = DeviceContext()
        self.n = Int(String(constants["n"]))
        self.taps = Int(String(constants["k"]))
        self.outputs = self.n - self.taps + 1
        self.dev_x = self.ctx.enqueue_create_buffer[DType.float32](self.n)
        self.dev_w = self.ctx.enqueue_create_buffer[DType.float32](self.taps)
        self.dev_y = self.ctx.enqueue_create_buffer[DType.float32](self.outputs)
        self.y = List[Float32](length=self.outputs, fill=Float32(0))
        var x = load[DType.float32](work + "/in/x.bin", self.n)
        self.ctx.enqueue_copy(dst_buf=self.dev_x, src_ptr=x.unsafe_ptr())
        var w = load[DType.float32](work + "/in/w.bin", self.taps)
        self.ctx.enqueue_copy(dst_buf=self.dev_w, src_ptr=w.unsafe_ptr())
        self.ctx.synchronize()
        _ = x^
        _ = w^

    def launch(mut self) raises:
        self.ctx.enqueue_function[conv1d_valid](
            Int64(self.taps), Int64(self.outputs), self.dev_x, self.dev_w, self.dev_y,
            grid_dim=ceildiv(self.outputs, BLOCK), block_dim=BLOCK,
        )

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.bin", self.y)
