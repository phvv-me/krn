"""Correctness folder G2 in Mojo: the chain (2x + 1)^2 as two kernels, the affine map into a device buffer and then its square, each element
rounded to float32 once per operation. Mojo's device context exposes no graph capture or second stream in this build, so the replay is
the two launches enqueued again, and the consumer's order is the order of the one stream the kernels run on, which is the ordering the
folder checks."""

from std.math import ceildiv
from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from std.sys import size_of

comptime BLOCK = 256


def affine(n: Int64, x: Pointer[Float32, MutAnyOrigin], y: Pointer[Float32, MutAnyOrigin]):
    var i = Int(global_idx.x)
    if i < Int(n):
        y[unsafe_offset=i] = 2 * x[unsafe_offset=i] + 1


def square(n: Int64, y: Pointer[Float32, MutAnyOrigin], z: Pointer[Float32, MutAnyOrigin]):
    var i = Int(global_idx.x)
    if i < Int(n):
        z[unsafe_offset=i] = y[unsafe_offset=i] * y[unsafe_offset=i]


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
    var y: List[Float32]
    var dev_x: DeviceBuffer[DType.float32]
    var dev_affine: DeviceBuffer[DType.float32]
    var dev_z: DeviceBuffer[DType.float32]

    def __init__(out self, work: String, constants: Dict[String, String]) raises:
        self.ctx = DeviceContext()
        self.n = Int(String(constants["n"]))
        self.dev_x = self.ctx.enqueue_create_buffer[DType.float32](self.n)
        self.dev_affine = self.ctx.enqueue_create_buffer[DType.float32](self.n)
        self.dev_z = self.ctx.enqueue_create_buffer[DType.float32](self.n)
        self.y = List[Float32](length=self.n, fill=Float32(0))
        var x = load[DType.float32](work + "/in/x.bin", self.n)
        self.ctx.enqueue_copy(dst_buf=self.dev_x, src_ptr=x.unsafe_ptr())
        self.ctx.synchronize()
        _ = x^

    def launch(mut self) raises:
        var grid = ceildiv(self.n, BLOCK)
        self.ctx.enqueue_function[affine](Int64(self.n), self.dev_x, self.dev_affine, grid_dim=grid, block_dim=BLOCK)
        self.ctx.enqueue_function[square](Int64(self.n), self.dev_affine, self.dev_z, grid_dim=grid, block_dim=BLOCK)

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_z)
        self.ctx.synchronize()
        store(work + "/out/y.bin", self.y)
