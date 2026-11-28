"""Correctness folder R1 in Mojo: the int32 word of each code, k times 2654435761 modulo 2^32 read as signed, and its wrapping inclusive and
exclusive cumulative sums, written as int32 pairs per element. One thread walks the 65536 values in order, a scan of that length
needing no parallel scheme. Arithmetic is on Int64 with the wrap to int32 after each step, so every partial sum is the int32 value
NumPy's int32 scan holds, and the output keeps all 32 bits."""

from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from std.sys import size_of

comptime MULTIPLIER = Int64(2654435761)


def wrap32(v: Int64) -> Int64:
    var u = v & 0xFFFFFFFF
    return u - ((u >> 31) << 32)


def int_scan(length: Int64, codes: Pointer[Float32, MutAnyOrigin], y: Pointer[Int32, MutAnyOrigin]):
    if thread_idx.x == 0 and block_idx.x == 0:
        var running = Int64(0)
        for i in range(Int(length)):
            var exclusive = running
            running = wrap32(running + wrap32(Int64(codes[unsafe_offset=i]) * MULTIPLIER))
            y[unsafe_offset=2 * i] = Int32(running)
            y[unsafe_offset=2 * i + 1] = Int32(exclusive)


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
    var length: Int
    var y: List[Int32]
    var dev_x: DeviceBuffer[DType.float32]
    var dev_y: DeviceBuffer[DType.int32]

    def __init__(out self, work: String, constants: Dict[String, String]) raises:
        self.ctx = DeviceContext()
        self.length = Int(String(constants["length"]))
        self.dev_x = self.ctx.enqueue_create_buffer[DType.float32](self.length)
        self.dev_y = self.ctx.enqueue_create_buffer[DType.int32](2 * self.length)
        self.y = List[Int32](length=2 * self.length, fill=Int32(0))
        var x = load[DType.float32](work + "/in/codes.bin", self.length)
        self.ctx.enqueue_copy(dst_buf=self.dev_x, src_ptr=x.unsafe_ptr())
        self.ctx.synchronize()
        _ = x^

    def launch(mut self) raises:
        self.ctx.enqueue_function[int_scan](
            Int64(self.length), self.dev_x, self.dev_y, grid_dim=1, block_dim=1
        )

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.int32.bin", self.y)
