"""Correctness folder F4 in Mojo: each float32 subnormal of both signs, read from its uint32 pattern and copied, and multiplied by two in float32
arithmetic, the multiply being the one the folder checks. The copy is a bit move and keeps the subnormal. The product is float arithmetic, which a
target that flushes float32 subnormals (the Apple GPU) returns as zero, so the check fails on that row as the folder intends."""

from std.math import ceildiv
from std.memory import bitcast
from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from host_files import load, store

comptime BLOCK = 256
comptime COLUMNS = 4


def scale(
    n: Int64,
    positive: Pointer[UInt32, MutAnyOrigin],
    negative: Pointer[UInt32, MutAnyOrigin],
    y: Pointer[Float32, MutAnyOrigin],
):
    var i = Int(global_idx.x)
    if i < Int(n):
        var up = bitcast[DType.float32](positive[unsafe_offset=i])
        var down = bitcast[DType.float32](negative[unsafe_offset=i])
        y[unsafe_offset=i * COLUMNS] = up
        y[unsafe_offset=i * COLUMNS + 1] = up * 2
        y[unsafe_offset=i * COLUMNS + 2] = down
        y[unsafe_offset=i * COLUMNS + 3] = down * 2


struct Job:
    var ctx: DeviceContext
    var n: Int
    var y: List[Float32]
    var dev_positive: DeviceBuffer[DType.uint32]
    var dev_negative: DeviceBuffer[DType.uint32]
    var dev_y: DeviceBuffer[DType.float32]

    def __init__(out self, work: String, constants: Dict[String, String]) raises:
        self.ctx = DeviceContext()
        self.n = Int(String(constants["codes"]))
        self.dev_positive = self.ctx.enqueue_create_buffer[DType.uint32](self.n)
        self.dev_negative = self.ctx.enqueue_create_buffer[DType.uint32](self.n)
        self.dev_y = self.ctx.enqueue_create_buffer[DType.float32](self.n * COLUMNS)
        self.y = List[Float32](length=self.n * COLUMNS, fill=Float32(0))
        var positive = load[DType.uint32](work + "/in/positive.uint32.bin", self.n)
        var negative = load[DType.uint32](work + "/in/negative.uint32.bin", self.n)
        self.ctx.enqueue_copy(dst_buf=self.dev_positive, src_ptr=positive.unsafe_ptr())
        self.ctx.enqueue_copy(dst_buf=self.dev_negative, src_ptr=negative.unsafe_ptr())
        self.ctx.synchronize()
        _ = positive^
        _ = negative^

    def launch(mut self) raises:
        self.ctx.enqueue_function[scale](
            Int64(self.n), self.dev_positive, self.dev_negative, self.dev_y, grid_dim=ceildiv(self.n, BLOCK), block_dim=BLOCK
        )

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.bin", self.y)
