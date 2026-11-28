"""Correctness folder C1 (segments) in Mojo: the warp shuffles inside every sub-warp segment of 2, 4, 8, 16 and 32 lanes, by the
library's full-warp shuffles (shuffle_idx for the source read, shuffle_xor, shuffle_up and shuffle_down for the masks and deltas).
Each thread keeps the value of the lane it reads when that lane is in its segment and its own value otherwise, the rule of the
folder's reference. Every thread writes 485 columns, the source read, then xor, up and down for the deltas 0 to 31, per width."""

from max.gpu import WARP_SIZE, global_idx, lane_id
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.primitives import warp
from std.math import ceildiv
from std.sys import size_of

comptime BLOCK = 256
comptime WIDTHS = 5
comptime STEPS = 32
comptime PER_WIDTH = 1 + 3 * STEPS
comptime COLUMNS = WIDTHS * PER_WIDTH


def segment_shuffles(codes: Pointer[Float32, MutAnyOrigin], y: Pointer[Float32, MutAnyOrigin]):
    var thread = Int(global_idx.x)
    var lane = Int(lane_id())
    var value = codes[unsafe_offset=thread]
    var own = Int(value)
    for k in range(WIDTHS):
        var width = 2 << k
        var base = lane // width * width
        var column = thread * COLUMNS + k * PER_WIDTH
        y[unsafe_offset=column] = warp.shuffle_idx(value, UInt32(base + (own & (WARP_SIZE - 1)) % width))
        for step in range(STEPS):
            var mate = warp.shuffle_xor(value, UInt32(step))
            var above = warp.shuffle_up(value, UInt32(step))
            var below = warp.shuffle_down(value, UInt32(step))
            var partner = lane ^ step
            y[unsafe_offset=column + 1 + step] = mate if base <= partner and partner < base + width else value
            y[unsafe_offset=column + 1 + STEPS + step] = above if lane - step >= base else value
            y[unsafe_offset=column + 1 + 2 * STEPS + step] = below if lane + step < base + width else value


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
    var threads: Int
    var y: List[Float32]
    var dev_codes: DeviceBuffer[DType.float32]
    var dev_y: DeviceBuffer[DType.float32]

    def __init__(out self, work: String, constants: Dict[String, String]) raises:
        self.ctx = DeviceContext()
        self.threads = Int(String(constants["threads"]))
        self.dev_codes = self.ctx.enqueue_create_buffer[DType.float32](self.threads)
        self.dev_y = self.ctx.enqueue_create_buffer[DType.float32](self.threads * COLUMNS)
        self.y = List[Float32](length=self.threads * COLUMNS, fill=Float32(0))
        var codes = load[DType.float32](work + "/in/codes.bin", self.threads)
        self.ctx.enqueue_copy(dst_buf=self.dev_codes, src_ptr=codes.unsafe_ptr())
        self.ctx.synchronize()
        _ = codes^

    def launch(mut self) raises:
        self.ctx.enqueue_function[segment_shuffles](
            self.dev_codes, self.dev_y, grid_dim=ceildiv(self.threads, BLOCK), block_dim=BLOCK
        )

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.bin", self.y)
