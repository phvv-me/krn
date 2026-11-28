"""GPU MODE problem 2 in Mojo: the inclusive prefix sum of a vector in three kernels, with 1024-value tiles. A first kernel reduces each tile to
its sum with the library's block.sum. A second, one block, scans the tile sums into exclusive offsets with the warp-scan block scan of
L1_092. A third scans each tile in place from its offset, the same block scan with the tile's offset as the carry. No atomics, so the
order is fixed. Float32 throughout."""

from max.gpu import WARP_SIZE, block_idx, lane_id, thread_idx, warp_id
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.primitives import block, warp
from max.gpu.sync import barrier
from layout import row_major
from layout.tile_tensor import stack_allocation
from std.math import ceildiv
from std.sys import size_of

comptime BLOCK = 256
comptime WARPS = BLOCK // WARP_SIZE
comptime PER_THREAD = 4
comptime TILE = BLOCK * PER_THREAD


def tile_sums(n: Int64, x: Pointer[Float32, MutAnyOrigin], sums: Pointer[Float32, MutAnyOrigin]):
    var count = Int(n)
    var i = Int(block_idx.x) * TILE + Int(thread_idx.x) * PER_THREAD
    var s = Float32(0)
    comptime for j in range(PER_THREAD):
        if i + j < count:
            s += x[unsafe_offset=i + j]
    var total = block.sum[block_size=BLOCK, broadcast=False](s)
    if thread_idx.x == 0:
        sums[unsafe_offset=Int(block_idx.x)] = total


def exclusive_offsets(tiles: Int64, sums: Pointer[Float32, MutAnyOrigin], offsets: Pointer[Float32, MutAnyOrigin]):
    var totals = stack_allocation[dtype=DType.float32, address_space=.SHARED](row_major[WARPS]())
    var lane = Int(lane_id())
    var w = Int(warp_id())
    var n = Int(tiles)
    var carry = Float32(0)
    for c0 in range(0, n, TILE):
        var i = c0 + Int(thread_idx.x) * PER_THREAD
        var before = SIMD[DType.float32, PER_THREAD](0)
        var running = Float32(0)
        comptime for j in range(PER_THREAD):
            before[j] = running
            if i + j < n:
                running += sums[unsafe_offset=i + j]
        var inclusive = warp.prefix_sum[exclusive=False](running)
        var below = warp.shuffle_up(inclusive, 1)
        if lane == WARP_SIZE - 1:
            totals[w] = inclusive
        barrier()
        var prefix = carry
        for k in range(WARPS):
            var total = totals[k]
            if k < w:
                prefix += total
            carry += total
        if lane > 0:
            prefix += below
        comptime for j in range(PER_THREAD):
            if i + j < n:
                offsets[unsafe_offset=i + j] = prefix + before[j]
        barrier()


def tile_scan(n: Int64, x: Pointer[Float32, MutAnyOrigin], offsets: Pointer[Float32, MutAnyOrigin], y: Pointer[Float32, MutAnyOrigin]):
    var totals = stack_allocation[dtype=DType.float32, address_space=.SHARED](row_major[WARPS]())
    var lane = Int(lane_id())
    var w = Int(warp_id())
    var count = Int(n)
    var i = Int(block_idx.x) * TILE + Int(thread_idx.x) * PER_THREAD
    var scan = SIMD[DType.float32, PER_THREAD](0)
    var running = Float32(0)
    comptime for j in range(PER_THREAD):
        if i + j < count:
            running += x[unsafe_offset=i + j]
        scan[j] = running
    var inclusive = warp.prefix_sum[exclusive=False](running)
    var below = warp.shuffle_up(inclusive, 1)
    if lane == WARP_SIZE - 1:
        totals[w] = inclusive
    barrier()
    var prefix = offsets[unsafe_offset=Int(block_idx.x)]
    for k in range(WARPS):
        if k < w:
            prefix += totals[k]
    if lane > 0:
        prefix += below
    comptime for j in range(PER_THREAD):
        if i + j < count:
            y[unsafe_offset=i + j] = prefix + scan[j]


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
    var tiles: Int
    var y: List[Float32]
    var dev_x: DeviceBuffer[DType.float32]
    var dev_y: DeviceBuffer[DType.float32]
    var dev_sums: DeviceBuffer[DType.float32]
    var dev_offsets: DeviceBuffer[DType.float32]

    def __init__(out self, work: String, constants: Dict[String, String]) raises:
        self.ctx = DeviceContext()
        self.n = Int(String(constants["n"]))
        self.tiles = ceildiv(self.n, TILE)
        self.dev_x = self.ctx.enqueue_create_buffer[DType.float32](self.n)
        self.dev_y = self.ctx.enqueue_create_buffer[DType.float32](self.n)
        self.dev_sums = self.ctx.enqueue_create_buffer[DType.float32](self.tiles)
        self.dev_offsets = self.ctx.enqueue_create_buffer[DType.float32](self.tiles)
        self.y = List[Float32](length=self.n, fill=Float32(0))
        var x = load[DType.float32](work + "/in/x.bin", self.n)
        self.ctx.enqueue_copy(dst_buf=self.dev_x, src_ptr=x.unsafe_ptr())
        self.ctx.synchronize()
        _ = x^

    def launch(mut self) raises:
        var count = Int64(self.n)
        self.ctx.enqueue_function[tile_sums](count, self.dev_x, self.dev_sums, grid_dim=self.tiles, block_dim=BLOCK)
        self.ctx.enqueue_function[exclusive_offsets](
            Int64(self.tiles), self.dev_sums, self.dev_offsets, grid_dim=1, block_dim=BLOCK
        )
        self.ctx.enqueue_function[tile_scan](
            count, self.dev_x, self.dev_offsets, self.dev_y, grid_dim=self.tiles, block_dim=BLOCK
        )

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.bin", self.y)
