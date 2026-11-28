"""KernelBench level 1, problem 89 in Mojo: the prefix sum of each row, one block of 256 threads per row walking the row in 1024-value chunks. Each
thread scans its four consecutive values in registers, warp.prefix_sum scans the thread totals across each warp, and one barrier per chunk publishes
the eight warp totals, which every thread adds below its warp with the row's carry. The warp totals alternate between two shared slots, so the next
chunk never overwrites a total still being read, as in CUB's BlockScanWarpScans (cub/block/specializations/block_scan_warp_scans.cuh)."""

from max.gpu import WARP_SIZE, block_idx, lane_id, thread_idx, warp_id
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.primitives import warp
from max.gpu.sync import barrier
from layout import row_major
from layout.tile_tensor import stack_allocation
from std.sys import size_of

comptime BLOCK = 256
comptime WARPS = BLOCK // WARP_SIZE
comptime PER_THREAD = 4
comptime CHUNK = BLOCK * PER_THREAD


def cumsum_rows(length: Int64, x: Pointer[Float32, MutAnyOrigin], y: Pointer[Float32, MutAnyOrigin]):
    var totals = stack_allocation[dtype=DType.float32, address_space=.SHARED](row_major[2 * WARPS]())
    var lane = Int(lane_id())
    var w = Int(warp_id())
    var n = Int(length)
    var base = Int(block_idx.x) * n
    var carry = Float32(0)
    var slot = 0
    for c0 in range(0, n, CHUNK):
        var i = c0 + Int(thread_idx.x) * PER_THREAD
        var scan = SIMD[DType.float32, PER_THREAD](0)
        var running = Float32(0)
        comptime for j in range(PER_THREAD):
            if i + j < n:
                running += x[unsafe_offset=base + i + j]
            scan[j] = running
        var inclusive = warp.prefix_sum[exclusive=False](running)
        var below = warp.shuffle_up(inclusive, 1)
        if lane == WARP_SIZE - 1:
            totals[slot * WARPS + w] = inclusive
        barrier()
        var prefix = carry
        for k in range(WARPS):
            var total = totals[slot * WARPS + k]
            if k < w:
                prefix += total
            carry += total
        if lane > 0:
            prefix += below
        comptime for j in range(PER_THREAD):
            if i + j < n:
                y[unsafe_offset=base + i + j] = prefix + scan[j]
        slot ^= 1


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
            Int64(self.length), self.dev_x, self.dev_y, grid_dim=self.batch, block_dim=BLOCK
        )

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.bin", self.y)
