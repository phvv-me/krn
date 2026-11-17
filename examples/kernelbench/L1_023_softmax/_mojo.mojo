"""KernelBench level 1, problem 23 in Mojo: the softmax of each row, four rows per block. Each row streams through 1024-column
chunks with an online maximum and sum; its 64 lanes merge their (max, sum) pairs through shared memory, and the ragged last
chunk is never loaded past the row end. The row kernel of study example 520, in float32."""

from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.sync import barrier
from layout import row_major
from layout.tile_tensor import stack_allocation
from std.math import ceildiv, exp
from std.sys import size_of

comptime TILE_ROWS = 4
comptime CHUNK = 1024
comptime LANES = 64
comptime THREADS = TILE_ROWS * LANES
comptime FLOOR = Float32(-3.0e38)


def softmax_long_rows(rows: Int32, cols: Int32, x: Pointer[Float32, MutAnyOrigin], y: Pointer[Float32, MutAnyOrigin]):
    var n_rows = Int(rows)
    var n_cols = Int(cols)
    var part_max = stack_allocation[dtype=DType.float32, address_space=.SHARED](row_major[THREADS]())
    var part_sum = stack_allocation[dtype=DType.float32, address_space=.SHARED](row_major[THREADS]())
    var t = Int(thread_idx.x)
    var local_row = t // LANES
    var lane = t % LANES
    var row = Int(block_idx.x) * TILE_ROWS + local_row
    var live = row < n_rows
    var source = min(row, n_rows - 1)
    var m = FLOOR
    var s = Float32(0)
    for c0 in range(0, n_cols, CHUNK):
        var m_lane = FLOOR
        var s_lane = Float32(0)
        for c in range(c0 + lane, min(c0 + CHUNK, n_cols), LANES):
            var v = x[unsafe_offset=source * n_cols + c]
            var m_new = max(m_lane, v)
            s_lane = s_lane * exp(m_lane - m_new) + exp(v - m_new)
            m_lane = m_new
        part_max[t] = m_lane
        part_sum[t] = s_lane
        barrier()
        var m_chunk = FLOOR
        for k in range(LANES):
            m_chunk = max(m_chunk, part_max[local_row * LANES + k])
        var s_chunk = Float32(0)
        for k in range(LANES):
            s_chunk += part_sum[local_row * LANES + k] * exp(part_max[local_row * LANES + k] - m_chunk)
        barrier()
        var m_next = max(m, m_chunk)
        s = s * exp(m - m_next) + s_chunk * exp(m_chunk - m_next)
        m = m_next
    if live:
        for c0 in range(0, n_cols, CHUNK):
            for c in range(c0 + lane, min(c0 + CHUNK, n_cols), LANES):
                y[unsafe_offset=row * n_cols + c] = exp(x[unsafe_offset=row * n_cols + c] - m) / s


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
    var rows: Int
    var cols: Int
    var y: List[Float32]
    var dev_x: DeviceBuffer[DType.float32]
    var dev_y: DeviceBuffer[DType.float32]

    def __init__(out self, work: String, constants: Dict[String, String]) raises:
        self.ctx = DeviceContext()
        self.rows = Int(String(constants["batch"]))
        self.cols = Int(String(constants["dim"]))
        var n = self.rows * self.cols
        self.dev_x = self.ctx.enqueue_create_buffer[DType.float32](n)
        self.dev_y = self.ctx.enqueue_create_buffer[DType.float32](n)
        self.y = List[Float32](length=n, fill=Float32(0))
        var x = load[DType.float32](work + "/in/x.bin", n)
        self.ctx.enqueue_copy(dst_buf=self.dev_x, src_ptr=x.unsafe_ptr())
        self.ctx.synchronize()
        _ = x^

    def launch(mut self) raises:
        self.ctx.enqueue_function[softmax_long_rows](
            Int32(self.rows), Int32(self.cols), self.dev_x, self.dev_y,
            grid_dim=ceildiv(self.rows, TILE_ROWS), block_dim=THREADS,
        )

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.bin", self.y)
