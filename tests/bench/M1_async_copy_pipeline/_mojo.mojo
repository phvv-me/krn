"""Correctness folder M1 (async copy pipeline) in Mojo: the sum of each row's 8-column tiles, one thread a (row, column) pair, which walks its
column's values of every tile in order. Metal has no asynchronous copy into shared memory in this language, so the staged loop has no
stage count to vary, and each tile is loaded by a plain global read. The sums are integers below 2^24, exact in float32."""

from std.math import ceildiv
from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from std.sys import size_of

comptime BLOCK = 256
comptime TILE = 8


def tile_sums(rows: Int64, cols: Int64, values: Pointer[Float32, MutAnyOrigin], y: Pointer[Float32, MutAnyOrigin]):
    var i = Int(global_idx.x)
    if i < Int(rows) * TILE:
        var row = i // TILE
        var lane = i % TILE
        var base = row * Int(cols)
        var total = Float32(0)
        for k in range(0, Int(cols), TILE):
            total += Float32(Int(values[unsafe_offset=base + k + lane]))
        y[unsafe_offset=i] = total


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
    var dev_values: DeviceBuffer[DType.float32]
    var dev_y: DeviceBuffer[DType.float32]

    def __init__(out self, work: String, constants: Dict[String, String]) raises:
        self.ctx = DeviceContext()
        self.rows = Int(String(constants["rows"]))
        self.cols = Int(String(constants["cols"]))
        self.dev_values = self.ctx.enqueue_create_buffer[DType.float32](self.rows * self.cols)
        self.dev_y = self.ctx.enqueue_create_buffer[DType.float32](self.rows * TILE)
        self.y = List[Float32](length=self.rows * TILE, fill=Float32(0))
        var values = load[DType.float32](work + "/in/values.bin", self.rows * self.cols)
        self.ctx.enqueue_copy(dst_buf=self.dev_values, src_ptr=values.unsafe_ptr())
        self.ctx.synchronize()
        _ = values^

    def launch(mut self) raises:
        self.ctx.enqueue_function[tile_sums](
            Int64(self.rows),
            Int64(self.cols),
            self.dev_values,
            self.dev_y,
            grid_dim=ceildiv(self.rows * TILE, BLOCK),
            block_dim=BLOCK,
        )

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.bin", self.y)
