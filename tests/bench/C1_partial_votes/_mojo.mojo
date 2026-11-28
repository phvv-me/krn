"""Correctness folder C1 (partial votes) in Mojo: one warp per code, its ballot, all and any under a partial member mask, by full-warp
votes. Each lane's participation and predicate are computed from the code, the member mask is warp.vote of participation, and the
ballot is warp.vote of member and predicate (the vote of the lanes under the mask, as the folder's Triton version). all is ballot
equal to the mask and any is ballot nonzero, so no vote runs under a partial mask, which the Apple GPU does not offer."""

from max.gpu import WARP_SIZE, global_idx, lane_id
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.primitives import warp
from std.math import ceildiv
from host_files import load, store

comptime BLOCK = 256
comptime VOTES = 3


def warp_votes(codes: Pointer[Float32, MutAnyOrigin], votes: Pointer[UInt32, MutAnyOrigin]):
    var thread = Int(global_idx.x)
    var code = UInt32(codes[unsafe_offset=thread // WARP_SIZE])
    var lane = UInt32(lane_id())
    var member = lane >= 16 or ((code >> lane) & 1) == 1
    var predicate = ((code >> ((lane + 5) % 16)) & 1) == 1
    var mask = warp.vote[DType.uint32](member)
    var ballot = warp.vote[DType.uint32](member and predicate)
    var everyone = UInt32(1) if ballot == mask else UInt32(0)
    var someone = UInt32(1) if ballot != 0 else UInt32(0)
    votes[unsafe_offset=thread * VOTES] = ballot
    votes[unsafe_offset=thread * VOTES + 1] = everyone
    votes[unsafe_offset=thread * VOTES + 2] = someone


struct Job:
    var ctx: DeviceContext
    var warps: Int
    var threads: Int
    var y: List[UInt32]
    var dev_codes: DeviceBuffer[DType.float32]
    var dev_y: DeviceBuffer[DType.uint32]

    def __init__(out self, work: String, constants: Dict[String, String]) raises:
        self.ctx = DeviceContext()
        self.warps = Int(String(constants["warps"]))
        self.threads = Int(String(constants["threads"]))
        self.dev_codes = self.ctx.enqueue_create_buffer[DType.float32](self.warps)
        self.dev_y = self.ctx.enqueue_create_buffer[DType.uint32](self.threads * VOTES)
        self.y = List[UInt32](length=self.threads * VOTES, fill=UInt32(0))
        var codes = load[DType.float32](work + "/in/codes.bin", self.warps)
        self.ctx.enqueue_copy(dst_buf=self.dev_codes, src_ptr=codes.unsafe_ptr())
        self.ctx.synchronize()
        _ = codes^

    def launch(mut self) raises:
        self.ctx.enqueue_function[warp_votes](
            self.dev_codes, self.dev_y, grid_dim=ceildiv(self.threads, BLOCK), block_dim=BLOCK
        )

    def write_outputs(mut self, work: String) raises:
        self.ctx.enqueue_copy(dst_ptr=self.y.unsafe_ptr(), src_buf=self.dev_y)
        self.ctx.synchronize()
        store(work + "/out/y.uint32.bin", self.y)
