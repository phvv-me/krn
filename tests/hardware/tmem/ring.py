"""The shared-memory side of the hand-placed probes (Gluon): a TMA ring of operand slots with its barriers, the register
layout a tensor memory tile loads into, and the tile store through TMA."""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.blackwell import (
    fence_async_shared,
    mbarrier,
    tcgen05_commit,
    tcgen05_mma,
    tensor_memory_descriptor_type,
    tma,
)


@gluon.constexpr_function
def registers(rows, cols, layout):
    return tensor_memory_descriptor_type(gl.float32, [rows, cols], layout, [rows, cols]).get_reg_layout(num_warps=4)


@gluon.jit
def barriers(count: gl.constexpr):
    made = gl.allocate_shared_memory(gl.int64, [count, 1], mbarrier.MBarrierLayout())
    for index in gl.static_range(count):
        mbarrier.init(made.index(index), count=1)
    return made


@gluon.jit
def store_tile(out_desc, smem, tile, origin):
    smem.store(tile.to(out_desc.dtype))
    fence_async_shared()
    tma.async_store(out_desc, origin, smem)
    tma.store_wait(0)


@gluon.aggregate
class Ring:
    """Shared-memory slots for two operands, loaded by TMA: `ready` is arrived on when a slot's loads land, `free` when
    the product that read the slot completes."""

    left_desc: tma.tensor_descriptor
    right_desc: tma.tensor_descriptor
    left: gl.shared_memory_descriptor
    right: gl.shared_memory_descriptor
    ready: gl.shared_memory_descriptor
    free: gl.shared_memory_descriptor

    @gluon.jit
    def advance(self, acc, origin, step, steps):
        slots: gl.constexpr = self.left.shape[0]
        depth: gl.constexpr = self.left.shape[2]
        slot, later = step % slots, step + slots - 1
        mbarrier.wait(self.ready.index(slot), (step // slots) & 1)
        rhs = self.right.index(slot).permute((1, 0))
        tcgen05_mma(self.left.index(slot), rhs, acc, use_acc=step > 0, mbarriers=[self.free.index(slot)])
        reuse = later % slots
        mbarrier.wait(self.free.index(reuse), ((step - 1) // slots) & 1, pred=(step > 0) & (later < steps))
        self.load([origin[0], later * depth], [origin[1], later * depth], reuse, later < steps)

    @gluon.jit
    def allocate(left_desc, right_desc, slots: gl.constexpr):
        left_shape: gl.constexpr = [slots, left_desc.block_shape[0], left_desc.block_shape[1]]
        right_shape: gl.constexpr = [slots, right_desc.block_shape[0], right_desc.block_shape[1]]
        left = gl.allocate_shared_memory(left_desc.dtype, left_shape, left_desc.layout)
        right = gl.allocate_shared_memory(right_desc.dtype, right_shape, right_desc.layout)
        return Ring(left_desc, right_desc, left, right, barriers(slots), barriers(slots))

    @gluon.jit
    def load(self, left_at, right_at, slot, pred):
        bar = self.ready.index(slot)
        mbarrier.expect(bar, self.left_desc.nbytes_per_cta + self.right_desc.nbytes_per_cta, pred=pred)
        tma.async_load(self.left_desc, left_at, bar, self.left.index(slot), pred=pred)
        tma.async_load(self.right_desc, right_at, bar, self.right.index(slot), pred=pred)

    @gluon.jit
    def multiply(self, acc, origin, k_size):
        slots: gl.constexpr = self.left.shape[0]
        depth: gl.constexpr = self.left.shape[2]
        steps, done = k_size // depth, barriers(1)
        for step in gl.static_range(slots - 1):
            self.load([origin[0], step * depth], [origin[1], step * depth], step, True)
        for step in range(steps):
            self.advance(acc, origin, step, steps)
        tcgen05_commit(done.index(0))
        mbarrier.wait(done.index(0), 0)
