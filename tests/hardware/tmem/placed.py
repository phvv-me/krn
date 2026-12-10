"""Design B, typed tensor memory placed by hand (Gluon), at its best without warp specialization: a GEMM over a
three-stage TMA ring whose products free their slot through an mbarrier, and a flash attention forward whose S, P and O
live in tensor memory, P written over S's columns and read by the second product from there, O rescaled in place.
The attention's variant `reduce` takes the row maximum on the tensor memory read (`tcgen05.ld.red`), and `registers`
holds O in registers, as the control for where O lives. Checked against torch; `python placed.py`."""

from functools import partial

import torch
from census import Row, log, seconds
from ring import Ring, barriers, registers, store_tile
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.blackwell import (
    TensorMemoryLayout,
    allocate_tensor_memory,
    mbarrier,
    tcgen05_mma,
    tensor_memory_descriptor,
    tma,
)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

LOG2E = 1.4426950408889634
VARIANTS = ("placed", "reduce", "registers")


@gluon.jit
def gemm(descs, k_size):
    a_desc, b_desc, c_desc = descs
    block_m: gl.constexpr = c_desc.block_shape[0]
    block_n: gl.constexpr = c_desc.block_shape[1]
    layout: gl.constexpr = TensorMemoryLayout((block_m, block_n), col_stride=1)
    acc = allocate_tensor_memory(gl.float32, [block_m, block_n], layout)
    origin = (gl.program_id(0) * block_m, gl.program_id(1) * block_n)
    Ring.allocate(a_desc, b_desc, 3).multiply(acc, origin, k_size)
    smem = gl.allocate_shared_memory(c_desc.dtype, [block_m, block_n], c_desc.layout)
    store_tile(c_desc, smem, acc.load(registers(block_m, block_n, layout)), [origin[0], origin[1]])


@gluon.aggregate
class Attention:
    """One block of queries: S and O in tensor memory with P over S's columns, the query tile, and the barriers the
    products and the query load arrive on. The online softmax state it carries is (row maximum, row total, O held in
    registers by the `registers` variant)."""

    q_smem: gl.shared_memory_descriptor
    s_tmem: tensor_memory_descriptor
    o_tmem: tensor_memory_descriptor
    p_tmem: tensor_memory_descriptor
    done: gl.shared_memory_descriptor
    keys: gl.tensor
    steps: gl.tensor
    scale: gl.tensor
    s_reg: gl.constexpr
    o_reg: gl.constexpr
    variant: gl.constexpr

    @gluon.jit
    def accumulate(self, v_smem, shrink, held, step):
        in_registers: gl.constexpr = self.variant == "registers"
        rescale = gl.expand_dims(gl.convert_layout(shrink, gl.SliceLayout(1, self.o_reg)), 1)
        if not in_registers:
            self.o_tmem.store(self.o_tmem.load(self.o_reg) * rescale, pred=step > 0)
        first = self.steps if in_registers else 0
        tcgen05_mma(self.p_tmem, v_smem, self.o_tmem, use_acc=step > first, mbarriers=[self.done.index(0)])
        mbarrier.wait(self.done.index(0), 1)
        if in_registers:
            held = held * rescale + self.o_tmem.load(self.o_reg)
        return held

    @gluon.jit
    def allocate(q_desc, k_desc, seq, scale, variant: gl.constexpr):
        block_m: gl.constexpr = q_desc.block_shape[0]
        head: gl.constexpr = q_desc.block_shape[1]
        block_n: gl.constexpr = k_desc.block_shape[0]
        s_layout: gl.constexpr = TensorMemoryLayout((block_m, block_n), col_stride=1)
        o_layout: gl.constexpr = TensorMemoryLayout((block_m, head), col_stride=1)
        s_tmem = allocate_tensor_memory(gl.float32, [block_m, block_n], s_layout)
        p_tmem = s_tmem.reinterpret(q_desc.dtype, [block_m, 2 * block_n], s_layout).slice(0, block_n)
        o_tmem = allocate_tensor_memory(gl.float32, [block_m, head], o_layout)
        q_smem = gl.allocate_shared_memory(q_desc.dtype, [block_m, head], q_desc.layout)
        return Attention(
            q_smem,
            s_tmem,
            o_tmem,
            p_tmem,
            barriers(2),
            gl.program_id(1) * seq,
            seq // block_n,
            scale,
            registers(block_m, block_n, s_layout),
            registers(block_m, head, o_layout),
            variant,
        )

    @gluon.jit
    def attend(self, ring, state, step):
        top, total, held = state
        slot, ahead = step % 2, self.keys + (step + 1) * self.s_tmem.shape[1]
        ring.load([ahead, 0], [ahead, 0], 1 - slot, step + 1 < self.steps)
        self.score_block(ring, slot, step)
        score, new_top = self.scores(top)
        weight, shrink = gl.exp2(score - gl.expand_dims(new_top, 1)), gl.exp2(top - new_top)
        total = total * shrink + gl.sum(weight, 1)
        self.p_tmem.store(weight.to(self.p_tmem.dtype))
        held = self.accumulate(ring.right.index(slot), shrink, held, step)
        return new_top, total, held

    @gluon.jit
    def finish(self, o_desc, state, row):
        out = state[2] if self.variant == "registers" else self.o_tmem.load(self.o_reg)
        total = gl.expand_dims(gl.convert_layout(state[1], gl.SliceLayout(1, self.o_reg)), 1)
        store_tile(o_desc, self.q_smem, out / total, [row, 0])

    @gluon.jit
    def load_query(self, q_desc, row):
        mbarrier.expect(self.done.index(1), q_desc.nbytes_per_cta)
        tma.async_load(q_desc, [row, 0], self.done.index(1), self.q_smem)
        mbarrier.wait(self.done.index(1), 0)

    @gluon.jit
    def score_block(self, ring, slot, step):
        mbarrier.wait(ring.ready.index(slot), (step // 2) & 1)
        keys = ring.left.index(slot).permute((1, 0))
        tcgen05_mma(self.q_smem, keys, self.s_tmem, use_acc=False, mbarriers=[self.done.index(0)])
        mbarrier.wait(self.done.index(0), 0)

    @gluon.jit
    def scores(self, top):
        if self.variant == "reduce":
            score, row_top = self.s_tmem.load_max(self.s_reg)
            row_top = gl.convert_layout(row_top, top.type.layout)
        else:
            score = self.s_tmem.load(self.s_reg)
            row_top = gl.max(score, 1)
        return score * self.scale, gl.maximum(top, row_top * self.scale)

    @gluon.jit
    def start(self):
        rows: gl.constexpr = gl.SliceLayout(1, self.s_reg)
        block_m: gl.constexpr = self.s_tmem.shape[0]
        head: gl.constexpr = self.o_tmem.shape[1]
        top = gl.full([block_m], float("-inf"), gl.float32, rows)
        if self.variant == "registers":
            held = gl.zeros([block_m, head], gl.float32, self.o_reg)
        else:
            held = gl.zeros([block_m], gl.float32, rows)
        return top, gl.zeros([block_m], gl.float32, rows), held


@gluon.jit
def attention(descs, seq, scale, VARIANT: gl.constexpr):
    q_desc, k_desc, v_desc, o_desc = descs
    work = Attention.allocate(q_desc, k_desc, seq, scale, VARIANT)
    ring = Ring.allocate(k_desc, v_desc, 2)
    row = work.keys + gl.program_id(0) * q_desc.block_shape[0]
    work.load_query(q_desc, row)
    ring.load([work.keys, 0], [work.keys, 0], 0, True)
    state = work.start()
    for step in range(work.steps):
        state = work.attend(ring, state, step)
    work.finish(o_desc, state, row)


def descriptor(tensor: torch.Tensor, block: list[int]) -> TensorDescriptor:
    """Build a TMA descriptor over `tensor` that loads `block` at a time.

    The tensor has shape (rows, columns) and dtype float16.
    """
    return TensorDescriptor.from_tensor(tensor, block, gl.NVMMASharedLayout.get_default_for(block, gl.float16))


def run_gemm(size: int) -> None:
    left, right = (torch.randint(-2, 3, (size, size), device="cuda").half() for _ in range(2))
    out = torch.empty(size, size, device="cuda", dtype=torch.float16)
    descs = (descriptor(left, [128, 64]), descriptor(right, [128, 64]), descriptor(out, [128, 128]))
    launch = partial(gemm[size // 128, size // 128], descs, size, num_warps=4)
    compiled = launch()
    correct = torch.equal(out.float(), left.float() @ right.float().T)
    vendor = seconds(partial(torch.mm, left, right.T))
    Row(f"B gemm {size}", 2 * size**3, seconds(launch), vendor, correct, compiled.asm["ptx"]).log()


def attention_launch(tensors: tuple[torch.Tensor, ...], block_n: int, variant: str) -> partial:
    """Bind the attention to `tensors` (q, k, v, out), each of shape (heads, seq, head) and dtype float16."""
    heads, seq, head = tensors[0].shape
    blocks = ([128, head], [block_n, head], [block_n, head], [128, head])
    descs = tuple(descriptor(t.view(heads * seq, head), b) for t, b in zip(tensors, blocks, strict=True))
    return partial(attention[seq // 128, heads], descs, seq, head**-0.5 * LOG2E, variant, num_warps=4)


def run_attention(head: int, block_n: int, variant: str) -> None:
    q, k, v = (torch.randn(1, 16, 4096, head, device="cuda", dtype=torch.float16) for _ in range(3))
    out = torch.empty_like(q)
    launch = attention_launch((q[0], k[0], v[0], out[0]), block_n, variant)
    compiled = launch()
    correct = torch.allclose(out, torch.nn.functional.scaled_dot_product_attention(q, k, v), atol=2e-2, rtol=2e-2)
    vendor = seconds(partial(torch.nn.functional.scaled_dot_product_attention, q, k, v))
    name = f"B attention d{head} bn{block_n} {variant}"
    Row(name, 4 * 16 * 4096 * 4096 * head, seconds(launch), vendor, correct, compiled.asm["ptx"]).log()


def main() -> None:
    log.info("design B, placed by hand: %s", torch.cuda.get_device_name())
    for size in (4096, 8192):
        run_gemm(size)
    for head in (64, 128):
        for block_n in (64, 128):
            run_attention(head, block_n, "placed")


if __name__ == "__main__":
    main()
