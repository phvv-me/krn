"""Design A, tensor memory inferred: plain Triton, where the kernel names only `dot` and the compiler decides what lives
in tensor memory. A GEMM and a flash attention forward over TMA descriptors, with Triton's warp specialization on or
off, and an MXFP8 product, each checked against torch and searched for the tcgen05 forms the compiler chose;
`python implicit.py`."""

from functools import partial

import torch
import triton
import triton.language as tl
from census import Row, log, seconds
from triton.tools.tensor_descriptor import TensorDescriptor

LOG2E = 1.4426950408889634
BLOCK = tl.constexpr(128)
RUN = tl.constexpr(32)


@triton.jit
def gemm(descs, k_size, SPECIALIZE: tl.constexpr):
    a_desc, b_desc, c_desc = descs
    block_m: tl.constexpr = c_desc.block_shape[0]
    block_n: tl.constexpr = c_desc.block_shape[1]
    depth: tl.constexpr = a_desc.block_shape[1]
    m0, n0 = tl.program_id(0) * block_m, tl.program_id(1) * block_n
    acc = tl.zeros((block_m, block_n), tl.float32)
    for step in tl.range(0, k_size, depth, warp_specialize=SPECIALIZE):
        acc = tl.dot(a_desc.load([m0, step]), b_desc.load([n0, step]).T, acc, input_precision="ieee")
    c_desc.store([m0, n0], acc.to(tl.float16))


@triton.jit
def attention(descs, seq, scale, SPECIALIZE: tl.constexpr):
    q_desc, k_desc, v_desc, o_desc = descs
    block_m: tl.constexpr = q_desc.block_shape[0]
    block_n: tl.constexpr = k_desc.block_shape[0]
    row, keys = tl.program_id(1) * seq + tl.program_id(0) * block_m, tl.program_id(1) * seq
    query = q_desc.load([row, 0])
    top, total = tl.full((block_m,), float("-inf"), tl.float32), tl.zeros((block_m,), tl.float32)
    acc = tl.zeros((block_m, q_desc.block_shape[1]), tl.float32)
    for start in tl.range(0, seq, block_n, warp_specialize=SPECIALIZE):
        score = tl.dot(query, k_desc.load([keys + start, 0]).T, input_precision="ieee") * scale
        new_top = tl.maximum(top, tl.max(score, 1))
        weight, shrink = tl.exp2(score - new_top[:, None]), tl.exp2(top - new_top)
        total = total * shrink + tl.sum(weight, 1)
        value = v_desc.load([keys + start, 0])
        acc = acc * shrink[:, None] + tl.dot(weight.to(tl.float16), value, input_precision="ieee")
        top = new_top
    o_desc.store([row, 0], (acc / total[:, None]).to(tl.float16))


@triton.jit
def scaled(operands, out, n_size, k_size):
    left, left_scale, right, right_scale = operands
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    depth, runs = tl.arange(0, BLOCK), tl.arange(0, BLOCK // RUN)
    acc = tl.zeros((BLOCK, BLOCK), tl.float32)
    for step in range(0, k_size, BLOCK):
        lhs = tl.load(left + rows[:, None] * k_size + (step + depth)[None, :])
        rhs = tl.load(right + cols[:, None] * k_size + (step + depth)[None, :]).T
        lhs_scale = tl.load(left_scale + rows[:, None] * (k_size // RUN) + (step // RUN + runs)[None, :])
        rhs_scale = tl.load(right_scale + cols[:, None] * (k_size // RUN) + (step // RUN + runs)[None, :])
        acc = tl.dot_scaled(lhs, lhs_scale, "e4m3", rhs, rhs_scale, "e4m3", acc)
    tl.store(out + rows[:, None] * n_size + cols[None, :], acc)


def run_gemm(size: int, *, specialize: bool) -> None:
    left, right = (torch.randint(-2, 3, (size, size), device="cuda").half() for _ in range(2))
    out = torch.empty(size, size, device="cuda", dtype=torch.float16)
    blocks = ([128, 64], [128, 64], [128, 128])
    descs = tuple(TensorDescriptor.from_tensor(t, b) for t, b in zip((left, right, out), blocks, strict=True))
    launch = partial(gemm[size // 128, size // 128], descs, size, specialize, num_warps=4, num_stages=4)
    compiled = launch()
    correct = torch.equal(out.float(), left.float() @ right.float().T)
    vendor = seconds(partial(torch.mm, left, right.T))
    Row(f"A gemm {size} ws={specialize}", 2 * size**3, seconds(launch), vendor, correct, compiled.asm["ptx"]).log()


def attention_launch(tensors: tuple[torch.Tensor, ...], block_n: int, *, specialize: bool) -> partial:
    """Bind the attention to `tensors` (q, k, v, out), each of shape (heads, seq, head) and dtype float16."""
    heads, seq, head = tensors[0].shape
    blocks = ([128, head], [block_n, head], [block_n, head], [128, head])
    descs = tuple(
        TensorDescriptor.from_tensor(t.view(heads * seq, head), b) for t, b in zip(tensors, blocks, strict=True)
    )
    grid = (seq // 128, heads)
    return partial(attention[grid], descs, seq, head**-0.5 * LOG2E, specialize, num_warps=4, num_stages=2)


def run_attention(head: int, block_n: int, *, specialize: bool) -> None:
    q, k, v = (torch.randn(1, 16, 4096, head, device="cuda", dtype=torch.float16) for _ in range(3))
    out = torch.empty_like(q)
    launch = attention_launch((q[0], k[0], v[0], out[0]), block_n, specialize=specialize)
    compiled = launch()
    correct = torch.allclose(out, torch.nn.functional.scaled_dot_product_attention(q, k, v), atol=2e-2, rtol=2e-2)
    vendor = seconds(partial(torch.nn.functional.scaled_dot_product_attention, q, k, v))
    name = f"A attention d{head} bn{block_n} ws={specialize}"
    Row(name, 4 * 16 * 4096 * 4096 * head, seconds(launch), vendor, correct, compiled.asm["ptx"]).log()


def mx_operand(size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw integer-valued e4m3 codes and their e8m0 scales.

    The codes have shape (size, size) and dtype float8; the scales have shape (size, size // 32), one per run of 32.
    """
    codes = torch.randint(-4, 5, (size, size), device="cuda").float().to(torch.float8_e4m3fn)
    return codes, torch.randint(124, 130, (size, size // 32), device="cuda", dtype=torch.uint8)


def dequantize(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Expand `codes` of shape (rows, k) by `scales` of shape (rows, k // 32) into dtype float32."""
    return codes.float() * (scales.float() - 127).exp2().repeat_interleave(32, 1)


def run_scaled(size: int) -> None:
    left, right = mx_operand(size), mx_operand(size)
    out = torch.empty(size, size, device="cuda", dtype=torch.float32)
    launch = partial(scaled[size // 128, size // 128], (*left, *right), out, size, size, num_warps=4)
    compiled = launch()
    correct = torch.allclose(out, dequantize(*left) @ dequantize(*right).T, rtol=1e-5, atol=1e-3)
    vendor = seconds(partial(torch.mm, left[0].bfloat16(), right[0].bfloat16().T))
    Row(f"A mxfp8 {size} (vendor bf16)", 2 * size**3, seconds(launch), vendor, correct, compiled.asm["ptx"]).log()


def main() -> None:
    log.info("design A, implicit: %s, triton %s", torch.cuda.get_device_name(), triton.__version__)
    run_scaled(4096)
    for specialize in (False, True):
        for size in (4096, 8192):
            run_gemm(size, specialize=specialize)
        for head in (64, 128):
            for block_n in (64, 128):
                run_attention(head, block_n, specialize=specialize)


if __name__ == "__main__":
    main()
