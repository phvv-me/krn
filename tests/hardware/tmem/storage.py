"""Tensor memory as plain storage, no matrix product: a softmax over rows of 512 floats, whose block of 128 rows
(256 KiB, more than the register file holds) is either kept in tensor memory between the statistics pass and the write
pass or read again from global memory. The kernels differ only in where the tile lives; `python storage.py`."""

from functools import partial

import torch
from census import census, log, seconds
from ring import registers
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.blackwell import TensorMemoryLayout, allocate_tensor_memory

LOG2E = gl.constexpr(1.4426950408889634)
ROWS, CHUNK, COLS = gl.constexpr(128), gl.constexpr(64), gl.constexpr(512)


@gluon.jit
def softmax(x_ptr, y_ptr, STAGE: gl.constexpr):
    layout: gl.constexpr = TensorMemoryLayout((ROWS, CHUNK), col_stride=1)
    reg: gl.constexpr = registers(ROWS, CHUNK, layout)
    rows = gl.expand_dims(gl.program_id(0) * ROWS + gl.arange(0, ROWS, gl.SliceLayout(1, reg)), 1) * COLS
    cols = gl.expand_dims(gl.arange(0, CHUNK, gl.SliceLayout(0, reg)), 0)
    stash = allocate_tensor_memory(gl.float32, [ROWS, COLS], layout)
    top = gl.full([ROWS], float("-inf"), gl.float32, gl.SliceLayout(1, reg))
    total = gl.zeros([ROWS], gl.float32, gl.SliceLayout(1, reg))
    for chunk in gl.static_range(COLS // CHUNK):
        x = gl.load(x_ptr + rows + chunk * CHUNK + cols) * LOG2E
        if STAGE:
            stash.slice(chunk * CHUNK, CHUNK).store(x)
        new_top = gl.maximum(top, gl.max(x, 1))
        total = total * gl.exp2(top - new_top) + gl.sum(gl.exp2(x - gl.expand_dims(new_top, 1)), 1)
        top = new_top
    for chunk in gl.static_range(COLS // CHUNK):
        offsets = rows + chunk * CHUNK + cols
        x = stash.slice(chunk * CHUNK, CHUNK).load(reg) if STAGE else gl.load(x_ptr + offsets) * LOG2E
        gl.store(y_ptr + offsets, gl.exp2(x - gl.expand_dims(top, 1)) / gl.expand_dims(total, 1))


def run(count: int, *, stage: bool) -> None:
    x = torch.randn(count, 512, device="cuda")
    y = torch.empty_like(x)
    launch = partial(softmax[count // 128,], x, y, stage, num_warps=4)
    compiled = launch()
    correct = torch.allclose(y, torch.softmax(x, 1), atol=1e-6, rtol=1e-4)
    took, moved = seconds(launch), 2 * x.numel() * 4
    log.info(
        "rows %d staged=%s correct=%s %.1f us %.0f GB/s regs=%s spills=%s tcgen05 %s",
        count,
        stage,
        correct,
        took * 1e6,
        moved / took / 1e9,
        compiled.n_regs,
        compiled.n_spills,
        census(compiled.asm["ptx"]),
    )


def main() -> None:
    log.info("tensor memory as storage: %s", torch.cuda.get_device_name())
    for count in (8192, 262144):
        x = torch.randn(count, 512, device="cuda")
        vendor = seconds(partial(torch.softmax, x, 1))
        log.info("rows %d vendor %.1f us %.0f GB/s", count, vendor * 1e6, 2 * x.numel() * 4 / vendor / 1e9)
        for stage in (False, True):
            run(count, stage=stage)


if __name__ == "__main__":
    main()
