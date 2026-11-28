"""Correctness folder C1 (segments) in Helion: every thread's 485 shuffle results, a 2-D tile loop over threads and
columns that works out the lane each column reads as common.py states it (the source read from the thread's own value,
then the xor masks, up deltas and down deltas, a source outside the segment giving the thread's own lane) and gathers
the value there by a tensor index, as examples/embedding.py (revision v1.6.0) gathers rows. Helion has no warp
shuffle; its hl.inline_asm_elementwise leaves which lane holds which element to the compiler, so the gather stands in
for shfl, shfl_xor, shfl_up and shfl_down, as in the torch version. A fixed Config, no autotuning."""

import helion
import helion.language as hl
import numpy as np
import pytest
import torch
from kbench import setup
from kbench.tensors import hold, to_numpy

COLUMNS = 485  # per width: the source read, 32 xor masks, 32 up deltas and 32 down deltas


@helion.kernel(config=helion.Config(block_sizes=[32, 128], num_warps=4))
def shuffles(values: torch.Tensor) -> torch.Tensor:
    threads = values.size(0)
    out = torch.empty([threads, COLUMNS], dtype=values.dtype, device=values.device)
    for tile_t, tile_c in hl.tile([threads, COLUMNS]):
        thread = tile_t.index[:, None]
        column = tile_c.index[None, :]
        lane = thread % 32
        width = 2 << (column // 97)
        base = lane // width * width
        step = (column % 97 - 1) % 32
        operation = (column % 97 - 1) // 32
        moved = torch.where(operation == 0, lane ^ step, torch.where(operation == 1, lane - step, lane + step))
        inside = (moved >= base) & (moved < base + width)
        read = base + (values[tile_t][:, None] & 31) % width
        source = torch.where(column % 97 == 0, read, torch.where(inside, moved, lane))
        out[tile_t, tile_c] = values[thread - lane + source]
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
    (codes,) = data.inputs
    data.check(to_numpy(bench(shuffles)(hold(codes.astype(np.int32), "cuda"))).astype(np.float64))
