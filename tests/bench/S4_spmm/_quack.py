"""QuACK batched GEMM on groups of compressed rows sharing the same keys."""

from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F
from kbench import setup
from kbench.plugin import NamedRefusal
from kbench.tensors import hold, to_numpy

from tests.bench.common.py.packed_rows import check_output
from tests.bench.common.py.product_groups import batch_width, pack
from tests.bench.common.py.quack_gemm import gemm_for
from tests.bench.common.py.torch_rows import compressed


def multiply(buffers, right, plan, gemm):
    pointers, columns, values = buffers
    rows, side, batch, height, lengths = plan
    if size := batch_width(plan):
        bounds = pointers.view(torch.int32)
        position = bounds[:-1, None] + torch.arange(size, device=right.device, dtype=torch.int32)
        live = position < bounds[1:, None]
        index = position.masked_fill(~live, 0).flatten()
        columns = columns.view(torch.int32).index_select(0, index)
        tiles = values.view(-1, side, side).index_select(0, index)
        values = tiles.masked_fill(~live.reshape(-1, 1, 1), 0)
        batch, lengths = rows // side, (size,)
    unit = max(side, 1)
    if side == -1:
        columns = columns.reshape(-1, rows).T
        values = values.reshape(-1, rows).T
    indices = columns.reshape(batch, -1)
    tiles = values.reshape(batch, -1, unit, unit)
    width = right.shape[1]
    if padding := -width % 8:
        right = F.pad(right, (0, padding))
    blocks = right.view(-1, unit, right.shape[1])
    start, parts = 0, []
    for size in lengths:
        stop = start + height * size
        if size:
            left = tiles[:, start:stop].reshape(batch, height, size, unit, unit)
            left = left.transpose(2, 3).reshape(batch, height * unit, size * unit).contiguous()
            index = indices[:, start : start + size].reshape(-1).view(torch.int32)
            rhs = blocks.index_select(0, index).view(batch, size * unit, -1)
            parts.append(gemm(left, rhs))
        else:
            parts.append(right.new_zeros((batch, height * unit, right.shape[1])))
        start = stop
    output = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
    return output.reshape(rows, -1)[:, :width]


@setup
@pytest.mark.usefixtures("cuda_device")
def check(data, bench):
    a, b = data.inputs
    gemm = gemm_for(data)
    buffers, plan = pack(data, a, compressed, "quack_tuned_gather_matmul")
    rows, side, batch, _, lengths = plan
    if size := batch_width(plan):
        batch, lengths = rows // side, (size,)
    gathered = batch * sum(lengths) * max(1, side) * (b.shape[1] + -b.shape[1] % 8) * b.itemsize
    if gathered > 256 << 20:
        raise NamedRefusal("QuACK grouped GEMM exceeds the 256 MiB gather budget")
    right = hold(b, "cuda")
    data.work = replace(data.work, bytes=data.storage_bytes + b.nbytes + a.shape[0] * b.shape[1] * b.itemsize)
    check_output(data, to_numpy(bench(multiply)(buffers, right, plan, gemm)))
