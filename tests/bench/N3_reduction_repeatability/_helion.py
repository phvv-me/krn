"""Correctness folder N3 in Helion: float32 row sums, the row reduction of upstream examples/sum.py (revision v1.6.0):
one `hl.tile` over the rows and `sum(-1)` over each tile's whole rows, within the float32 bound of common.py's float64
sums. One compiled reduction keeps one order, which stands in for krn's repeatable mode: the timed launch and two more
must give the same bits. A fixed Config of 32-row tiles and 4 warps; no autotuning."""

import helion
import helion.language as hl
import numpy as np
import pytest
import torch
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.tensors import hold, to_numpy

LAUNCHES = 3


@helion.kernel(config=helion.Config(block_sizes=[32], num_warps=4, _triton_config_enable_fp_fusion=False))
def row_sums(x: torch.Tensor) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    rows, _ = x.size()
    out = torch.empty([rows, 1], dtype=torch.float32, device=x.device)
    for tile in hl.tile(rows):
        out[tile, :] = x[tile, :].sum(-1, keepdim=True)
    return out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: helion needs a CUDA device here")
    x = hold(data.inputs[0], "cuda")
    runs = [to_numpy(bench(row_sums)(x))] + [to_numpy(row_sums(x)) for _ in range(LAUNCHES - 1)]
    for run in runs[1:]:
        np.testing.assert_array_equal(run.view(np.uint32), runs[0].view(np.uint32), err_msg="repeated bits")
    data.check(runs[0])
