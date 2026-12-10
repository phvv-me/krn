"""PyTorch times the sparse product after cuSPARSELt compression. The independent oracle checks the logical output
of the padded FP16 or BF16 multiplication."""

import torch
from kbench import setup
from kbench.plugin import NamedRefusal
from kbench.tensors import hold, to_numpy
from torch.sparse import to_sparse_semi_structured

from tests.bench.S3_matmul_2_4.common import pad_tiles


def prune_2_4(a: torch.Tensor) -> torch.Tensor:
    """Each group of four keeps its two largest magnitudes, ties to the earlier entry, as the reference does: a stable
    descending sort ranks the group, and the first two of the ranking are kept."""
    groups = a.reshape(a.shape[0], -1, 4)
    order = torch.sort(groups.abs(), dim=2, descending=True, stable=True).indices[:, :, :2]
    mask = torch.zeros_like(groups, dtype=torch.bool).scatter_(2, order, True)
    return torch.where(mask, groups, torch.zeros_like(groups)).reshape(a.shape)


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        raise NamedRefusal("unsupported: cuSPARSELt through torch needs a CUDA device here")
    a, b = data.inputs
    if a.dtype.name not in ("float16", "bfloat16"):
        raise NamedRefusal(f"cuSPARSELt 2:4 requires FP16 or BF16 operands for this comparison, received {a.dtype}")
    # A 64-wide envelope also fits PyTorch's CUTLASS sparse backend.
    left, right = pad_tiles(a, b, 64, 64, 8)
    x, y = (hold(operand, "cuda") for operand in (left, right))
    compressed = to_sparse_semi_structured(prune_2_4(x))
    out = bench(torch.mm)(compressed, y)
    data.check(to_numpy(out)[: a.shape[0], : b.shape[1]])
