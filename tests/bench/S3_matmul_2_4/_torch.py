"""KernelBench-style 2:4 structured sparse product in eager PyTorch: the pruned A is compressed once by
`torch.sparse.to_sparse_semi_structured` (cuSPARSELt), before the timed call, and the timed call is `torch.mm` of the
compressed A with the dense B, in float16. The dense matmul of the same pruned matrix checks the compressed product
before it is timed, and the oracle is the common float64 reference.
"""

import numpy as np
import torch
from kbench import setup
from kbench.plugin import NamedRefusal
from torch.sparse import to_sparse_semi_structured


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
    a, b = (torch.as_tensor(array.astype(np.float16), device="cuda") for array in data.inputs)
    pruned = prune_2_4(a)
    compressed = to_sparse_semi_structured(pruned)
    torch.testing.assert_close(torch.mm(compressed, b), torch.mm(pruned, b), rtol=1e-2, atol=1e-2)
    data.check(bench(torch.mm)(compressed, b).cpu().numpy())
