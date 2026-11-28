"""KernelBench level 1, problem 1 in float64, in nvmath-python: C = A @ B through `Matmul` (cuBLASLt) with the compute
type COMPUTE_64F_EMULATED_FIXEDPOINT, so the library's own FP64 emulation runs on CUDA tensors. C is the inplace output
with beta 0, written with no allocation. The plan is made before the timed call, which times `execute` alone."""

import torch
from kbench import setup
from kbench.plugin import NamedRefusal
from nvmath.linalg.advanced import Matmul, MatmulComputeType, MatmulOptions

OPTIONS = MatmulOptions(compute_type=MatmulComputeType.COMPUTE_64F_EMULATED_FIXEDPOINT, inplace=True)


def plan(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> Matmul:
    """The planned product of a and b, written into c. Not a context manager: the plugin times the call after the body,
    so the object must outlive it."""
    mm = Matmul(a, b, c, beta=0.0, options=OPTIONS)
    mm.plan()
    return mm


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        raise NamedRefusal("unsupported: nvmath needs a CUDA device here")
    a, b = (torch.as_tensor(t, device="cuda") for t in data.inputs)
    c = torch.empty((a.shape[0], b.shape[1]), device="cuda", dtype=torch.float64)
    mm = plan(a, b, c)
    data.check(bench(mm.execute)().cpu().numpy())
