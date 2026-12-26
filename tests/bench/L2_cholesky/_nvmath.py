"""cuSOLVER's Cholesky factor through nvmath's bindings, in place on a copy of A.

cuSOLVER reads columns first, so the lower triangle of a row-major matrix is its upper one."""

import numpy as np
import pytest
import torch
from kbench import setup
from nvmath.bindings import cusolverDn as cusolver

from . import common

UPPER = 1
FLOAT32 = 0


class Factor:
    """The workspace and handle of one shape."""

    def __init__(self, a: torch.Tensor) -> None:
        self.handle, self.params = cusolver.create(), cusolver.create_params()
        cusolver.set_stream(self.handle, torch.cuda.current_stream().cuda_stream)
        self.n, self.out = a.shape[-1], torch.empty_like(a)
        self.info = torch.zeros(len(a) if a.ndim == 3 else 1, dtype=torch.int32, device=a.device)
        self.matrix = self.out.data_ptr()
        if a.ndim == 3:
            step = a.element_size() * self.n**2
            self.matrices = torch.arange(len(a), device=a.device, dtype=torch.int64) * step + self.matrix
            return
        problem = self.handle, self.params, UPPER, self.n, FLOAT32, self.matrix, self.n, FLOAT32
        on_device, on_host = cusolver.xpotrf_buffer_size(*problem)
        self.space = torch.empty(on_device, dtype=torch.uint8, device=a.device)
        self.host = np.empty(on_host, np.uint8)
        self.problem = *problem, self.space.data_ptr(), on_device, self.host.ctypes.data, on_host

    def __call__(self, a: torch.Tensor) -> torch.Tensor:
        self.out.copy_(a)
        if a.ndim == 3:
            pointers, info = self.matrices.data_ptr(), self.info.data_ptr()
            cusolver.spotrf_batched(self.handle, UPPER, self.n, pointers, self.n, info, len(a))
        else:
            cusolver.xpotrf(*self.problem, self.info.data_ptr())
        return self.out


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: cuSOLVER needs a CUDA device")
    a = torch.as_tensor(common.matrix(*data.inputs), device="cuda")
    common.check(data, np.tril(bench(Factor(a))(a).cpu().numpy()))
