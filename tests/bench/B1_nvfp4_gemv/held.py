"""The folder's inputs on the CUDA device in the layouts the NVFP4 libraries read, made before the timed call: the codes
as float4_e2m1fn_x2, b padded with zero rows to the `rows` the library's product takes, and the E4M3 scales in cuBLAS's
block-scaling layout (`common.blocked`), b's for its one row."""

import numpy as np
import torch
from kbench.tensors import hold

from tests.bench.B1_nvfp4_gemv.common import blocked, e4m3


def held(inputs: tuple[np.ndarray, ...], rows: int) -> tuple[torch.Tensor, ...]:
    a, b, sa, sb = inputs
    vector = np.zeros((len(b), rows, b.shape[-1]), np.uint8)
    vector[:, 0] = b
    codes = (hold(x, "cuda").view(torch.float4_e2m1fn_x2) for x in (a, vector))
    return *codes, *(hold(blocked(e4m3(s)), "cuda") for s in (sa, sb[:, None]))
