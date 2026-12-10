"""NVFP4 GEMV through QuACK's sm_120 block-scaled GEMM (`GemmSm120`, `kind::mxf4nvf4` with E4M3 scales a run of 16),
reached by its `gemm` interface on `BlockScaledOperand`s: every batch in one call, the vector padded to the 8 columns
its output's 16-byte rows ask for, scales in the blocked layout, float16 out into a kept buffer, its default
configuration (no autotuning); the first column of each product is the GEMV."""

from functools import partial
from importlib import import_module

import torch
from kbench import setup
from kbench.plugin import NamedRefusal
from kbench.tensors import to_numpy

from tests.bench.B1_nvfp4_gemv.held import held


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        raise NamedRefusal("QuACK's NVFP4 GEMM requires a CUDA GPU")
    try:
        operand, interface = (import_module(f"quack.{name}") for name in ("blockscaled.operand", "gemm_interface"))
    except ModuleNotFoundError as error:
        if error.name != "quack":
            raise
        raise NamedRefusal("Install quack-kernels in the CUDA benchmark environment") from error
    a, b, sa, sb = held(data.inputs, rows=8)
    left, right = (operand.BlockScaledOperand.from_parts(x, s, "nvfp4") for x, s in ((a, sa), (b, sb)))
    out = torch.empty((*a.shape[:2], 8), dtype=torch.float16, device="cuda")
    bench(partial(interface.gemm, left, right.mT, out=out, tuned=False))()
    data.check(to_numpy(out[..., 0]))
