"""KernelBench level 1, the activations in Triton.

The flat elementwise kernel of the Triton vector-add tutorial (python/tutorials/01-vector-add.py, revision v3.9.0), 1024
lanes per program over the flattened tensor with int64 offsets and a mask, float32 math at every type. The function is a
constexpr, as the activation of the matmul tutorial is; tanh, expm1 and log1p come from libdevice, which tl lacks."""

from functools import partial

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.plugin import NamedRefusal
from kbench.tensors import best_device, hold, to_numpy
from triton.compiler.errors import CompilationError
from triton.language.extra.cuda import libdevice

BLOCK = 1024


@triton.jit
def activation_kernel(y_ptr, x_ptr, n_elements, BLOCK: tl.constexpr, FUNCTION: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask).to(tl.float32)
    if FUNCTION == "relu":
        y = tl.maximum(x, 0.0)
    elif FUNCTION == "leaky_relu":
        y = tl.where(x > 0.0, x, x * 0.01)
    elif FUNCTION == "sigmoid":
        y = tl.div_rn(1.0, 1.0 + tl.exp(-x))
    elif FUNCTION == "tanh":
        y = libdevice.tanh(x)
    elif FUNCTION == "swish":
        y = tl.div_rn(x, 1.0 + tl.exp(-x))
    elif FUNCTION == "selu":
        y = tl.where(x > 0.0, x * 1.0507009873554805, libdevice.expm1(x) * 1.7580993408473766)
    elif FUNCTION == "hard_sigmoid":
        y = tl.div_rn(tl.clamp(x + 3.0, 0.0, 6.0), 6.0)
    elif FUNCTION == "softplus":
        y = tl.where(x > 20.0, x, libdevice.log1p(tl.exp(x)))
    elif FUNCTION == "softsign":
        y = tl.div_rn(x, 1.0 + tl.abs(x))
    elif FUNCTION == "elu":
        y = tl.where(x > 0.0, x, libdevice.expm1(x))
    elif FUNCTION == "gelu":
        y = 0.5 * x * (1.0 + tl.erf(x * 0.7071067811865476))
    elif FUNCTION == "new_gelu":
        z = 0.7978845608028654 * (x + 0.044715 * x * x * x)
        y = 0.5 * x * (2.0 - 2.0 / (tl.exp(2.0 * z) + 1.0))
    else:
        y = tl.clamp(x, -1.0, 1.0)
    tl.store(y_ptr + offsets, y.to(y_ptr.dtype.element_ty), mask=mask)


def activation(function: str, x: torch.Tensor) -> torch.Tensor:
    n = x.numel()
    y = torch.empty_like(x)
    activation_kernel[(triton.cdiv(n, BLOCK),)](y, x, n, BLOCK=BLOCK, FUNCTION=function)
    return y


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: triton needs a CUDA device here")
    (x,) = data.inputs
    with NamedRefusal.triton_fp8(CompilationError):
        y = bench(partial(activation, data.params["function"]))(hold(x, "cuda"))
    data.check(to_numpy(y))
