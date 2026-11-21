"""NVIDIA's own header functions, `krn.lang.nv.cuda_fp16` and `krn.lang.nv.cuda_bf16`, on every device
`krn.devices()` lists.

A kernel calls `cuda_fp16.hexp(x)` and the function of `cuda_fp16.h` itself is linked into it. On an NVIDIA device
`exp`, `log`, `sqrt`, `sin` and `tanh` of every code of both halves that is no subnormal are held to the gate of
`krn.math`, 1 per cent of mpmath's value rounded once to the type (tests/helpers/elementary.py). Every other device
refuses the call by name and says where it runs."""

import ml_dtypes
import numpy as np
import pytest

import krn
from krn import Matrix, Vector, items, kernel
from krn import types as T
from krn.errors import TargetError
from krn.facts.targets import NV
from krn.lang.nv import cuda_bf16, cuda_fp16

from ..helpers import elementary
from ..helpers.exact_grid import Grid

NAMES = ("exp", "log", "sqrt", "sin", "tanh")
GATE = 0.01  # the relative error a result of krn.math may have


@kernel
def halves(x: Vector[T.f16], out: Matrix[T.f16]) -> None:
    for i in items(x.shape[0]):
        out[0, i] = cuda_fp16.hexp(x[i])
        out[1, i] = cuda_fp16.hlog(x[i])
        out[2, i] = cuda_fp16.hsqrt(x[i])
        out[3, i] = cuda_fp16.hsin(x[i])
        out[4, i] = cuda_fp16.htanh(x[i])


@kernel
def brains(x: Vector[T.bf16], out: Matrix[T.bf16]) -> None:
    for i in items(x.shape[0]):
        out[0, i] = cuda_bf16.hexp(x[i])
        out[1, i] = cuda_bf16.hlog(x[i])
        out[2, i] = cuda_bf16.hsqrt(x[i])
        out[3, i] = cuda_bf16.hsin(x[i])
        out[4, i] = cuda_bf16.htanh(x[i])


@pytest.mark.parametrize("kind", [np.float16, ml_dtypes.bfloat16], ids=["f16", "bf16"])
def test_a_header_function_is_the_vendor_function_on_nvidia_and_refused_by_name_elsewhere(
    kind: Grid,
) -> None:
    caller = halves if kind is np.float16 else brains
    x = np.arange(0, 65536, 4, dtype=np.uint16).view(kind)
    x = x[elementary.ordinary(x)]
    wants = [elementary.wanted(name, x, kind) for name in NAMES]
    for device in krn.devices():
        out = np.zeros((len(NAMES), x.size), kind)
        if not isinstance(device.target, NV):
            with pytest.raises(TargetError, match=r"hexp is not available on .*run it on NV"):
                caller[device](x, out)
            continue
        caller[device](x, out)
        for name, got, want in zip(NAMES, out, wants, strict=True):
            asked = elementary.ordinary(want)
            off = x[asked][elementary.missed(got[asked], want[asked], GATE)]
            assert off.size == 0, (device.target.arch, name, off[:3])
