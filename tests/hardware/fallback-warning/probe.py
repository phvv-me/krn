"""The software-fallback warnings two kernels raise on the first GPU: a float32 fused multiply-add whose operands are
expressions, one native instruction that must not warn, and an int32 `abs_diff`, a sequence of four operations that
must."""

import logging
import warnings

import numpy as np

import krn
from krn import Vector, items, kernel
from krn import math as kmath
from krn import types as T

logging.basicConfig(level=logging.INFO, format="%(message)s")


@kernel
def fused(x: Vector[T.f32], y: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(out):
        out[i] = kmath.fma(x[i] * y[i], -y[i], x[i] + 1.0)


@kernel
def apart(x: Vector[T.i32], y: Vector[T.i32], out: Vector[T.u32]) -> None:
    for i in items(out):
        out[i] = kmath.abs_diff(x[i] + 1, y[i])


device = next(each for each in krn.devices() if each.kind == "gpu")
floats = [krn.tensor(np.arange(256, dtype=np.float32), device=device) for _ in range(3)]
signed = krn.tensor(np.arange(256, dtype=np.int32), device=device)
ints = [signed, signed, krn.empty((256,), dtype=T.u32, device=device)]
for name, run, operands in (("fused", fused, floats), ("apart", apart, ints)):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run(*operands)
        operands[2].numpy()
    raised = [str(each.message) for each in caught if "native instruction" in str(each.message)]
    logging.info("%s: %d software-fallback warnings %s", name, len(raised), raised)
