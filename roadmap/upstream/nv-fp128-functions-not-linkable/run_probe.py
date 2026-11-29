"""Run fp128 on the card: a float64 kernel whose one call is rewritten to compute in fp128 and return a residual.

The kernel computes `sqrt(x)`; the rewritten text widens x to fp128, takes the fp128 root, squares it, subtracts x and
narrows the residual. In float64 that residual is about 1e-16 x; in fp128 it is about 1e-34 x."""

import dataclasses
import re
import sys
import warnings

import numpy as np

import krn
import krn.backends as backends
from krn import Vector, items, kernel, math
from krn import types as T

warnings.simplefilter("ignore")
backend = backends.cuda_python
original = backend.lower
ROOT = sys.argv[1] if len(sys.argv) > 1 else "__nv_fp128_sqrt"
CALL = re.compile(r"^(\s*)(%[\w.]+) = call double @llvm\.sqrt\.f64\(double (%[\w.]+)\)(.*)$", re.MULTILINE)


def widened(match: re.Match[str]) -> str:
    indent, result, operand, tail = match.groups()
    return "\n".join(
        [
            f"{indent}%w.in = fpext double {operand} to fp128",
            f"{indent}%w.root = call fp128 @{ROOT}(fp128 %w.in)",
            f"{indent}%w.square = fmul fp128 %w.root, %w.root",
            f"{indent}%w.residual = fsub fp128 %w.square, %w.in",
            f"{indent}{result} = fptrunc fp128 %w.residual to double{tail}",
        ]
    )


def lower(*args, **kwargs):
    lowered = original(*args, **kwargs)
    text, count = CALL.subn(widened, lowered.text)
    if count != 1:
        return lowered
    text = text.replace("declare double @llvm.sqrt.f64(double)", f"declare fp128 @{ROOT}(fp128)")
    return dataclasses.replace(lowered, text=text)


backend.lower = lower


@kernel
def rooted(x: Vector[T.f64], out: Vector[T.f64]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.sqrt(x[i])


device = next(d for d in krn.devices() if d.target.arch.startswith("sm_"))
x = np.array([2.0, 3.0, 5.0, 0.1, 1e10, 7.0])
out = np.zeros_like(x)
try:
    rooted[device](x, out)
    sys.stdout.write(f"{device.target.arch} {ROOT}: residual of sqrt(x)**2 - x = {out.tolist()}\n")
    sys.stdout.write(f"float64 would give about {(np.sqrt(x) ** 2 - x).tolist()}\n")
except Exception as error:
    sys.stdout.write(f"{device.target.arch} {ROOT}: {type(error).__name__}: {str(error)[:600]}\n")
