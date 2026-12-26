"""Does libNVVM on this card take fp128? Lower a float64 kernel, spell its floats fp128, and compile that text."""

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
backend = backends.nv
lowered_texts = []
original = backend.lower


def lower(*args, **kwargs):
    lowered = original(*args, **kwargs)
    lowered_texts.append(lowered)
    return lowered


backend.lower = lower


@kernel
def arithmetic(x: Vector[T.f64], out: Vector[T.f64]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] * x[i] + x[i] / x[i]


@kernel
def rooted(x: Vector[T.f64], out: Vector[T.f64]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.sqrt(x[i])


device = next(d for d in krn.devices() if d.target.arch.startswith("sm_"))
sys.stdout.write(f"device {device.target.arch}\n")
try:
    from cuda.bindings import nvvm

    sys.stdout.write(f"libnvvm version {nvvm.version()} ir version {nvvm.ir_version()}\n")
except Exception as error:
    sys.stdout.write(f"nvvm version unavailable: {error}\n")
x = np.linspace(0.5, 4.0, 16)


@kernel
def summed(x: Vector[T.f64], out: Vector[T.f64]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] + x[i]


for fn in (summed, arithmetic, rooted):
    fn[device](x, np.zeros_like(x))
    lowered = lowered_texts[-1]
    text = lowered.text.replace("double", "fp128")
    text = re.sub(r"__nv_(sqrt|sin)\b", r"__nv_fp128_\1", text)
    wide = dataclasses.replace(lowered, text=text)
    try:
        build = backend._build(wide)
        ptx = build.ptx if isinstance(build.ptx, str) else build.ptx.decode(errors="replace")
        lines = [line for line in ptx.splitlines() if re.search(r"fp128|f128|\.b128|call|\.extern", line)]
        sys.stdout.write(
            f"{fn.name if hasattr(fn, 'name') else fn}: fp128 text compiled, {len(ptx.splitlines())} PTX lines\n"
        )
        sys.stdout.write("\n".join(lines[:25]) + "\n")
    except Exception as error:
        sys.stdout.write(
            f"{[l for l in text.splitlines() if 'fp128' in l and ('call' in l or 'declare' in l or 'fadd' in l or 'fmul' in l or 'fdiv' in l)][:6]}\n"
        )
        sys.stdout.write(f"fp128 text refused: {type(error).__name__}: {str(error)[:1500]}\n")
