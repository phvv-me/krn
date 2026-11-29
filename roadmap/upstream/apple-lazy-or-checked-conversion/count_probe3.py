import sys
import warnings

import ml_dtypes
import numpy as np

import krn
from krn import Vector, items, kernel, math
from krn import types as T

warnings.simplefilter("ignore")


@kernel
def a(n: Vector[T.u32], out: Vector[T.bf16]) -> None:
    for i in items(n.shape[0]):
        near = n[i].to(T.bf16)
        high = near > 4278190080.0 or math.fmin(near, 4278190080.0).to(T.u32) > n[i]
        out[i] = math.nextafter(near, -math.inf) if high else near


@kernel
def b(n: Vector[T.u32], out: Vector[T.bf16]) -> None:
    for i in items(n.shape[0]):
        near = n[i].to(T.bf16)
        out[i] = math.nextafter(near, -math.inf) if near > 4278190080.0 else near


@kernel
def c(n: Vector[T.u32], out: Vector[T.bf16]) -> None:
    for i in items(n.shape[0]):
        near = n[i].to(T.bf16)
        out[i] = math.nextafter(near, -math.inf)


@kernel
def d(n: Vector[T.u32], out: Vector[T.u1]) -> None:
    for i in items(n.shape[0]):
        near = n[i].to(T.bf16)
        out[i] = near > 4278190080.0


n = np.array([4294967295, 4294967294, 4278190080, 4278190081, 16777217, 5], np.uint32)
device = next(iter(krn.devices()))
for name, fn in (("or", a), ("plain", b), ("always", c)):
    out = np.zeros(n.size, ml_dtypes.bfloat16)
    fn[device](n, out)
    sys.stdout.write(f"{name} {out.astype(np.float64).tolist()}\n")
flag = np.zeros(n.size, np.bool_)
d[device](n, flag)
sys.stdout.write(f"flag {flag.tolist()}\n")
