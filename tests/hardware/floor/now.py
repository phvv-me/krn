"""Where the host floor of the board's floor-bound krn calls goes, at their smallest sizes, on each device kind argv
names: each call's steady time, its kernels and its split by module (`krn.profile.profile_call`)."""

import logging
import sys
from functools import partial

import numpy as np

import krn
from krn import T, Vector, items, kernel, la, lib, math
from krn.lib import maps
from krn.profile import profile_call

logging.basicConfig(level=logging.INFO, format="%(message)s")
rng = np.random.default_rng(0)


@kernel
def vector_add[E: T.fp](a: Vector[E], b: Vector[E], out: Vector[E]) -> None:
    for i in items(a):
        out[i] = (a[i].to(T.f32) + b[i].to(T.f32)).to(out.dtype)


def tensor(*shape: int, device: krn.Device) -> krn.Tensor:
    return krn.tensor(rng.uniform(-1, 1, shape).astype(np.float32), device=device)


top = int(sys.argv[1])
for kind in sys.argv[2:]:
    device = next(each for each in krn.devices() if each.kind == kind)
    one, out = tensor(1, device=device), krn.empty(1, dtype=T.f32, device=device)
    rows, cube = tensor(4, 8, device=device), tensor(1, 4, 4, 4, device=device)
    left, right, column = tensor(4, 4, device=device), tensor(4, 4, device=device), tensor(4, 1, device=device)
    plan = lib.plan_matmul(left, right, out=krn.empty((4, 4), dtype=T.f32, device=device))
    for label, call in (
        ("vector_add 1", partial(vector_add, one, one, out)),
        ("each cos 1", partial(maps.each, one, out, fn=math.cos, acc=T.f32)),
        ("softmax 4x8", partial(la.softmax, rows)),
        ("layer norm 1x4x4x4", partial(la.normalize, cube, 3, center=math.mean, scale=partial(math.rms, eps=1e-5))),
        ("matmul plan 4x4", plan),
        ("matmul 4x4 @ 4x1", partial(lib.matmul, left, column)),
        ("sum 4x8", partial(rows.sum, axis=1)),
        ("cumsum 1", partial(one.cumsum, axis=0)),
    ):
        logging.info("\n".join(profile_call(call, device=device, label=f"{kind} {label}").lines(top)))
