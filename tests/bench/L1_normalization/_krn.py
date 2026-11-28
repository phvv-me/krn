"""KernelBench level 1, the normalizations in krn as written kernels. A kind over trailing axes is one row a line
and `normalize_rows` called with its parts: the mean or no center, the power as its map, a mean or a sum as its
reduction, and the moved value over the root of that plus eps as what it writes. RMS over the features is the same
call on a rank-3 view, which normalizes along its middle axis. Batch normalization, whose lines span the batch and
the positions, is the library call of `_krn_library.py` alone."""

from functools import partial

import pytest
from kbench import setup

import krn
from krn import Matrix, T, Tensor, kernel, math
from krn.la.lines import normalize_rows, origin, over_root, power, total

ACC = T.f32


@kernel
def centered[E: T.fp, A: T.fp](x: Matrix[E], y: Matrix[E], acc: type[A]) -> None:
    normalize_rows(
        x, y, acc, center=math.mean, by=partial(power, p=2), reduce=math.mean, then=partial(over_root, p=2, eps=1e-5)
    )


@kernel
def by_mean_magnitude[E: T.fp, A: T.fp](x: Matrix[E], y: Matrix[E], acc: type[A]) -> None:
    normalize_rows(x, y, acc, center=origin, by=partial(power, p=1), reduce=math.mean, then=partial(over_root, p=1))


@kernel
def by_norm[E: T.fp, A: T.fp](x: Matrix[E], y: Matrix[E], acc: type[A]) -> None:
    normalize_rows(x, y, acc, center=origin, by=partial(power, p=2), reduce=total, then=partial(over_root, p=2))


@kernel
def by_rms_of_features[E: T.fp, A: T.fp](x: Tensor[E, T.L[3]], y: Tensor[E, T.L[3]], acc: type[A]) -> None:
    normalize_rows(
        x, y, acc, center=origin, by=partial(power, p=2), reduce=math.mean, then=partial(over_root, p=2, eps=1e-5)
    )


@setup
def check(data, bench, device):
    (x,) = data.inputs
    kind = data.params["kind"]
    if kind == "batch":
        pytest.skip("unsupported: a line across the batch and the positions is `krn.la.normalize`, the library version")
    if kind == "rms":
        view, run = x.reshape(x.shape[0], x.shape[1], -1), partial(by_rms_of_features[device], acc=ACC)
    else:
        rows = {"instance": x.shape[0] * x.shape[1], "group": x.shape[0] * 8, "frobenius": 1}.get(kind, x.shape[0])
        written = {"l1": by_mean_magnitude, "l2": by_norm, "frobenius": by_norm}.get(kind, centered)
        view, run = x.reshape(rows, -1), partial(written[device], acc=ACC)
    held = krn.tensor(view, device=device)
    y = krn.empty(held.shape, dtype=held.dtype, device=device)
    bench(run)(held, y)
    data.check(y.numpy().reshape(x.shape))
