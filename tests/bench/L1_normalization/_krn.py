"""KernelBench level 1, the normalizations in krn as written kernels. A kind over trailing axes is one row a line
and `normalize_rows` called with its parts: the mean or no center, the power as its map, a mean or a sum as its
reduction, and the moved value over the root of that plus eps as what it writes. RMS over the features is the same
call on a rank-3 view, which normalizes along its middle axis. Batch normalization, whose lines span the batch and
the positions, and LayerNorm over the three trailing axes are the library call `krn.la.normalize`."""

from functools import partial

from kbench import setup

import krn
from krn import Matrix, T, Tensor, kernel, math
from krn.la import normalize
from krn.la.lines import normalize_rows, origin, over_root, power, total
from tests.bench.common.py.block_operands import measure, place_inputs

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
    with device:
        (x,), unpack = place_inputs(data, device)
        kind = data.params["kind"]
        if kind in ("batch", "layer"):
            center = math.mean if data.params.get("center") else origin
            scale = partial(math.rms, eps=data.params.get("eps", 0.0))
            axes = data.params["axes"] if kind == "batch" else 3
            out = measure(bench, unpack, normalize, x, axes, center=center, scale=scale)
            data.check(out.numpy())
            return
        if kind == "rms":
            view, run = x.reshape(x.shape[0], x.shape[1], -1), partial(by_rms_of_features, acc=ACC)
        else:
            batch = x.shape[0]
            rows = {"instance": batch * x.shape[1], "group": batch * data.params.get("groups", 1), "frobenius": 1}.get(
                kind, batch
            )
            written = {"l1": by_mean_magnitude, "l2": by_norm, "frobenius": by_norm}.get(kind, centered)
            view, run = x.reshape(rows, -1), partial(written, acc=ACC)
        y = krn.empty(view.shape, dtype=view.dtype, device=device)
        measure(bench, unpack, run, view, y)
        data.check(y.numpy().reshape(x.shape))
