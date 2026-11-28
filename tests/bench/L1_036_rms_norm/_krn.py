"""KernelBench level 1, problem 36 in krn, the family route: the input is the problem's own layout, viewed as (batch,
features, H x W) without a copy, and `normalize_rows` called on a rank-3 tensor normalizes along its middle axis, the
features of each position, with no center, the square as its map, a mean as its reduction and the moved value over the
root of that mean plus eps as what it writes. The kernel's node for rank 3 is chosen by the argument's rank."""

from functools import partial

from kbench import setup

import krn
from krn import T, Tensor, kernel, math
from krn.la.lines import normalize_rows, origin, over_root, power

ACC = T.f32


@kernel
def rms_norm[E: T.fp, A: T.fp](x: Tensor[E, T.L[3]], y: Tensor[E, T.L[3]], acc: type[A]) -> None:
    normalize_rows(
        x, y, acc, center=origin, by=partial(power, p=2), reduce=math.mean, then=partial(over_root, p=2, eps=1e-5)
    )


@setup
def check(data, bench, device):
    (x,) = data.inputs
    planes = x.reshape(x.shape[0], x.shape[1], -1)
    held = krn.tensor(planes, device=device)
    y = krn.empty(held.shape, dtype=held.dtype, device=device)
    bench(rms_norm[device])(held, y, acc=ACC)
    data.check(y.numpy().reshape(x.shape))
