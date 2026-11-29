"""KernelBench level 1, the scans along rows in krn as host calls on device tensors: `x.cumprod(axis=1)` and
`x.cumsum(axis=1)` with `reverse=True` for the sum from the right, `exclusive=True` for the elements before each one,
and `where=` for the masked sum. The declared scans over one tile are in `_krn.py`."""

from kbench import setup

import krn


def cumprod_rows(x):
    return x.cumprod(axis=1)


def cumsum_reverse(x):
    return x.cumsum(axis=1, reverse=True)


def cumsum_exclusive(x):
    return x.cumsum(axis=1, exclusive=True)


def masked_cumsum(x, mask):
    return x.cumsum(axis=1, where=mask >= 0.5)


VERSIONS = {
    "L1_090_cumprod": cumprod_rows,
    "L1_091_cumsum_reverse": cumsum_reverse,
    "L1_092_cumsum_exclusive": cumsum_exclusive,
    "L1_093_masked_cumsum": masked_cumsum,
}


@setup
def check(data, bench, device):
    held = (krn.tensor(v, device=device) for v in data.inputs)
    data.check(bench(VERSIONS[data.problem])(*held).numpy())
