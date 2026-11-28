"""KernelBench level 1, problem 94 in krn, the family route: the mean squared error is `mean_of`, the one kernel of the
losses, with the squared difference as its term and the inverse of the element count as its scale."""

from kbench import setup

import krn
from krn import T, kernel
from krn.lib.losses import mean_of


@kernel
def squared_error(predictions, targets):
    difference = predictions - targets
    return difference * difference


@setup
def check(data, bench, device):
    predictions, targets = (krn.tensor(v, device=device) for v in data.inputs)
    total = krn.empty(1, dtype=T.f32, device=device)
    count = predictions.shape[0] * predictions.shape[1]
    bench(mean_of[device])(predictions, targets, total, 1.0 / count, term=squared_error)
    data.check(total.numpy())
