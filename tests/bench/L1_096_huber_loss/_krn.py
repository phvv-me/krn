"""KernelBench level 1, problem 96 in krn, the family route: the Huber loss is `mean_of`, the one kernel of the losses,
with its quadratic-below-one term and the inverse of the element count as its scale."""

from kbench import setup

import krn
from krn import T, kernel, math
from krn.lib.losses import mean_of


@kernel
def huber_term(predictions, targets):
    difference = predictions - targets
    size = abs(difference)
    return math.where(size < 1.0, 0.5 * difference * difference, size - 0.5)


@setup
def check(data, bench, device):
    predictions, targets = (krn.tensor(v, device=device) for v in data.inputs)
    total = krn.empty(1, dtype=T.f32, device=device)
    count = predictions.shape[0] * predictions.shape[1]
    bench(mean_of[device])(predictions, targets, total, 1.0 / count, term=huber_term)
    data.check(total.numpy())
