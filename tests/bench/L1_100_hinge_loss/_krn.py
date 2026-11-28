"""KernelBench level 1, problem 100 in krn, the family route: the hinge loss is `mean_of`, the one kernel of the losses,
with the clamped margin as its term and the inverse of the element count as its scale."""

from kbench import setup

import krn
from krn import T, kernel, math
from krn.lib.losses import mean_of


@kernel
def hinge_term(predictions, targets):
    margin = 1.0 - predictions * targets
    return math.where(margin > 0.0, margin, 0.0)


@setup
def check(data, bench, device):
    predictions, targets = (krn.tensor(v, device=device) for v in data.inputs)
    total = krn.empty(1, dtype=T.f32, device=device)
    count = predictions.shape[0] * predictions.shape[1]
    bench(mean_of[device])(predictions, targets, total, 1.0 / count, term=hinge_term)
    data.check(total.numpy())
