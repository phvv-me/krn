"""KernelBench level 1, problem 98 in krn, the family route: the KL divergence is `mean_of`, the one kernel of the
losses, with the term t (log t - log p) and the inverse of the batch size as its scale (`batchmean`)."""

from kbench import setup

import krn
from krn import T, kernel, math
from krn.lib.losses import mean_of


@kernel
def kl_term(predictions, targets):
    return targets * (math.log(targets) - math.log(predictions))


@setup
def check(data, bench, device):
    rows = data.inputs[0].shape[0]
    predictions, targets = (krn.tensor(x / x.sum(axis=1, keepdims=True), device=device) for x in data.inputs)
    total = krn.empty(1, dtype=T.f32, device=device)
    bench(mean_of[device])(predictions, targets, total, 1.0 / rows, term=kl_term)
    data.check(total.numpy())
