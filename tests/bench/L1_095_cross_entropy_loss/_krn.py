"""KernelBench level 1, problem 95 in krn, the family route: the cross entropy is `mean_of`, the one kernel of the
losses, with a term of the rows and the inverse of the row count as its scale. A row's term is its logsumexp less the
logit at its class, floor(u times the classes) clipped to the last class, picked by matching the column index so that no
gather is needed; the targets are the one value a row, as a column."""

from kbench import setup

import krn
from krn import T, arange, kernel, math
from krn.lib.losses import mean_of


@kernel
def cross_entropy_term(logits, targets):
    classes = logits.shape[1]
    label = math.min(math.floor(targets * classes), classes - 1)
    picked = math.where(arange(classes, 1, rank=2) == label, logits, 0.0).sum(axis=1, keepdims=True)
    return logits.logsumexp(axis=1, keepdims=True) - picked


@setup
def check(data, bench, device):
    logits, targets = data.inputs
    held, labels = krn.tensor(logits, device=device), krn.tensor(targets.reshape(-1, 1), device=device)
    total = krn.empty(1, dtype=T.f32, device=device)
    bench(mean_of[device])(held, labels, total, 1.0 / logits.shape[0], term=cross_entropy_term)
    data.check(total.numpy())
