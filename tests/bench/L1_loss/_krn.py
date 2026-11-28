"""KernelBench level 1, the losses in krn: `krn.lib.losses.mean_of` sums a term over two inputs as tiles and scales
the sum, and each loss is its term. A term reduces within a row where the loss does (the log of the sum of
exponentials, a distance), and the triplet's third input is bound to its term."""

from functools import partial

from kbench import setup

import krn
from krn import T, arange, kernel, math
from krn.lib.losses import mean_of


@kernel
def squared_error(predictions, targets):
    difference = predictions - targets
    return difference * difference


@kernel
def cross_entropy_term(logits, targets):
    classes = logits.shape[1]
    label = math.min(math.floor(targets * classes), classes - 1)
    picked = math.where(arange(classes, 1, rank=2) == label, logits, 0.0).sum(axis=1, keepdims=True)
    return logits.logsumexp(axis=1, keepdims=True) - picked


@kernel
def huber_term(predictions, targets):
    difference = predictions - targets
    size = abs(difference)
    return math.where(size < 1.0, 0.5 * difference * difference, size - 0.5)


@kernel
def kl_term(predictions, targets):
    return targets * (math.log(targets) - math.log(predictions))


@kernel
def triplet_term(anchor, positive, negative):
    to_positive = anchor - positive + 0.000001
    to_negative = anchor - negative[:, :].to(T.f32) + 0.000001
    positive_distance = math.sqrt((to_positive * to_positive).sum(axis=1, keepdims=True))
    negative_distance = math.sqrt((to_negative * to_negative).sum(axis=1, keepdims=True))
    return math.max(positive_distance - negative_distance + 1.0, 0.0)


@kernel
def hinge_term(predictions, targets):
    margin = 1.0 - predictions * targets
    return math.where(margin > 0.0, margin, 0.0)


TERMS = {
    "mse": squared_error,
    "cross_entropy": cross_entropy_term,
    "huber": huber_term,
    "kl_div": kl_term,
    "hinge": hinge_term,
}
OVER_ROWS = {"cross_entropy", "kl_div", "triplet_margin"}


@setup
def check(data, bench, device):
    loss = data.params["loss"]
    first, second, *third = data.inputs
    if loss == "kl_div":
        first, second = (x / x.sum(axis=1, keepdims=True) for x in (first, second))
    held = [krn.tensor(v.reshape(v.shape[0], -1), device=device) for v in (first, second, *third)]
    term = partial(triplet_term, negative=held[2]) if third else TERMS[loss]
    total = krn.empty(1, dtype=T.f32, device=device)
    scale = 1.0 / (first.shape[0] if loss in OVER_ROWS else first.size)
    bench(mean_of[device])(held[0], held[1], total, scale, term=term)
    data.check(total.numpy())
