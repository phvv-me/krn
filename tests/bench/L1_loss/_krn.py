from functools import partial

from kbench import setup

import krn
from krn import Matrix, T, Tile, arange, kernel, math
from krn.ops.losses import mean_of, mean_rows
from tests.bench.common.py.block_operands import measure, place_inputs


@kernel
def squared_error(predictions: Tile[T.f32], targets: Tile[T.f32]) -> Tile[T.f32]:
    difference = predictions - targets
    return difference * difference


@kernel
def cross_entropy_term(logits: Matrix[T.fp], targets: Matrix[T.fp], row: T.Integer, classes: int) -> T.f32:
    values = logits[row, :].to(T.f32)
    target = targets[row, :].to(T.f32).sum()
    label = math.min((target * classes).to(T.i32), T.i32(classes - 1))
    picked = math.where(arange(classes) == label, values, 0.0).sum()
    return values.logsumexp() - picked


@kernel
def huber_term(predictions: Tile[T.f32], targets: Tile[T.f32]) -> Tile[T.f32]:
    difference = predictions - targets
    size = abs(difference)
    return math.where(size < 1.0, 0.5 * difference * difference, size - 0.5)


@kernel
def kl_term(predictions: Matrix[T.fp], targets: Matrix[T.fp], row: T.Integer) -> T.f32:
    p = predictions[row, :].to(T.f32)
    t = targets[row, :].to(T.f32)
    p = p / p.sum()
    t = t / t.sum()
    return (t * (math.log(t) - math.log(p))).sum()


@kernel
def triplet_term(anchor: Matrix[T.fp], positive: Matrix[T.fp], row: T.Integer, negative: Matrix[T.fp]) -> T.f32:
    a = anchor[row, :].to(T.f32)
    to_positive = a - positive[row, :].to(T.f32) + 0.000001
    to_negative = a - negative[row, :].to(T.f32) + 0.000001
    positive_distance = math.sqrt((to_positive * to_positive).sum())
    negative_distance = math.sqrt((to_negative * to_negative).sum())
    return math.max(positive_distance - negative_distance + 1.0, 0.0)


@kernel
def hinge_term(predictions: Tile[T.f32], targets: Tile[T.f32]) -> Tile[T.f32]:
    margin = 1.0 - predictions * targets
    return math.where(margin > 0.0, margin, 0.0)


TERMS = {
    "mse": squared_error,
    "huber": huber_term,
    "hinge": hinge_term,
}


@setup
def check(data, bench, device):
    with device:
        loss = data.params["loss"]
        inputs, unpack = place_inputs(data, device)
        first, second, *third = (v.reshape(v.shape[0], -1) for v in inputs)
        if loss in ("cross_entropy", "triplet_margin", "kl_div"):
            parts = krn.empty(first.shape[0], dtype=T.f32, device=device)
            if loss == "kl_div":
                term = kl_term
            elif third:
                term = partial(triplet_term, negative=third[0])
            else:
                term = partial(cross_entropy_term, classes=first.shape[1])
            total = measure(bench, unpack, mean_rows, first, second, parts, term=term)
        else:
            total = krn.empty(1, dtype=T.f32, device=device)
            scale = 1.0 / (first.shape[0] * first.shape[1])
            measure(bench, unpack, mean_of, first, second, total, scale, term=TERMS[loss])
        data.check(total.numpy())
