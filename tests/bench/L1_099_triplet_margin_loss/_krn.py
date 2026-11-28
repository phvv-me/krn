"""KernelBench level 1, problem 99 in krn, the family route: the triplet margin loss is `mean_of`, the one kernel of the
losses, with a term of the rows and the inverse of the row count as its scale. A row's term is max(0, d(a, p) - d(a, n)
+ 1), each distance the root of a row sum of squares of x - y + eps. The third operand, the negatives, reaches the term
through a `functools.partial`, which makes it an operand of the launch."""

from functools import partial

from kbench import setup

import krn
from krn import T, kernel, math
from krn.lib.losses import mean_of


@kernel
def triplet_term(anchor, positive, negative):
    to_positive = anchor - positive + 0.000001
    to_negative = anchor - negative[:, :].to(T.f32) + 0.000001
    positive_distance = math.sqrt((to_positive * to_positive).sum(axis=1, keepdims=True))
    negative_distance = math.sqrt((to_negative * to_negative).sum(axis=1, keepdims=True))
    return math.max(positive_distance - negative_distance + 1.0, 0.0)


@setup
def check(data, bench, device):
    anchor, positive, negative = (krn.tensor(v, device=device) for v in data.inputs)
    total = krn.empty(1, dtype=T.f32, device=device)
    term = partial(triplet_term, negative=negative)
    bench(mean_of[device])(anchor, positive, total, 1.0 / anchor.shape[0], term=term)
    data.check(total.numpy())
