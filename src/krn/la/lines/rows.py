"""The family kernel of the lines: one skeleton for every normalization along a row, the parts that differ passed in.

A line is a row of a matrix, as in `krn.la.lines`, or, for a rank-3 tensor, a column along its middle axis (a node of
the same kernel, chosen by the rank of the argument). Each line of `x` is moved by a center, mapped by `by`, reduced by
`reduce` and written by `then`:

    moved = row - center(row)         # a reduction of the row, or `origin` for none
    mapped = by(moved)                # what each value adds to the reduction: exp, abs, square, a power
    y[r, :] = then(moved, mapped, reduce(mapped))

`then` takes the moved row, the mapped row and the reduction, since a stable log softmax needs `moved - log(total)`
where a softmax needs `mapped / total`, and neither should recompute the other's input. Each member of the family is
this kernel with its four parts:

| member         | center    | by                | reduce   | then                |
| softmax        | amax      | exp               | total    | quotient            |
| log softmax    | amax      | exp               | total    | minus_log           |
| layer norm     | mean      | square            | mean     | over_root (p=2)     |
| RMS norm       | origin    | square            | mean     | over_root (p=2)     |
| L1, L2, Lp     | origin    | power (p)         | total    | over_root (p)       |
| L-infinity     | origin    | abs               | amax     | over_root (p=1)     |

The kernel names no size, dtype or target. The planner reads the length of a row and picks a thread, a simdgroup or
warp, a block or several blocks for it, the dtype is `E` and the accumulator `A`, and a target's instruction sits
under `exp`, `rsqrt` and the reductions. A part that needs another body for one target or dtype states it with
`part.on`, the same decorator every kernel has.
"""

from ... import Matrix, Tensor, items, kernel, math
from ... import types as T


@kernel
def total(x, axis=-1, keepdims=False):
    """The sum of a float tile over `axis`, accumulated in f32 for floats of 32 bits or fewer."""
    return x.sum(axis=axis, keepdims=keepdims)


@kernel
def quotient(moved, mapped, reduced):
    """The mapped value over the reduction: a softmax is exp(x - max) over its sum."""
    return mapped / reduced


@kernel
def minus_log(moved, mapped, reduced):
    """The moved value less the log of the reduction: the stable log softmax, which never takes the log of an
    underflowed exponential."""
    return moved - math.log(reduced)


@kernel
def power(moved, p):
    """The magnitude of the moved value to the power `p`: the part a p-norm reduces."""
    if p == 1:
        mapped = math.abs(moved)
    elif p == 2:
        mapped = moved * moved
    else:
        mapped = math.pow(math.abs(moved), p)
    return mapped


@kernel
def over_root(moved, mapped, reduced, p, eps=0.0):
    """The moved value over the p-th root of the reduction, `eps` added under the root: x / ||x||_p, or a layer
    norm's x * rsqrt(mean + eps) when the reduction is a mean of squares."""
    if p == 1:
        scaled = moved / (reduced + eps)
    elif p == 2:
        scaled = moved * math.rsqrt(reduced + eps)
    else:
        scaled = moved / math.pow(reduced + eps, 1.0 / p)
    return scaled


@kernel
def _normalized(line, center, by, reduce, then):
    """One line moved, mapped, reduced and written: the algebra both ranks of `normalize_rows` share."""
    moved = line - center(line)
    mapped = by(moved)
    return then(moved, mapped, reduce(mapped))


@kernel
def normalize_rows[E: T.fp, A: T.fp](x: Matrix[E], y: Matrix[E], acc: type[A], *, center, by, reduce, then) -> None:
    """Each row of `x` in `y`, moved by `center`, mapped by `by`, reduced by `reduce` and written by `then`.

    The four parts are keyword-only: a launch names them, or a kernel passes its own on.

    center: a reduction of a row, `f(row)`, such as `math.mean`, `math.amax` or `la.lines.origin`.
    by: a function of the moved row, `f(moved)`, such as `math.exp` or `partial(power, p=3)`.
    reduce: a reduction of the mapped row, `f(mapped)`, such as `total`, `math.mean` or `math.amax`.
    then: the value written, `f(moved, mapped, reduced)`, such as `quotient` or `partial(over_root, p=2)`.
    acc: the type the row is held and reduced in.
    """
    for r in items(x.shape[0]):
        y[r, :] = _normalized(x[r, :].to(acc), center, by, reduce, then).to(y.dtype)


@normalize_rows.on
def _[E: T.fp, A: T.fp](x: Tensor[E, T.L[3]], y: Tensor[E, T.L[3]], acc: type[A], *, center, by, reduce, then) -> None:
    """A rank-3 tensor is (outer, n, inner), and each line runs along the middle axis: the features of a position."""
    for o, i in items(x.shape[0], x.shape[2]):
        y[o, :, i] = _normalized(x[o, :, i].to(acc), center, by, reduce, then).to(y.dtype)
