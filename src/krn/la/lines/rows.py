from ... import Kernel, Matrix, Tensor, Tile, items, kernel, math
from ... import types as T


@kernel
def total[A: T.fp](x: Tile[A], axis=-1, keepdims=False) -> Tile[A] | A:
    """The sum of a float tile over `axis`, accumulated in f32 for floats of 32 bits or fewer."""
    return x.sum(axis=axis, keepdims=keepdims)


@kernel
def quotient[A: T.fp](moved: Tile[A], mapped: Tile[A], reduced: Tile[A] | A) -> Tile[A]:
    """The mapped value over the reduction: a softmax is exp(x - max) over its sum."""
    return mapped / reduced


@kernel
def minus_log[A: T.fp](moved: Tile[A], mapped: Tile[A], reduced: Tile[A] | A) -> Tile[A]:
    """The moved value less the log of the reduction: the stable log softmax, which never takes the log of an
    underflowed exponential."""
    return moved - math.log(reduced)


@kernel
def power[A: T.fp](moved: Tile[A], p: int | float) -> Tile[A]:
    """The magnitude of the moved value to the power `p`: the part a p-norm reduces."""
    if p == 1:
        mapped = math.abs(moved)
    elif p == 2:
        mapped = moved * moved
    else:
        mapped = math.pow(math.abs(moved), p)
    return mapped


@kernel
def over_root[A: T.fp](moved: Tile[A], mapped: Tile[A], reduced: Tile[A] | A, p: int | float, eps=0.0) -> Tile[A]:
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
def _normalized[A: T.fp](
    line: Tile[A],
    center: Kernel[..., Tile[A] | A],
    by: Kernel[..., Tile[A]],
    reduce: Kernel[..., Tile[A] | A],
    then: Kernel[..., Tile[A]],
) -> Tile[A]:
    """One line moved, mapped, reduced and written: the algebra both ranks of `normalize_rows` share."""
    moved = line - center(line)
    mapped = by(moved)
    return then(moved, mapped, reduce(mapped))


@kernel
def normalize_rows[E: T.fp, A: T.fp](
    x: Matrix[E],
    y: Matrix[E],
    acc: type[A],
    *,
    center: Kernel[..., Tile[A] | A],
    by: Kernel[..., Tile[A]],
    reduce: Kernel[..., Tile[A] | A],
    then: Kernel[..., Tile[A]],
) -> None:
    """Each row of `x` in `y`, moved by `center`, mapped by `by`, reduced by `reduce` and written by `then`."""
    for r in items(x.shape[0]):
        y[r, :] = _normalized(x[r, :].to(acc), center, by, reduce, then)


@normalize_rows.on
def _[E: T.fp, A: T.fp](
    x: Tensor[E, T.L[3]],
    y: Tensor[E, T.L[3]],
    acc: type[A],
    *,
    center: Kernel[..., Tile[A] | A],
    by: Kernel[..., Tile[A]],
    reduce: Kernel[..., Tile[A] | A],
    then: Kernel[..., Tile[A]],
) -> None:
    """A rank-3 tensor is (outer, n, inner), and each line runs along the middle axis: the features of a position."""
    for o, i in items(x.shape[0], x.shape[2]):
        y[o, :, i] = _normalized(x[o, :, i].to(acc), center, by, reduce, then)
