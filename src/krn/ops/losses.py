from .. import Kernel, Matrix, Tile, Vector, items, kernel
from .. import types as T


@kernel
def mean_of[E: T.fp](
    first: Matrix[E], second: Matrix[E], total: Vector[T.f32], scale: T.f32, term: Kernel[..., Tile[T.f32]]
) -> None:
    """The sum of `term` over the two inputs, times `scale`, in the one-element `total`."""
    total[0] = term(first[:, :].to(T.f32), second[:, :].to(T.f32)).sum(axis=1).sum() * scale


@kernel
def _loss_rows(
    first: Matrix[T.Scalar], second: Matrix[T.Scalar], parts: Vector[T.f32], term: Kernel[..., T.f32]
) -> None:
    for row in items(parts):
        parts[row] = term(first, second, row)


def mean_rows(first, second, parts: Vector[T.f32], *, term):
    """Average one scalar loss per row using the supplied f32 workspace."""
    _loss_rows(first, second, parts, term=term)
    return parts.mean().reshape(1)
