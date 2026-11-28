from .. import Matrix, Vector, kernel
from .. import types as T


@kernel
def mean_of[E: T.fp](first: Matrix[E], second: Matrix[E], total: Vector[T.f32], scale: T.f32, term) -> None:
    """The sum of `term` over the two inputs, times `scale`, in the one-element `total`."""
    total[0] = term(first[:, :].to(T.f32), second[:, :].to(T.f32)).sum(axis=1).sum() * scale
