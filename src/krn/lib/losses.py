from .. import Matrix, Vector, kernel
from .. import types as T


@kernel
def mean_of[E: T.fp](first: Matrix[E], second: Matrix[E], total: Vector[T.f32], scale: T.f32, term) -> None:
    """The sum of `term` over the two inputs, times `scale`, in the one-element `total`.

    term: `f(first, second)` over f32 tiles of the whole inputs, giving a matrix tile of every record's value, the
        elements themselves or a column of one value a row. The sum runs along each row, then over the rows.
    """
    total[0] = term(first[:, :].to(T.f32), second[:, :].to(T.f32)).sum(axis=1).sum() * scale
