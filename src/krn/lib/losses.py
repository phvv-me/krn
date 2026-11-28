"""The family kernel of the losses: a scaled sum of one term over every record.

`mean_of` is `total[0] = scale * sum(term(first, second))`. The term is a tile function of the two inputs that the
caller writes, so mean squared error, Huber, hinge and KL divergence are a term of the elements, and cross entropy and
the triplet margin a term of the rows (a column of one value a row, reduced along axis 1 inside the term, with
`keepdims=True` so that it stays a matrix). `scale` is
the inverse of the count the mean divides by: the elements for the elementwise losses, the rows for the row losses and
the batch for KL's `batchmean`.

The kernel names no size, dtype or target: the whole-tensor sum is a declared reduction, so the plan reads its extent
and picks a thread, a group, a block or several blocks with a combine, and the inputs are widened to f32, the type a sum
of floats of 32 bits or fewer accumulates in. A term that reads a third tensor takes it from a `functools.partial`,
which makes it an operand of the launch.
"""

from .. import Matrix, Vector, kernel
from .. import types as T


@kernel
def mean_of[E: T.fp](first: Matrix[E], second: Matrix[E], total: Vector[T.f32], scale: T.f32, term) -> None:
    """The sum of `term` over the two inputs, times `scale`, in the one-element `total`.

    term: `f(first, second)` over f32 tiles of the whole inputs, giving a matrix tile of every record's value, the
        elements themselves or a column of one value a row. The sum runs along each row, then over the rows.
    """
    total[0] = term(first[:, :].to(T.f32), second[:, :].to(T.f32)).sum(axis=1).sum() * scale
