"""The family kernel of the elementwise maps: `y = fn(x)` for every element, `fn` computed in `acc`.

`fn` is a function of one value: a `krn.math` function (`math.erf`), a kernel of the caller's, or a
`functools.partial` of either that binds its other arguments. The element widens to `acc` (f32 for the floats of 32 bits
or fewer), `fn` runs there, and the result rounds once to the element type, as the other languages compute the narrow
types. The vectors are the flat storage of the operands (`x.reshape(-1)` on the host), so one kernel serves every rank,
and the plan picks the lanes for the size class of the length.
"""

from .. import Vector, items, kernel
from .. import types as T


@kernel
def each[E: T.Scalar, A: T.fp](x: Vector[E], y: Vector[E], fn, acc: type[A]) -> None:
    """`y[i] = fn(x[i])` for every element, `fn` computed in `acc` and rounded once to the element type.

    fn: a function of one value of type `acc`.
    """
    for i in items(x.shape[0]):
        element = x[i]
        y[i] = fn(element.to(acc)).to(element.dtype)
