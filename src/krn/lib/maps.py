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
