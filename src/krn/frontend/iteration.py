from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING, overload
from typing import Literal as L

from ..types.numbers.integer import Integer, i64
from ..types.numbers.scalar import Scalar
from .declarations import intercepted_by_capture

if TYPE_CHECKING:
    from .tensor import Tensor


@overload
def items(count: Integer | int, /) -> Iterator[i64]: ...


@overload
def items(count: Integer | int, other: Integer | int, /, *counts: Integer | int) -> Iterator[tuple[i64, ...]]: ...


@overload
def items[E: Scalar](tensor: Tensor[E, L[1]], /) -> Iterator[i64]: ...


@overload
def items[E: Scalar](tensor: Tensor[E], /) -> Iterator[tuple[i64, ...]]: ...


def items(*counts: Integer | int | Tensor) -> Iterator[i64] | Iterator[tuple[i64, ...]]:
    """The items this thread owns out of `count`: thread `t` of `T` gets `t`, `t + T`, `t + 2T` and so on.

    Across all threads each index below `count` is owned once, so a store indexed by the item writes each element
    once. The index is an `i64`, so convert it to a narrower type to call a function that takes one. The loop variable
    is read-only in its body; bind a new name to change its value. With several counts, `for b, c in items(n, m)` owns
    each pair of a row-major `n` by `m` grid once: `b` is the row and `c` the column, each an `i64`, and the
    pairs run as one flat `n * m` loop.
    """
    intercepted_by_capture("items")


def sum[S: Scalar](terms: Iterable[S], /) -> S:
    """The terms added in order, in the type of the terms."""
    intercepted_by_capture("sum")
