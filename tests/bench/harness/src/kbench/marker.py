"""The `@setup` marker of a version file: the test its function is, and the size classes it runs at."""

from collections.abc import Callable
from typing import overload

from ._values import value


@value
class Setup:
    """A version file's test: the function the plugin runs, and the size classes it runs at.

    sizes: empty for the example's default, else the size classes named here.
    """

    function: Callable[..., None]
    sizes: tuple[str, ...] = ()


@overload
def setup(function: Callable[..., None], /) -> Setup: ...


@overload
def setup(*, sizes: tuple[str, ...] = ()) -> Callable[[Callable[..., None]], Setup]: ...


def setup(
    function: Callable[..., None] | None = None, *, sizes: tuple[str, ...] = ()
) -> Setup | Callable[[Callable[..., None]], Setup]:
    """Mark a function as the test of its version file. `@setup(sizes=("small", "kb"))` narrows the size classes."""
    if function is None:
        return lambda fn: Setup(function=fn, sizes=sizes)
    return Setup(function=function, sizes=sizes)
