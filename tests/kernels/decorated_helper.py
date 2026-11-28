import functools
from collections.abc import Callable


def negated[**P](fn: Callable[P, float]) -> Callable[P, float]:
    @functools.wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> float:
        return -fn(*args, **kwargs)

    return wrapper


@negated
def doubled(x: float) -> float:
    return x * 2.0
