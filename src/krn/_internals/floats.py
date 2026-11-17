"""Exact float folding for compile-time `Const[float]` values: a number folds only when a float holds it exactly."""


def float_if_exact(value: int | float) -> float | None:
    """The float that `value` folds to, or None when an int is not exact as one or overflows a float."""
    try:
        folded = float(value)
    except OverflowError:
        return None
    return None if isinstance(value, int) and folded != value else folded
