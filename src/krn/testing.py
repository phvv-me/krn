"""Checks for the examples and the scripts that run kernels: a result close to its reference at the precision of its
element type, a refusal that must be raised, and the devices a script runs on.

`assert_close` takes krn tensors, NumPy arrays or Python numbers. Its tolerance is `4 * eps * sqrt(accumulation) *
max|expected|`, with eps the machine epsilon of the element type and `accumulation` the length of the sums that made the
values (1 for elementwise results): the leading constant of the example contract's threshold `4 * eps * sqrt(K) *
max|a| * max|b|`. With `ulp` it allows that many spacings of the element type at each expected value instead. Integers
and booleans must match exactly.
"""

import logging
import math
import re
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from functools import wraps

import numpy as np

import krn
from krn.runtime.api import Device
from krn.runtime.arguments import numpy_dtype
from krn.types.numbers.scalar import Scalar

__all__ = ["assert_close", "each_device", "label", "on_each_device", "refuses"]

_FACTOR = 4  # the leading constant of the C4 threshold `4 * eps * sqrt(K) * max|a| * max|b|`


def assert_close(
    actual: krn.Tensor | np.ndarray | np.generic | float,
    expected: krn.Tensor | np.ndarray | np.generic | float,
    *,
    dtype: type[Scalar] | None = None,
    accumulation: int = 1,
    ulp: float | None = None,
) -> None:
    """Fail with AssertionError unless `actual` matches `expected` at the precision of `dtype`.

    dtype: the element type the tolerance is taken in; `expected` is rounded to it. Default: the dtype of `actual`.
    accumulation: the length K of the sums that produced the values; the tolerance grows with sqrt(K).
    ulp: the bound in spacings of `dtype` at each expected value, in place of the epsilon formula.
    """
    got, want = _host(actual), _host(expected)
    if got.shape != want.shape:
        raise AssertionError(f"assert_close: shape {got.shape} is not the expected shape {want.shape}")
    element = numpy_dtype(dtype) if dtype is not None else got.dtype
    if not np.issubdtype(element, np.floating):
        _first_mismatch(got == want, got, want, None, f"exact equality for {element}")
        return
    with np.errstate(all="ignore"):
        rounded = want.astype(element)
        got64, want64 = got.astype(element).astype(np.float64), rounded.astype(np.float64)
        finite = np.isfinite(want64)
        error = np.abs(got64 - want64)
        special = (got64 == want64) | (np.isnan(got64) & np.isnan(want64))
        if ulp is None:
            eps = np.finfo(element).eps
            scale = float(np.max(np.abs(want64), initial=0.0, where=finite))
            bound = _FACTOR * eps * math.sqrt(accumulation) * scale
            formula = f"{_FACTOR} * eps {eps:.3g} * sqrt(accumulation {accumulation}) * max|expected| {scale:.3g}"
            measured, tolerance = error, f"{bound:.3g} = {formula}"
        else:
            measured, bound, tolerance = error / np.spacing(rounded), ulp, f"{ulp:g} ulp of {element}"
        ok = np.where(finite, measured <= bound, special)
    _first_mismatch(ok, got, want, measured, tolerance)


def _host(value: krn.Tensor | np.ndarray | np.generic | float) -> np.ndarray:
    """The host copy of `value`: a tensor's `numpy()`, which waits for the work that produced it."""
    return value.numpy() if isinstance(value, krn.Tensor) else np.asarray(value)


def _first_mismatch(
    ok: np.ndarray, got: np.ndarray, want: np.ndarray, measured: np.ndarray | None, tolerance: str
) -> None:
    """Raise AssertionError at the first element where `ok` is False, naming its index, both values, the measured
    difference and the tolerance."""
    if ok.all():
        return
    index = tuple(int(i) for i in np.unravel_index(np.argmin(ok), ok.shape))
    shown = "" if measured is None else f", |difference| {measured[index]:.3g}"
    raise AssertionError(
        f"assert_close: first mismatch at index {index}: actual {got[index].item()!r}, expected "
        f"{want[index].item()!r}{shown}; the tolerance is {tolerance}"
    )


@contextmanager
def refuses(error_type: type[BaseException], match: str | None = None) -> Generator[None]:
    """Expect `error_type` from the block. Fail with AssertionError when nothing is raised, or when the message does not
    contain a match of the regex `match`; any other error propagates."""
    try:
        yield
    except error_type as error:
        if match is not None and re.search(match, str(error)) is None:
            message = f"{error_type.__name__} says {str(error)!r}, which does not match {match!r}"
            raise AssertionError(message) from error
        return
    raise AssertionError(f"expected {error_type.__name__}, but nothing was raised")


def label(device: Device) -> str:
    """The tag a report line starts with for `device`, such as `[device apple_m4]`."""
    return device.label


def each_device() -> Iterator[Device]:
    """Each device krn can launch on here, in alias order: `krn.devices()`."""
    yield from krn.devices()


def on_each_device(main: Callable[[Device], None]) -> Callable[[], None]:
    """Run `main(device)` for each device of `krn.devices()`, in order, with logging configured for the report lines."""

    @wraps(main)
    def run() -> None:
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        for device in each_device():
            main(device)

    return run
