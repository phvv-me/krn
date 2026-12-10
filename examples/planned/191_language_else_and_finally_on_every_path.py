"""`else` and `finally` on the paths the other examples leave out: a rethrow, an error raised in `else`, a raise in
`finally`

An `else` runs only when the body completed, and an error raised in `else` skips the handlers of its own `try`, so it
reaches the host even though a matching handler is written. `finally` runs exactly once on every path, and here it runs
after a bare rethrow and after an `else` that raised, with the writes of the lanes that did not fail kept. A plain
`raise` in `finally` while an error is pending keeps that error as its context, which the host reads as `__context__`.
Each launch fails one lane, so the error reaches the host bare with its notes.

Milestone: 1
Topics: else with an error in the body, else raising past its own handlers, finally after a rethrow, finally context
Needs: 161_language_handlers_else_finally_and_rethrow
"""

import logging
from functools import partial

import numpy as np

import krn
from krn import host, items, kernel
from krn import types as T

log = logging.getLogger("191_language_else_and_finally_on_every_path")


@kernel
def rethrow_then_finally(x: T.vf32, y: T.vf32, count: T.vi32) -> None:
    for i in items(x):
        try:
            if x[i] == 0.0:
                raise ValueError("rethrown zero")
            y[i] = 1.0
        except ValueError:
            raise
        finally:
            count[i] = count[i] + 1


@kernel
def else_raises_past_handler(x: T.vf32, y: T.vf32, count: T.vi32) -> None:
    for i in items(x):
        try:
            if x[i] == 0.0:
                raise ValueError("zero")
            y[i] = 1.0
        except ValueError:
            y[i] = -1.0
        else:
            if x[i] == 2.0:
                raise KeyError("in else")
        finally:
            count[i] = count[i] + 1


@kernel
def finally_raise_keeps_context(x: T.vf32, y: T.vf32, count: T.vi32) -> None:
    for i in items(x):
        try:
            if x[i] == 0.0:
                raise ValueError("body")
            y[i] = 1.0
        finally:
            count[i] = count[i] + 1
            if x[i] == 0.0:
                raise KeyError("finally")


def delivered(device: host.Device, error_class: type[BaseException], launch: partial) -> BaseException:
    """Runs one launch that must deliver `error_class` at sync, and returns that exception."""
    try:
        launch()
        device.sync()
    except error_class as error:
        return error
    raise AssertionError(f"no {error_class.__name__} was delivered")


def main() -> None:
    for device in krn.devices():
        check(device)


def check(device: krn.host.Device) -> None:
    with device:
        level = f"[device {device.target.arch}]"

        x = krn.tensor(np.array([1, 0, 2], np.float32), device=device)  # lane 1 rethrows
        y, count = krn.zeros(3, dtype=T.f32, device=device), krn.zeros(3, dtype=T.i32, device=device)
        error = delivered(device, ValueError, partial(rethrow_then_finally, x, y, count))
        assert str(error) == "rethrown zero", str(error)
        np.testing.assert_array_equal(y.numpy(), np.array([1, 0, 1], np.float32))
        np.testing.assert_array_equal(count.numpy(), np.array([1, 1, 1], np.int32))
        log.info(
            "%s rethrown error reaches the host; finally ran once on every lane: %s", level, count.numpy().tolist()
        )

        x = krn.tensor(np.array([1, 2, 0], np.float32), device=device)  # lane 1 raises in else, lane 2 is caught
        y, count = krn.zeros(3, dtype=T.f32, device=device), krn.zeros(3, dtype=T.i32, device=device)
        error = delivered(device, KeyError, partial(else_raises_past_handler, x, y, count))
        assert str(error) == "'in else'", str(error)
        np.testing.assert_array_equal(y.numpy(), np.array([1, 1, -1], np.float32))
        np.testing.assert_array_equal(count.numpy(), np.array([1, 1, 1], np.int32))
        log.info("%s an error in else skips its own handler; y %s, finally once per lane", level, y.numpy().tolist())

        x = krn.tensor(np.array([1, 0], np.float32), device=device)  # lane 1 raises ValueError, finally raises KeyError
        y, count = krn.zeros(2, dtype=T.f32, device=device), krn.zeros(2, dtype=T.i32, device=device)
        error = delivered(device, KeyError, partial(finally_raise_keeps_context, x, y, count))
        assert str(error) == "'finally'", str(error)
        assert isinstance(error.__context__, ValueError) and str(error.__context__) == "body", repr(error.__context__)
        np.testing.assert_array_equal(count.numpy(), np.array([1, 1], np.int32))
        log.info("%s a raise in finally keeps the pending error as its context: %r", level, error.__context__)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
