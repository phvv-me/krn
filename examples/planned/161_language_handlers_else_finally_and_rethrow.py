"""Exception regions in kernels: handlers, else, finally and rethrow, each path asserted lane by lane

A kernel `try` is lane-local. A handler that names its class recovers the lane, a tuple names several classes, and a
subclass matches a base class. An error no handler matches is delivered at sync bare, with the writes of the other
lanes kept. `else` runs only when the body completed, and an error raised in `else` skips the handlers of its own `try`.
`finally` runs once on every path: the normal one, a caught one, a rethrown one, one raised in a handler and one raised
in `else`. A raise in a handler or in `finally` chains its context or cause, `from e` names the cause, `from None`
hides the context, and a bare `raise` in `finally` re-raises a pending error or fails with `No active exception to
reraise` when none is pending. Each uncaught case launches one failing lane, so the error arrives as one exception. The
two kernels that raise in a handler without `from` are held as text (`krn.debug.from_text`), since a linter asks for
`from` there.

Milestone: 1
Topics: try and except, tuple handlers, subclass match, unmatched errors, else, finally, rethrow, chained causes
Needs: 160_language_recover_lanes_with_device_exceptions
"""

import logging
from functools import partial
from pathlib import Path

import numpy as np

import krn
from krn import Items, debug, grid, host, kernel
from krn import types as T

log = logging.getLogger("161_language_handlers_else_finally_and_rethrow")
LANES = 4


@kernel
def all_parts(x: T.vf32, y: T.vf32, count: T.vi32) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        try:
            if x[i] == 0.0:
                raise ValueError("zero")
            y[i] = 1.0
        except ValueError:
            y[i] = -1.0
        else:
            y[i] = 2.0
        finally:
            count[i] = count[i] + 1


@kernel
def tuple_handler(x: T.vf32, y: T.vf32) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        try:
            if x[i] == 0.0:
                raise TypeError("zero")
            y[i] = 1.0
        except ValueError, TypeError:
            y[i] = -1.0


@kernel
def subclass_match(x: T.vf32, y: T.vf32) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        try:
            if x[i] == 0.0:
                raise ZeroDivisionError("zero")
            y[i] = 1.0
        except ArithmeticError:
            y[i] = -1.0


@kernel
def unmatched(x: T.vf32, y: T.vf32) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        try:
            if x[i] == 0.0:
                raise ValueError("unmatched zero")
            y[i] = 1.0
        except TypeError:
            y[i] = -1.0


@kernel
def nested(x: T.vf32, y: T.vf32) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        try:
            try:
                if x[i] == 0.0:
                    raise ValueError("inner")
                y[i] = 1.0
            except TypeError:
                y[i] = -2.0
        except ValueError:
            y[i] = -1.0


@kernel
def else_raises(x: T.vf32, y: T.vf32) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        try:
            if x[i] == 0.0:
                raise ValueError("zero")
        except ValueError:
            y[i] = -1.0
        else:
            if x[i] > 5.0:
                raise ValueError("in else")
            y[i] = 2.0


@kernel
def bare_rethrow(x: T.vf32, y: T.vf32) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        try:
            if x[i] == 0.0:
                raise ValueError("rethrown zero")
            y[i] = 1.0
        except ValueError:
            raise


IMPLICIT = debug.from_text(
    """
    from krn import grid, kernel
    from krn import types as T


    @kernel
    def wrap_context(x: T.vf32, y: T.vf32) -> None:
        i = grid.thread_rank()
        if i < x.shape[0]:
            try:
                if x[i] == 0.0:
                    raise ValueError("zero")
                y[i] = 1.0
            except ValueError:
                raise RuntimeError("wrapped")


    @kernel
    def finally_after_handler_raise(x: T.vf32, y: T.vf32, count: T.vi32) -> None:
        i = grid.thread_rank()
        if i < x.shape[0]:
            try:
                if x[i] == 0.0:
                    raise ValueError("zero")
                y[i] = 1.0
            except ValueError:
                raise RuntimeError("in handler")
            finally:
                count[i] = count[i] + 1
    """,
    "implicit_context",
)


@kernel
def wrap_from(x: T.vf32, y: T.vf32) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        try:
            if x[i] == 0.0:
                raise ValueError("zero")
            y[i] = 1.0
        except ValueError as e:
            raise RuntimeError("wrapped") from e


@kernel
def wrap_none(x: T.vf32, y: T.vf32) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        try:
            if x[i] == 0.0:
                raise ValueError("zero")
            y[i] = 1.0
        except ValueError:
            raise RuntimeError("wrapped") from None


@kernel
def finally_raises(x: T.vf32, y: T.vf32, count: T.vi32) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        try:
            if x[i] == 0.0:
                raise ValueError("body")
            y[i] = 1.0
        finally:
            count[i] = count[i] + 1
            if x[i] == 0.0:
                raise KeyError("finally")


@kernel
def finally_reraises(x: T.vf32, y: T.vf32, count: T.vi32) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        try:
            if x[i] == 0.0:
                raise ValueError("body")
            y[i] = 1.0
        finally:
            count[i] = count[i] + 1
            if x[i] == 0.0:
                raise


@kernel
def finally_without_pending(x: T.vf32, y: T.vf32, count: T.vi32) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        try:
            y[i] = 1.0
        finally:
            count[i] = count[i] + 1
            if x[i] == 0.0:
                raise


def expect(device: host.Device, error_class: type[BaseException], launch: partial) -> BaseException:
    """Runs one launch that must deliver `error_class` at sync, and returns that exception."""
    try:
        launch()
        device.sync()
    except error_class as error:
        return error
    raise AssertionError(f"no {error_class.__name__} was delivered")


def main() -> None:
    for device in krn.devices():
        with device:
            level = f"[device {device.target.arch}]"
            x = krn.tensor(np.array([2, 0, 4, 8], np.float32), device=device)

            y, count = krn.zeros(LANES, dtype=T.f32, device=device), krn.zeros(LANES, dtype=T.i32, device=device)
            all_parts(x, y, count, launch=Items(LANES))
            device.sync()
            np.testing.assert_array_equal(y.numpy(), np.array([2, -1, 2, 2], np.float32))
            np.testing.assert_array_equal(count.numpy(), np.ones(LANES, np.int32))
            log.info("%s try, except, else and finally: %s, finally once per lane", level, y.numpy().tolist())

            for name, kernel_fn in [
                ("tuple handler", tuple_handler),
                ("subclass match", subclass_match),
                ("nested", nested),
            ]:
                y = krn.zeros(LANES, dtype=T.f32, device=device)
                kernel_fn(x, y, launch=Items(LANES))
                device.sync()
                np.testing.assert_array_equal(y.numpy(), np.array([1, -1, 1, 1], np.float32))
                log.info("%s %s recovered lane 1: %s", level, name, y.numpy().tolist())

            y = krn.zeros(LANES, dtype=T.f32, device=device)
            error = expect(device, ValueError, partial(unmatched, x, y, launch=Items(LANES)))
            assert str(error) == "unmatched zero", str(error)
            np.testing.assert_array_equal(y.numpy(), np.array([1, 0, 1, 1], np.float32))
            log.info(
                "%s unmatched error delivered bare; the other lanes kept their writes: %s", level, y.numpy().tolist()
            )

            y = krn.zeros(LANES, dtype=T.f32, device=device)
            error = expect(device, ValueError, partial(else_raises, x, y, launch=Items(LANES)))
            assert str(error) == "in else", str(error)
            np.testing.assert_array_equal(y.numpy(), np.array([2, -1, 2, 0], np.float32))
            log.info("%s an error in else skipped its own handler: lane 3 wrote nothing", level)

            y = krn.zeros(LANES, dtype=T.f32, device=device)
            error = expect(device, ValueError, partial(bare_rethrow, x, y, launch=Items(LANES)))
            assert str(error) == "rethrown zero", str(error)
            line = next(
                n for n, text in enumerate(Path(__file__).read_text().splitlines(), 1) if "rethrown zero" in text
            )
            assert any(f"{Path(__file__).name}:{line}:" in note for note in error.__notes__), error.__notes__
            log.info("%s bare rethrow kept the original raise at line %d", level, line)

            y = krn.zeros(LANES, dtype=T.f32, device=device)
            error = expect(device, RuntimeError, partial(IMPLICIT.wrap_context, x, y, launch=Items(LANES)))
            assert str(error) == "wrapped" and isinstance(error.__context__, ValueError), error.__context__
            y = krn.zeros(LANES, dtype=T.f32, device=device)
            error = expect(device, RuntimeError, partial(wrap_from, x, y, launch=Items(LANES)))
            assert str(error) == "wrapped" and str(error.__cause__) == "zero", error.__cause__
            y = krn.zeros(LANES, dtype=T.f32, device=device)
            error = expect(device, RuntimeError, partial(wrap_none, x, y, launch=Items(LANES)))
            assert error.__cause__ is None and error.__suppress_context__, error
            log.info("%s raise in a handler: context, from e and from None all as Python sets them", level)

            for name, kernel_fn, error_class, text in [
                ("raise in handler", IMPLICIT.finally_after_handler_raise, RuntimeError, "in handler"),
                ("raise in finally", finally_raises, KeyError, "finally"),
                ("bare raise in finally", finally_reraises, ValueError, "body"),
                (
                    "bare raise, nothing pending",
                    finally_without_pending,
                    RuntimeError,
                    "No active exception to reraise",
                ),
            ]:
                y, count = krn.zeros(LANES, dtype=T.f32, device=device), krn.zeros(LANES, dtype=T.i32, device=device)
                error = expect(device, error_class, partial(kernel_fn, x, y, count, launch=Items(LANES)))
                assert text in str(error) or text in error.args, error
                np.testing.assert_array_equal(count.numpy(), np.ones(LANES, np.int32))
                log.info("%s %s: %s, finally ran once on every lane", level, name, error)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
