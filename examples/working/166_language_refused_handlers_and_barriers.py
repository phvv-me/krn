"""Exception forms a kernel refuses at capture, each by its message, and what a barrier admits before it

A kernel names the exception classes it handles. An `except*` group, a handler's exception used as a value, a `try`
nested five deep, a bare `raise` outside a handler and a `KeyboardInterrupt` raise are refused before anything runs. A
barrier inside a `try` region is refused, and so is a raise that can end some lanes of a block before a barrier the
others reach, because the waiting lanes would hang. A raise that depends only on block-uniform values, such as a
parameter, is admitted before the same barrier. Each refusal names both source lines it concerns, and the example
checks those lines. A checked operation that fails in one lane is no raise of the kernel's: that lane records its error
and still reaches the barrier, its later writes are dropped, and the other lanes finish with their values.

Milestone: 1
Topics: refused except forms, exception groups, nested try depth, barrier and raise refusals, uniform exits
Needs: 160_language_recover_lanes_with_device_exceptions
"""

import logging
from pathlib import Path

import numpy as np

import krn
from krn import Items, block, grid, kernel, testing
from krn import types as T
from krn.errors import CaptureError

log = logging.getLogger("166_language_refused_handlers_and_barriers")
LANES = 4


@kernel
def except_star(x: T.vf32, y: T.vf32) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        try:
            y[i] = 1.0 / x[i]
        except* ValueError:
            y[i] = -1.0


@kernel
def handler_value(x: T.vf32, y: T.vf32) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        try:
            if x[i] == 0.0:
                raise ValueError("zero")
        except ValueError as e:
            y[i] = 1.0 if e else 0.0


@kernel
def nested_five(x: T.vf32, y: T.vf32) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        try:
            try:
                try:
                    try:
                        try:
                            y[i] = 1.0
                        except ValueError:
                            y[i] = 2.0
                    except ValueError:
                        y[i] = 2.0
                except ValueError:
                    y[i] = 2.0
            except ValueError:
                y[i] = 2.0
        except ValueError:
            y[i] = 2.0


@kernel
def bare_raise_outside(x: T.vf32, y: T.vf32) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        raise


@kernel
def keyboard(x: T.vf32, y: T.vf32) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        if x[i] == 0.0:
            raise KeyboardInterrupt()
        y[i] = 1.0


@kernel
def barrier_in_try(x: T.vf32, y: T.vf32) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        try:
            block.sync()
            y[i] = 1.0
        except ValueError:
            y[i] = -1.0


@kernel
def raise_before_barrier(x: T.vf32, y: T.vf32) -> None:
    i = grid.thread_rank()
    if i < x.shape[0] and x[i] < 0.0:
        raise ValueError("uneven lane")
    block.sync()
    y[i] = 1.0


@kernel
def uniform_raise_before_barrier(x: T.vf32, y: T.vf32, n: T.u32) -> None:
    if n == 0:
        raise ValueError("no work")
    block.sync()
    i = grid.thread_rank()
    if i < x.shape[0]:
        y[i] = 1.0


@kernel
def divide_then_sync(x: T.vi32, d: T.vi32, out: T.vi32) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        out[i] = x[i] // d[i]
    block.sync()
    if i < x.shape[0]:
        out[i] = out[i] + 1


def main() -> None:
    for device in krn.devices():
        with device:
            level = f"[device {device.target.arch}]"
            x = krn.tensor(np.array([2, 0, 4, 8], np.float32))
            y = krn.zeros(LANES, dtype=T.f32)
            refusals = [
                (except_star, "group handling inside a kernel is a separate capability: `except*` is not admitted"),
                (
                    handler_value,
                    "the exception `e` of a handler is not a value: only `raise` and `raise ... from e` take it",
                ),
                (nested_five, "try statements nest at most 4 deep; this one is depth 5"),
                (bare_raise_outside, "no active exception to re-raise"),
                (keyboard, "KeyboardInterrupt is refused as host control flow"),
                (barrier_in_try, "a barrier inside a try region is not admitted: move the barrier outside the try"),
            ]
            for kernel_fn, fragment in refusals:
                with testing.refuses(CaptureError, fragment):
                    kernel_fn(x, y, launch=Items(LANES))
            log.info("%s %d refused forms, each named by its message", level, len(refusals))

            raise_line = next(
                n for n, text in enumerate(Path(__file__).read_text().splitlines(), 1) if '"uneven lane"' in text
            )
            barrier_line = raise_line + 1
            name = Path(__file__).name
            with testing.refuses(
                CaptureError,
                "this raise can end some lanes of a block while the others wait at the barrier at",
                f"{name}:{raise_line}:",
                f"barrier at {Path(__file__)}:{barrier_line}:",
            ):
                raise_before_barrier(x, y, launch=Items(LANES))
            log.info(
                "%s the raise on line %d names the barrier on line %d as its wait", level, raise_line, barrier_line
            )

            out = krn.zeros(LANES, dtype=T.f32)
            uniform_raise_before_barrier(x, out, 1, launch=Items(LANES))
            device.sync()
            np.testing.assert_array_equal(out.numpy(), np.ones(LANES, np.float32))
            log.info("%s a raise on a parameter test is admitted before the barrier: %s", level, out.numpy().tolist())

            quotients = krn.zeros(LANES, dtype=T.i32)
            with testing.refuses(OverflowError, "i32 division overflows"):
                divide_then_sync(
                    krn.tensor(np.array([10, -2147483648, 9, 8], np.int32)),
                    krn.tensor(np.array([2, -1, 3, 4], np.int32)),
                    quotients,
                    launch=Items(LANES),
                )
                device.sync()
            np.testing.assert_array_equal(quotients.numpy(), np.array([6, 0, 4, 3], np.int32))
            log.info("%s the lane that failed reached the barrier: %s", level, quotients.numpy().tolist())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
