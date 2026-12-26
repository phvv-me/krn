"""A `return` inside a loop is refused at the statement, and a helper that returns from both arms of an `if` compiles

An entry kernel's `return` of an expression returns a new array, and a kernel that returns nothing ends with a bare
`return` or none at all. A `return` inside a loop, in an entry kernel or a helper, would run the code after it once
per pass, so capture refuses it at the statement, with the rule and the fix named: assign the result in each branch
and return it once at the end. A helper annotated `-> T.f32` that returns from both arms of an `if` is rewritten to
one trailing return, and gives the right values. The example checks each refusal by its message and each return by
its values.

Milestone: 1
Topics: return placement, loop refusal in kernels and helpers, returns from both arms of a helper, trailing returns
Needs: 142_language_return_forms_in_kernels
"""

import logging

import numpy as np

import krn
from krn import Vector, empty_like, items, kernel, testing
from krn import types as T
from krn.errors import CaptureError

log = logging.getLogger("131_language_return_only_as_the_last_statement")


@kernel
def mid_body_return(x: T.vf32, out: T.vf32) -> None:
    for i in items(x):
        if x[i] < 0.0:
            return
        out[i] = x[i]


def clamp_two_returns(v: T.f32) -> T.f32:
    if v < 0.0:
        return T.f32(0.0)
    return v


@kernel
def uses_clamp_two_returns(x: T.vf32, out: T.vf32) -> None:
    for i in items(x):
        out[i] = clamp_two_returns(x[i])


def clamp_return_in_loop(v: T.f32) -> T.f32:
    for _ in (1, 2):
        if v < 0.0:
            return T.f32(0.0)
    return v


@kernel
def uses_clamp_return_in_loop(x: T.vf32, out: T.vf32) -> None:
    for i in items(x):
        out[i] = clamp_return_in_loop(x[i])


@kernel
def doubled(x: T.vf32) -> Vector[T.f32]:
    y = empty_like(x)
    for i in items(x):
        y[i] = x[i] * 2.0
    return y


@testing.on_each_device
def main(device: krn.host.Device) -> None:
    with device:
        level = f"[device {device.target.arch}]"
        x = krn.tensor(np.array([1.0, -2.0], np.float32))
        with testing.refuses(CaptureError, "`return` must be the last statement"):
            mid_body_return(x, krn.zeros(2, dtype=T.f32, device=device))
        with testing.refuses(CaptureError, "`return` must be the last statement"):
            uses_clamp_return_in_loop(x, krn.zeros(2, dtype=T.f32, device=device))
        clamped = krn.zeros(2, dtype=T.f32)
        uses_clamp_two_returns(x, clamped)
        np.testing.assert_array_equal(clamped.numpy(), np.array([1.0, 0.0], np.float32))
        log.info("%s a helper with returns in both arms gives %s", level, clamped.numpy().tolist())
        result = doubled(krn.tensor(np.array([0.5, 1.0, 2.0], np.float32))).numpy()
        np.testing.assert_array_equal(result, np.array([1.0, 2.0, 4.0], np.float32))
        log.info("%s a trailing return of a new array gives %s", level, result.tolist())


if __name__ == "__main__":
    main()
