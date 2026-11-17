"""`all` stops at its first false term, `not` evaluates its operand once, and a chained comparison evaluates its middle
operand once

A helper that counts its calls shows how many terms ran. `all` over four terms whose first is false runs one term, as
Python's `all` does, and `all` over `[2, 3, 0, 4]` runs three. `not` on a helper call runs the call once. A chained
comparison `0 < m(x) < 2` evaluates `m` once for the lane, not once per comparison, and gives the Python answer. Each
kernel runs on one lane, so the counter is written by one thread.

Milestone: 1
Topics: all early exit, not with a side effect, chained comparison with a middle operand evaluated once
Needs: 141_language_loop_bounds_exits_and_short_circuits
"""

import logging

import numpy as np

import krn
from krn import Vector, items, kernel
from krn import types as T

log = logging.getLogger("126_language_all_not_and_chains_evaluate_once")


def bump_test(counter: Vector[T.u32], v: T.f32):
    counter[0] = counter[0] + 1
    return v > 1.0


def bump_value(counter: Vector[T.u32], v: T.f32):
    counter[0] = counter[0] + 1
    return v


@kernel
def all_counted(x: Vector[T.f32], counter: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(out.shape[0]):
        out[i] = T.u32(all(bump_test(counter, x[j]) for j in range(x.shape[0])))


@kernel
def not_counted(x: Vector[T.f32], counter: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(out.shape[0]):
        out[i] = T.u32(1) if not bump_test(counter, x[i]) else T.u32(0)


@kernel
def chain_counted(x: Vector[T.f32], counter: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(out.shape[0]):
        out[i] = T.u32(1) if 0.0 < bump_value(counter, x[i]) < 2.0 else T.u32(0)


def run(kernel_fn, values: list[float], device: krn.host.Device) -> tuple[int, int]:
    """Runs one lane over the values, and returns the output and the number of terms the counter saw."""
    counter, out = krn.zeros(1, dtype=T.u32, device=device), krn.zeros(1, dtype=T.u32, device=device)
    kernel_fn[device](krn.tensor(np.array(values, np.float32), device=device), counter, out)
    return int(out.numpy()[0]), int(counter.numpy()[0])


def main() -> None:
    for device in krn.devices():
        check(device)


def check(device: krn.host.Device) -> None:
    level = f"[device {device.target.arch}]"

    result, terms = run(all_counted, [0, 2, 3, 4], device)
    assert (result, terms) == (0, 1), (result, terms)
    result, terms = run(all_counted, [2, 3, 0, 4], device)
    assert (result, terms) == (0, 3), (result, terms)
    log.info("%s all stops at the first false term: 1 of 4 terms, then 3 of 4 terms", level)

    result, terms = run(not_counted, [1.5], device)
    assert (result, terms) == (0, 1), (result, terms)
    result, terms = run(not_counted, [0.5], device)
    assert (result, terms) == (1, 1), (result, terms)
    log.info("%s not runs its operand once: %s", level, terms)

    for value in (-1.0, 0.5, 2.0, 3.0):
        result, terms = run(chain_counted, [value], device)
        assert result == int(0.0 < value < 2.0) and terms == 1, (value, result, terms)
    log.info("%s 0 < m(x) < 2 runs the middle operand once and matches Python on -1, 0.5, 2 and 3", level)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
