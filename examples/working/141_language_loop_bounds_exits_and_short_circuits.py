"""Loop bounds, loop exits, loop else and short circuits, each checked against the Python it copies

A `range` bound is read once, when the loop starts, so rebinding the name that held it in the body does not change the
count, and a bound read from memory or computed as `n + 1` counts as Python does. A `while` test is read on every pass
and stops when the counter reaches a bound the body does not change. `break` leaves the innermost loop, `continue`
skips the rest of one pass, and the `else` of a loop runs only when the loop ends without a `break`, including a loop
that runs zero times. `and`, `or` and `any` stop at the first term that decides them: a helper that counts its calls
shows how many terms ran, and a chained comparison reads its middle operand once.

Milestone: 1
Topics: range bounds, while tests, break, continue, loop else, short circuits, chained comparisons
Needs: 140_language_match_break_and_guards_in_kernels
"""

import logging

import numpy as np

import krn
from krn import items, kernel
from krn import types as T

log = logging.getLogger("141_language_loop_bounds_exits_and_short_circuits")


@kernel
def bound_local(x: T.vu32, out: T.vu32) -> None:
    """`n` is rebound in the body, and the loop still runs the count it had at entry."""
    for i in items(x.shape[0]):
        n = x[i]
        for _ in range(n):
            n = T.u32(1)
            out[i] = out[i] + 1


@kernel
def bound_memory(x: T.vu32, out: T.vu32) -> None:
    """The bound is read from memory once; the body overwrites that element and the count does not change."""
    for i in items(x.shape[0]):
        for _ in range(x[i]):
            x[i] = T.u32(1)
            out[i] = out[i] + 1


@kernel
def bound_expression(x: T.vu32, out: T.vu32) -> None:
    """The bound `n + 1` is computed once at entry."""
    for i in items(x.shape[0]):
        n = x[i]
        for _ in range(n + 1):
            n = T.u32(0)
            out[i] = out[i] + 1


@kernel
def while_test(out: T.vu32, n: T.u32) -> None:
    """The test `k < n` is read on every pass, and the count stops when the counter reaches the bound."""
    for i in items(out.shape[0]):
        k = T.u32(0)
        while k < n:
            out[i] = out[i] + 1
            k = k + 1


@kernel
def while_else(out: T.vu32, n: T.u32) -> None:
    """The test ends the loop, not a break, so the `else` runs."""
    for i in items(out.shape[0]):
        k = T.u32(0)
        while k < n:
            k = k + 1
        else:
            out[i] = out[i] + 100


@kernel
def while_break(out: T.vu32, n: T.u32) -> None:
    """The break at the second pass leaves the loop with the counter at 2, and the `else` is skipped."""
    for i in items(out.shape[0]):
        k = T.u32(0)
        while k < n:
            k = k + 1
            if k == 2:
                break
        else:
            out[i] = 77
        out[i] = out[i] + k


@kernel
def first_hit(x: T.vf32, key: T.vf32, out: T.vu32) -> None:
    """The index of the first match, found by break; the `else` gives 99 when no index matches."""
    for i in items(out.shape[0]):
        for j in range(x.shape[0]):
            if x[j] == key[i]:
                out[i] = T.u32(j)
                break
        else:
            out[i] = T.u32(99)


@kernel
def sum_even(x: T.vf32, out: T.vf32) -> None:
    """Odd indices are skipped by continue; the even values are summed."""
    for i in items(out.shape[0]):
        out[i] = 0.0
        for j in range(x.shape[0]):
            if j % 2 == 1:
                continue
            out[i] = out[i] + x[j]


@kernel
def until_negative(x: T.vf32, out: T.vu32) -> None:
    """Counts the values before the first negative one, inside a loop over items."""
    for i in items(out.shape[0]):
        out[i] = 0
        for j in range(x.shape[0]):
            if x[j] < 0.0:
                break
            out[i] = out[i] + 1


@kernel
def zero_trip(out: T.vf32) -> None:
    """`range(0)` runs no pass, so the `else` is the only statement that runs."""
    for i in items(out.shape[0]):
        out[i] = 0.0
        for _ in range(0):
            out[i] = 1.0
        else:
            out[i] = 99.0


def bump_test(counter: T.vu32, v: T.f32):
    counter[0] = counter[0] + 1
    return v > 1.0


@kernel
def any_counted(x: T.vf32, counter: T.vu32, out: T.vu32) -> None:
    """`any` stops at the first true term, so the helper runs once per term up to and including it."""
    for i in items(out.shape[0]):
        out[i] = T.u32(any(bump_test(counter, x[j]) for j in range(x.shape[0])))


@kernel
def or_counted(x: T.vf32, counter: T.vu32, out: T.vu32) -> None:
    """The right operand of `or` runs only when the left is false."""
    for i in items(out.shape[0]):
        out[i] = T.u32(1) if x[i] > 0.0 or bump_test(counter, T.f32(9.0)) else T.u32(0)


@kernel
def and_counted(x: T.vf32, counter: T.vu32, out: T.vu32) -> None:
    """The right operand of `and` does not run when the left is false."""
    for i in items(out.shape[0]):
        out[i] = T.u32(1) if x[i] > 5.0 and bump_test(counter, T.f32(9.0)) else T.u32(0)


@kernel
def between(x: T.vf32, out: T.vu32) -> None:
    """A chained comparison: 0 < x < 2, with the middle operand read once."""
    for i in items(out.shape[0]):
        out[i] = T.u32(1) if 0.0 < x[i] < 2.0 else T.u32(0)


def main() -> None:
    for device in krn.devices():
        level = f"[device {device.target.arch}]"

        x = np.array([3, 2, 0, 1], np.uint32)
        for kernel_name, expected, run in [
            ("bound_local", x, bound_local),
            ("bound_memory", x, bound_memory),
            ("bound_expression", x + 1, bound_expression),
        ]:
            out = krn.zeros(4, dtype=T.u32, device=device)
            run[device](krn.tensor(x.copy(), device=device), out)
            np.testing.assert_array_equal(out.numpy(), expected)
            log.info("%s %s: the range bound counted as Python does: %s", level, kernel_name, expected.tolist())

        for kernel_name, expected, run in [
            ("while_test", [3, 3], while_test),
            ("while_else", [100, 100], while_else),
            ("while_break", [2, 2], while_break),
        ]:
            out = krn.zeros(2, dtype=T.u32, device=device)
            run[device](out, 3)
            np.testing.assert_array_equal(out.numpy(), expected)
            log.info("%s %s with bound 3: %s", level, kernel_name, expected)

        hits = np.array([5, 6, 7, 8], np.float32)
        keys = np.array([7, 9, 5], np.float32)
        found = krn.zeros(3, dtype=T.u32, device=device)
        first_hit[device](krn.tensor(hits, device=device), krn.tensor(keys, device=device), found)
        want = [next((j for j in range(4) if hits[j] == key), 99) for key in keys]
        np.testing.assert_array_equal(found.numpy(), np.array(want, np.uint32))
        log.info("%s break and for-else: first indices %s", level, want)

        values = np.array([0, 1, 2, 3, 4, 5], np.float32)
        even = krn.zeros(2, dtype=T.f32, device=device)
        sum_even[device](krn.tensor(values, device=device), even)
        np.testing.assert_array_equal(even.numpy(), np.full(2, values[::2].sum(), np.float32))
        log.info("%s continue skips odd indices: %s", level, even.numpy().tolist())

        signs = np.array([1, 2, -1, 3], np.float32)
        count = krn.zeros(2, dtype=T.u32, device=device)
        until_negative[device](krn.tensor(signs, device=device), count)
        np.testing.assert_array_equal(count.numpy(), np.array([2, 2], np.uint32))
        log.info("%s break inside a loop over items: %s", level, count.numpy().tolist())

        empty = krn.zeros(2, dtype=T.f32, device=device)
        zero_trip[device](empty)
        np.testing.assert_array_equal(empty.numpy(), np.full(2, 99.0, np.float32))
        log.info("%s zero-trip loop: the else ran: %s", level, empty.numpy().tolist())

        values = np.array([0, 2, 0, 0], np.float32)  # any stops at index 1, the first term above 1
        counter, out = krn.zeros(1, dtype=T.u32, device=device), krn.zeros(1, dtype=T.u32, device=device)
        any_counted[device](krn.tensor(values, device=device), counter, out)
        np.testing.assert_array_equal(counter.numpy(), np.array([2], np.uint32))
        np.testing.assert_array_equal(out.numpy(), np.array([1], np.uint32))
        log.info("%s any stopped after %d of 4 terms", level, counter.numpy()[0])

        signs = np.array([1, -1], np.float32)  # only the second lane evaluates the right operand of or
        counter, out = krn.zeros(1, dtype=T.u32, device=device), krn.zeros(2, dtype=T.u32, device=device)
        or_counted[device](krn.tensor(signs, device=device), counter, out)
        np.testing.assert_array_equal(out.numpy(), np.array([1, 1], np.uint32))
        np.testing.assert_array_equal(counter.numpy(), np.array([1], np.uint32))
        log.info("%s or ran its right operand once, for the false lane", level)

        counter, out = krn.zeros(1, dtype=T.u32, device=device), krn.zeros(2, dtype=T.u32, device=device)
        and_counted[device](krn.tensor(signs, device=device), counter, out)
        np.testing.assert_array_equal(out.numpy(), np.zeros(2, np.uint32))
        np.testing.assert_array_equal(counter.numpy(), np.zeros(1, np.uint32))
        log.info("%s and never ran its right operand: the left was false everywhere", level)

        probe = np.array([-1, 0.5, 2, 3], np.float32)
        flags = krn.zeros(4, dtype=T.u32, device=device)
        between[device](krn.tensor(probe, device=device), flags)
        np.testing.assert_array_equal(flags.numpy(), np.array([0, 1, 0, 0], np.uint32))
        log.info("%s chained comparison 0 < x < 2 on %s: %s", level, probe.tolist(), flags.numpy().tolist())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
