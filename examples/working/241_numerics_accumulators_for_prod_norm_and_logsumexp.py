"""`Acc=` and `D=` on prod, norm and logsumexp: the accumulator widens the squares and exponentials, and a result type
that cannot hold the accumulator is refused

Each reduction takes an accumulator and a result type. A row of f16 values of 300 and 400 has squares that overflow f16,
so the norm with `Acc=T.f32` is 500, while the same norm accumulated in f16 is infinite. A product of eight twos is
exact with the default accumulator. The log-sum-exp of two zeros is log 2 in f32. Integer sums keep their type and wrap,
so a u8 row of 255s sums to 253 with the default accumulator, and an explicit `D=u8` under `Acc=u32` keeps the low byte
of 765. A `norm` with `Acc=f16` is refused at capture (`sqrt needs f32 or f64`), so an f16 norm needs an f32
accumulator.

Milestone: 2
Topics: accumulator keywords, prod, norm, logsumexp, integer wrap, result type refusals, float64 operands
Needs: 252_numerics_accumulator_keywords_on_sums_means_and_integers
"""

import logging
from collections.abc import Callable

import numpy as np

import krn
from krn import block, kernel, zeros
from krn import types as T
from krn.errors import CaptureError, TargetError

log = logging.getLogger("241_numerics_accumulators_for_prod_norm_and_logsumexp")


@kernel
def prod_of_row(x: T.mf16, out: T.mf16) -> None:
    rows, cols = block.tile(1, 8)
    total = zeros(T.f16, 1, 1)
    total += x[rows, cols].prod(axis=1, keepdims=True)
    out[rows, slice(0, 1)] = total


@kernel
def norm_wide(x: T.mf16, out: T.mf16) -> None:
    rows, cols = block.tile(1, 2)
    total = zeros(T.f16, 1, 1)
    total += x[rows, cols].norm(axis=1, keepdims=True, Acc=T.f32, D=T.f16)
    out[rows, slice(0, 1)] = total


@kernel
def norm_narrow(x: T.mf16, out: T.mf16) -> None:
    rows, cols = block.tile(1, 2)
    total = zeros(T.f16, 1, 1)
    total += x[rows, cols].norm(axis=1, keepdims=True, Acc=T.f16)
    out[rows, slice(0, 1)] = total


@kernel
def logsumexp_wide(x: T.mf32, out: T.mf32) -> None:
    rows, cols = block.tile(1, 2)
    total = zeros(T.f32, 1, 1)
    total += x[rows, cols].logsumexp(axis=1, keepdims=True, Acc=T.f32, D=T.f32)
    out[rows, slice(0, 1)] = total


@kernel
def sum_u8_into_u8(x: T.mu8, out: T.mu8) -> None:
    rows, cols = block.tile(1, 3)
    total = zeros(T.u8, 1, 1)
    total += x[rows, cols].sum(axis=1, keepdims=True, Acc=T.u32, D=T.u8)
    out[rows, slice(0, 1)] = total


@kernel
def sum_u8_default(x: T.mu8, out: T.mu8) -> None:
    rows, cols = block.tile(1, 3)
    total = zeros(T.u8, 1, 1)
    total += x[rows, cols].sum(axis=1, keepdims=True)
    out[rows, slice(0, 1)] = total


def refused(level: str, name: str, fragment: str, launch: Callable[[], None]) -> None:
    """The launch must raise a CaptureError or TargetError whose message holds `fragment`, before any write."""
    try:
        launch()
    except (CaptureError, TargetError) as error:
        assert fragment in str(error), str(error)
        log.info("%s %s refused: %s", level, name, str(error).splitlines()[0][:150])
    else:
        raise AssertionError(f"expected a refusal for {name}")


def main() -> None:
    for device in krn.devices():
        check(device)


def check(device: krn.host.Device) -> None:
    level = f"[device {device.target.arch}]"

    rows = np.array([[2, 2, 2, 2, 2, 2, 2, 2]], np.float16)
    out = krn.zeros((1, 1), dtype=T.f16, device=device)
    prod_of_row[device](krn.tensor(rows, device=device), out)
    assert out.numpy()[0, 0] == 256.0, out.numpy()
    log.info("%s the default accumulator takes the product of eight twos: %s", level, out.numpy()[0, 0])

    big = np.array([[300, 400]], np.float16)
    out = krn.zeros((1, 1), dtype=T.f16, device=device)
    norm_wide[device](krn.tensor(big, device=device), out)
    assert out.numpy()[0, 0] == 500.0, out.numpy()
    log.info("%s norm with Acc=f32 of [300, 400] is %s; the squares would overflow f16", level, out.numpy()[0, 0])

    refused(
        level,
        "a norm with Acc=f16",
        "sqrt needs f32 or f64",
        lambda: norm_narrow[device](krn.tensor(big, device=device), krn.zeros((1, 1), dtype=T.f16, device=device)),
    )

    zeros_row = np.zeros((1, 2), np.float32)
    out = krn.zeros((1, 1), dtype=T.f32, device=device)
    logsumexp_wide[device](krn.tensor(zeros_row, device=device), out)
    np.testing.assert_allclose(out.numpy(), np.array([[np.log(2.0)]], np.float32), rtol=2**-22)
    log.info("%s logsumexp of two zeros is log 2: %s", level, out.numpy()[0, 0])

    full = np.array([[255, 255, 255]], np.uint8)
    out = krn.zeros((1, 1), dtype=T.u8, device=device)
    sum_u8_default[device](krn.tensor(full, device=device), out)
    assert out.numpy()[0, 0] == 253, out.numpy()  # 765 wraps in u8, as integers do
    log.info("%s the default u8 accumulator wraps 765 to %s", level, out.numpy()[0, 0])

    out = krn.zeros((1, 1), dtype=T.u8, device=device)
    sum_u8_into_u8[device](krn.tensor(full, device=device), out)
    assert out.numpy()[0, 0] == 253, out.numpy()  # Acc=u32 gives 765, and the explicit D=u8 keeps the low byte
    log.info("%s D=u8 under Acc=u32 converts 765 to %s", level, out.numpy()[0, 0])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
