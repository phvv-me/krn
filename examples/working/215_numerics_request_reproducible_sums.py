"""One cancellation-heavy sum under native, repeatable and portable requests, and the four refusals that bound them

Each row holds 1e8, fourteen ones and -1e8, so its exact sum is 14, but an f32 accumulator at 1e8 has a spacing of 8
and absorbs the ones added next to it. The block is 300 identical rows, so the launch crosses a block edge. NATIVE
runs the routine's own order and promises no bits across hardware or shapes, so only the error bound is asserted.
REPEATABLE repeats the bits for the same target, configuration and launch geometry, so three runs on the card agree
bit for bit, and a second geometry is reported with no claim, since a sum keeps no tiling invariance. Four requests
are refused before the launch: tiling invariance, a portable set naming sm_90a, a portable set naming this card, and
portable without a set. A sum has no canonical order on any target yet, so each portable set is refused by name for the
first operation its targets cannot repeat: the reduction on a target that keeps float32 subnormals, and on a target
that flushes them (Apple GPUs) the add of the row, which the contract refuses before it reaches the reduction. Each
refusal leaves the output zero.

Milestone: 1
Topics: reductions, reproducibility, portable requests, refusals
Needs: 210_numerics_sum_rows_with_explicit_accumulators
"""

import logging
from collections.abc import Generator
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path

import numpy as np

import krn
from krn import Invariance, Portable, Reproducibility, block, configure, kernel, zeros
from krn import types as T
from krn.errors import SettingError, TargetError

log = logging.getLogger("215_numerics_request_reproducible_sums")
THIS = Path(__file__).resolve()
ROW = np.array([1e8] + [1.0] * 14 + [-1e8], np.float32)
ROWS = np.tile(ROW, (300, 1))
EXACT = sum((Fraction(float(value)) for value in ROW), Fraction(0))  # exact rational sum, independent of krn
ABS_SUM = float(sum(abs(Fraction(float(value))) for value in ROW))
UNIT = 2.0**-24  # unit roundoff of f32 with round to nearest


# A reduction's type keeps only its rank, so each kernel adds the sum to a zero tile before it stores the result.
@kernel
def row_sum(x: T.mf32, out: T.mf32) -> None:
    rows, cols = block.tile(1, 16)
    total = zeros(T.f32, 1, 1)
    total += x[rows, cols].sum(axis=1, keepdims=True)
    out[rows, slice(0, 1)] = total


@kernel
def row_sum_wide(x: T.mf32, out: T.mf32) -> None:
    rows, cols = block.tile(1, 32)
    total = zeros(T.f32, 1, 1)
    total += x[rows, cols].sum(axis=1, keepdims=True)
    out[rows, slice(0, 1)] = total


def first_line(error: BaseException) -> str:
    return str(error).splitlines()[0].replace(f"{THIS.parent}/", "")


@contextmanager
def refused(level: str, name: str, error: type[Exception], fragment: str, out: np.ndarray) -> Generator[None]:
    """The block must raise `error` with `fragment` in its message, before the launch, leaving `out` zero."""
    try:
        yield
    except error as caught:
        assert fragment in str(caught), str(caught)
        assert not out.any(), f"{name} wrote its output"
        log.info("%s %s refused before the launch: %s", level, name, first_line(caught))
    else:
        raise AssertionError(f"expected {error.__name__} for {name}")


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    log.info("%s row %s, exact sum %s, sum of |x| %g", level, ROW.tolist(), EXACT, ABS_SUM)
    bound = (ROW.size - 1) * UNIT * ABS_SUM

    native = np.zeros((300, 1), np.float32)
    row_sum[device](ROWS, native)
    assert np.all(np.abs(native.ravel() - float(EXACT)) <= bound)
    log.info(
        "%s native: sum=%r on every row, error %g <= bound %g = (n-1) 2**-24 sum|x|",
        level,
        float(native[0, 0]),
        abs(float(native[0, 0]) - float(EXACT)),
        bound,
    )

    with configure(reproducibility=Reproducibility.REPEATABLE):
        repeats = [np.zeros((300, 1), np.float32) for _ in range(3)]
        for out in repeats:
            row_sum[device](ROWS, out)
        for out in repeats[1:]:
            np.testing.assert_array_equal(out, repeats[0])
        log.info("%s repeatable, geometry 16: three runs share the bits, sum=%r", level, float(repeats[0][0, 0]))
        wide = np.zeros((300, 1), np.float32)
        row_sum_wide[device](ROWS, wide)
        log.info(
            "%s repeatable, geometry 32 (16 masked lanes): sum=%r; bits are claimed for one geometry only",
            level,
            float(wide[0, 0]),
        )

    out = np.zeros((300, 1), np.float32)
    other = Portable(targets=("sm_90a",), dtypes=(T.f32,))
    named = Portable(targets=(device.target.arch,), dtypes=(T.f32,))
    with (
        refused(level, "tiling invariance", TargetError, "keeps no invariance", out),
        configure(invariance=Invariance.TILING),
    ):
        row_sum[device](ROWS, out)

    with (
        refused(level, "portable set naming another card", TargetError, "is not available on sm_90a", out),
        configure(reproducibility=Reproducibility.PORTABLE, portable=other),
    ):
        row_sum[device](ROWS, out)

    with (
        refused(level, "portable set naming this card", TargetError, f"is not available on {device.target.arch}", out),
        configure(reproducibility=Reproducibility.PORTABLE, portable=named),
    ):
        row_sum[device](ROWS, out)

    with (
        refused(level, "portable without a set", SettingError, "a krn.Portable naming targets", out),
        configure(reproducibility=Reproducibility.PORTABLE),
    ):
        row_sum[device](ROWS, out)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
