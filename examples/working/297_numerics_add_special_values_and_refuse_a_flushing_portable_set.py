"""
float32 add over signed zeros, subnormals, infinities and NaN agrees with NumPy bit for bit, except where Metal flushes
a subnormal

Each lane adds two float32 values: signed zeros keep their sign, a NaN stays a NaN (its payload is not compared), and an
infinity stays infinite. A subnormal sum is exact on the NumPy reference and on the CPU target, but Apple GPUs flush
subnormal operands and results to zero, so on apple_m4 the two subnormal lanes give zero, which the example asserts
rather than hides. A portable request naming apple_m4 is therefore refused before the launch, with the target and the
reason, while the same request naming only the CPU target runs. Fused expressions are not part of this example.

Milestone: 2
Topics: elementwise add, special values, signed zero, subnormals, portable requests
Needs: 215_numerics_request_reproducible_sums
"""

import logging
from collections.abc import Callable

import numpy as np

import krn
from krn import Portable, Reproducibility, configure, items, kernel
from krn import types as T
from krn.errors import TargetError

log = logging.getLogger("297_numerics_add_special_values_and_refuse_a_flushing_portable_set")
A = np.array([-0.0, 1e-40, np.inf, np.nan, 1.0, 3e-45], np.float32)
B = np.array([-0.0, 0.0, 1.0, 1.0, -1.0, 0.0], np.float32)
SUBNORMAL = [1, 5]  # the lanes whose operands or result are subnormal


@kernel
def add(a, b, out) -> None:
    for i in items(a):
        out[i] = a[i] + b[i]


def same_bits(actual: np.ndarray, expected: np.ndarray, lanes: list[int]) -> None:
    """Equal bit patterns on `lanes`, with every NaN taken as one class since its payload and sign are unspecified."""
    for lane in lanes:
        if np.isnan(expected[lane]):
            assert np.isnan(actual[lane]), f"lane {lane}: {actual[lane]!r} is not NaN"
        else:
            assert actual[lane].view(np.uint32) == expected[lane].view(np.uint32), (lane, actual[lane], expected[lane])


def refused(level: str, fragment: str, launch: Callable[[], None]) -> None:
    """The launch must raise TargetError whose message holds `fragment`."""
    try:
        launch()
    except TargetError as error:
        assert fragment in str(error), str(error)
        log.info("%s refused before the launch: %s", level, fragment)
    else:
        raise AssertionError(f"expected TargetError containing {fragment!r}")


def main() -> None:
    expected = A + B
    for device in krn.devices():
        check(device, expected)
    neon_only = Portable(targets=("neon",), dtypes=(T.f32,))
    apple_too = Portable(targets=("neon", "apple_m4"), dtypes=(T.f32,))
    for device in krn.devices():
        check_portable(device, apple_too, neon_only)


def check(device: krn.host.Device, expected: np.ndarray) -> None:
    with device:
        level = f"[device {device.target.arch}]"
        out = np.zeros(A.size, np.float32)
        add(A, B, out)
        lanes = [lane for lane in range(A.size) if lane not in SUBNORMAL]
        same_bits(out, expected, lanes)
        assert out[0].view(np.uint32) == np.float32(-0.0).view(np.uint32), "-0.0 + -0.0 lost its sign"
        flushed = device.target.arch.startswith("apple")
        for lane in SUBNORMAL:
            assert out[lane] == (0.0 if flushed else expected[lane]), (lane, out[lane])
        log.info("%s special values match NumPy; subnormal lanes give %s", level, out[SUBNORMAL].tolist())


def check_portable(device: krn.host.Device, apple_too: Portable, neon_only: Portable) -> None:
    with device:
        level = f"[device {device.target.arch}]"
        out = np.zeros(A.size, np.float32)
        with configure(reproducibility=Reproducibility.PORTABLE, portable=apple_too):
            refused(level, "apple_m4", lambda: add(A, B, out))
        assert not out.any(), "a refused add wrote its output"
        with configure(reproducibility=Reproducibility.PORTABLE, portable=neon_only):
            if device.target.arch == "neon":
                add(A, B, out)
                log.info("%s the CPU-only portable set runs", level)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
