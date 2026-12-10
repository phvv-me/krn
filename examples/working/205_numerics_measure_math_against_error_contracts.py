"""Strict and fast math measured on the card against float64, with the bounds each operation states

`krn.math` returns IEEE results: a correctly rounded reciprocal and square root, signed zeros, infinities, and NaN for
a domain error, with no Python exception. The square root of -0.0 keeps its sign. Its twin `krn.fast.math` has the
same names, and each name pairs with a `krn.math` name of the same signature, so a call site changes its import and
nothing else: the first check proves that pairing. The strict reciprocal and square root are correctly rounded, so
each stays within half a float32 spacing of the exact value on 4000 seeded normal inputs. The fast forms carry the
bounds CUDA states for them, reciprocal 1 ulp, square root 3 ulp and exp 2 + floor(1.173 |x|) ulp, and the check
asserts those bounds on the same inputs. Errors are measured against float64 in units of the float32 spacing at the
exact value. Subnormal inputs are reported apart from the normal ones, because some targets flush them to zero. AMD
refuses `fast.math.recip` until an AMD lowering is verified, so its capture raises TargetError before any launch.

Milestone: 1
Topics: strict and fast math, IEEE special values, error contracts, subnormals, namespace contract, target refusal
Needs: 200_numerics_count_bits_and_use_scalar_math
"""

import inspect
import logging

import numpy as np

import krn
import krn.fast
import krn.fast.math as fast_math
import krn.math as math
from krn import Kernel, host, items, kernel, targets
from krn import types as T
from krn.debug import capture
from krn.errors import TargetError

log = logging.getLogger("205_numerics_measure_math_against_error_contracts")
SEED = 0
COUNT = 4000
REPEAT = 50  # the special and tiny inputs repeat to 300 lanes, which crosses a block edge
INF, NAN = np.inf, np.nan
HALF_ULP = 0.5


@kernel
def strict_ops(x: T.mf32, out: T.mf32) -> None:
    """Row 0 is reciprocal, row 1 sqrt and row 2 exp of the same element index."""
    for i in items(x.shape[1]):
        out[0, i] = math.recip(x[0, i])
        out[1, i] = math.sqrt(x[1, i])
        out[2, i] = math.exp(x[2, i])


@kernel
def fast_ops(x: T.mf32, out: T.mf32) -> None:
    """The approximate counterpart of strict_ops, row for row."""
    for i in items(x.shape[1]):
        out[0, i] = fast_math.recip(x[0, i])
        out[1, i] = fast_math.sqrt(x[1, i])
        out[2, i] = fast_math.exp(x[2, i])


@kernel
def fast_reciprocal(x: T.vf32, out: T.vf32) -> None:
    for i in items(x):
        out[i] = fast_math.recip(x[i])


KERNELS: tuple[tuple[str, Kernel], ...] = (("krn.math", strict_ops), ("krn.fast.math", fast_ops))
SPECIAL_INPUTS = np.tile(
    np.array(
        [[-0.0, 0.0, INF, -INF, NAN, -1.0], [-0.0, 0.0, INF, -INF, NAN, -1.0], [0.0, INF, -INF, NAN, 1000.0, -1000.0]],
        np.float32,
    ),
    (1, REPEAT),
)
SPECIAL_RESULTS = np.tile(
    np.array(
        [[-INF, INF, 0.0, -0.0, NAN, -1.0], [-0.0, 0.0, INF, NAN, NAN, NAN], [1.0, INF, 0.0, NAN, INF, 0.0]], np.float32
    ),
    (1, REPEAT),
)


def evaluate(device: host.Device, kernel_: Kernel, x: np.ndarray) -> np.ndarray:
    """The three rows of `kernel_` on the card for the three rows of `x`, as float32."""
    with device:
        out = np.zeros_like(x)
        kernel_(x, out)
        return out


def check_signatures() -> int:
    fast_names = sorted(krn.fast.math.__all__)
    assert set(fast_names) <= set(math.__all__), sorted(set(fast_names) - set(math.__all__))
    assert krn.fast.__all__ == ["math"]
    for name in fast_names:
        strict = str(inspect.signature(getattr(math, name)))
        fast = str(inspect.signature(getattr(fast_math, name)))
        assert strict == fast, f"{name}: {fast} is not {strict}"
    return len(fast_names)


def normal_inputs() -> np.ndarray:
    """Seeded normal inputs: the reciprocal and sqrt rows share positive values, the exp row spans [-80, 80]."""
    rng = np.random.default_rng(SEED)
    positive = (2.0 ** rng.uniform(-120, 120, COUNT)).astype(np.float32)
    return np.stack([positive, positive, rng.uniform(-80, 80, COUNT).astype(np.float32)])


def exact(x: np.ndarray) -> np.ndarray:
    """The float64 reciprocal, sqrt and exp of the three rows of `x`."""
    v = x.astype(np.float64)
    return np.stack([1.0 / v[0], np.sqrt(v[1]), np.exp(v[2])])


def ulp_error(actual: np.ndarray, expected: np.ndarray) -> np.ndarray:
    """The error of each float32 `actual` against the float64 `expected`, in float32 spacings at `expected`."""
    return np.abs(actual.astype(np.float64) - expected) / np.spacing(expected.astype(np.float32)).astype(np.float64)


def fast_bound(x: np.ndarray) -> np.ndarray:
    """The CUDA bound in ulp of each fast row on each input: reciprocal 1, sqrt 3, exp 2 + floor(1.173 |x|)."""
    return np.stack([np.ones(COUNT), np.full(COUNT, 3.0), 2 + np.floor(1.173 * np.abs(x[2].astype(np.float64)))])


def assert_special(actual: np.ndarray, expected: np.ndarray) -> None:
    """Equal values, NaN where NaN is expected, and each zero with the sign it is expected to have."""
    np.testing.assert_array_equal(actual, expected)
    zero = expected == 0
    np.testing.assert_array_equal(np.signbit(actual[zero]), np.signbit(expected[zero]))


def device_kernels(device: host.Device, level: str) -> tuple[tuple[str, Kernel], ...]:
    """The kernels the device runs. The CPU has no fast square root, so it refuses the fast kernel by name, and runs
    krn.math alone."""
    try:
        evaluate(device, fast_ops, SPECIAL_INPUTS)
    except TargetError as refusal:
        assert device.target.vendor == "cpu" and "fast.math." in str(refusal), str(refusal)
        assert f"is not available on {device.target.arch}" in str(refusal), str(refusal)
        log.info("%s krn.fast.math is refused by name on the CPU; krn.math runs alone", level)
        return KERNELS[:1]
    return KERNELS


def special_case(device: host.Device, level: str, kernels: tuple[tuple[str, Kernel], ...]) -> None:
    for name, kernel_ in kernels:
        assert_special(evaluate(device, kernel_, SPECIAL_INPUTS), SPECIAL_RESULTS)
        log.info("%s %s: IEEE special values hold for reciprocal, sqrt and exp", level, name)


def normal_case(device: host.Device, level: str, kernels: tuple[tuple[str, Kernel], ...]) -> None:
    x = normal_inputs()
    expected = exact(x)
    strict = ulp_error(evaluate(device, strict_ops, x), expected)
    assert np.all(strict[:2] <= HALF_ULP), strict[:2].max(axis=1)
    log.info(
        "%s krn.math, %d normal inputs, seed %d: worst ulp reciprocal %.3g, sqrt %.3g (both within 0.5), exp %.3g",
        level,
        COUNT,
        SEED,
        *strict.max(axis=1),
    )
    if len(kernels) == 1:  # the CPU refuses the fast kernel, so there is no fast row to bound
        return
    fast = ulp_error(evaluate(device, fast_ops, x), expected)
    bound = fast_bound(x)
    assert np.all(fast <= bound), (fast - bound).max(axis=1)
    log.info(
        "%s krn.fast.math, same inputs: worst ratio to its CUDA bound reciprocal %.3g, sqrt %.3g, exp %.3g",
        level,
        *(fast / bound).max(axis=1),
    )


def subnormal_case(device: host.Device, level: str, kernels: tuple[tuple[str, Kernel], ...]) -> None:
    x = np.tile(np.array([1e-40, 2.0**-149], np.float32), (3, 150))
    expected = exact(x[:, :2])
    log.info("%s subnormal inputs 1e-40, 2**-149; exact reciprocal=%s sqrt=%s exp=%s", level, *expected.tolist())
    for name, kernel_ in kernels:
        out = evaluate(device, kernel_, x)
        log.info(
            "%s %s on subnormal inputs: reciprocal=%s sqrt=%s", level, name, out[0, :2].tolist(), out[1, :2].tolist()
        )


def tiny_case(device: host.Device, level: str, kernels: tuple[tuple[str, Kernel], ...]) -> None:
    x = np.tile(np.array([0, 1, 4, 9], np.float32), (3, 75))
    log.info("%s input x=%s in each row: reciprocal, sqrt and exp", level, x[0, :4].tolist())
    for name, kernel_ in kernels:
        out = evaluate(device, kernel_, x)
        np.testing.assert_array_equal(out[1], np.tile([0, 1, 2, 3], 75))
        assert np.all(out[2, ::4] == 1.0), out[2, :4]
        log.info(
            "%s %s: reciprocal=%s sqrt=%s exp(0)=%s", level, name, out[0, :4].tolist(), out[1, :4].tolist(), out[2, 0]
        )


def amd_refusal() -> None:
    try:
        capture(fast_reciprocal, target=targets.AMD.of("gfx942"))
    except TargetError as error:
        assert "fast.math.recip is not available on gfx942" in str(error), str(error)
        log.info("[capture] gfx942 refuses fast.math.recip before any launch")
    else:
        raise AssertionError("expected TargetError")


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    names = check_signatures()
    log.info("[inspect] %d krn.fast.math names, each with the signature of its krn.math name", names)
    kernels = device_kernels(device, level)
    tiny_case(device, level, kernels)
    special_case(device, level, kernels)
    normal_case(device, level, kernels)
    subnormal_case(device, level, kernels)
    amd_refusal()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
