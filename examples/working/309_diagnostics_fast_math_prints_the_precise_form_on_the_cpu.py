"""Fast math runs on every device: a CPU has no approximate form, so it prints the precise function of the same name

`fast.math.sqrt`, `exp`, `recip` and `div` run on each device and agree with float64 within 2**-20 relative. An NVIDIA
card or the Apple GPU prints its approximate form. The CPU target neon has none, so it prints the precise strict
function, and the bound its CPU row states, 0.5 ULP for sqrt, recip and div, is checked here in ULP. `math.dp4a` runs on
each device too: one NVIDIA instruction or four byte products elsewhere, matching Python integers with the sum
wrapped to 32 bits. The Apple GPU emits dp4a as a sequence and says so with a PerformanceWarning, which is expected.

Milestone: 4
Topics: diagnostics, fast math, the CPU fallback, dp4a, targets
Needs: 305_diagnostics_read_compile_errors
"""

import logging

import numpy as np

import krn
import krn.fast.math as fast_math
import krn.math as math
from krn import Vector, items, kernel
from krn import types as T

log = logging.getLogger("309_diagnostics_fast_math_prints_the_precise_form_on_the_cpu")
SEED = 0
TOLERANCE = 2**-20
CPU_ULP = 0.5  # the bound the CPU row of fast.math sqrt, recip and div states, measured on neon


@kernel
def dot4(a: Vector[T.i32], b: Vector[T.i32], c: Vector[T.i32], out: Vector[T.i32]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.dp4a(a[i], b[i], c[i])


@kernel
def root(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = fast_math.sqrt(x[i])


@kernel
def exponential(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = fast_math.exp(x[i])


@kernel
def reciprocal(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = fast_math.recip(x[i])


@kernel
def quotient(x: Vector[T.f32], y: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = fast_math.div(x[i], y[i])


def dp4a_oracle(a: int, b: int, c: int) -> int:
    """`c` plus the four signed byte products of `a` and `b`, wrapped to a signed 32-bit word."""
    total = c
    for lane in range(4):
        x, y = (a >> (8 * lane)) & 0xFF, (b >> (8 * lane)) & 0xFF
        x, y = x - 256 if x >= 128 else x, y - 256 if y >= 128 else y
        total += x * y
    return (total + 2**31) % 2**32 - 2**31


def random_words(rng: np.random.Generator, count: int) -> np.ndarray:
    """Seeded 32-bit words, signed, so the byte products take both signs."""
    return rng.integers(-(2**31), 2**31, count, dtype=np.int32)


def ulps(got: np.ndarray, exact: np.ndarray) -> np.ndarray:
    """The distance from `got` to the float64 `exact`, in units of the float32 spacing at `exact`."""
    _, exponent = np.frexp(np.abs(exact))
    return np.abs(got.astype(np.float64) - exact) / np.ldexp(1.0, exponent - 24)


def main() -> None:
    for device in krn.devices():
        check(device)


def check(device: krn.host.Device) -> None:
    level = f"[device {device.target.arch}]"
    rng = np.random.default_rng(SEED)
    a = np.concatenate([np.array([0x7F7F7F7F, -1, -(2**31)], np.int32), random_words(rng, 300)])
    b = np.concatenate([np.array([0x7F7F7F7F, -1, -(2**31)], np.int32), random_words(rng, 300)])
    c = np.concatenate([np.array([2**31 - 1, 0, 0], np.int32), random_words(rng, 300)])
    expected = [dp4a_oracle(int(x), int(y), int(z)) for x, y, z in zip(a, b, c, strict=True)]
    out = np.zeros(a.size, np.int32)
    dot4[device](a, b, c, out)
    assert out.tolist() == expected, [hex(v) for v in out[:3]]
    log.info("%s math.dp4a on the lanes: %d words agree with the byte-product oracle", level, a.size)

    xs = np.linspace(0.5, 3.0, 257, dtype=np.float32)
    es = np.linspace(-1.0, 1.0, 257, dtype=np.float32)
    ys = xs[::-1].copy()
    roots = np.zeros_like(xs)
    root[device](xs, roots)
    exact_roots = np.sqrt(xs.astype(np.float64))
    np.testing.assert_allclose(roots, exact_roots, rtol=TOLERANCE)
    exps = np.zeros_like(es)
    exponential[device](es, exps)
    np.testing.assert_allclose(exps, np.exp(es.astype(np.float64)), rtol=TOLERANCE)
    recips = np.zeros_like(xs)
    reciprocal[device](xs, recips)
    exact_recips = 1.0 / xs.astype(np.float64)
    np.testing.assert_allclose(recips, exact_recips, rtol=TOLERANCE)
    quotients = np.zeros_like(xs)
    quotient[device](xs, ys, quotients)
    exact_quotients = xs.astype(np.float64) / ys
    np.testing.assert_allclose(quotients, exact_quotients, rtol=TOLERANCE)
    log.info("%s fast.math sqrt, exp, recip and div run here and agree with float64 within 2**-20", level)

    if device.target.vendor == "cpu":
        for name, got, exact in (
            ("sqrt", roots, exact_roots),
            ("recip", recips, exact_recips),
            ("div", quotients, exact_quotients),
        ):
            assert ulps(got, exact).max() <= CPU_ULP, name
        log.info("%s on the CPU, fast.math sqrt, recip and div agree with float64 within their stated 0.5 ULP", level)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
