"""ULP accuracy of the transcendental functions on every device `krn.devices()` lists. A result is measured against its
float64 reference, in units of the float32 spacing at that reference, over references in the normal range. The metric is
unrounded: the error is measured against the float64 value itself, not against its float32 rounding (manager ruling,
2026-11-13), so a stated figure is a fraction of a unit and only this measure reproduces it. The stated
figures are fractions (0.82, 1.53, 1.68), which only this unrounded measure can reproduce: a reference rounded to
float32 reads whole units.

N4 (fast-math bounds): each `krn.fast.math` function over a structured sweep of float32 patterns. Its bound is the `ulp`
of its Approximation constant, read from krn; a function whose constant is absent has its maximum logged and no claim.
On Apple a row whose definition says it prints the precise form must equal the strict function bit for bit. A target
with no approximate form refuses a fast name by name, or resolves it to the exact (IEEE) implementation, which satisfies
the fast contract (an upper bound on error); a resolution is visible in explain(), whose decisions must name the
fallback ("exact implementation used"), and the result must equal the strict function bit for bit (manager ruling,
2026-11-13).

N5 (libm accuracy): each strict `krn.math` function over a seeded float32 sample and the structured sweep, its ULP
histogram logged per target,
and its maximum asserted against the figure its docstring or the roadmap states for that function on that target. A
function with no stated figure on a target has its maximum logged and no claim.
"""

import logging

import numpy as np
from scipy import special

import krn
from krn import Items, Vector, items, kernel
from krn import math as kmath
from krn import types as T
from krn._internals.operation import approximation
from krn.errors import TargetError
from krn.facts.targets import CPU, Apple
from krn.fast import math as fast

log = logging.getLogger(__name__)

SEED = 20261113
SAMPLE = 1 << 22
STRIDE = 1 << 10
EDGE = 1 << 12
BINS = 10
TINY = float(np.finfo(np.float32).tiny)
FLT_MAX = float(np.finfo(np.float32).max)


@kernel
def fast_sqrt(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = fast.sqrt(x[i])


@kernel
def fast_rsqrt(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = fast.rsqrt(x[i])


@kernel
def fast_recip(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = fast.recip(x[i])


@kernel
def fast_div(x: Vector[T.f32], y: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = fast.div(x[i], y[i])


@kernel
def fast_exp(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = fast.exp(x[i])


@kernel
def fast_exp2(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = fast.exp2(x[i])


@kernel
def fast_exp10(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = fast.exp10(x[i])


@kernel
def fast_log(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = fast.log(x[i])


@kernel
def fast_log2(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = fast.log2(x[i])


@kernel
def fast_log10(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = fast.log10(x[i])


@kernel
def fast_sin(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = fast.sin(x[i])


@kernel
def fast_cos(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = fast.cos(x[i])


@kernel
def fast_tan(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = fast.tan(x[i])


@kernel
def fast_tanh(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = fast.tanh(x[i])


@kernel
def fast_pow(x: Vector[T.f32], y: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = fast.pow(x[i], y[i])


@kernel
def strict_sqrt(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = kmath.sqrt(x[i])


@kernel
def strict_rsqrt(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = kmath.rsqrt(x[i])


@kernel
def strict_recip(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = kmath.recip(x[i])


@kernel
def strict_div(x: Vector[T.f32], y: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = kmath.div(x[i], y[i])


@kernel
def strict_exp(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = kmath.exp(x[i], method="precise")


@kernel
def strict_exp2(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = kmath.exp2(x[i])


@kernel
def strict_exp10(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = kmath.exp10(x[i])


@kernel
def strict_log(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = kmath.log(x[i], method="precise")


@kernel
def strict_log2(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = kmath.log2(x[i])


@kernel
def strict_log10(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = kmath.log10(x[i])


@kernel
def strict_sin(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = kmath.sin(x[i], method="precise")


@kernel
def strict_cos(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = kmath.cos(x[i])


@kernel
def strict_tan(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = kmath.tan(x[i])


@kernel
def strict_tanh(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = kmath.tanh(x[i], method="precise")


@kernel
def strict_pow(x: Vector[T.f32], y: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = kmath.pow(x[i], y[i])


@kernel
def strict_erf(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = kmath.erf(x[i], method="precise")


FAST = {
    "sqrt": fast_sqrt, "rsqrt": fast_rsqrt, "recip": fast_recip, "div": fast_div, "exp": fast_exp,
    "exp2": fast_exp2, "exp10": fast_exp10, "log": fast_log, "log2": fast_log2, "log10": fast_log10,
    "sin": fast_sin, "cos": fast_cos, "tan": fast_tan, "tanh": fast_tanh, "pow": fast_pow,
}  # fmt: skip
STRICT = {
    "sqrt": strict_sqrt, "rsqrt": strict_rsqrt, "recip": strict_recip, "div": strict_div, "exp": strict_exp,
    "exp2": strict_exp2, "exp10": strict_exp10, "log": strict_log, "log2": strict_log2, "log10": strict_log10,
    "sin": strict_sin, "cos": strict_cos, "tan": strict_tan, "tanh": strict_tanh, "pow": strict_pow,
    "erf": strict_erf,
}  # fmt: skip
REFERENCE = {
    "sqrt": np.sqrt, "rsqrt": lambda x: 1.0 / np.sqrt(x), "recip": lambda x: 1.0 / x, "div": np.divide,
    "exp": np.exp, "exp2": np.exp2, "exp10": lambda x: np.power(10.0, x), "log": np.log, "log2": np.log2,
    "log10": np.log10, "sin": np.sin, "cos": np.cos, "tan": np.tan, "tanh": np.tanh, "pow": np.power,
    "erf": special.erf,
}  # fmt: skip
BINARY = frozenset({"div", "pow"})
LIBM = ("exp", "log", "sin", "cos", "tanh", "erf", "rsqrt", "pow")

# The figures a docstring or the roadmap states, per function and vendor, in ULP, as printed. The Apple figures are the
# exhaustive measurements of math-coverage R4 (exp, log, tanh, pow), of the erf docstring and of the sin docstring. The
# CPU figures are sampled worst cases from the docstrings, except sin, which is exhaustive; cos, tanh and pow state none
# on CPU. The NVIDIA figures are the exhaustive precise-form measurements of card round C6 (math-coverage, 2026-11-09);
# no NVIDIA device runs here.
STATED = {
    ("exp", "apple"): "2.0",  # roadmap/01-language/math-coverage.md, R4 exhaustive on M4 Pro
    ("log", "apple"): "3.0",
    ("sin", "apple"): "3.45",  # math/__init__.py, sin docstring: exhaustive on apple_m4
    ("pow", "apple"): "2.0",  # R4, 50M pairs
    ("erf", "apple"): "1.68",  # math/__init__.py, erf docstring, exhaustive over float32 on apple_m4
    ("exp", "cpu"): "0.514",  # math/__init__.py, exp docstring, sampled on neon
    ("log", "cpu"): "0.81",  # math/__init__.py, log docstring: the host's logf, 0.554 on neon and 0.808 on avx2
    ("sin", "cpu"): "0.8458",  # math/__init__.py, sin docstring: exhaustive on neon, the host libm's sinf
    ("rsqrt", "cpu"): "0.5",  # math/__init__.py, rsqrt docstring: one Newton step on the exact residual
    ("exp", "nv"): "1.93",  # roadmap/01-language/math-coverage.md, card round C6, exhaustive
    ("log", "nv"): "0.86",
    ("sin", "nv"): "1.50",
    ("cos", "nv"): "1.51",
    ("rsqrt", "nv"): "1.49",
}


def stated_bound(printed: str) -> float:
    """A printed figure compared at its printed precision: the figure plus half of its last printed digit."""
    return float(printed) + 0.5 * 10 ** -len(printed.partition(".")[2])


def structured() -> np.ndarray:
    """Every STRIDE-th float32 bit pattern over the whole range, and the first and last EDGE patterns of each of the 256
    binades, where a range reduction changes branch."""
    strided = np.arange(0, 1 << 32, STRIDE, dtype=np.uint64)
    binade = np.arange(256, dtype=np.uint64)[:, None] << 23
    head = (binade + np.arange(EDGE, dtype=np.uint64)).ravel()
    tail = (binade + (1 << 23) - EDGE + np.arange(EDGE, dtype=np.uint64)).ravel()
    return np.unique(np.concatenate([strided, head, tail])).astype(np.uint32).view(np.float32)


def patterns(rng: np.random.Generator, high: int = 1 << 32) -> np.ndarray:
    """SAMPLE seeded float32 bit patterns below `high`, so `1 << 31` draws only non-negative values."""
    return rng.integers(0, high, SAMPLE, dtype=np.uint32).view(np.float32)


def libm_operands(name: str, rng: np.random.Generator) -> tuple[np.ndarray, ...]:
    """The seeded float32 operands of one libm function, then the structured sweep, where a stated maximum is measured
    at its worst input: values over each function's useful range, and bit patterns over the whole range for the rest."""
    sweep = structured()
    match name:
        case "exp":
            return (np.concatenate([rng.uniform(-87.0, 88.0, SAMPLE).astype(np.float32), sweep]),)
        case "log":
            return (np.concatenate([np.exp2(rng.uniform(-126.0, 127.0, SAMPLE)).astype(np.float32), sweep]),)
        case "rsqrt":
            return (np.concatenate([patterns(rng, 1 << 31), sweep]),)
        case "pow":
            x = np.concatenate([np.exp2(rng.uniform(-20.0, 20.0, SAMPLE)).astype(np.float32), sweep])
            y = np.concatenate([rng.uniform(-8.0, 8.0, SAMPLE).astype(np.float32), np.roll(sweep, sweep.size // 3)])
            return (x, y)
        case _:
            return (np.concatenate([patterns(rng), sweep]),)


def normal_or_zero(x: np.ndarray) -> np.ndarray:
    """Finite operands that are zero or normal: a flushing target reads a subnormal operand as zero, out of bound."""
    return np.isfinite(x) & ((np.abs(x) >= TINY) | (x == 0))


def normal_result(exact: np.ndarray) -> np.ndarray:
    """Exact results that are normal and representable in float32, the range each stated figure covers."""
    return (np.abs(exact) >= TINY) & (np.abs(exact) <= FLT_MAX)


def ulp_error(got: np.ndarray, exact: np.ndarray) -> np.ndarray:
    """The distance from `got` to the float64 `exact`, in units of the float32 spacing at `exact`; NaN is infinite."""
    _, exponent = np.frexp(np.abs(exact))
    with np.errstate(all="ignore"):
        error = np.abs(got.astype(np.float64) - exact) / np.ldexp(1.0, exponent - 24)
    return np.where(np.isnan(error), np.inf, error)


def histogram(error: np.ndarray) -> list[int]:
    """Counts of ULP errors in the unit bins 0 to BINS - 2, and in BINS - 1 for every error from BINS - 1 upward."""
    return np.bincount(np.minimum(np.floor(error), BINS - 1).astype(np.int64), minlength=BINS).tolist()


def same_bits(a: np.ndarray, b: np.ndarray) -> bool:
    """Whether two float32 arrays hold the same bit patterns, with every NaN read as one pattern."""
    canonical = np.uint32(0x7FC00000)
    return bool(
        np.array_equal(
            np.where(np.isnan(a), canonical, a.view(np.uint32)), np.where(np.isnan(b), canonical, b.view(np.uint32))
        )
    )


def run_or_refuse(kern, device, name: str, *arrays: np.ndarray) -> np.ndarray | None:
    """The float32 result of `kern` on `device`, or None where the target refuses `name` by name, which is asserted to
    name the function and to give its way out."""
    out = np.zeros_like(arrays[0])
    try:
        kern[device](*arrays, out, launch=Items(arrays[0].size))
    except TargetError as error:
        assert name in str(error) and "Instead:" in str(error), str(error)
        return None
    return out


def stated_ulp(name: str, device) -> float | None:
    """The Approximation constant's bound for `fast.<name>` on the device's target, or None where it states none."""
    found = approximation(f"fast.{name}", device.target)
    return None if found is None else found.ulp


def vendor_of(device) -> str:
    if isinstance(device.target, Apple):
        return "apple"
    return "cpu" if isinstance(device.target, CPU) else device.target.vendor


def test_fast_forms_without_an_approximate_form_refuse_or_resolve_and_say_so() -> None:
    xs = np.linspace(0.25, 2.0, 64, dtype=np.float32)
    ys = np.linspace(1.0, 3.0, 64, dtype=np.float32)
    for device in krn.devices():
        if device.target.prints_fast_form:
            continue
        for name in FAST:
            args = (xs, ys)[: 2 if name in BINARY else 1]
            got = run_or_refuse(FAST[name], device, name, *args)
            if got is None:
                log.info("fast.%s refused by name on %s", name, device.target.arch)
                continue
            precise = run_or_refuse(STRICT[name], device, name, *args)
            assert precise is not None and same_bits(got, precise), (name, device.target.arch)
            out = krn.empty(xs.size, dtype=T.f32, device=device)  # the device arrays place the plan on this device
            explanation = FAST[name].explain(*(krn.tensor(a, device=device) for a in args), out)
            decided = " ".join(part for row in explanation.decisions for part in row)
            assert "exact implementation used" in decided, (name, device.target.arch, decided)
            log.info("fast.%s resolved to the exact implementation on %s, named in explain()", name, device.target.arch)


def test_fast_forms_are_within_their_stated_bound_on_every_device() -> None:
    xs = structured()
    ys = np.roll(xs, xs.size // 3)
    for device in krn.devices():
        for name in FAST:
            args = (xs, ys)[: 2 if name in BINARY else 1]
            got = run_or_refuse(FAST[name], device, name, *args)
            if got is None:
                continue
            with np.errstate(all="ignore"):
                exact = REFERENCE[name](*(a.astype(np.float64) for a in args))
                valid = normal_result(exact) & np.logical_and.reduce([normal_or_zero(a) for a in args])
            error = ulp_error(got[valid], exact[valid])
            bound = stated_ulp(name, device)
            worst = int(np.argmax(error))
            log.info(
                "fast.%s on %s: n=%d max=%.3f ulp, bound %s, histogram %s",
                name, device.target.arch, error.size, error.max(),
                "none stated" if bound is None else f"{bound}", histogram(error),
            )  # fmt: skip
            if bound is not None:
                assert error.max() <= bound, (name, device.target.arch, args[0][valid][worst], error.max())
            if isinstance(device.target, Apple) and approximation(f"fast.{name}", device.target) is None:
                strict = run_or_refuse(STRICT[name], device, name, *args)
                assert strict is not None and same_bits(got, strict), f"fast.{name} is not the precise form on apple_m4"


def test_libm_ulp_histograms_and_stated_bounds_on_every_device() -> None:
    failures = []
    for device in krn.devices():
        vendor = vendor_of(device)
        for name in LIBM:
            args = libm_operands(name, np.random.default_rng(SEED))
            got = run_or_refuse(STRICT[name], device, name, *args)
            if got is None:
                continue
            with np.errstate(all="ignore"):
                exact = REFERENCE[name](*(a.astype(np.float64) for a in args))
                valid = normal_result(exact) & np.logical_and.reduce([normal_or_zero(a) for a in args])
            error = ulp_error(got[valid], exact[valid])
            versioned = kmath.tanh.bound(device.target, T.f32, "precise") if name == "tanh" else None
            stated = STATED.get((name, vendor), None if versioned is None else str(versioned))
            log.info(
                "%s on %s: n=%d max=%.5f ulp, stated %s, histogram %s",
                name, device.target.arch, error.size, error.max(),
                "none" if stated is None else f"{stated}", histogram(error),
            )  # fmt: skip
            if stated is not None and error.max() > stated_bound(stated):
                worst = int(np.argmax(error))
                failures.append(
                    f"{name} on {device.target.arch}: max {error.max():.5f} ulp above stated {stated}, "
                    f"at x = {args[0][valid][worst]!r}"
                )
    assert not failures, failures
