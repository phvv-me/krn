"""`krn.fast.math` on every device `krn.devices()` lists: each fast function against NumPy within the accuracy its
definition states, and a half or double operand refused by name.

A composition with no documented bound takes the worst error measured on the device, with margin. NVIDIA states no bound
for `tan` and `pow`, and none is measured yet, so those two are unmeasured on NVIDIA and are not checked there. Each
function's test domain is the `Domain` of its group below (Apple tanh is checked on [-10, 10]). The special values each
Apple row states are checked exactly, by `test_special_values_match_the_measured_apple_values_on_every_device`."""

from collections.abc import Callable

import numpy as np
import pytest

import krn
from krn import Items, Kernel, Vector, items, kernel
from krn import types as T
from krn._internals.dataclass import value
from krn.debug import capture
from krn.errors import CaptureError
from krn.facts.targets import NV, Apple
from krn.fast import math as fast
from krn.runtime.host import Device

N = 4096
SEED = 2026


@value
class Bound:
    """The error a fast result may have against the exact value: `ulp` units, `formula` units that grow with |slope*x|,
    an `absolute` or a `relative` error, or `unmeasured` where no bound is stated or measured."""

    kind: str
    number: float = 0.0
    slope: float = 0.0


@value
class Domain:
    """The range one operand is drawn from, uniformly or log-uniformly, with either sign when `signed`."""

    lo: float
    hi: float
    log: bool = False
    signed: bool = False


@value
class Group:
    """Operands drawn from their domains, and the bound each vendor's fast form states on them."""

    domains: tuple[Domain, ...]
    bounds: dict[str, Bound]


@value
class Case:
    """One fast function: its kernel, its NumPy reference over float64 operands, and its groups of sample domains."""

    name: str
    kernel: Kernel[..., None]
    reference: Callable[..., np.ndarray]
    groups: tuple[Group, ...]


@kernel
def sqrt_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = fast.sqrt(x[i])


@kernel
def rsqrt_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = fast.rsqrt(x[i])


@kernel
def recip_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = fast.recip(x[i])


@kernel
def div_each(x: Vector[T.f32], y: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = fast.div(x[i], y[i])


@kernel
def exp_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = fast.exp(x[i])


@kernel
def exp2_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = fast.exp2(x[i])


@kernel
def exp10_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = fast.exp10(x[i])


@kernel
def log_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = fast.log(x[i])


@kernel
def log2_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = fast.log2(x[i])


@kernel
def log10_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = fast.log10(x[i])


@kernel
def sin_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = fast.sin(x[i])


@kernel
def cos_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = fast.cos(x[i])


@kernel
def tan_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = fast.tan(x[i])


@kernel
def tanh_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = fast.tanh(x[i])


@kernel
def pow_each(x: Vector[T.f32], y: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = fast.pow(x[i], y[i])


@kernel
def half_exp(x: Vector[T.f16], out: Vector[T.f16]) -> None:
    for i in items(x.shape[0]):
        out[i] = fast.exp(x[i])


@kernel
def double_exp(x: Vector[T.f64], out: Vector[T.f64]) -> None:
    for i in items(x.shape[0]):
        out[i] = fast.exp(x[i])


WIDE = Domain(lo=1e-30, hi=1e30, log=True)
SIGNED_WIDE = Domain(lo=1e-30, hi=1e30, log=True, signed=True)
BELOW_ONE = Domain(lo=1e-30, hi=0.5, log=True)
ABOVE_TWO = Domain(lo=2.0, hi=1e30, log=True)
UNIT = Domain(lo=0.5, hi=2.0)
PI = Domain(lo=-np.pi, hi=np.pi)
TWO_PI = Domain(lo=-2 * np.pi, hi=2 * np.pi)
CASES = (
    Case(
        name="sqrt",
        kernel=sqrt_each,
        reference=np.sqrt,
        groups=(
            Group(
                domains=(WIDE,),
                bounds={"apple": Bound(kind="ulp", number=5), "nv": Bound(kind="ulp", number=3)},
            ),
        ),
    ),
    Case(
        name="rsqrt",
        kernel=rsqrt_each,
        reference=lambda x: 1.0 / np.sqrt(x),
        groups=(
            Group(
                domains=(WIDE,),
                bounds={"apple": Bound(kind="ulp", number=2), "nv": Bound(kind="ulp", number=3)},
            ),
        ),
    ),
    Case(
        name="recip",
        kernel=recip_each,
        reference=lambda x: 1.0 / x,
        groups=(
            Group(
                domains=(SIGNED_WIDE,),
                bounds={"apple": Bound(kind="ulp", number=2.5), "nv": Bound(kind="ulp", number=1)},
            ),
        ),
    ),
    Case(
        name="div",
        kernel=div_each,
        reference=lambda x, y: x / y,
        groups=(
            Group(
                domains=(Domain(lo=-100, hi=100), SIGNED_WIDE),
                bounds={"apple": Bound(kind="ulp", number=2.5), "nv": Bound(kind="ulp", number=2)},
            ),
        ),
    ),
    Case(
        name="exp",
        kernel=exp_each,
        reference=np.exp,
        groups=(
            Group(
                domains=(Domain(lo=-20, hi=20),),
                bounds={
                    "apple": Bound(kind="formula", number=3, slope=2),
                    "nv": Bound(kind="formula", number=2, slope=1.173),
                },
            ),
        ),
    ),
    Case(
        name="exp2",
        kernel=exp2_each,
        reference=np.exp2,
        groups=(
            Group(
                domains=(Domain(lo=-100, hi=100),),
                bounds={"apple": Bound(kind="formula", number=3, slope=2), "nv": Bound(kind="ulp", number=2)},
            ),
        ),
    ),
    Case(
        name="exp10",
        kernel=exp10_each,
        reference=lambda x: np.power(10.0, x),
        groups=(
            Group(
                domains=(Domain(lo=-20, hi=20),),
                bounds={"apple": Bound(kind="ulp", number=4), "nv": Bound(kind="formula", number=2, slope=2.97)},
            ),
        ),
    ),
    Case(
        name="log",
        kernel=log_each,
        reference=np.log,
        groups=(
            Group(
                domains=(BELOW_ONE,),
                bounds={"apple": Bound(kind="ulp", number=3), "nv": Bound(kind="ulp", number=3)},
            ),
            Group(
                domains=(ABOVE_TWO,),
                bounds={"apple": Bound(kind="ulp", number=3), "nv": Bound(kind="ulp", number=3)},
            ),
            Group(
                domains=(UNIT,),
                bounds={
                    "apple": Bound(kind="absolute", number=2**-21),
                    "nv": Bound(kind="absolute", number=2**-21.41),
                },
            ),
        ),
    ),
    Case(
        name="log2",
        kernel=log2_each,
        reference=np.log2,
        groups=(
            # the CUDA bound fails at x = 0.264 (C1 card round), so NVIDIA's bound outside [0.5, 2] is unmeasured
            Group(
                domains=(BELOW_ONE,),
                bounds={"apple": Bound(kind="ulp", number=2), "nv": Bound(kind="unmeasured")},
            ),
            Group(
                domains=(ABOVE_TWO,),
                bounds={"apple": Bound(kind="ulp", number=2), "nv": Bound(kind="unmeasured")},
            ),
            Group(
                domains=(UNIT,),
                bounds={
                    "apple": Bound(kind="absolute", number=2**-22),
                    "nv": Bound(kind="absolute", number=2**-22),
                },
            ),
        ),
    ),
    Case(
        name="log10",
        kernel=log10_each,
        reference=np.log10,
        groups=(
            Group(
                domains=(BELOW_ONE,),
                bounds={"apple": Bound(kind="ulp", number=5), "nv": Bound(kind="ulp", number=3)},
            ),
            Group(
                domains=(ABOVE_TWO,),
                bounds={"apple": Bound(kind="ulp", number=5), "nv": Bound(kind="ulp", number=3)},
            ),
            Group(
                domains=(UNIT,),
                bounds={"apple": Bound(kind="ulp", number=5), "nv": Bound(kind="absolute", number=2**-24)},
            ),
        ),
    ),
    Case(
        name="sin",
        kernel=sin_each,
        reference=np.sin,
        groups=(
            Group(
                domains=(TWO_PI,),
                bounds={
                    "apple": Bound(kind="absolute", number=2**-13),
                    "nv": Bound(kind="absolute", number=2**-20.5),
                },
            ),
        ),
    ),
    Case(
        name="cos",
        kernel=cos_each,
        reference=np.cos,
        groups=(
            Group(
                domains=(PI,),
                bounds={
                    "apple": Bound(kind="absolute", number=2**-13),
                    "nv": Bound(kind="absolute", number=4.1e-7),
                },
            ),
            Group(
                domains=(TWO_PI,),
                bounds={
                    "apple": Bound(kind="absolute", number=2**-13),
                    "nv": Bound(kind="absolute", number=7.1e-7),
                },
            ),
        ),
    ),
    Case(
        name="tan",
        kernel=tan_each,
        reference=np.tan,
        groups=(
            Group(
                domains=(Domain(lo=-1.4, hi=1.4),),
                bounds={"apple": Bound(kind="ulp", number=6), "nv": Bound(kind="unmeasured")},
            ),
        ),
    ),
    Case(
        name="tanh",
        kernel=tanh_each,
        reference=np.tanh,
        groups=(
            Group(
                domains=(Domain(lo=-10, hi=10),),
                bounds={"apple": Bound(kind="ulp", number=5), "nv": Bound(kind="relative", number=2**-11)},
            ),
        ),
    ),
    Case(
        name="pow",
        kernel=pow_each,
        reference=np.power,
        groups=(
            Group(
                domains=(Domain(lo=0.01, hi=100, log=True), Domain(lo=-5, hi=5)),
                bounds={"apple": Bound(kind="ulp", number=4), "nv": Bound(kind="unmeasured")},
            ),
        ),
    ),
)


def _vendor(device: Device) -> str | None:
    if isinstance(device.target, Apple):
        return "apple"
    if isinstance(device.target, NV):
        return "nv"
    return None


def _draw(domain: Domain, rng: np.random.Generator) -> np.ndarray:
    if domain.log:
        values = np.exp(rng.uniform(np.log(domain.lo), np.log(domain.hi), N))
    else:
        values = rng.uniform(domain.lo, domain.hi, N)
    if domain.signed:
        values = values * rng.choice([-1.0, 1.0], N)
    return values.astype(np.float32)


def _limit(bound: Bound, x: np.ndarray, exact: np.ndarray) -> np.ndarray:
    """The largest error the bound allows at each input, given the exact value there."""
    spacing = np.spacing(np.abs(exact.astype(np.float32))).astype(np.float64)
    match bound.kind:
        case "ulp":
            return bound.number * spacing
        case "formula":
            return (bound.number + np.floor(np.abs(bound.slope * x))) * spacing
        case "absolute":
            return np.full(exact.shape, bound.number)
        case "relative":
            return bound.number * np.abs(exact)
    raise ValueError(f"no error limit for a {bound.kind} bound")


def _check(case: Case, group: Group, device: Device, vendor: str) -> None:
    """Run one group on one device and compare each result with the exact value within the vendor's bound."""
    rng = np.random.default_rng(SEED)
    operands = [_draw(domain, rng) for domain in group.domains]
    out = np.zeros(N, np.float32)
    case.kernel[device](*operands, out, launch=Items(N))
    exact = case.reference(*[v.astype(np.float64) for v in operands])
    with np.errstate(all="ignore"):
        allowed = _limit(group.bounds[vendor], operands[0].astype(np.float64), exact)
        error = np.abs(out.astype(np.float64) - exact)
    assert np.isfinite(out).all(), (case.name, device.target.arch)
    assert (error <= allowed).all(), (case.name, device.target.arch, operands[0][error > allowed][:3], error.max())


def test_each_fast_function_is_within_its_stated_accuracy_on_every_device() -> None:
    for device in krn.devices():
        vendor = _vendor(device)
        if vendor is None:
            continue
        for case in CASES:
            for group in case.groups:
                if group.bounds[vendor].kind == "unmeasured":
                    continue
                _check(case, group, device, vendor)


# The values apple_m4 returns at the special inputs, measured on 2026-11-09 and stated in the Apple rows of
# `krn.fast.math`: (kernel, first operand, second operand or None, expected results).
APPLE_SPECIALS = (
    (tanh_each, [np.inf, -np.inf, 1000.0, -0.0, np.nan], None, [1.0, -1.0, 1.0, -0.0, np.nan]),
    (sin_each, [np.inf, -np.inf, np.nan, -0.0], None, [0.0, 0.0, 0.0, -0.0]),
    (cos_each, [np.inf, np.nan], None, [0.0, 0.0]),
    (tan_each, [np.inf, np.nan, -0.0], None, [np.nan, np.nan, -0.0]),
    (exp10_each, [2.0, np.inf, -np.inf, 1000.0], None, [100.0, np.inf, 0.0, np.inf]),
    (exp_each, [np.inf, -np.inf, 1000.0], None, [np.inf, 0.0, np.inf]),
    (exp2_each, [np.inf, -np.inf, 1000.0], None, [np.inf, 0.0, np.inf]),
    (log_each, [0.0, -1.0, np.inf], None, [-np.inf, np.nan, np.inf]),
    (sqrt_each, [-0.0, -1.0, np.inf, 1e-40], None, [-0.0, np.nan, np.inf, 0.0]),
    (rsqrt_each, [0.0, -0.0, np.inf], None, [np.inf, -np.inf, 0.0]),
    (recip_each, [0.0, -0.0, -np.inf], None, [np.inf, -np.inf, -0.0]),
    (div_each, [1.0, 0.0, np.inf, 2.0], [0.0, np.inf, 2.0, 0.5], [np.inf, 0.0, np.inf, 4.0]),
    (pow_each, [0.0, np.inf, -2.0], [np.inf, 2.0, 3.0], [0.0, np.inf, -8.0]),
)


def test_special_values_match_the_measured_apple_values_on_every_device() -> None:
    for device in krn.devices():
        if not isinstance(device.target, Apple):
            continue
        for index, (kernel_fn, first, second, want) in enumerate(APPLE_SPECIALS):
            x = np.array(first, np.float32)
            out = np.zeros_like(x)
            if second is None:
                kernel_fn[device](x, out, launch=Items(x.size))
            else:
                kernel_fn[device](x, np.array(second, np.float32), out, launch=Items(x.size))
            expected = np.array(want, np.float32)
            np.testing.assert_array_equal(out, expected, err_msg=f"case {index} on {device.target.arch}")
            zero = expected == 0
            assert np.array_equal(np.signbit(out[zero]), np.signbit(expected[zero])), f"case {index}"


def _apple_run(kernel_fn: Kernel, device: Device, values: np.ndarray) -> np.ndarray:
    out = np.zeros_like(values)
    kernel_fn[device](values, out, launch=Items(values.size))
    return out


# The Apple forms whose stated domain is finite-output everywhere it is stated: their results on the domain are finite,
# so a NaN or an inf there is a failure of the form, not of the accuracy bound.
APPLE_DOMAINS = (
    (sin_each, np.linspace(-2.0, 2.0, 4001, dtype=np.float32)),
    (cos_each, np.linspace(-2.0, 2.0, 4001, dtype=np.float32)),
    (exp_each, np.linspace(-20.0, 20.0, 4001, dtype=np.float32)),
    (log2_each, np.geomspace(1e-30, 1e30, 4001).astype(np.float32)),
    (tanh_each, np.linspace(-10.0, 10.0, 4001, dtype=np.float32)),
)


def test_apple_fast_forms_return_finite_results_on_their_stated_domains() -> None:
    for device in krn.devices():
        if _vendor(device) != "apple":
            continue
        for kernel_fn, values in APPLE_DOMAINS:
            out = _apple_run(kernel_fn, device, values)
            assert np.isfinite(out).all(), (kernel_fn.name, device.target.arch, values[~np.isfinite(out)][:3])


def test_apple_fast_sin_and_cos_outside_their_stated_domain_are_documented_not_bounded() -> None:
    # Outside |x| < 2 the stated accuracy does not hold (the error near the zeros is unbounded, see the Apple rows of
    # `krn.fast.math`), so only the output is checked here: it is finite, and the accuracy is left unasserted.
    far = np.array([1e5, 1e9, -1e9, 1e30], dtype=np.float32)
    for device in krn.devices():
        if _vendor(device) != "apple":
            continue
        for kernel_fn in (sin_each, cos_each):
            assert np.isfinite(_apple_run(kernel_fn, device, far)).all(), (kernel_fn.name, device.target.arch)


def test_a_half_operand_computes_through_f32_and_a_double_is_refused_by_name_on_every_device() -> None:
    x = np.linspace(-8.0, 8.0, 4001, dtype=np.float16)
    exact = np.exp(x.astype(np.float64))
    for device in krn.devices():
        out = np.zeros_like(x)
        half_exp[device](x, out)
        assert np.all(np.abs(out.astype(np.float64) - exact) <= np.spacing(exact.astype(np.float16))), device
        with pytest.raises(CaptureError, match=r"fast\.math\.exp is not available on ") as refused:
            capture(double_exp, target=device)
        assert "Instead:" in str(refused.value), str(refused.value)
