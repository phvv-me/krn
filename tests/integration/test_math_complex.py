"""Complex values on every device `krn.devices()` lists: the operators, the parts and each function of `krn.math` that
is closed over the complex numbers.

`c64` runs wherever `f32` does. `c128` runs where the target has FLOAT64 and is refused by name where it lacks it. The
operators are checked against the same formulas in NumPy's real arithmetic, part by part and bit for bit. A function is
checked against NumPy's complex128 result of the same operands, with its error counted in units of the last place of
the larger part of that result; the bound of each function is its measured error on the devices of 2026-11-16 with
room for another target's libm. A complex128 result has no wider NumPy type, so its reference is mpmath at 40 digits.
Branch cuts and infinities are checked against C99 Annex G, which NumPy's own library does not follow everywhere. The
values at the ends of a type are exact ones, by mpmath at 60 digits, and a target that flushes subnormals is not asked
for one."""

import mpmath
import numpy as np
import pytest

import krn
from krn import Feature, Vector, items, kernel, math
from krn import types as T
from krn.errors import TargetError

# NumPy's name of each function, and the largest error in units of the last place that a device may show
FUNCTIONS = {
    "sqrt": (np.sqrt, 4), "exp": (np.exp, 8), "expm1": (np.expm1, 12), "exp2": (np.exp2, 8), "log": (np.log, 12),
    "log2": (np.log2, 12), "log10": (np.log10, 12), "log1p": (np.log1p, 12), "sin": (np.sin, 12), "cos": (np.cos, 12),
    "tan": (np.tan, 24), "sinh": (np.sinh, 12), "cosh": (np.cosh, 12), "tanh": (np.tanh, 24), "asin": (np.arcsin, 12),
    "acos": (np.arccos, 12), "atan": (np.arctan, 12), "asinh": (np.arcsinh, 12), "acosh": (np.arccosh, 12),
    "atanh": (np.arctanh, 12), "square": (np.square, 4), "recip": (np.reciprocal, 4), "sign": (np.sign, 6),
    "conj": (np.conj, 0), "round": (np.round, 0), "exp10": (lambda z: 10.0**z, 24),
    "sinpi": (lambda z: np.sin(np.pi * z), 24), "cospi": (lambda z: np.cos(np.pi * z), 24),
    "tanpi": (lambda z: np.tan(np.pi * z), 24), "sinc": (np.sinc, 24), "deg2rad": (lambda z: z * (np.pi / 180), 2),
    "rad2deg": (lambda z: z * (180 / np.pi), 2), "rsqrt": (lambda z: 1 / np.sqrt(z), 8),
    "cosm1": (lambda z: -2 * np.sin(z / 2) ** 2, 16),
}  # fmt: skip
PI, INF, NAN = np.pi, np.inf, np.nan
ACOSH_2, ATANH_HALF = 1.3169578969248166, 0.5493061443340549  # acosh(2), and atanh(1 / 2), the real part of atanh(2)
Z = complex
# operand, then the value C99 Annex G gives: each side of a branch cut, and the infinities
CUTS = {
    "sqrt": [
        (Z(-4, 0.0), Z(0, 2)),
        (Z(-4, -0.0), Z(0, -2)),
        (Z(-INF, 1), Z(0, INF)),
        (Z(1, INF), Z(INF, INF)),
    ],
    "log": [(Z(-1, 0.0), Z(0, PI)), (Z(-1, -0.0), Z(0, -PI)), (Z(0, 0), Z(-INF, 0))],
    "asin": [(Z(2, 0.0), Z(PI / 2, ACOSH_2)), (Z(2, -0.0), Z(PI / 2, -ACOSH_2))],
    "acos": [(Z(2, 0.0), Z(0, -ACOSH_2)), (Z(2, -0.0), Z(0, ACOSH_2))],
    "atanh": [
        (Z(2, 0.0), Z(ATANH_HALF, PI / 2)),
        (Z(2, -0.0), Z(ATANH_HALF, -PI / 2)),
        (Z(1, 0), Z(INF, 0)),
        (Z(INF, 1), Z(0, PI / 2)),
    ],
    "acosh": [(Z(-2, 0.0), Z(ACOSH_2, PI)), (Z(-2, -0.0), Z(ACOSH_2, -PI)), (Z(-INF, 1), Z(INF, PI))],
    "asinh": [(Z(0.0, 2), Z(ACOSH_2, PI / 2)), (Z(-0.0, 2), Z(-ACOSH_2, PI / 2)), (Z(INF, INF), Z(INF, PI / 4))],
    "atan": [(Z(0.0, 2), Z(PI / 2, ATANH_HALF)), (Z(-0.0, 2), Z(-PI / 2, ATANH_HALF))],
    "exp": [(Z(-INF, 1), Z(0, 0)), (Z(INF, 0), Z(INF, 0)), (Z(1, 0), Z(np.e, 0))],
    "tanh": [(Z(INF, 1), Z(1, 0)), (Z(-INF, NAN), Z(-1, 0))],
    "sign": [(Z(0, 0), Z(0, 0)), (Z(INF, 3), Z(1, 0)), (Z(2, -INF), Z(0, -1))],
}
TOP, LEAST = float(np.finfo(np.float32).max), 2.0**-149  # the largest and the smallest float32
# a case of `ENDS` whose float32 route holds a subnormal value though its operand and its result do not: 1 / TOP
THROUGH_SUBNORMAL = {("sinc", complex(0.0, TOP))}
COSH_2PI, SINH_2PI = 267.74676148374822, 267.7448940410165
# operand, then its exact value: where an intermediate would leave the type though the result stays in it, the zeros
# of sin and cos of pi x, and the sign of each zero. A part past the type is an infinity of the type.
ENDS = {
    "sqrt": [(Z(2.0**102, 2.0**-80), Z(2.0**51, 2.0**-132)), (Z(-(2.0**102), 2.0**-80), Z(2.0**-132, 2.0**51))],
    "log": [(Z(LEAST, LEAST), Z(-102.93235631315188, PI / 4)), (Z(TOP, TOP), Z(89.06941264234833, PI / 4))],
    "log1p": [(Z(TOP, TOP), Z(89.06941264234833, PI / 4))],
    "atanh": [(Z(TOP, TOP), Z(1.4693680261090186e-39, PI / 2))],
    "exp": [(Z(180, 2.0**-140), Z(1.4893842007818384e78, 1.0685807581927604e36))],
    "exp2": [(Z(0.0, 100000), Z(0.18742842183390215, -0.9822782633698319))],
    "exp10": [(Z(0.0, 100000), Z(0.18703550038761558, -0.9823531552322486))],
    "sin": [
        (Z(2.0**-100, 100), Z(10602752609165.978, 1.3440585709080677e43)),
        (Z(2.0**-140, 180), Z(5.342903790963802e35, 7.446921003909192e77)),
    ],
    "cos": [
        (Z(2.0**-100, 100), Z(1.3440585709080677e43, -10602752609165.978)),
        (Z(2.0**-140, 180), Z(7.446921003909192e77, -5.342903790963802e35)),
    ],
    "cosm1": [
        (Z(2.0**-100, 100), Z(1.3440585709080677e43, -10602752609165.978)),
        (Z(1, 0.5), Z(-0.39074109084220577, -0.4384865798925953)),
    ],
    "sinpi": [
        (Z(1, 0.0), Z(0.0, -0.0)),
        (Z(-1, 0.0), Z(-0.0, -0.0)),
        (Z(0.5, 2), Z(COSH_2PI, 0.0)),
        (Z(3, 2), Z(0.0, -SINH_2PI)),
        (Z(0.0, 2000), Z(0.0, INF)),
        (Z(0.0, TOP), Z(0.0, INF)),
        (Z(0.0, 2.0**28), Z(0.0, INF)),
        (Z(0.0, 2.0**31), Z(0.0, INF)),
    ],
    "cospi": [(Z(0.5, 2), Z(0.0, -SINH_2PI)), (Z(1, 0.0), Z(-1, -0.0)), (Z(0.0, 2000), Z(INF, -0.0))],
    "tanpi": [
        (Z(0.5, 1), Z(0.0, 1.0037418731973213)),
        (Z(-0.5, 1), Z(-0.0, 1.0037418731973213)),
        (Z(2.5, -0.25), Z(0.0, -1.524868618822064)),
        (Z(0.5, 0.0), Z(INF, 0.0)),
        (Z(0.25, 15), Z(2.342822468469991e-41, 1.0)),
    ],
    "sinc": [
        (Z(2.0**-20, 0.0), Z(0.9999999999985039, -0.0)),
        (Z(LEAST, 0.0), Z(1, -0.0)),
        (Z(0.0, 2000), Z(INF, 0.0)),
        (Z(0.25, 2000), Z(INF, -INF)),
        (Z(0.0, TOP), Z(INF, 0.0)),
    ],
    "rsqrt": [(Z(INF, INF), Z(0.0, -0.0)), (Z(INF, 1), Z(0.0, -0.0))],
}


@kernel
def sqrt_of[C: T.cfp](a: Vector[C], out: Vector[C]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.sqrt(a[i])


@kernel
def exp_of[C: T.cfp](a: Vector[C], out: Vector[C]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.exp(a[i])


@kernel
def expm1_of[C: T.cfp](a: Vector[C], out: Vector[C]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.expm1(a[i])


@kernel
def exp2_of[C: T.cfp](a: Vector[C], out: Vector[C]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.exp2(a[i])


@kernel
def log_of[C: T.cfp](a: Vector[C], out: Vector[C]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.log(a[i])


@kernel
def log2_of[C: T.cfp](a: Vector[C], out: Vector[C]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.log2(a[i])


@kernel
def log10_of[C: T.cfp](a: Vector[C], out: Vector[C]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.log10(a[i])


@kernel
def log1p_of[C: T.cfp](a: Vector[C], out: Vector[C]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.log1p(a[i])


@kernel
def sin_of[C: T.cfp](a: Vector[C], out: Vector[C]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.sin(a[i])


@kernel
def cos_of[C: T.cfp](a: Vector[C], out: Vector[C]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.cos(a[i])


@kernel
def tan_of[C: T.cfp](a: Vector[C], out: Vector[C]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.tan(a[i])


@kernel
def sinh_of[C: T.cfp](a: Vector[C], out: Vector[C]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.sinh(a[i])


@kernel
def cosh_of[C: T.cfp](a: Vector[C], out: Vector[C]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.cosh(a[i])


@kernel
def tanh_of[C: T.cfp](a: Vector[C], out: Vector[C]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.tanh(a[i])


@kernel
def asin_of[C: T.cfp](a: Vector[C], out: Vector[C]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.asin(a[i])


@kernel
def acos_of[C: T.cfp](a: Vector[C], out: Vector[C]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.acos(a[i])


@kernel
def atan_of[C: T.cfp](a: Vector[C], out: Vector[C]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.atan(a[i])


@kernel
def asinh_of[C: T.cfp](a: Vector[C], out: Vector[C]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.asinh(a[i])


@kernel
def acosh_of[C: T.cfp](a: Vector[C], out: Vector[C]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.acosh(a[i])


@kernel
def atanh_of[C: T.cfp](a: Vector[C], out: Vector[C]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.atanh(a[i])


@kernel
def square_of[C: T.cfp](a: Vector[C], out: Vector[C]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.square(a[i])


@kernel
def recip_of[C: T.cfp](a: Vector[C], out: Vector[C]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.recip(a[i])


@kernel
def sign_of[C: T.cfp](a: Vector[C], out: Vector[C]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.sign(a[i])


@kernel
def conj_of[C: T.cfp](a: Vector[C], out: Vector[C]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.conj(a[i])


@kernel
def round_of[C: T.cfp](a: Vector[C], out: Vector[C]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.round(a[i])


@kernel
def exp10_of[C: T.cfp](a: Vector[C], out: Vector[C]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.exp10(a[i])


@kernel
def sinpi_of[C: T.cfp](a: Vector[C], out: Vector[C]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.sinpi(a[i])


@kernel
def cospi_of[C: T.cfp](a: Vector[C], out: Vector[C]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.cospi(a[i])


@kernel
def tanpi_of[C: T.cfp](a: Vector[C], out: Vector[C]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.tanpi(a[i])


@kernel
def sinc_of[C: T.cfp](a: Vector[C], out: Vector[C]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.sinc(a[i])


@kernel
def deg2rad_of[C: T.cfp](a: Vector[C], out: Vector[C]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.deg2rad(a[i])


@kernel
def rad2deg_of[C: T.cfp](a: Vector[C], out: Vector[C]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.rad2deg(a[i])


@kernel
def rsqrt_of[C: T.cfp](a: Vector[C], out: Vector[C]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.rsqrt(a[i])


@kernel
def cosm1_of[C: T.cfp](a: Vector[C], out: Vector[C]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.cosm1(a[i])


KERNELS = {
    "sqrt": sqrt_of, "exp": exp_of, "expm1": expm1_of, "exp2": exp2_of, "log": log_of, "log2": log2_of,
    "log10": log10_of, "log1p": log1p_of, "sin": sin_of, "cos": cos_of, "tan": tan_of, "sinh": sinh_of,
    "cosh": cosh_of, "tanh": tanh_of, "asin": asin_of, "acos": acos_of, "atan": atan_of, "asinh": asinh_of,
    "acosh": acosh_of, "atanh": atanh_of, "square": square_of, "recip": recip_of, "sign": sign_of, "conj": conj_of,
    "round": round_of, "exp10": exp10_of, "sinpi": sinpi_of, "cospi": cospi_of, "tanpi": tanpi_of, "sinc": sinc_of,
    "deg2rad": deg2rad_of, "rad2deg": rad2deg_of, "rsqrt": rsqrt_of, "cosm1": cosm1_of,
}  # fmt: skip


@kernel
def operators(a: Vector[T.c64], b: Vector[T.c64], r: Vector[T.f32], out: Vector[T.c64], op: int) -> None:
    for i in items(a.shape[0]):
        if op == 0:
            out[i] = a[i] + b[i]
        elif op == 1:
            out[i] = a[i] - b[i]
        elif op == 2:
            out[i] = a[i] * b[i]
        elif op == 3:
            out[i] = a[i] / b[i]
        elif op == 4:
            out[i] = -a[i]
        elif op == 5:
            out[i] = a[i].conj()
        elif op == 6:
            out[i] = a[i] * r[i] + 1.5
        else:
            out[i] = T.c64(a[i].imag, b[i].real)


@kernel
def examined(
    a: Vector[T.c64], nan: Vector[T.u1], infinite: Vector[T.u1], finite: Vector[T.u1], size: Vector[T.f32]
) -> None:
    for i in items(a.shape[0]):
        nan[i] = math.isnan(a[i])
        infinite[i] = math.isinf(a[i])
        finite[i] = math.isfinite(a[i])
        size[i] = abs(a[i])


@kernel
def raised(a: Vector[T.c64], b: Vector[T.c64], out: Vector[T.c64]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.pow(a[i], b[i])


def sample(count: int = 6000) -> np.ndarray:
    """A complex128 vector of 3 * `count` operands in every direction.

    A third spans nine decades of size, a third lies around the unit circle, and a third around the origin."""
    rng = np.random.default_rng(2026)
    angle = rng.uniform(-np.pi, np.pi, count)
    spread = 10.0 ** rng.uniform(-6, 3, count) * np.exp(1j * angle)
    near = np.exp(1j * angle) * (1 + rng.uniform(-1e-3, 1e-3, count))
    normal = rng.standard_normal(count) + 1j * rng.standard_normal(count)
    return np.concatenate([spread, near, normal])


def special(dtype: type[np.complexfloating]) -> np.ndarray:
    parts = [0.0, -0.0, 1.0, -2.0, np.inf, -np.inf, np.nan]
    return np.array([complex(real, imag) for real in parts for imag in parts], dtype)


def last_places(got: np.ndarray, want: np.ndarray, part: type[np.floating]) -> np.ndarray:
    """The error of each complex value of `got`, as a float64 array of its shape.

    The unit is the last place of the larger part of `want`, in the float type `part`."""
    size = np.maximum(np.abs(want.real), np.abs(want.imag)).astype(part)
    unit = np.spacing(np.maximum(size, np.finfo(part).tiny)).astype(np.float64)
    return np.maximum(np.abs(got.real - want.real), np.abs(got.imag - want.imag)) / unit


def joined(real: np.ndarray, imag: np.ndarray) -> np.ndarray:
    """The complex64 array of two float32 arrays of parts, with no arithmetic between them."""
    out = np.empty(real.shape, np.complex64)
    out.real, out.imag = real, imag
    return out


MPMATH = {
    "sqrt": mpmath.sqrt, "exp": mpmath.exp, "expm1": lambda z: mpmath.exp(z) - 1, "exp2": lambda z: mpmath.power(2, z),
    "log": mpmath.log, "log2": lambda z: mpmath.log(z) / mpmath.log(2),
    "log10": lambda z: mpmath.log(z) / mpmath.log(10),
    "log1p": lambda z: mpmath.log(1 + z), "sin": mpmath.sin, "cos": mpmath.cos, "tan": mpmath.tan, "sinh": mpmath.sinh,
    "cosh": mpmath.cosh, "tanh": mpmath.tanh, "asin": mpmath.asin, "acos": mpmath.acos, "atan": mpmath.atan,
    "asinh": mpmath.asinh, "acosh": mpmath.acosh, "atanh": mpmath.atanh, "square": lambda z: z * z,
    "recip": lambda z: 1 / z, "sign": lambda z: z / abs(z), "conj": mpmath.conj,
    "round": lambda z: mpmath.mpc(mpmath.nint(z.real), mpmath.nint(z.imag)),
    "exp10": lambda z: mpmath.power(10, z), "sinpi": mpmath.sinpi, "cospi": mpmath.cospi,
    "tanpi": lambda z: mpmath.sinpi(z) / mpmath.cospi(z), "sinc": mpmath.sincpi,
    "deg2rad": lambda z: z * mpmath.pi / 180, "rad2deg": lambda z: z * 180 / mpmath.pi,
    "rsqrt": lambda z: 1 / mpmath.sqrt(z), "cosm1": lambda z: mpmath.cos(z) - 1,
}  # fmt: skip


def exact(name: str, operands: np.ndarray) -> np.ndarray:
    """mpmath's value of the function at each complex128 operand, at 40 digits, rounded to complex128."""
    with mpmath.workdps(40):
        return np.array([complex(MPMATH[name](mpmath.mpc(z.real, z.imag))) for z in operands], np.complex128)


def same_bits(got: np.ndarray, want: np.ndarray) -> np.ndarray:
    """Whether each complex64 value of `got` has the bits of `want` in both parts, as a bool array.

    Any NaN stands for any NaN."""
    both = np.stack([got.real, got.imag, want.real, want.imag]).astype(np.float32)
    equal = (both[0].view(np.uint32) == both[2].view(np.uint32)) | (np.isnan(both[0]) & np.isnan(both[2]))
    return equal & ((both[1].view(np.uint32) == both[3].view(np.uint32)) | (np.isnan(both[1]) & np.isnan(both[3])))


def test_the_operators_give_the_bits_of_their_formulas_in_real_arithmetic_on_every_device() -> None:
    a = np.concatenate([special(np.complex64), sample(2000).astype(np.complex64)])
    b = a[::-1].copy()
    r = np.resize(np.array([0.0, -0.0, 1.0, -2.5, np.inf, np.nan, 3.0], np.float32), a.size)
    ar, ai, br, bi = a.real, a.imag, b.real, b.imag
    with np.errstate(all="ignore"):
        product = joined(ar * br - ai * bi, ar * bi + ai * br)
        # a real operand is a complex one with a zero imaginary part, so `+ 1.5` adds a zero to the imaginary part
        scaled = joined(ar * r - ai * np.float32(0) + np.float32(1.5), ar * np.float32(0) + ai * r + np.float32(0))
        wants = [a + b, a - b, product, None, -a, np.conj(a), scaled, joined(ai, br)]
        quotient = (a.astype(np.complex128) / b.astype(np.complex128)).astype(np.complex64)
    for device in krn.devices():
        for op, want in enumerate(wants):
            out = np.zeros_like(a)
            operators[device](a, b, r, out, op)
            if want is None:  # Smith's quotient: NumPy's own build fuses its products, so the bound is two last places
                finite = np.isfinite(quotient.real) & np.isfinite(quotient.imag)
                assert last_places(out[finite], quotient[finite], np.float32).max() <= 4, (device.target.arch, op)
                continue
            wrong = np.flatnonzero(~same_bits(out, want.astype(np.complex64)))
            assert wrong.size == 0, (
                device.target.arch,
                op,
                a[wrong[:3]],
                b[wrong[:3]],
                out[wrong[:3]],
                want[wrong[:3]],
            )


@pytest.mark.parametrize("name", sorted(FUNCTIONS))
def test_a_function_of_a_complex_value_is_within_its_bound_of_numpy_on_every_device(name: str) -> None:
    reference, bound = FUNCTIONS[name]
    for device in krn.devices():
        wide = Feature.FLOAT64 in device.target.features
        for dtype, part in ((np.complex64, np.float32), (np.complex128, np.float64)):
            operands = sample(6000 if dtype is np.complex64 else 250).astype(dtype)
            out = np.zeros_like(operands)
            if dtype is np.complex128 and not wide:
                with pytest.raises(TargetError, match="64-bit float"):
                    KERNELS[name][device](operands, out)
                continue
            KERNELS[name][device](operands, out)
            with np.errstate(all="ignore"):
                want = reference(operands.astype(np.complex128)) if dtype is np.complex64 else exact(name, operands)
            size = np.maximum(np.abs(want.real), np.abs(want.imag))
            kept = np.isfinite(size) & (size < np.finfo(part).max / 4) & (size > np.finfo(part).tiny * 1e8)
            error = last_places(out.astype(np.complex128)[kept], want[kept], part)
            worst = int(np.argmax(error)) if error.size else 0
            assert error.size and error.max() <= bound, (
                device.target.arch, name, dtype.__name__, float(error.max()), operands[kept][worst],
            )  # fmt: skip


@pytest.mark.parametrize("name", sorted(CUTS))
def test_a_branch_cut_and_an_infinity_follow_c99_on_every_device(name: str) -> None:
    for device in krn.devices():
        wide = Feature.FLOAT64 in device.target.features
        for dtype, bound in ((np.complex64, 2e-6), (np.complex128, 4e-15)) if wide else ((np.complex64, 2e-6),):
            operands = np.array([operand for operand, _ in CUTS[name]], dtype)
            want = np.array([value for _, value in CUTS[name]], dtype)
            out = np.zeros_like(operands)
            KERNELS[name][device](operands, out)
            close = np.isclose(out.real, want.real, rtol=bound, atol=0, equal_nan=True)
            close &= np.isclose(out.imag, want.imag, rtol=bound, atol=0, equal_nan=True)
            signed = (np.signbit(out.real) == np.signbit(want.real)) & (np.signbit(out.imag) == np.signbit(want.imag))
            wrong = np.flatnonzero(~(close & signed))
            assert wrong.size == 0, (device.target.arch, name, dtype.__name__, operands[wrong], out[wrong], want[wrong])


def below_normal(values: np.ndarray, part: type[np.floating]) -> np.ndarray:
    """The values that hold a nonzero part below the smallest normal float of `part`.

    values: a complex array of any shape. The result is a boolean array of that shape."""
    parts = np.abs(np.stack([values.real, values.imag]))
    return ((parts < np.finfo(part).tiny) & (parts != 0)).any(axis=0)


@pytest.mark.parametrize("name", sorted(ENDS))
def test_a_value_at_the_ends_of_its_type_keeps_its_exact_result_on_every_device(name: str) -> None:
    for device in krn.devices():
        wide = Feature.FLOAT64 in device.target.features
        types = ((np.complex64, np.float32, 2e-6), (np.complex128, np.float64, 2e-14))
        for dtype, part, bound in types if wide else types[:1]:
            with np.errstate(over="ignore"):
                operands = np.array([operand for operand, _ in ENDS[name]], dtype)
                want = np.array([value for _, value in ENDS[name]], dtype)
            out = np.zeros_like(operands)
            KERNELS[name][device](operands, out)
            close = np.isclose(out.real, want.real, rtol=bound, atol=0, equal_nan=True)
            close &= np.isclose(out.imag, want.imag, rtol=bound, atol=0, equal_nan=True)
            signed = (np.signbit(out.real) == np.signbit(want.real)) & (np.signbit(out.imag) == np.signbit(want.imag))
            flushed = below_normal(operands, part) | below_normal(want, part)
            if part is np.float32:
                flushed |= np.array([(name, operand) in THROUGH_SUBNORMAL for operand, _ in ENDS[name]])
            asked = ~flushed if device.target.denormal_flushes else np.ones_like(flushed)
            wrong = np.flatnonzero(~(close & signed) & asked)
            assert wrong.size == 0, (device.target.arch, name, dtype.__name__, operands[wrong], out[wrong], want[wrong])


def test_the_predicates_the_modulus_and_the_power_match_numpy_on_every_device() -> None:
    a = np.concatenate([special(np.complex64), sample(2000).astype(np.complex64)])
    rng = np.random.default_rng(7)
    base = (rng.standard_normal(4000) + 1j * rng.standard_normal(4000)).astype(np.complex64) * np.float32(3)
    exponent = (rng.standard_normal(4000) + 1j * rng.standard_normal(4000)).astype(np.complex64)
    base[:4], exponent[:4] = [0, 0, 1 + 1j, 2], [1 + 1j, 0, 0, 3]
    with np.errstate(all="ignore"):
        power = np.power(base.astype(np.complex128), exponent.astype(np.complex128))
        modulus = np.abs(a.astype(np.complex128))
    for device in krn.devices():
        flags = [np.zeros(a.size, np.bool_) for _ in range(3)]
        size = np.zeros(a.size, np.float32)
        examined[device](a, *flags, size)
        assert np.array_equal(flags[0], np.isnan(a)), device.target.arch
        assert np.array_equal(flags[1], np.isinf(a)), device.target.arch
        assert np.array_equal(flags[2], np.isfinite(a)), device.target.arch
        assert np.allclose(size, modulus, rtol=5e-7, atol=0, equal_nan=True), device.target.arch
        out = np.zeros_like(base)
        raised[device](base, exponent, out)
        assert np.array_equal(out[:4], np.array([0, 1, 1, 8], np.complex64)), (device.target.arch, out[:4])
        larger = np.maximum(np.abs(power.real), np.abs(power.imag))
        kept = np.isfinite(larger) & (larger < 1e37) & (larger > 1e-30)
        assert last_places(out.astype(np.complex128)[kept], power[kept], np.float32).max() <= 64, device.target.arch
