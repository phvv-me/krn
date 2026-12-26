import inspect
from collections.abc import Callable, Sequence
from typing import get_args, get_origin

import numpy as np
import pytest
import scipy.special as sp

import krn
from krn import Feature, Kernel, Tile, math
from krn.errors import CaptureError

SAMPLE = 2048
RELATIVE = 2.0**-10
STEPS = 64
LEAST = 2.0**-18
LARGEST = 1e20
FIXED = [
    "chebyc",
    "chebys",
    "chebyt",
    "chebyu",
    "hermite",
    "hermitenorm",
    "laguerre",
    "legendre",
    "sh_chebyt",
    "sh_chebyu",
    "sh_legendre",
]
ORTHOGONAL = (*FIXED, "gegenbauer", "genlaguerre", "jacobi", "sh_jacobi")
TEXT = """
from krn import Vector, items, kernel, math
from krn import types as T


@kernel
def {name}({operands}) -> None:
    for i in items(x0):
        {results} = math.{function}({arguments})
{stores}
"""

type Reference = Callable[..., np.ndarray | tuple[np.ndarray, ...]]


def _of_degree(evaluate: Reference, shift: float = 0.0) -> Reference:
    """`evaluate(n, x)` as PyTorch writes it, `f(x, n)`, over `x` or, shifted, over `2 * x - 1`."""
    return lambda x, n: evaluate(n, x * (2 if shift else 1) - shift)


def _third(n: np.ndarray, x: np.ndarray) -> np.ndarray:
    return np.cos((n + 0.5) * np.arccos(x)) / np.cos(0.5 * np.arccos(x))


def _fourth(n: np.ndarray, x: np.ndarray) -> np.ndarray:
    return np.sin((n + 0.5) * np.arccos(x)) / np.sin(0.5 * np.arccos(x))


CHEBYSHEV = {"t": sp.eval_chebyt, "u": sp.eval_chebyu, "v": _third, "w": _fourth}
NAMED: dict[str, Reference] = {
    **{name: getattr(sp, f"eval_{name}") for name in ORTHOGONAL},
    **{f"chebyshev_polynomial_{kind}": _of_degree(found) for kind, found in CHEBYSHEV.items()},
    **{f"shifted_chebyshev_polynomial_{kind}": _of_degree(found, 1.0) for kind, found in CHEBYSHEV.items()},
    "hermite_polynomial_h": _of_degree(sp.eval_hermite),
    "hermite_polynomial_he": _of_degree(sp.eval_hermitenorm),
    "laguerre_polynomial_l": _of_degree(sp.eval_laguerre),
    "legendre_polynomial_p": _of_degree(sp.eval_legendre),
    "assoc_laguerre": lambda x, n, k: sp.eval_genlaguerre(n, k, x),
    "airy_ai": lambda x: sp.airy(x)[0],
    "cospi": lambda x: np.cos(np.pi * x),
    "clip": lambda x, low, high: np.where(low <= high, np.clip(x, low, high), np.nan),
    "fdim": lambda x, y: np.maximum(x - y, 0),
    "fma": lambda x, y, z: x * y + z,
    "gelu": lambda x: x * sp.ndtr(x),
    "hyp2f1": lambda a, b, c, x: np.where(c == 0, np.nan, sp.hyp2f1(a, b, c, x)),
    "hyperu": lambda a, b, x: np.where(b == 0, np.nan, sp.hyperu(a, b, x)),
    "lambertw": lambda x: sp.lambertw(x).real,
    "lambertw_minus_one": lambda x: sp.lambertw(x, -1).real,
    "logb": lambda x: np.floor(np.log2(np.abs(x))),
    "nearbyint": np.rint,
    "norm3d": lambda x, y, z: np.sqrt(x * x + y * y + z * z),
    "norm4d": lambda x, y, z, w: np.sqrt(x * x + y * y + z * z + w * w),
    "rcbrt": lambda x: 1 / np.cbrt(x),
    "recip": lambda x: 1 / x,
    "remainder": lambda x, y: x - y * np.rint(x / y),
    "relu": lambda x: np.maximum(x, 0),
    "rhypot": lambda x, y: 1 / np.hypot(x, y),
    "rnorm3d": lambda x, y, z: 1 / np.sqrt(x * x + y * y + z * z),
    "rnorm4d": lambda x, y, z, w: 1 / np.sqrt(x * x + y * y + z * z + w * w),
    "round_away": lambda x: np.sign(x) * np.floor(np.abs(x) + 0.5),
    "rsqrt": lambda x: 1 / np.sqrt(x),
    "scalbln": np.ldexp,
    "scalbn": np.ldexp,
    "sigmoid": sp.expit,
    "silu": lambda x: x * sp.expit(x),
    "sincos": lambda x: (np.sin(x), np.cos(x)),
    "sincospi": lambda x: (np.sin(np.pi * x), np.cos(np.pi * x)),
    "sinpi": lambda x: np.sin(np.pi * x),
    "spacing": lambda x: np.spacing(x.astype(np.float32)),
    "tanpi": lambda x: np.tan(np.pi * x),
}

DRAWN = {
    "agm": "pp",
    "bdtr": "nnu",
    "bdtrc": "nnu",
    "beta": "pp",
    "betaln": "pp",
    "binom": "nn",
    "ellipe": "u",
    "ellipeinc": "au",
    "elliprc": "pp",
    "elliprj": "pppp",
    "expn": "np",
    "hyp0f1": "pu",
    "hyp1f1": "ppu",
    "hyp2f1": "uupu",
    "hyperu": "ppp",
    "jacobi": "npps",
    "jn": "np",
    "kn": "np",
    "lambertw": "p",
    "lambertw_minus_one": "b",
    "nbdtr": "nnu",
    "nbdtrc": "nnu",
    "poch": "pp",
    "polygamma": "np",
    "powm1": "pa",
    "sh_jacobi": "nppu",
    "shifted_chebyshev_polynomial_v": "un",
    "yn": "np",
    "zeta": "pp",
}
"""The operands of a function that is stated for a part of its reference's domain, a letter each: `a`ny, `p`ositive,
whole `n`umbers, the `u`nit interval, its `s`igned form, and the `b`ranch of the Lambert function below zero."""

QS = np.array([0.1, 1.0, 3.0, 5.0, 10.0])
DEGREES = np.array([0.0, 17.0, 45.0, 90.0, 133.0, 200.0])
INSIDE = np.array([-0.9, -0.5, 0.1, 0.7])
OUTSIDE = np.array([3.5, 5.0, 10.0])
WHOLE: dict[str, tuple[float | np.ndarray, ...]] = {
    **{f"roots_{name}": (8,) for name in FIXED},
    "roots_gegenbauer": (8, 1.5),
    "roots_genlaguerre": (8, 0.5),
    "roots_jacobi": (8, 0.5, 1.5),
    "roots_sh_jacobi": (8, 1.5, 0.5),
    "ellip_harm": (5.0, 8.0, 3, 2, OUTSIDE),
    "ellip_harm_2": (5.0, 8.0, 3, 2, OUTSIDE),
    "ellip_normal": (5.0, 8.0, 3, 2),
    "jnyn_zeros": (2, 6),
    "lpmv": (2, 3.0, np.abs(INSIDE)),
    "lqmn": (2, 3, 0.5),
    "lqn": (3, 0.5),
    "mathieu_a": (3, QS),
    "mathieu_b": (3, QS),
    "mathieu_cem": (3, 2.0, DEGREES),
    "mathieu_sem": (3, 2.0, DEGREES),
    "obl_ang1": (1, 2, 2.0, INSIDE),
    "obl_ang1_cv": (1, 2, 2.0, sp.obl_cv(1, 2, np.full(INSIDE.shape, 2.0)), INSIDE),
    "obl_cv": (1, 2, QS),
    "pbdv": (1.5, INSIDE),
    "pbvv": (1.5, INSIDE),
    "pbwa": (1.0, INSIDE),
    "pro_ang1": (1, 2, 2.0, INSIDE),
    "pro_ang1_cv": (1, 2, 2.0, sp.pro_cv(1, 2, np.full(INSIDE.shape, 2.0)), INSIDE),
    "pro_cv": (1, 2, QS),
}
"""The arguments of each function that takes a whole array on the host.

The zeros of the Bessel functions share a kernel that takes 12 to 84 s to build, so one function stands for them."""


def _is_variable(annotation: type) -> bool:
    return hasattr(annotation, "__bound__")


def _kind(annotation: type) -> str | None:
    """`f32` for an operand that takes any float, `i32` for a degree or an order, else None."""
    if get_origin(annotation) is Tile:
        return None
    if _is_variable(annotation) or any(map(_is_variable, get_args(annotation)[:1])):
        bound = str(getattr(annotation, "__bound__", None))
        return None if "Integer" in bound and "fp" not in bound and "Scalar" not in bound else "f32"
    return "i32" if "sint[typing.Literal[32]]" in str(annotation) else None


def _required(function: Callable) -> list[inspect.Parameter]:
    try:
        signature = inspect.signature(function)
    except TypeError, ValueError:
        return []
    if "device" in signature.parameters:
        return []
    return [p for p in signature.parameters.values() if p.default is p.empty and p.kind is not p.VAR_POSITIONAL]


def _drawn(name: str, kinds: Sequence[str]) -> list[np.ndarray]:
    """Operands of every size a function is stated for: 11 binades, the unit interval and small integers."""
    random = np.random.default_rng(20261225)
    drawn: list[np.ndarray] = []
    for kind, pool in zip(kinds, DRAWN.get(name, "a" * len(kinds)), strict=True):
        whole = random.integers(0, 9, SAMPLE)
        spread, unit = np.exp2(random.uniform(-6, 5, SAMPLE)), random.uniform(1e-3, 1, SAMPLE)
        mixed = np.choose(random.integers(0, 4, SAMPLE), (spread, -spread, unit, whole.astype(np.float64)))
        pools = {"a": mixed, "p": np.abs(mixed), "n": whole, "u": unit, "s": 2 * unit - 1, "b": -unit / np.e}
        drawn.append(whole.astype(np.int32) if kind == "i32" else pools[pool].astype(np.float32))
    return drawn


def _wanted(reference: Reference, operands: Sequence[np.ndarray]) -> np.ndarray:
    """The results of the reference in float64, one row a result."""
    exact = [x.astype(np.float64) if x.dtype.kind == "f" else x for x in operands]
    with np.errstate(all="ignore"):
        found = reference(*exact)
    return np.stack([np.asarray(each) for each in (found if isinstance(found, tuple) else (found,))])


def _cases() -> dict[str, tuple[tuple[str, ...], Reference]]:
    """Each public function that takes numbers and has a reference, with the kinds of its operands."""
    cases: dict[str, tuple[tuple[str, ...], Reference]] = {}
    for name, function in sorted(vars(math).items()):
        reference = NAMED.get(name) or getattr(np, name, None) or getattr(sp, name, None)
        if name.startswith("_") or not callable(function) or inspect.isclass(function) or reference is None:
            continue
        required = _required(function)
        kinds = tuple(filter(None, (_kind(each.annotation) for each in required)))
        if not kinds or len(kinds) < len(required):
            continue
        try:
            wanted = _wanted(reference, _drawn(name, kinds))
        except TypeError, ValueError:
            continue
        if wanted.dtype.kind in "biuf" and wanted.shape[1:] == (SAMPLE,):
            cases[name] = kinds, reference
    return cases


CASES = _cases()


def _launcher(name: str, kinds: Sequence[str], results: Sequence[str]) -> Kernel:
    """A kernel that calls the function once an item and stores each of its results."""
    operands = [f"x{i}: Vector[T.{kind}]" for i, kind in enumerate(kinds)]
    outputs = [f"out{i}: Vector[T.{kind}]" for i, kind in enumerate(results)]
    text = TEXT.format(
        name=f"{name}_each",
        function=name,
        operands=", ".join((*operands, *outputs)),
        arguments=", ".join(f"x{i}[i]" for i in range(len(kinds))),
        results=", ".join(f"r{i}" for i in range(len(results))),
        stores="\n".join(f"        out{i}[i] = r{i}" for i in range(len(results))),
    )
    return getattr(krn.debug.from_text(text, name), f"{name}_each")


def _slack(reference: Reference, operands: Sequence[np.ndarray], wanted: np.ndarray) -> np.ndarray:
    """What a result may be off: a part of itself, and what an operand's last places move the reference."""
    moved = np.zeros_like(wanted, np.float64)
    for place, operand in enumerate(operands):
        if operand.dtype.kind == "f":
            near = [*operands]
            near[place] = np.nextafter(operand, np.float32(np.inf))
            step = np.abs(_wanted(reference, near).astype(np.float64) - wanted)
            moved += np.where(np.isfinite(step), step, 0)
    return RELATIVE * np.abs(wanted) + STEPS * moved + LEAST


@pytest.mark.parametrize("name", CASES)
def test_a_function_matches_its_reference_on_every_device(name: str) -> None:
    kinds, reference = CASES[name]
    operands = _drawn(name, kinds)
    wanted = _wanted(reference, operands)
    size = np.abs(wanted.astype(np.float64))
    held = (np.isfinite(size) & (size < LARGEST) & ((size == 0) | (size > 1 / LARGEST))).all(axis=0)
    assert held.any(), "no drawn operand lies where the reference is finite"
    whole = np.dtype(np.int64) if wanted.dtype.kind in "biu" else np.dtype(np.float32)
    launcher = _launcher(name, kinds, ["i64" if whole.kind == "i" else "f32"] * len(wanted))
    slack, ran = _slack(reference, operands, wanted), 0
    for device in krn.devices():
        outputs = [np.zeros(SAMPLE, whole) for _ in wanted]
        with device:
            try:
                launcher(*operands, *outputs)
            except CaptureError as refused:
                assert "nstead" in str(refused), refused
                continue
        off = np.abs(np.stack(outputs).astype(np.float64) - wanted)
        off = np.where(np.isfinite(off), off, np.inf)[:, held]
        row, column = np.unravel_index(np.argmax(off - slack[:, held]), off.shape)
        at = [x[held][column].item() for x in operands]
        pair = outputs[row][held][column], wanted[row][held][column]
        assert off[row, column] <= slack[:, held][row, column], (device, at, pair)
        ran += 1
    assert ran, f"no device computes {name}"


@pytest.mark.parametrize("name", WHOLE)
def test_a_whole_array_function_matches_scipy_on_every_device(name: str) -> None:
    found = getattr(sp, name)(*WHOLE[name])
    wanted = [np.real(each) for each in (found if isinstance(found, tuple) else (found,))]
    for device in krn.devices():
        double = Feature.FLOAT64 in device.target.features
        results = getattr(math, name)(*WHOLE[name], dtype=np.float64 if double else np.float32, device=device)
        for result, want in zip(results if isinstance(results, tuple) else (results,), wanted, strict=True):
            off = np.abs(result.numpy().reshape(want.shape) - want) / np.maximum(np.abs(want), 1.0)
            assert (off <= (1e-7 if double else 1e-4)).all(), (device, result.numpy(), want)
