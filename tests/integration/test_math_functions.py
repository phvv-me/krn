"""Every function of one value in `krn.math`, at the narrow float types, on every device `krn.devices()` lists.

The functions are read from the module: a public callable of one operand that NumPy or SciPy has under the same name
is a case, and its float64 result there is the reference. A session runs the common functions; `--math` names others
(`--math j0,i0`, `--math all`), `--math-types` the types and `--math-devices` the targets:

    pytest tests/integration/test_math_functions.py --math exp,log --math-types f32,bf16 --math-devices apple

A type below 32 bits is checked at every one of its values, f32 over a seeded sample. The element is widened to f32,
the function runs there and the result is rounded once (`krn.lib.maps.each`), so a result may sit `ULPS` places from the
reference rounded to the element type. A function with versions runs its fastest one, held to the bound it states.
Only operands whose reference is finite and inside the type's range are compared, and none that is subnormal in f32
or gives such a result (a GPU flushes those), so a row measures the function and no overflow or flush convention.
"""

import inspect
from collections.abc import Callable

import ml_dtypes
import numpy as np
import pytest
import scipy.special

import krn
from krn import T, math
from krn._internals.forms import RealVersioned, Versioned
from krn.errors import CaptureError
from krn.lib.maps import each
from krn.runtime.host import Device

COMMON = (
    "abs", "acos", "asin", "atan", "ceil", "cos", "cosh", "erf", "exp", "exp2", "expm1", "floor", "log", "log10",
    "log1p", "log2", "sin", "sinh", "sqrt", "tan", "tanh", "trunc",
)  # fmt: skip
TYPES: dict[str, tuple[type[T.Scalar], np.dtype]] = {
    "f4": (T.f4e2m1, np.dtype(ml_dtypes.float4_e2m1fn)),
    "f6": (T.f6e2m3, np.dtype(ml_dtypes.float6_e2m3fn)),
    "f8": (T.f8e4m3fn, np.dtype(ml_dtypes.float8_e4m3fn)),
    "f16": (T.f16, np.dtype(np.float16)),
    "bf16": (T.bf16, np.dtype(ml_dtypes.bfloat16)),
    "f32": (T.f32, np.dtype(np.float32)),
}
ULPS = 4  # places of the element type a result may sit from the rounded reference
SAMPLE = 1 << 16  # f32 operands a session draws, seeded
PROBE = np.array([0.25, 0.5, 0.75], np.float64)
TINY = float(np.finfo(np.float32).tiny)  # the smallest normal f32: the functions run in f32

type Reference = Callable[[np.ndarray], np.ndarray]


def _reference(name: str) -> Reference | None:
    """NumPy's function of this name, else SciPy's, when it maps a float array to a float array of the same shape."""
    for module in (np, scipy.special):
        found = getattr(module, name, None)
        if not callable(found):
            continue
        try:
            out = found(PROBE)
        except TypeError, ValueError:
            continue
        if isinstance(out, np.ndarray) and out.shape == PROBE.shape and out.dtype.kind == "f":
            return found
    return None


def _cases() -> dict[str, Reference]:
    """Each public function of one required operand in `krn.math` that has a reference, by name."""
    found = {}
    for name, function in sorted(vars(math).items()):
        if name.startswith("_") or not callable(function) or inspect.isclass(function):
            continue
        try:
            operands = [
                each
                for each in inspect.signature(function).parameters.values()
                if each.default is each.empty and each.kind in (each.POSITIONAL_ONLY, each.POSITIONAL_OR_KEYWORD)
            ]
        except TypeError, ValueError:
            continue
        if len(operands) == 1 and (reference := _reference(name)) is not None:
            found[name] = reference
    return found


CASES = _cases()


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """One test a function and type the session names: the common functions and every type unless options say."""
    named = metafunc.config.getoption("--math")
    names = COMMON if named is None else sorted(CASES) if named == "all" else tuple(named.split(","))
    if unknown := [name for name in names if name not in CASES]:
        raise pytest.UsageError(f"--math names {unknown}, which krn.math has no function of one value for")
    types = (metafunc.config.getoption("--math-types") or ",".join(TYPES)).split(",")
    if unknown := [label for label in types if label not in TYPES]:
        raise pytest.UsageError(f"--math-types names {unknown}; the types are {', '.join(TYPES)}")
    metafunc.parametrize(("name", "label"), [(name, label) for name in names for label in types])


def _allowed(function: Callable, device: Device, label: str) -> float:
    """The places a result may sit from its reference. A function with versions runs its fastest one, which states its
    own bound for the target (`within`) or keeps the approximate contract, 2**-11 of the value: 2**12 places of f32."""
    if label != "f32" or not isinstance(function, Versioned | RealVersioned):
        return ULPS
    return max(ULPS, function.bound(device.target, T.f32) or 2.0**12)


def _devices(config: pytest.Config) -> list[Device]:
    """The devices of the session: every one krn lists, or those whose target a word of `--math-devices` names."""
    words = (config.getoption("--math-devices") or "").split(",")
    listed = krn.devices()
    return [d for d in listed if not words[0] or any(word in f"{d.target.vendor} {d.target.arch}" for word in words)]


def _operands(dtype: np.dtype) -> np.ndarray:
    """Every value of a type below 32 bits, and a seeded sample of f32 over 12 binades around 1 with both signs."""
    if dtype.itemsize < 4:
        codes = np.arange(1 << ml_dtypes.finfo(dtype).bits, dtype=f"u{dtype.itemsize}").view(dtype)
        return np.unique(codes[np.isfinite(codes.astype(np.float64))])
    random = np.random.default_rng(20261128)
    return (random.choice([-1.0, 1.0], SAMPLE) * np.exp2(random.uniform(-6, 6, SAMPLE))).astype(dtype)


def _places(got: np.ndarray, want: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """How many values of the type lie between each result and its reference rounded to the type."""
    if dtype.itemsize == 4:
        return np.abs(got.astype(np.float64) - want) / np.spacing(np.abs(want).astype(np.float32)).astype(np.float64)
    grid = _operands(dtype).astype(np.float64)
    rounded = want.astype(dtype).astype(np.float64)
    return np.abs(np.searchsorted(grid, got.astype(np.float64)) - np.searchsorted(grid, rounded))


def test_a_function_of_one_value_matches_its_reference_on_every_device(
    name: str, label: str, request: pytest.FixtureRequest
) -> None:
    element, dtype = TYPES[label]
    x = _operands(dtype)
    with np.errstate(all="ignore"):
        want = CASES[name](x.astype(np.float64))
    largest = float(np.max(_operands(dtype).astype(np.float64)))
    normal = lambda values: (values == 0) | (np.abs(values) >= TINY)  # noqa: E731
    held = np.isfinite(want) & (np.abs(want) <= largest) & normal(x.astype(np.float64)) & normal(want)
    function = getattr(math, name)
    if not held.any():
        pytest.skip(f"{name} has no finite result inside {label}")
    ran = 0
    for device in _devices(request.config):
        source = krn.tensor(x, device=device)
        out = krn.empty(source.shape, dtype=element, device=device)
        try:
            each[device](source, out, fn=function, acc=T.f32)
        except CaptureError as refused:  # a type or a target the function has no form for is refused by name
            assert name in str(refused) or label in str(refused), (device, refused)
            continue
        places = _places(out.numpy()[held], want[held], dtype)
        worst = int(np.argmax(places))
        assert places[worst] <= _allowed(function, device, label), (
            device,
            name,
            label,
            x[held][worst],
            out.numpy()[held][worst],
            want[held][worst],
        )
        ran += 1
    if not ran:
        pytest.skip(f"no device of this session computes {name} in {label}")
