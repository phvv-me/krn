import inspect
from collections.abc import Callable

import ml_dtypes
import numpy as np
import pytest
import scipy.special

import krn
from krn import Items, T, kernel, math
from krn._internals.forms import RealVersioned, Versioned
from krn.errors import CaptureError
from krn.frontend.block_scaling import mapped, quantize
from krn.lib.maps import each
from krn.runtime.host import Device

COMMON = (
    "abs", "acos", "asin", "atan", "ceil", "cos", "cosh", "erf", "exp", "exp2", "expm1", "floor", "log", "log10",
    "log1p", "log2", "sin", "sinh", "sqrt", "tan", "tanh", "trunc",
)  # fmt: skip
PLAIN: dict[str, tuple[type[T.Scalar], np.dtype]] = {
    "f16": (T.f16, np.dtype(np.float16)),
    "bf16": (T.bf16, np.dtype(ml_dtypes.bfloat16)),
    "f32": (T.f32, np.dtype(np.float32)),
}
SCALED: dict[str, np.dtype] = {
    "mx4": np.dtype(ml_dtypes.float4_e2m1fn),
    "mx6": np.dtype(ml_dtypes.float6_e2m3fn),
    "mx8": np.dtype(ml_dtypes.float8_e4m3fn),
}
TYPES = (*SCALED, *PLAIN)
SCALE = np.dtype(ml_dtypes.float8_e8m0fnu)
BLOCK = 32
BLOCKS = 64
ULPS = 4
SAMPLE = 1 << 16
PROBE = np.array([0.25, 0.5, 0.75], np.float64)
TINY = float(np.finfo(np.float32).tiny)

type Reference = Callable[[np.ndarray], np.ndarray]


def _reference(name: str) -> Reference | None:
    """NumPy's function of this name, else SciPy's, when it maps a float array to a float array of the same shape."""
    for module in (np, scipy.special):
        found = getattr(module, name, None)
        if not callable(found):
            continue
        try:
            with np.errstate(all="ignore"):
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


@kernel
def blocks(codes, scales, out, out_scales, fn) -> None:
    mapped(fn, codes, scales, out, out_scales)


def _devices(config: pytest.Config) -> list[Device]:
    """The devices of the session: every one krn lists, or those whose target a word of `--math-devices` names."""
    words = (config.getoption("--math-devices") or "").split(",")
    listed = krn.devices()
    return [d for d in listed if not words[0] or any(word in f"{d.target.vendor} {d.target.arch}" for word in words)]


def _values(dtype: np.dtype) -> np.ndarray:
    """Every finite value of a type below 32 bits, sorted."""
    codes = np.arange(1 << ml_dtypes.finfo(dtype).bits, dtype=f"u{dtype.itemsize}").view(dtype)
    return np.unique(codes[np.isfinite(codes.astype(np.float64))])


def _operands(dtype: np.dtype) -> np.ndarray:
    """Every value of a type below 32 bits, and a seeded sample of f32 over 12 binades around 1 with both signs."""
    if dtype.itemsize < 4:
        return _values(dtype)
    random = np.random.default_rng(20261128)
    return (random.choice([-1.0, 1.0], SAMPLE) * np.exp2(random.uniform(-6, 6, SAMPLE))).astype(dtype)


def _places(got: np.ndarray, want: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """How many values of the type lie between each result and its reference rounded to the type."""
    if dtype.itemsize == 4:
        return np.abs(got.astype(np.float64) - want) / np.spacing(np.abs(want).astype(np.float32)).astype(np.float64)
    grid = _values(dtype).astype(np.float64)
    rounded = np.clip(want, grid[0], grid[-1]).astype(dtype).astype(np.float64)
    return np.abs(np.searchsorted(grid, got.astype(np.float64)) - np.searchsorted(grid, rounded))


def _allowed(function: Callable, device: Device, label: str) -> float:
    """The places a result may sit from its reference. A function with versions runs its fastest one, which states its
    own bound for the target (`within`) or keeps the approximate contract, 2**-11 of the value: 2**12 places of f32."""
    if label != "f32" or not isinstance(function, Versioned | RealVersioned):
        return ULPS
    return max(ULPS, function.bound(device.target, T.f32) or 2.0**12)


def _normal(values: np.ndarray) -> np.ndarray:
    """Zero or at least the smallest normal f32, since the functions run in f32 and a GPU flushes below it."""
    return (values == 0) | (np.abs(values) >= TINY)


def _plain(name: str, label: str, device: Device) -> bool:
    """Check the function over a plain float type: every value of a type below 32 bits, a seeded sample of f32."""
    element, dtype = PLAIN[label]
    function = getattr(math, name)
    x = _operands(dtype)
    with np.errstate(all="ignore"):
        want = CASES[name](x.astype(np.float64))
    largest = float(np.finfo(dtype).max) if dtype.itemsize == 4 else float(_values(dtype).astype(np.float64)[-1])
    held = np.isfinite(want) & (np.abs(want) <= largest) & _normal(x.astype(np.float64)) & _normal(want)
    if not held.any():
        pytest.skip(f"{name} has no finite result inside {label}")
    source = krn.tensor(x, device=device)
    out = krn.empty(source.shape, dtype=element, device=device)
    each[device](source, out, fn=function, acc=T.f32)
    got = out.numpy()[held]
    places = _places(got, want[held], dtype)
    worst = int(np.argmax(places))
    assert places[worst] <= _allowed(function, device, label), (device, name, label, x[held][worst], got[worst])
    return True


def _scaled(name: str, label: str, device: Device) -> bool:
    """Check the function over an MX vector: blocks of 32 codes, each under one power-of-two scale.

    Every other block is positive, for the functions of positive values alone. The vector is quantized on the device
    and the function maps it block by block. Each result must sit within `ULPS` codes of the float64 reference on the
    scale its block took, a scale within one binade of the reference's."""
    dtype = SCALED[label]
    random = np.random.default_rng(20261128)
    values = random.standard_normal((BLOCKS, BLOCK)) * np.exp2(random.uniform(-3, 3, (BLOCKS, 1)))
    values[::2] = np.abs(values[::2])
    codes, scales = np.zeros(BLOCKS * BLOCK, dtype), np.zeros(BLOCKS, SCALE)
    quantize[device](values.astype(np.float32).reshape(-1), codes, scales, launch=Items(BLOCKS))
    out, out_scales = np.zeros_like(codes), np.zeros_like(scales)
    blocks[device](codes, scales, out, out_scales, fn=getattr(math, name), launch=Items(BLOCKS))
    x = codes.astype(np.float64).reshape(BLOCKS, BLOCK) * scales.astype(np.float64)[:, None]
    with np.errstate(all="ignore"):
        want = CASES[name](x)
    peak = np.abs(want).max(axis=1)
    rows = np.isfinite(want).all(axis=1) & _normal(want).all(axis=1) & (peak > 0)
    if not rows.any():
        pytest.skip(f"{name} has no block of finite results")
    scale = out_scales.astype(np.float64)[rows, None]
    largest = float(_values(dtype).astype(np.float64)[-1])
    top = 2.0 ** np.floor(np.log2(largest))
    ratio = peak[rows] / scale[:, 0]
    assert ((ratio >= top / 2 * 0.999) & (ratio <= top * 2 * 1.001)).all(), (
        device,
        name,
        label,
        ratio.min(),
        ratio.max(),
    )
    places = _places(out.reshape(BLOCKS, BLOCK)[rows], want[rows] / scale, dtype)
    assert places.max() <= ULPS, (device, name, label, float(places.max()))
    return True


def test_a_function_of_one_value_matches_its_reference_on_every_device(
    name: str, label: str, request: pytest.FixtureRequest
) -> None:
    """Every function of one value in `krn.math` against NumPy's or SciPy's of the same name, in float64.

    The functions are read from the module. A session checks the common ones; `--math exp,j0` or `--math all` names
    others, `--math-types` the types (mx4, mx6, mx8, f16, bf16, f32) and `--math-devices` words of a vendor or an arch.
    The types below 16 bits are the block-scaled ones, checked on vectors of whole blocks."""
    check = _scaled if label in SCALED else _plain
    ran = 0
    for device in _devices(request.config):
        try:
            ran += check(name, label, device)
        except CaptureError as refused:
            assert name in str(refused) or label in str(refused), (device, refused)
    if not ran:
        pytest.skip(f"no device of this session computes {name} in {label}")
