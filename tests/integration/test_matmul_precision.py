import ml_dtypes
import numpy as np
import pytest

import krn
from krn import lib
from krn import types as T
from krn.errors import TargetError
from krn.facts.targets import NV, Feature
from krn.lang.nv.cublaslt import version
from krn.lib.candidates import NoCandidate
from krn.runtime.host import Device

RTOL_F64 = 1e-12
RTOL_F32 = 1e-5
RTOL_TF32 = 1e-2
RTOL_BF16 = 2.0**-6
RTOL_FP8_F32 = 2.0**-10
FP8_SHAPES = [(64, 128, 32), (256, 512, 128)]
SHAPES = [(50, 70, 38), (256, 300, 129)]
REFUSAL = "FP64 emulation needs an NVIDIA tensor-core device"


def _operands(shape: tuple[int, int, int], kind: str) -> tuple[np.ndarray, np.ndarray]:
    m, k, n = shape
    rng = np.random.default_rng(0)
    a, b = rng.standard_normal((m, k)), rng.standard_normal((k, n))
    if kind == "wide":
        a *= 2.0 ** rng.integers(-10, 11, size=a.shape)
        b *= 2.0 ** rng.integers(-10, 11, size=b.shape)
    return a, b


def _emulates(device: Device) -> bool:
    return isinstance(device.target, NV) and device.target.sm >= 80


def _assert_normwise(actual: np.ndarray, want: np.ndarray, rtol: float) -> None:
    scale = float(np.max(np.abs(want)))
    error = float(np.max(np.abs(actual.astype(np.float64) - want)))
    assert error <= rtol * scale, f"normwise error {error:.3g} exceeds rtol {rtol:g} times the scale {scale:.3g}"


@pytest.mark.parametrize("kind", ["normal", "wide"])
@pytest.mark.parametrize("shape", SHAPES)
def test_exact_float64_matches_numpy_on_every_device_with_fp64(shape: tuple[int, int, int], kind: str) -> None:
    a, b = _operands(shape, kind)
    for device in krn.devices():
        x, y = krn.tensor(a, device=device), krn.tensor(b, device=device)
        if not device.target.has(Feature.FLOAT64):
            with pytest.raises(NoCandidate, match=f"float64 arithmetic, which {device.target.arch} lacks"):
                lib.matmul(x, y, precision="exact")
            continue
        out = lib.matmul(x, y, precision="exact")
        _assert_normwise(out.numpy(), a @ b, RTOL_F64)


@pytest.mark.parametrize("kind", ["normal", "wide"])
@pytest.mark.parametrize("shape", SHAPES)
def test_emulated_float64_matches_numpy_where_fp64_emulation_runs(shape: tuple[int, int, int], kind: str) -> None:
    a, b = _operands(shape, kind)
    want = a @ b
    for device in krn.devices():
        if not _emulates(device):
            continue
        x, y = krn.tensor(a, device=device), krn.tensor(b, device=device)
        _assert_normwise(lib.matmul(x, y, precision="emulated").numpy(), want, RTOL_F64)
        _assert_normwise(
            lib.matmul(x, y, precision="emulated", options=lib.LibOptions(mantissa_bits=48)).numpy(), want, RTOL_F64
        )


@pytest.mark.parametrize("shape", SHAPES)
def test_float32_exact_and_tf32_match_numpy_with_their_tolerances(shape: tuple[int, int, int]) -> None:
    a, b = (x.astype(np.float32) for x in _operands(shape, "normal"))
    want = a.astype(np.float64) @ b.astype(np.float64)
    for device in krn.devices():
        x, y = krn.tensor(a, device=device), krn.tensor(b, device=device)
        _assert_normwise(lib.matmul(x, y, precision="exact").numpy(), want, RTOL_F32)
        if isinstance(device.target, NV):
            _assert_normwise(lib.matmul(x, y, precision="tf32").numpy(), want, RTOL_TF32)


def test_emulated_is_refused_by_name_where_fp64_emulation_does_not_run() -> None:
    a, b = _operands(SHAPES[0], "normal")
    for device in krn.devices():
        if _emulates(device):
            continue
        x, y = krn.tensor(a, device=device), krn.tensor(b, device=device)
        with pytest.raises(TargetError, match=REFUSAL):
            lib.matmul(x, y, precision="emulated")


def test_mantissa_bits_is_refused_by_name_outside_fp64_emulation() -> None:
    a, b = (x.astype(np.float32) for x in _operands(SHAPES[0], "normal"))
    for device in krn.devices():
        x, y = krn.tensor(a, device=device), krn.tensor(b, device=device)
        with pytest.raises(TargetError, match="mantissa_bits=48"):
            lib.matmul(x, y, precision="exact", options=lib.LibOptions(mantissa_bits=48))


def test_emulated_float64_names_its_library_routine_and_mode_in_the_receipt() -> None:
    a, b = _operands(SHAPES[0], "normal")
    for device in krn.devices():
        if not _emulates(device):
            continue
        x, y = krn.tensor(a, device=device), krn.tensor(b, device=device)
        realized = lib.explain_matmul(x, y, precision="emulated")
        assert realized.algorithm == "cublaslt"
        assert realized.effective is not None
        routine = "COMPUTE_64F_EMULATED_FIXEDPOINT, strategy eager, mantissa dynamic"
        assert realized.effective.algorithm == f"{routine}, cuBLASLt {version()}"
        assert (
            realized.effective.workspace_bytes == lib.LibOptions.of(device.target, lib.Compute.EMULATED).workspace_bytes
        )


@pytest.mark.parametrize("shape", FP8_SHAPES)
def test_fp8_product_into_f32_runs_everywhere_and_into_bf16_only_in_the_tn_layout_from_sm_89(
    shape: tuple[int, int, int],
) -> None:
    """An fp8 product into f32 runs on every device, and into bf16 only through cuBLASLt.

    krn's own kernel takes fp8 into f32 everywhere, unless a vendor library measured faster; cuBLASLt writes bf16 from
    fp8 in the TN layout from sm_89, and other devices refuse it by name.
    """
    left, right = (part.astype(ml_dtypes.float8_e4m3fn) for part in _operands(shape, "normal"))
    want = left.astype(np.float64) @ right.astype(np.float64)
    for device in krn.devices():
        x, y = krn.tensor(left, device=device), krn.tensor(right, device=device)
        out = lib.matmul(x, y, out=krn.empty((shape[0], shape[2]), dtype=T.f32, device=device))
        _assert_normwise(out.numpy(), want, RTOL_FP8_F32)
        half = krn.empty((shape[0], shape[2]), dtype=T.bf16, device=device)
        if not (isinstance(device.target, NV) and device.target.sm >= 89):
            with pytest.raises(NoCandidate, match="bf16"):
                lib.matmul(x, y, out=half)
            continue
        with pytest.raises(NoCandidate, match="requires TN"):
            lib.matmul(x, y, out=half)
        lib.matmul(x, krn.tensor(np.ascontiguousarray(right.T), device=device).T, out=half)
        _assert_normwise(half.numpy(), want, RTOL_BF16)


def test_a_bias_of_the_outputs_type_adds_and_one_of_another_type_is_refused_on_every_device() -> None:
    rng = np.random.default_rng(23)
    a, b = rng.standard_normal((16, 8)).astype(np.float32), rng.standard_normal((8, 16)).astype(np.float32)
    bias = rng.standard_normal(16).astype(np.float32)
    for device in krn.devices():
        with device:
            out = lib.matmul(krn.tensor(a), krn.tensor(b), epilogue=lib.Epilogue.BIAS, bias=krn.tensor(bias)).numpy()
            np.testing.assert_allclose(out, a @ b + bias, rtol=RTOL_F32, atol=1e-5, err_msg=str(device))
            with pytest.raises(TypeError, match="a bias takes the output's type"):
                lib.matmul(
                    krn.tensor(a), krn.tensor(b), epilogue=lib.Epilogue.BIAS, bias=krn.tensor(bias.astype(np.float16))
                )
