"""`lib.matmul` under each precision, on every device `krn.devices()` lists, against a NumPy reference.

`exact` is each routine's own arithmetic: float64 products are native FP64 where the device has it. `emulated` on
float64 is cuBLASLt's fixed-point FP64 emulation, which runs on NVIDIA Ampere and newer; its dynamic mantissa control
meets rtol 1e-12 on uniform and wide-range operands, and so does a fixed count of 48 bits. A device without FP64 (Apple)
and an NVIDIA device before Ampere refuse `emulated` by name, and so does a mantissa count that no emulated multiply
reads. Two float8_e4m3fn operands multiply in cuBLASLt's FP8 product on an NVIDIA card of sm_89 or later, with b in
the TN layout (the transposed view of an (n, k) matrix) and a bf16 or f32 result; b held dense is declined with that
fix, and any other device refuses FP8 by name. The bound is normwise, max |C - R| <= rtol * max |R|, so cancellation
along one row does not set the bar.
"""

import ml_dtypes
import numpy as np
import pytest

import krn
from krn import lib
from krn import types as T
from krn.errors import TargetError
from krn.facts.targets import NV, Feature
from krn.lib.candidates import NoCandidate
from krn.lib.lib_cublaslt import version
from krn.runtime.host import Device

RTOL_F64 = 1e-12
RTOL_F32 = 1e-5
RTOL_TF32 = 1e-2
RTOL_BF16 = 2.0**-6  # a few spacings of the bf16 result at the scale of the product
RTOL_FP8_F32 = 2.0**-10  # the FP8 tensor core's accumulation: 2.7e-4 of the scale at 1024**3 on the RTX 4090
FP8_SHAPES = [(64, 128, 32), (256, 512, 128)]  # multiples of 16, as cuBLASLt's FP8 kernels need
SHAPES = [(50, 70, 38), (256, 300, 129)]  # ragged on every axis, as the edge tiles of the kernelbench folders are
REFUSAL = "FP64 emulation needs an NVIDIA tensor-core device"


def _operands(shape: tuple[int, int, int], kind: str) -> tuple[np.ndarray, np.ndarray]:
    m, k, n = shape
    rng = np.random.default_rng(0)  # seed 0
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
def test_fp8_product_runs_in_the_tn_layout_from_sm_89_and_is_refused_by_name_elsewhere(
    shape: tuple[int, int, int],
) -> None:
    left, right = (part.astype(ml_dtypes.float8_e4m3fn) for part in _operands(shape, "normal"))
    for device in krn.devices():
        x, y = krn.tensor(left, device=device), krn.tensor(right, device=device)
        fp8_sm89 = isinstance(device.target, NV) and device.target.sm >= 89
        for out_type, rtol in ((T.bf16, RTOL_BF16), (T.f32, RTOL_FP8_F32)):
            out = krn.empty((shape[0], shape[2]), dtype=out_type, device=device)
            if not fp8_sm89:
                with pytest.raises(NoCandidate, match="f8e4m3fn"):
                    lib.matmul(x, y, out=out)
                continue
            with pytest.raises(NoCandidate, match="requires TN"):
                lib.matmul(x, y, out=out)
            lib.matmul(x, krn.tensor(np.ascontiguousarray(right.T), device=device).T, out=out)
            _assert_normwise(out.numpy(), left.astype(np.float64) @ right.astype(np.float64), rtol)
