from functools import partial

import ml_dtypes
import numpy as np
import pytest

import krn
from krn import Lib, Matrix, PerformanceWarning, T, configure, items, kernel, lib
from krn.errors import AccessError, StreamOwnerError, TargetError
from krn.facts.targets import CPU, NV, Apple, Dtype
from krn.lang.apple import mps, mpsgraph, npu
from krn.lib.candidates import Declined, NoCandidate
from krn.runtime.launcher import take_launch_device

# the library's float16 product at sizes that take each route a device has: a product too small for a second device, a
# whole product on one that has a matrix engine beside the GPU, and one split between the two
SIZES = ((64, 64, 64), (1024, 1024, 1024), (1536, 2048, 1536), (2048, 512, 4096))
BOUND = 2e-3  # of the largest entry: a float16 result rounds to 2^-11 of it, and every route accumulates wider


def _reference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a.astype(np.float64) @ b.astype(np.float64)


@pytest.mark.hardware
@pytest.mark.parametrize("wide", [False, True])
def test_krn_bfloat16_projection_with_partial_tiles(wide: bool) -> None:
    rng = np.random.default_rng(17)
    a, b = (rng.integers(-23, 24, dims).astype(ml_dtypes.bfloat16) for dims in ((19, 35), (35, 81)))
    expected = _reference(a, b).astype(np.float32 if wide else ml_dtypes.bfloat16)
    for device in krn.devices():
        if not (
            isinstance(device.target, (Apple, CPU))
            or (isinstance(device.target, NV) and device.target.matrix_depth(Dtype.BF16, Dtype.BF16) is not None)
        ):
            continue
        left, right = (krn.tensor(value, device=device) for value in (a, b))
        out = krn.zeros((19, 81), dtype=T.f32 if wide else T.bf16, device=device)
        with configure(lib=Lib(mode="ours")):
            plan = lib.plan_matmul(left, right, out=out)
            assert plan() is out
        np.testing.assert_array_equal(out.numpy().astype(np.float32), expected.astype(np.float32))


@pytest.mark.hardware
@pytest.mark.parametrize("rows", [64, npu.EXTENT])
def test_neural_engine_prefix_and_one_gpu_tail_row(rows: int) -> None:
    device = next((device for device in krn.devices() if device.target.arch == "apple_m4"), None)
    if device is None or npu.unavailable():
        pytest.skip("requires an M4 GPU and Neural Engine")
    a, b, left, right = _tensors(device, (rows + 1, 128, 128), np.float16)
    result = krn.empty((rows + 1, 128), device=device, dtype=T.f16)
    run = npu.prepare(a, b, result, rows=rows)
    take_launch_device()
    assert run() is result
    assert take_launch_device() is device
    expected = _reference(left, right)
    np.testing.assert_allclose(result.numpy(), expected, atol=BOUND * np.abs(expected).max(), rtol=0)
    mps.prepare(a, b, result, first=rows + 1)()
    assert take_launch_device() is None


@pytest.mark.hardware
def test_prepared_neural_projection_reuses_live_inputs_after_shape_changes() -> None:
    device = next((d for d in krn.devices() if d.target.arch == "apple_m4"), None)
    if device is None or npu.unavailable():
        pytest.skip("requires an M4 GPU and Neural Engine")
    a, b, left, right = _tensors(device, (65, 128, 128), np.float16)
    out = krn.empty((65, 128), dtype=T.f16, device=device)
    product = npu.prepare(a, b, out, rows=64)
    for step in range(3):
        if step == 2:
            for multiple in range(1, npu.LOADED + 1):
                rows = npu.LANE * multiple
                npu.program(("alternate projection", rows), npu.matmul_mil(rows, 32, 32))
        np.copyto(np.asarray(a), left * (step + 1))
        np.copyto(np.asarray(b), -right if step == 1 else right)
        expected = _reference(left * (step + 1), -right if step == 1 else right)
        assert product() is out
        np.testing.assert_allclose(out.numpy(), expected, atol=BOUND * np.abs(expected).max(), rtol=0)


@pytest.mark.parametrize(("m", "k", "n"), SIZES)
def test_a_float16_product_agrees_with_numpy_through_whichever_route_the_library_takes(m: int, k: int, n: int) -> None:
    """`lib.matmul` of float16 matrices is the product of its stored values to the float16 rounding of its result, at
    each size, whether a vendor library, the matrix engine beside the GPU, a split of the rows between both, or our own
    kernel runs it, and the explanation names the route."""
    rng = np.random.default_rng(m + k + n)
    a_host, b_host = rng.uniform(-1, 1, (m, k)).astype(np.float16), rng.uniform(-1, 1, (k, n)).astype(np.float16)
    want = _reference(a_host, b_host)
    for device in krn.devices():
        a, b = krn.tensor(a_host, device=device), krn.tensor(b_host, device=device)
        out = lib.matmul(a, b)
        assert lib.explain_matmul(a, b).algorithm, device
        error = float(np.abs(out.numpy().astype(np.float64) - want).max() / np.abs(want).max())
        assert error < BOUND, (device, error)


def test_a_product_pinned_to_the_neural_engine_agrees_with_numpy_or_is_refused_by_name() -> None:
    """A device with a Neural Engine runs a float16 product there, in place in the tensors' buffers, and refuses a wider
    type by name; a device with none refuses the pin by name."""
    rng = np.random.default_rng(7)
    m, k, n = 2048, 1024, 2048
    a_host, b_host = rng.uniform(-1, 1, (m, k)).astype(np.float16), rng.uniform(-1, 1, (k, n)).astype(np.float16)
    want = _reference(a_host, b_host)
    for device in krn.devices():
        a, b = krn.tensor(a_host, device=device), krn.tensor(b_host, device=device)
        with configure(lib=Lib(mode="npu")):
            if "npu" not in device.target.libraries:
                with pytest.raises(NoCandidate, match="npu"):
                    lib.matmul(a, b)
                continue
            out = lib.matmul(a, b)
            assert lib.explain_matmul(a, b).algorithm == "npu", device
            error = float(np.abs(out.numpy().astype(np.float64) - want).max() / np.abs(want).max())
            assert error < BOUND, (device, error)
            wide = (
                krn.tensor(a_host.astype(np.float32), device=device),
                krn.tensor(b_host.astype(np.float32), device=device),
            )
            with pytest.raises(NoCandidate, match="float16"):
                lib.matmul(*wide)


def test_a_float8_product_is_widened_where_the_device_has_no_8_bit_product_and_agrees_with_numpy() -> None:
    """An Apple GPU has no 8-bit float product, and every value of one is exact in float16, so `lib.matmul` widens
    the operands on the device and multiplies float16 into a float32 result, which is the product of the stored
    values to float32 accumulation."""
    rng = np.random.default_rng(13)
    a_host = rng.uniform(-2, 2, (96, 128)).astype(ml_dtypes.float8_e4m3fn)
    b_host = rng.uniform(-2, 2, (128, 64)).astype(ml_dtypes.float8_e4m3fn)
    want = _reference(a_host.astype(np.float32), b_host.astype(np.float32))
    for device in krn.devices():
        if "mps" not in device.target.libraries:
            continue
        a, b = krn.tensor(a_host, device=device), krn.tensor(b_host, device=device)
        with pytest.warns(PerformanceWarning, match="widens"):
            out = lib.matmul(a, b)
        assert out.dtype is T.f32
        np.testing.assert_allclose(out.numpy(), want, rtol=1e-5, atol=1e-4)


def test_a_bfloat16_product_agrees_with_numpy_on_a_device_whose_library_takes_it() -> None:
    """MPS has no type for bfloat16, so an Apple GPU's product of two bfloat16 matrices can run as a graph, and agrees
    with the product of the stored values to the bfloat16 rounding of its result, whichever body the call takes: the
    graph where the library is pinned to it, and the fastest for the problem otherwise."""
    rng = np.random.default_rng(11)
    a_host = rng.uniform(-1, 1, (512, 256)).astype(ml_dtypes.bfloat16)
    b_host = rng.uniform(-1, 1, (256, 384)).astype(ml_dtypes.bfloat16)
    want = _reference(a_host.astype(np.float32), b_host.astype(np.float32))
    for device in krn.devices():
        if "mpsgraph" not in device.target.libraries:
            continue
        a, b = krn.tensor(a_host, device=device), krn.tensor(b_host, device=device)
        for pinned in ("mpsgraph", "auto"):
            with configure(lib=Lib(mode=pinned)):
                out = lib.matmul(a, b)
                assert out.dtype is T.bf16
                algorithm = lib.explain_matmul(a, b).algorithm
                assert algorithm, device
                if pinned != "auto":
                    assert algorithm == pinned, device
                error = float(np.abs(out.numpy().astype(np.float64) - want).max() / np.abs(want).max())
                assert error < 8e-3, (device, pinned, error)


@kernel
def clear(out: Matrix[T.f16]) -> None:
    for i, j in items(out):
        out[i, j] = 0.0


def _tensors(device: krn.host.Device, shape: tuple[int, int, int], dtype: type) -> tuple:
    """Two tensors and their host values of `dtype`, for a product of `shape` (m, k, n)."""
    m, k, n = shape
    rng = np.random.default_rng(m + n)
    a_host, b_host = rng.uniform(-1, 1, (m, k)).astype(dtype), rng.uniform(-1, 1, (k, n)).astype(dtype)
    return krn.tensor(a_host, device=device), krn.tensor(b_host, device=device), a_host, b_host


def test_native_apple_products_validate_buffers_and_stream_before_submission() -> None:
    device = next((d for d in krn.devices() if "mps" in d.target.libraries), None)
    if device is None:
        pytest.skip("requires an Apple GPU")
    left = krn.empty((128, 64), dtype=T.f16, device=device)
    right = krn.empty((64, 128), dtype=T.f16, device=device)
    out = krn.tensor(np.ones((128, 128), np.float16), device=device)
    for prepare in (mps.prepare, mpsgraph.prepare, npu.prepare):
        with pytest.raises(ValueError, match="matching inner extents"):
            prepare(left, left)
        with pytest.raises(ValueError, match=r"\(128, 128\)"):
            prepare(left, right, out=right)
        for other in (available for available in krn.devices() if available is not device):
            with pytest.raises(AccessError):
                prepare(left, krn.empty(right.shape, dtype=T.f16, device=other))
            with pytest.raises(StreamOwnerError):
                prepare(left, right, stream=other.default_stream)
    for first in (-1, 129):
        with pytest.raises(ValueError, match="first product row"):
            mps.prepare(left, right, out, first=first)
    assert mps.prepare(left, right, out, first=128)() is out
    np.testing.assert_array_equal(out.numpy(), 1)


@pytest.mark.hardware
@pytest.mark.parametrize("route", ["matmul", "plan", "stacked", "mps", "mpsgraph", "npu"])
def test_matrix_products_respect_a_read_only_output(route: str) -> None:
    devices = [d for d in krn.devices() if route in ("matmul", "plan", "stacked") or route in d.target.libraries]
    if not devices:
        pytest.skip(f"requires a device with {route}")
    for device in devices:
        stored = krn.zeros(128 * 128, dtype=T.f16, device=device)
        out = device._import_dlpack(stored, T.f16).reshape(128, 128)
        assert not out.permission.write
        matrix = krn.ones(128 * 128, dtype=T.f16, device=device).reshape(128, 128)
        with pytest.raises(TargetError, match="does not permit writes"):
            if route == "stacked":
                right = krn.ones((2, 128, 128), dtype=T.f16, device=device)
                lib.matmul(matrix.reshape(2, 64, 128), right, out=out.reshape(2, 64, 128))
            elif route == "plan":
                lib.plan_matmul(matrix, matrix, out=out)
            elif route == "npu":
                npu.prepare(matrix, matrix, out, rows=64)
            elif route == "mps":
                mps.prepare(matrix, matrix, out)
            elif route == "mpsgraph":
                mpsgraph.prepare(matrix, matrix, out)
            else:
                lib.matmul(matrix, matrix, out=out)
        np.testing.assert_array_equal(stored.numpy(), 0)


def test_the_apple_libraries_are_plain_functions_of_tensors() -> None:
    """`krn.lang.apple.mps.matmul`, `mpsgraph.matmul` and `npu.matmul` multiply tensors with no `lib` call, each of the
    types it takes and the rows of a split, and raise `Declined` naming the reason for another."""
    for device in krn.devices():
        if "mps" not in device.target.libraries:
            continue
        a, b, a_host, b_host = _tensors(device, (256, 128, 192), np.float16)
        want = _reference(a_host, b_host)
        for body in (mps.matmul, mpsgraph.matmul, partial(npu.matmul, rows=256)):
            out = body(a, b)
            error = float(np.abs(out.numpy().astype(np.float64) - want).max() / np.abs(want).max())
            assert error < BOUND, (body, error)
        rows = np.zeros((256, 192), np.float32)
        half = krn.tensor(rows, device=device)
        wide = mps.matmul(a, b, half, first=128)
        assert np.abs(wide.numpy()[:128]).max() == 0.0, "MPS wrote rows before `first`"
        error = float(np.abs(wide.numpy()[128:] - want[128:]).max() / np.abs(want).max())
        assert error < BOUND, error
        split = npu.matmul(a, b, rows=128)
        error = float(np.abs(split.numpy().astype(np.float64) - want).max() / np.abs(want).max())
        assert error < BOUND, error
        floats = krn.tensor(a_host.astype(np.float32), device=device)
        with pytest.raises(Declined, match="float16"):
            npu.matmul(floats, floats)
        bfloats = krn.tensor(a_host.astype(ml_dtypes.bfloat16), device=device)
        with pytest.raises(Declined, match="f16 or f32"):
            mps.matmul(bfloats, bfloats.T)


def test_a_product_is_pinned_to_each_body_a_device_has_and_refused_by_name_elsewhere() -> None:
    """A pin names a body of the `General` that runs the product: `explain` names it, the call agrees with NumPy, and a
    device without that body refuses the pin by name."""
    for device in krn.devices():
        a, b, a_host, b_host = _tensors(device, (2048, 1024, 2048), np.float16)
        want = _reference(a_host, b_host)
        for body in ("npu", "mps", "mpsgraph"):
            with configure(lib=Lib(mode=body)):
                if body not in device.target.libraries:
                    with pytest.raises(NoCandidate, match=body):
                        lib.matmul(a, b)
                    continue
                if body == "mpsgraph":
                    with pytest.raises(NoCandidate, match="bfloat16"):
                        lib.matmul(a, b)
                    continue
                out = lib.matmul(a, b)
                assert lib.explain_matmul(a, b).algorithm == body
                error = float(np.abs(out.numpy().astype(np.float64) - want).max() / np.abs(want).max())
                assert error < BOUND, (device, body, error)


@pytest.mark.parametrize(
    ("dtype", "shape"),
    [
        (np.float16, (64, 64, 64)),
        (np.float16, (512, 512, 512)),
        (np.float16, (1024, 1024, 1024)),
        (ml_dtypes.bfloat16, (256, 256, 256)),
        (np.float32, (512, 256, 128)),
    ],
)
def test_a_plan_runs_the_product_again_with_nothing_else_done(dtype: type, shape: tuple[int, int, int]) -> None:
    """A plan of a product runs the body that is fastest for it, names it, and multiplies again each time it is called,
    into the tensor it was made with."""
    for device in krn.devices():
        with device:
            if dtype is ml_dtypes.bfloat16 and "mpsgraph" not in device.target.libraries:
                continue
            a, b, a_host, b_host = _tensors(device, shape, dtype)
            want = a_host.astype(np.float64) @ b_host.astype(np.float64)
            bound = 8e-3 if dtype is ml_dtypes.bfloat16 else BOUND
            plan = lib.plan_matmul(a, b)
            assert plan.algorithm
            for _ in range(3):
                out = plan()
                assert out is plan.out
                error = float(np.abs(out.numpy().astype(np.float64) - want).max() / np.abs(want).max())
                assert error < bound, (device, plan.algorithm, error)
            if dtype is np.float16 and plan.algorithm != "npu":
                clear(plan.out, launch=krn.Items(plan.out.shape[0] * plan.out.shape[1]))
                plan()
                error = float(np.abs(plan.out.numpy().astype(np.float64) - want).max() / np.abs(want).max())
                assert error < bound, (device, plan.algorithm, error)


def test_a_plan_refuses_operands_it_would_have_to_widen() -> None:
    """A plan holds no conversion, so fp8 operands that an Apple GPU widens on each call are refused by name."""
    for device in krn.devices():
        if "mps" not in device.target.libraries:
            continue
        a = krn.tensor(np.ones((64, 64), ml_dtypes.float8_e4m3fn), device=device)
        with pytest.raises(NoCandidate, match="as they are stored"):
            lib.plan_matmul(a, a)
