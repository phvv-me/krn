import ml_dtypes
import numpy as np
import pytest

import krn
from krn import Lib, T, configure, lib
from krn.errors import PerformanceWarning
from krn.lib.candidates import NoCandidate

# the library's float16 product at sizes that take each route a device has: a product too small for a second device, a
# whole product on one that has a matrix engine beside the GPU, and one split between the two
SIZES = ((64, 64, 64), (1024, 1024, 1024), (1536, 2048, 1536), (2048, 512, 4096))
BOUND = 2e-3  # of the largest entry: a float16 result rounds to 2^-11 of it, and every route accumulates wider


def _reference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a.astype(np.float64) @ b.astype(np.float64)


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
    """MPS has no type for bfloat16, so an Apple GPU's product of two bfloat16 matrices runs as a graph, and agrees with
    the product of the stored values to the bfloat16 rounding of its result."""
    rng = np.random.default_rng(11)
    a_host = rng.uniform(-1, 1, (512, 256)).astype(ml_dtypes.bfloat16)
    b_host = rng.uniform(-1, 1, (256, 384)).astype(ml_dtypes.bfloat16)
    want = _reference(a_host.astype(np.float32), b_host.astype(np.float32))
    for device in krn.devices():
        if "mpsgraph" not in device.target.libraries:
            continue
        a, b = krn.tensor(a_host, device=device), krn.tensor(b_host, device=device)
        out = lib.matmul(a, b)
        assert out.dtype is T.bf16
        assert lib.explain_matmul(a, b).algorithm == "mpsgraph", device
        error = float(np.abs(out.numpy().astype(np.float64) - want).max() / np.abs(want).max())
        assert error < 8e-3, (device, error)
