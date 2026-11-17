"""The reductions of a tile on every device `krn.devices()` lists, each against NumPy: sum, prod, mean, norm,
logsumexp, max and min over the axis of a ragged 5 by 250 matrix; the rules of the accumulation policy (the result is
the operand's type, a float of at most 32 bits accumulates in f32, an integer in its own type, `Acc=` and `D=` each
name one and neither changes the other, a narrowing accumulator checks each operand as `.to(...)` does, and a float
refuses an integer accumulator by name); and the block templates over 2 by 2 blocks. A float64 sum stays f64 where the
device has 64-bit floats, and is refused by name where it has none."""

import numpy as np
import pytest

import krn
from krn.errors import CaptureError, TargetError
from krn.facts.targets import Feature
from tests.kernels import reduction_callers as callers

ROWS = {
    "sum": (callers.row_sum, lambda x: x.sum(axis=1, keepdims=True), (-1.0, 1.0)),
    "prod": (callers.row_prod, lambda x: x.prod(axis=1, keepdims=True), (0.99, 1.01)),
    "mean": (callers.row_mean, lambda x: x.mean(axis=1, keepdims=True), (-1.0, 1.0)),
    "norm": (callers.row_norm, lambda x: np.sqrt((x * x).sum(axis=1, keepdims=True)), (-1.0, 1.0)),
    "logsumexp": (callers.row_logsumexp, lambda x: np.log(np.exp(x).sum(axis=1, keepdims=True)), (-3.0, 3.0)),
    "max": (callers.row_max, lambda x: x.max(axis=1, keepdims=True), (-3.0, 3.0)),
    "min": (callers.row_min, lambda x: x.min(axis=1, keepdims=True), (-3.0, 3.0)),
}
BLOCKS = {
    "sum": (callers.block_sum, lambda b: b.sum(axis=(1, 3))),
    "mean": (callers.block_mean, lambda b: b.mean(axis=(1, 3))),
    "max": (callers.block_max, lambda b: b.max(axis=(1, 3))),
    "min": (callers.block_min, lambda b: b.min(axis=(1, 3))),
}


def _matrix(low: float, high: float, dtype: type = np.float32) -> np.ndarray:
    return np.random.default_rng(7).uniform(low, high, (5, 250)).astype(dtype)


@pytest.mark.receipt(case="reconcile-reductions", level="device")
def test_each_row_reduction_matches_numpy_on_every_device(request: pytest.FixtureRequest) -> None:
    for name, (kernel, reference, domain) in ROWS.items():
        x = _matrix(*domain)
        want = reference(x.astype(np.float64))
        for device in krn.devices():
            request.node.user_properties.append(("krn.device", device.target.arch))
            out = np.zeros((5, 1), np.float32)
            kernel[device](x, out)
            np.testing.assert_allclose(out, want, rtol=1e-4, atol=1e-5, err_msg=f"{name} on {device}")


@pytest.mark.receipt(case="reconcile-reductions", level="device")
def test_a_half_sum_accumulates_in_f32_and_returns_half_on_every_device(request: pytest.FixtureRequest) -> None:
    x = _matrix(-1.0, 1.0, np.float16)
    want = x.astype(np.float64).sum(axis=1, keepdims=True)
    for device in krn.devices():
        request.node.user_properties.append(("krn.device", device.target.arch))
        out = np.zeros((5, 1), np.float16)
        callers.row_sum_half[device](x, out)
        assert out.dtype == np.float16
        # one rounding to half of an f32 sum: within half a unit in the last place of each row's sum
        np.testing.assert_allclose(out.astype(np.float64), want, rtol=1e-3, atol=1e-4, err_msg=f"f16 sum on {device}")


@pytest.mark.receipt(case="reconcile-reductions", level="device")
def test_a_named_f32_accumulator_of_a_half_sum_still_returns_half_on_every_device(
    request: pytest.FixtureRequest,
) -> None:
    x = _matrix(-1.0, 1.0, np.float16)
    want = x.astype(np.float64).sum(axis=1, keepdims=True)
    for device in krn.devices():
        request.node.user_properties.append(("krn.device", device.target.arch))
        out = np.zeros((5, 1), np.float16)
        callers.row_sum_half_accumulated[device](x, out)
        assert out.dtype == np.float16
        np.testing.assert_allclose(
            out.astype(np.float64), want, rtol=1e-3, atol=1e-4, err_msg=f"Acc=f32 sum on {device}"
        )


@pytest.mark.receipt(case="reconcile-reductions", level="device")
def test_a_half_sum_with_a_float_result_returns_f32_on_every_device(request: pytest.FixtureRequest) -> None:
    x = _matrix(-1.0, 1.0, np.float16)
    want = x.astype(np.float64).sum(axis=1, keepdims=True)
    for device in krn.devices():
        request.node.user_properties.append(("krn.device", device.target.arch))
        out = np.zeros((5, 1), np.float32)
        callers.row_sum_half_wide[device](x, out)
        assert out.dtype == np.float32
        np.testing.assert_allclose(out, want, rtol=1e-5, atol=1e-5, err_msg=f"D=f32 sum on {device}")


@pytest.mark.receipt(case="reconcile-reductions", level="device")
def test_a_half_sum_with_a_half_accumulator_returns_half_on_every_device(request: pytest.FixtureRequest) -> None:
    x = _matrix(-1.0, 1.0, np.float16)
    want = x.astype(np.float64).sum(axis=1, keepdims=True)
    for device in krn.devices():
        request.node.user_properties.append(("krn.device", device.target.arch))
        out = np.zeros((5, 1), np.float16)
        callers.row_sum_half_named[device](x, out)
        assert out.dtype == np.float16
        # a float16 accumulator rounds at every add, so the bound is loose: the result is a half of the same sum
        np.testing.assert_allclose(out.astype(np.float64), want, atol=0.5, err_msg=f"Acc=f16 sum on {device}")


@pytest.mark.receipt(case="reconcile-reductions", level="device")
def test_unsigned_sum_and_maximum_keep_the_operand_type_and_are_exact_on_every_device(
    request: pytest.FixtureRequest,
) -> None:
    x = np.random.default_rng(3).integers(0, 1000, (5, 250), dtype=np.uint32)
    for device in krn.devices():
        request.node.user_properties.append(("krn.device", device.target.arch))
        total = np.zeros((5, 1), np.uint32)
        callers.row_sum_unsigned[device](x, total)
        np.testing.assert_array_equal(total, x.sum(axis=1, keepdims=True, dtype=np.uint32))
        largest = np.zeros((5, 1), np.uint32)
        callers.row_max_unsigned[device](x, largest)
        np.testing.assert_array_equal(largest, x.max(axis=1, keepdims=True))


@pytest.mark.receipt(case="reconcile-reductions", level="device")
def test_a_narrowing_accumulator_wraps_each_operand_as_to_does_on_every_device(request: pytest.FixtureRequest) -> None:
    rng = np.random.default_rng(11)
    small = rng.integers(0, 2, (5, 250), dtype=np.uint32)
    large = rng.integers(0, 1000, (5, 250), dtype=np.uint32)
    for device in krn.devices():
        request.node.user_properties.append(("krn.device", device.target.arch))
        out = np.zeros((5, 1), np.uint32)
        callers.row_sum_narrow[device](small, out)
        np.testing.assert_array_equal(out, small.sum(axis=1, keepdims=True, dtype=np.uint32))
        callers.row_sum_narrow[device](large, out)
        wrapped = large.astype(np.uint8).sum(axis=1, keepdims=True, dtype=np.uint8)
        np.testing.assert_array_equal(out, wrapped)


@pytest.mark.receipt(case="reconcile-reductions", level="device")
def test_a_float_sum_refuses_an_integer_accumulator_by_name_on_every_device(request: pytest.FixtureRequest) -> None:
    x = _matrix(-1.0, 1.0)
    for device in krn.devices():
        request.node.user_properties.append(("krn.device", device.target.arch))
        out = np.zeros((5, 1), np.int32)
        with pytest.raises(
            CaptureError, match=r"cannot accumulate f32 in i32: convert the operand with \.to\(\.\.\.\) first"
        ):
            callers.row_sum_float_integer[device](x, out)


@pytest.mark.receipt(case="reconcile-reductions", level="device")
def test_a_float64_sum_stays_float64_or_is_refused_by_name_on_every_device(request: pytest.FixtureRequest) -> None:
    x = _matrix(-1.0, 1.0)
    want = x.astype(np.float64).sum(axis=1, keepdims=True)
    for device in krn.devices():
        request.node.user_properties.append(("krn.device", device.target.arch))
        out = np.zeros((5, 1), np.float64)
        if device.target.has(Feature.FLOAT64):
            callers.row_sum_wide[device](x, out)
            assert out.dtype == np.float64
            np.testing.assert_allclose(out, want, rtol=1e-12, atol=1e-12, err_msg=f"f64 sum on {device}")
        else:
            with pytest.raises(TargetError, match="f64 is not available"):
                callers.row_sum_wide[device](x, out)


@pytest.mark.receipt(case="reconcile-reductions", level="device")
def test_each_block_template_matches_numpy_on_every_device(request: pytest.FixtureRequest) -> None:
    source = np.random.default_rng(5).standard_normal((16, 512)).astype(np.float32)
    blocks = source.astype(np.float64).reshape(8, 2, 256, 2)
    for name, (kernel, reference) in BLOCKS.items():
        for device in krn.devices():
            request.node.user_properties.append(("krn.device", device.target.arch))
            out = np.zeros((8, 256), np.float32)
            kernel[device](source, out, launch=krn.Tiles(source.shape, (8, 256)))
            np.testing.assert_allclose(out, reference(blocks), rtol=1e-5, atol=1e-5, err_msg=f"{name} on {device}")


@pytest.mark.receipt(case="reconcile-reductions", level="device")
def test_argmax_and_argmin_take_the_first_extremum_and_rank_nan_above_numbers_on_every_device(
    request: pytest.FixtureRequest,
) -> None:
    """Planted ties and NaNs over 250 lanes: a tie keeps the lowest index, the first NaN wins both argmax and argmin
    (NaN ranks above every number), and an all-equal row gives index 0. Each index equals NumPy's."""
    x = np.random.default_rng(7).uniform(-3, 3, (5, 250)).astype(np.float32)  # seed 7
    x[0, [40, 200]] = 9.0  # a tie at the maximum: index 40
    x[1, [77, 12]] = np.nan  # the first NaN is index 12
    x[2] = 7.0  # every lane ties: index 0
    x[3, [5, 99]] = -9.0  # a tie at the minimum: index 5
    for kernel, reference in ((callers.row_argmax, np.argmax), (callers.row_argmin, np.argmin)):
        want = reference(x, axis=1)
        for device in krn.devices():
            request.node.user_properties.append(("krn.device", device.target.arch))
            out = np.zeros((5, 1), np.int32)
            kernel[device](x, out)
            np.testing.assert_array_equal(out.ravel(), want, err_msg=f"{reference.__name__} on {device}")
    ints = np.random.default_rng(7).integers(-5, 5, (5, 250), dtype=np.int32)  # seed 7
    ints[4, [3, 240]] = 99  # a tie at the maximum: index 3
    for device in krn.devices():
        request.node.user_properties.append(("krn.device", device.target.arch))
        out = np.zeros((5, 1), np.int32)
        callers.row_argmax_i32[device](ints, out)
        np.testing.assert_array_equal(out.ravel(), np.argmax(ints, axis=1), err_msg=f"integer argmax on {device}")
