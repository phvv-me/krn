"""A host reduction of a device tensor matches NumPy: `sum`, `max`, `min` and `mean` over every axis, and over all
of them, of rank-2 and rank-3 tensors with extents ragged against 64-wide tiles, with and without keepdims, on every
device `krn.devices()` lists, for float32 and int32. A float16 sum accumulates in float32, so it matches a float64
reference to float16's rounding; a mean of an integer is refused by name, and an integer sum wraps in int32."""

import numpy as np
import pytest

import krn

SHAPES = [(70, 67), (3, 70, 67)]
OPS = [("sum", np.float32), ("max", np.float32), ("min", np.float32), ("mean", np.float32)]
INT_OPS = [("sum", np.int32), ("max", np.int32), ("min", np.int32)]


@pytest.mark.receipt(case="reconcile-mean", level="device")
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize(("op", "dtype"), [*OPS, *INT_OPS])
def test_every_axis_and_all_axes_match_numpy_on_every_device(
    shape: tuple[int, ...], op: str, dtype: type[np.generic], request: pytest.FixtureRequest
) -> None:
    rng = np.random.default_rng(0)  # seed 0
    a = rng.standard_normal(shape).astype(dtype) if dtype is np.float32 else rng.integers(-50, 50, shape, dtype=dtype)
    for device in krn.devices():
        request.node.user_properties.append(("krn.device", device.target.arch))
        x = krn.tensor(a, device=device)
        for axis in [*range(-len(shape), len(shape)), None]:
            for keepdims in (False, True):
                expected = getattr(np, op)(a, axis=axis, keepdims=keepdims)
                result = getattr(x, op)(axis=axis, keepdims=keepdims)
                assert result.shape == expected.shape
                np.testing.assert_allclose(result.numpy(), expected, rtol=1e-4, atol=1e-4)


@pytest.mark.receipt(case="reconcile-reductions", level="device")
def test_float16_sum_accumulates_in_float32_and_returns_float16_on_every_device(request: pytest.FixtureRequest) -> None:
    """Over 4096 terms near one half the sum nears 2048, where a float16 accumulator stalls, so the fold runs in float32
    and the result is rounded once to float16: within half a float16 ulp, 2**-11 of the value, which rtol 2**-10 covers.
    The all-axes sum of the smaller tensor stays below float16's largest value, 65504."""
    rng = np.random.default_rng(0)  # seed 0
    tall = rng.random((3, 4096, 67), dtype=np.float32).astype(np.float16)
    small = rng.random((2, 4096, 4), dtype=np.float32).astype(np.float16)
    for device in krn.devices():
        request.node.user_properties.append(("krn.device", device.target.arch))
        x = krn.tensor(tall, device=device)
        for keepdims in (False, True):
            result = x.sum(axis=1, keepdims=keepdims)
            expected = tall.astype(np.float64).sum(axis=1, keepdims=keepdims)
            assert result.numpy().dtype == np.float16
            np.testing.assert_allclose(result.numpy(), expected, rtol=2**-10, atol=0)
        total = krn.tensor(small, device=device).sum()
        assert total.numpy().dtype == np.float16
        np.testing.assert_allclose(total.numpy(), small.astype(np.float64).sum(), rtol=2**-10, atol=0)


@pytest.mark.receipt(case="reconcile-mean", level="device")
def test_mean_of_an_integer_is_refused_by_name_on_every_device(request: pytest.FixtureRequest) -> None:
    a = np.arange(12, dtype=np.int32).reshape(3, 4)
    for device in krn.devices():
        request.node.user_properties.append(("krn.device", device.target.arch))
        x = krn.tensor(a, device=device)
        for axis in (0, None):
            with pytest.raises(TypeError, match=r"mean of i32 is refused.*convert the tensor to a float first"):
                x.mean(axis=axis)


@pytest.mark.receipt(case="reconcile-reductions", level="device")
def test_integer_sum_wraps_in_its_own_type_on_every_device(request: pytest.FixtureRequest) -> None:
    a = np.full((2, 3), 2**30, dtype=np.int32)  # three of them sum to 3 * 2**30, which wraps past 2**31
    expected = np.sum(a, axis=1, dtype=np.int32)
    for device in krn.devices():
        request.node.user_properties.append(("krn.device", device.target.arch))
        np.testing.assert_array_equal(krn.tensor(a, device=device).sum(axis=1).numpy(), expected)


@pytest.mark.receipt(case="reconcile-reductions", level="device")
def test_argmax_and_argmin_match_numpy_on_every_axis_and_the_flat_tensor_on_every_device(
    request: pytest.FixtureRequest,
) -> None:
    """Planted ties and NaNs in a ragged rank-3 tensor: every axis, every keepdims and the flat form agree with NumPy
    bit for bit. A tie keeps the first position, the first NaN wins both argmax and argmin, and the result is int32."""
    a = np.random.default_rng(7).uniform(-3, 3, (3, 70, 67)).astype(np.float32)  # seed 7
    a[0, 5, 9] = a[0, 60, 9] = 9.0  # a tie at the maximum along axis 1: position 5
    a[1, 12, 3] = np.nan  # the first NaN along axis 1 is position 12
    a[2, :, 4] = -9.0  # a tie at the minimum everywhere: position 0
    for name, reference in (("argmax", np.argmax), ("argmin", np.argmin)):
        for device in krn.devices():
            request.node.user_properties.append(("krn.device", device.target.arch))
            x = krn.tensor(a, device=device)
            for axis in (0, 1, 2, -1, None):
                for keepdims in (False, True):
                    got = getattr(x, name)(axis=axis, keepdims=keepdims)
                    want = reference(a, axis=axis, keepdims=keepdims)
                    assert got.numpy().dtype == np.int32
                    np.testing.assert_array_equal(got.numpy(), want, err_msg=f"{name} axis={axis} on {device}")
