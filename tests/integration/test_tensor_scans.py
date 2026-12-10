import numpy as np
import pytest

import krn
from krn import T

SHAPES = [(70, 67), (3, 70, 67)]


def _softmax_reference(a: np.ndarray, axis: int) -> np.ndarray:
    b = a.astype(np.float64)
    e = np.exp(b - b.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize(("dtype", "rtol", "atol"), [(np.float32, 1e-4, 1e-6), (np.float16, 2**-9, 2**-14)])
def test_softmax_matches_numpy_on_every_axis_and_device(
    shape: tuple[int, ...], dtype: type[np.generic], rtol: float, atol: float
) -> None:
    rng = np.random.default_rng(0)
    a = (4 * rng.standard_normal(shape)).astype(dtype)
    for device in krn.devices():
        x = krn.tensor(a, device=device)
        for axis in range(-len(shape), len(shape)):
            result = x.softmax(axis=axis)
            assert result.shape == shape
            assert result.numpy().dtype == dtype
            np.testing.assert_allclose(result.numpy(), _softmax_reference(a, axis), rtol=rtol, atol=atol)


@pytest.mark.parametrize("keys", [5, 300, 4100])
def test_softmax_of_rows_masked_with_negative_infinity_matches_numpy_on_every_device(keys: int) -> None:
    a = np.random.default_rng(1).uniform(-4, 4, (64, keys)).astype(np.float32)
    a[np.arange(keys) > np.arange(64)[:, None]] = -np.inf
    for device in krn.devices():
        result = krn.tensor(a, device=device).softmax(axis=-1).numpy()
        np.testing.assert_allclose(result, _softmax_reference(a, -1), rtol=1e-4, atol=1e-6, err_msg=device.target.arch)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", [np.float32, np.int32])
def test_cumsum_matches_numpy_on_every_axis_and_device(shape: tuple[int, ...], dtype: type[np.generic]) -> None:
    rng = np.random.default_rng(0)
    a = rng.standard_normal(shape).astype(dtype) if dtype is np.float32 else rng.integers(-50, 50, shape, dtype=dtype)
    for device in krn.devices():
        x = krn.tensor(a, device=device)
        for axis in range(-len(shape), len(shape)):
            result = x.cumsum(axis=axis)
            expected = np.cumsum(a, axis=axis, dtype=np.float64)
            assert result.shape == shape
            np.testing.assert_allclose(result.numpy(), expected, rtol=1e-4, atol=1e-4)


def test_integer_cumsum_wraps_in_its_own_type_on_every_device() -> None:
    a = np.full((2, 3), 2**30, dtype=np.int32)
    expected = np.cumsum(a, axis=1, dtype=np.int32)
    for device in krn.devices():
        result = krn.tensor(a, device=device).cumsum(axis=1)
        assert result.numpy().dtype == np.int32
        np.testing.assert_array_equal(result.numpy(), expected)


def test_cumprod_exclusive_reverse_and_masked_cumsum_match_numpy_on_every_axis_and_device() -> None:
    """The scan variants over every axis of a ragged rank-3 float tensor, against float64 NumPy: a running product, an
    exclusive sum (the elements before each position), a reverse sum (from the end), and a masked sum (the elements the
    mask holds add, the others add nothing)."""
    rng = np.random.default_rng(11)
    a = rng.uniform(0.9, 1.1, (3, 70, 67)).astype(np.float32)
    keep = rng.random((3, 70, 67)) < 0.6
    reference64 = a.astype(np.float64)
    for device in krn.devices():
        x, mask = krn.tensor(a, device=device), krn.tensor(keep, device=device)
        for axis in (0, 1, 2, -1):
            np.testing.assert_allclose(
                x.cumprod(axis=axis).numpy(), np.cumprod(reference64, axis=axis), rtol=1e-4, err_msg=f"cumprod {axis}"
            )
            np.testing.assert_allclose(
                x.cumsum(axis, exclusive=True).numpy(),
                np.cumsum(reference64, axis=axis) - reference64,
                rtol=1e-4,
                atol=1e-4,
                err_msg=f"exclusive {axis}",
            )
            np.testing.assert_allclose(
                x.cumsum(axis, reverse=True).numpy(),
                np.flip(np.cumsum(np.flip(reference64, axis), axis), axis),
                rtol=1e-4,
                atol=1e-4,
                err_msg=f"reverse {axis}",
            )
            np.testing.assert_allclose(
                x.cumsum(axis, where=mask).numpy(),
                np.cumsum(np.where(keep, reference64, 0.0), axis=axis),
                rtol=1e-4,
                atol=1e-4,
                err_msg=f"masked {axis}",
            )
        ints = rng.integers(-3, 4, (5, 130)).astype(np.int32)
        y = krn.tensor(ints, device=device)
        np.testing.assert_array_equal(y.cumsum(1, exclusive=True).numpy(), np.cumsum(ints, 1) - ints)
        np.testing.assert_array_equal(y.cumsum(1, reverse=True).numpy(), np.flip(np.cumsum(np.flip(ints, 1), 1), 1))
        np.testing.assert_array_equal(y.cumprod(1).numpy(), np.cumprod(ints.astype(np.int64), 1).astype(np.int32))


def test_scan_options_combine_along_rows_and_not_along_another_axis() -> None:
    """Along the rows of a matrix one scan takes every option, checked against NumPy. Along another axis each option is
    a scan of its own, so combining them is refused by name before any launch, except where the device's vendor
    graph runs the unmasked scan (MPSGraph on an Apple GPU), which takes both options along any axis."""
    rng = np.random.default_rng(5)
    a = rng.standard_normal((6, 301)).astype(np.float32)
    keep = rng.random((6, 301)) < 0.6
    whole, kept = a.astype(np.float64), np.where(keep, a.astype(np.float64), 0.0)
    after = np.flip(np.cumsum(np.flip(whole, 1), 1), 1)
    for device in krn.devices():
        x, mask = krn.tensor(a, device=device), krn.tensor(keep, device=device)
        combined = {
            "exclusive reverse": (x.cumsum(1, exclusive=True, reverse=True), after - whole),
            "masked reverse": (x.cumsum(1, reverse=True, where=mask), np.flip(np.cumsum(np.flip(kept, 1), 1), 1)),
            "masked exclusive": (x.cumsum(1, exclusive=True, where=mask), np.cumsum(kept, 1) - kept),
        }
        for name, (got, want) in combined.items():
            np.testing.assert_allclose(got.numpy(), want, rtol=1e-4, atol=1e-4, err_msg=f"{name} on {device}")
        try:
            down = x.cumsum(0, exclusive=True, reverse=True).numpy()
        except NotImplementedError as refused:
            assert "exclusive reverse cumsum is not built" in str(refused), f"{device}: {refused}"
        else:
            want = np.flip(np.cumsum(np.flip(whole, 0), 0), 0) - whole
            np.testing.assert_allclose(down, want, rtol=1e-4, atol=1e-4, err_msg=f"exclusive reverse down on {device}")
        with pytest.raises(TypeError, match="masked cumsum takes no exclusive or reverse option"):
            x.cumsum(0, reverse=True, where=mask)


def test_scans_reject_out_of_range_axes_and_misshapen_masks_before_dispatch() -> None:
    for device in krn.devices():
        x = krn.tensor(np.ones((2, 3), np.float32), device=device)
        mask = krn.tensor(np.ones((3, 2), np.bool_), device=device)
        for axis in (3, -3):
            for scan in (x.cumsum, x.cumprod):
                with pytest.raises(IndexError, match="out of range"):
                    scan(axis)
        for axis in (0, 1):
            with pytest.raises(ValueError, match="mask shape"):
                x.cumsum(axis, where=mask)


def test_cumsum_of_each_form_of_call_matches_numpy_on_every_device() -> None:
    """The plain call of a vector or a matrix, at the default or a negative axis, goes to the held scan; a result type
    other than the operand's, or a mask, to a scan of its own. An integer sum wraps in the operand's type, which a
    result type changes as `D=` does, the result only; a mask that is not boolean is refused by name."""
    rng = np.random.default_rng(11)
    ints = rng.integers(-100, 100, (6, 40), dtype=np.int8)
    keep = rng.random((6, 40)) < 0.5
    rows = np.cumsum(ints, 1, dtype=np.int8)
    for device in krn.devices():
        x, row, mask = (krn.tensor(each, device=device) for each in (ints, ints[0], keep))
        forms = {
            "a vector": (row.cumsum(), rows[0]),
            "a vector at axis -1": (row.cumsum(-1), rows[0]),
            "a matrix at axis -2": (x.cumsum(-2), np.cumsum(ints, 0, dtype=np.int8)),
            "a matrix into int32": (x.cumsum(1, dtype=T.i32), rows.astype(np.int32)),
            "a matrix into its own type": (x.cumsum(1, dtype=T.i8), rows),
            "a masked matrix": (x.cumsum(-1, where=mask), np.cumsum(np.where(keep, ints, 0), 1, dtype=np.int8)),
        }
        for name, (got, want) in forms.items():
            answer = got.numpy()
            assert answer.dtype == want.dtype, f"{name} on {device}: {answer.dtype}"
            np.testing.assert_array_equal(answer, want, err_msg=f"{name} on {device}")
        with pytest.raises(TypeError, match="boolean mask"):
            x.cumsum(1, where=x)
