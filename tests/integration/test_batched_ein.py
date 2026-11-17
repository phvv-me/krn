"""The batched product `b m k, b k n -> b m n` with `krn.ein` on every device `krn.devices()` lists, against NumPy
einsum: one launch whose z grid axis is the batch, with ragged tiles. A batch that is not the leading axis of both
inputs and of the output, a contracted axis in the other position, and brackets are refused by name on every device."""

import ml_dtypes
import numpy as np
import pytest

import krn
from krn import types as T
from krn.errors import EinError, TargetError

RNG = np.random.default_rng(11)
X = RNG.standard_normal((3, 20, 24)).astype(np.float32)
Y = RNG.standard_normal((3, 24, 17)).astype(np.float32)


def test_a_batched_product_matches_numpy_einsum_on_every_device() -> None:
    want = np.einsum("bmk,bkn->bmn", X.astype(np.float64), Y.astype(np.float64))
    for device in krn.devices():
        out = krn.ein("b m k, b k n -> b m n", krn.tensor(X, device=device), krn.tensor(Y, device=device)).numpy()
        np.testing.assert_allclose(out, want, rtol=1e-4, atol=1e-4, err_msg=str(device))


@pytest.mark.parametrize(
    ("expr", "left", "right", "reason"),
    [
        ("m b k, b k n -> b m n", X.transpose(1, 0, 2), Y, "a batched product is"),
        ("b m k, b n k -> b m n", X, Y.transpose(0, 2, 1), "a batched product is"),
        ("b m k, b k n -> m b n", X, Y, "the output of a batched product must be"),
        ("b [m] k, b k n -> b m n", X, Y, "brackets name the axes an op reduces"),
    ],
)
def test_other_batch_placements_are_refused_by_name_on_every_device(
    expr: str, left: np.ndarray, right: np.ndarray, reason: str
) -> None:
    for device in krn.devices():
        with pytest.raises(EinError, match=reason):
            krn.ein(
                expr,
                krn.tensor(np.ascontiguousarray(left), device=device),
                krn.tensor(np.ascontiguousarray(right), device=device),
            )


def test_float16_and_bfloat16_accumulate_in_float32_on_every_device() -> None:
    for host_dtype in (np.float16, ml_dtypes.bfloat16):
        x_host, y_host = X.astype(host_dtype), Y.astype(host_dtype)
        want = np.einsum("bmk,bkn->bmn", x_host.astype(np.float64), y_host.astype(np.float64))
        for device in krn.devices():
            out = krn.ein("b m k, b k n -> b m n", krn.tensor(x_host, device=device), krn.tensor(y_host, device=device))
            assert out.dtype is T.f32, f"the output of {host_dtype} operands is float32"
            np.testing.assert_allclose(out.numpy(), want, rtol=1e-4, atol=1e-4, err_msg=f"{host_dtype} on {device}")


def test_integer_operands_are_refused_by_name_on_every_device() -> None:
    for device in krn.devices():
        ints = krn.tensor(np.ones((3, 20, 24), np.int32), device=device)
        with pytest.raises(EinError, match=r"a batched product runs on"):
            krn.ein("b m k, b k n -> b m n", ints, krn.tensor(np.ones((3, 24, 17), np.int32), device=device))


def test_float64_runs_where_the_device_has_it_and_is_refused_by_name_elsewhere() -> None:
    want = np.einsum("bmk,bkn->bmn", X.astype(np.float64), Y.astype(np.float64))
    for device in krn.devices():
        try:
            x64, y64 = krn.tensor(X.astype(np.float64), device=device), krn.tensor(Y.astype(np.float64), device=device)
            out = krn.ein("b m k, b k n -> b m n", x64, y64)
        except TargetError as error:
            assert device.target.arch in str(error), f"the refusal names {device.target.arch}"
            assert "float64" in str(error).lower(), f"the refusal names float64 on {device.target.arch}"
            continue
        assert out.dtype is T.f64, "the output of float64 operands is float64"
        np.testing.assert_allclose(out.numpy(), want, rtol=1e-10, atol=1e-10, err_msg=str(device))
