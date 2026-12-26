import numpy as np
import pytest

import krn

from ..kernels import returned_arrays as kernels


@pytest.mark.parametrize("shape", [(1, 1), (3, 70), (129, 33), (2, 9000), (1, 200_000)])
def test_whole_expressions_reduce_rows_and_columns_of_any_length(device: krn.host.Device, shape: tuple) -> None:
    """Folds of a column and of a product, and a softmax that needs two folds of each row.

    The longest rows take a launch of several phases, whose workspaces must not meet the returned array."""
    x, y = np.random.default_rng(11).standard_normal((2, *shape)).astype(np.float32)
    left, right = krn.tensor(x, device=device), krn.tensor(y, device=device)
    spans, places = kernels.column_ranges(left)
    np.testing.assert_array_equal(spans.numpy(), np.ptp(x, 0))
    np.testing.assert_array_equal(places.numpy(), x.argmax(0))
    products = kernels.row_products(left, right).numpy()
    np.testing.assert_allclose(products, (x * y).sum(1, dtype=np.float64), rtol=1e-5, atol=1e-3)
    powers = np.exp(x - x.max(1, keepdims=True), dtype=np.float64)
    shares = powers / powers.sum(1, keepdims=True)
    np.testing.assert_allclose(kernels.row_softmax(left).numpy(), shares, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("shape", [(1, 1), (3, 70), (129, 33), (2, 9000), (1, 200_000)])
def test_whole_expressions_view_their_operands_and_center_a_line(device: krn.host.Device, shape: tuple) -> None:
    """Turned operands, a mean taken off a vector, and one taken off each row in place."""
    rng = np.random.default_rng(13)
    x, y = rng.standard_normal(shape).astype(np.float32), rng.standard_normal(shape[::-1]).astype(np.float32)
    rows, columns = krn.tensor(x, device=device), krn.tensor(y, device=device)
    np.testing.assert_array_equal(kernels.signs(rows, columns).numpy(), np.where(x.T > 0, x.T, y[:, ::-1]))
    line = x[:, 0]
    centered = kernels.centered(krn.tensor(line, device=device)).numpy()
    np.testing.assert_allclose(centered, line - line.mean(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(kernels.centered_rows(rows).numpy(), x - x.mean(1, keepdims=True), rtol=1e-5, atol=1e-5)
