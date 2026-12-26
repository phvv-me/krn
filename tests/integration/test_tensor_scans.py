import numpy as np
import pytest

import krn

SHAPES = [(4099,), (70, 67), (3, 9001)]


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", [np.float32, np.int32])
def test_scans_match_numpy_on_every_device(shape: tuple[int, ...], dtype: type[np.generic]) -> None:
    """Each option of a running sum along rows, a masked reversed one, and a running product."""
    rng = np.random.default_rng(11)
    wide = rng.uniform(0.999, 1.001, shape) if dtype is np.float32 else rng.choice([-1.0, 1.0], shape)
    a = wide.astype(dtype)
    keep = np.where(wide > 1, wide, 0)
    total = np.cumsum(wide, -1)
    for device in krn.devices():
        x = krn.tensor(a, device=device)
        for found, expected in (
            (x.cumsum(), total),
            (x.cumsum(-1, exclusive=True), total - wide),
            (x.cumsum(reverse=True), np.flip(np.cumsum(np.flip(wide, -1), -1), -1)),
            (x.cumprod(), np.cumprod(wide, -1)),
        ):
            assert found.shape == shape
            np.testing.assert_allclose(found.numpy(), expected, rtol=1e-4, atol=1e-4)
        if dtype is np.float32:
            found = x.cumsum(where=x > 1.0, reverse=True).numpy()
            np.testing.assert_allclose(found, np.flip(np.cumsum(np.flip(keep, -1), -1), -1), rtol=1e-4, atol=1e-4)
