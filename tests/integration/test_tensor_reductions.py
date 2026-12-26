import numpy as np
import pytest

import krn


@pytest.mark.receipt(case="reconcile-reductions", level="device")
def test_argmax_and_argmin_match_numpy_on_every_axis_and_the_flat_tensor_on_every_device(
    request: pytest.FixtureRequest,
) -> None:
    """Planted ties and NaNs in a ragged rank-3 tensor: every axis, every keepdims and the flat form agree with NumPy
    bit for bit. A tie keeps the first position, the first NaN wins both argmax and argmin, and the result is int32."""
    a = np.random.default_rng(7).uniform(-3, 3, (3, 70, 67)).astype(np.float32)
    a[0, 5, 9] = a[0, 60, 9] = 9.0
    a[1, 12, 3] = np.nan
    a[2, :, 4] = -9.0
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
