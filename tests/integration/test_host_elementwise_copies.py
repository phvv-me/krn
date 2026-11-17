"""The host elementwise ops on every device `krn.devices()` lists: a view that is not row-major is copied with a
PerformanceWarning that names the copy's bytes, and its values equal NumPy; a row-major view is read in place, with no
copy warning."""

import warnings

import numpy as np
import pytest

import krn
from krn.errors import PerformanceWarning

WIDE = (np.arange(1, 13, dtype=np.float32).reshape(3, 4) / 7).astype(np.float32)


def test_a_transposed_view_is_copied_with_a_warning_and_matches_numpy_on_every_device() -> None:
    want = np.exp(WIDE.T.astype(np.float64))
    for device in krn.devices():
        x = krn.tensor(WIDE, device=device)
        with pytest.warns(PerformanceWarning, match=r"copies 12 f32 elements \(48 bytes\)"):
            got = x.T.exp().numpy()
        np.testing.assert_allclose(got, want, rtol=1e-5, err_msg=str(device))


def test_a_row_major_view_is_read_in_place_without_a_copy_warning_on_every_device() -> None:
    want = np.exp(WIDE.astype(np.float64))
    for device in krn.devices():
        x = krn.tensor(WIDE, device=device)
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            got = x.exp().numpy()
        np.testing.assert_allclose(got, want, rtol=1e-5, err_msg=str(device))
        assert not [warning for warning in seen if "copies" in str(warning.message)], str(device)
