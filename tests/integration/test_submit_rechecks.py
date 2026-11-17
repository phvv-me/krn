"""A bound launch checks its arguments again at each submit: a rebind that makes a written array overlap another is
refused by name on every device, and a rebind to distinct arrays launches again on the same bound kernel."""

import numpy as np
import pytest

import krn
from krn import Vector, items, kernel
from krn import types as T


@kernel
def copy_plus_one(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] + 1


def test_a_submit_refuses_a_rebind_that_overlaps_a_written_array_and_launches_after_a_distinct_rebind() -> None:
    x_host = np.arange(4, dtype=np.int32)
    for device in krn.devices():
        x = krn.tensor(x_host, device=device)
        out = krn.empty(4, dtype=T.i32, device=device)
        bound = copy_plus_one[device].bind(x, out)
        bound.submit()
        np.testing.assert_array_equal(out.numpy(), x_host + 1, err_msg=str(device.target.arch))
        bound.rebind(out, out)
        with pytest.raises(TypeError, match="overlaps"):
            bound.submit()
        other = krn.empty(4, dtype=T.i32, device=device)
        bound.rebind(x, other)
        bound.submit()
        np.testing.assert_array_equal(other.numpy(), x_host + 1, err_msg=str(device.target.arch))
