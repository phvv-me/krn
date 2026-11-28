"""`math.inf` and `math.nan` are kernel constants, and a `float("inf")` in a kernel is refused by name

A kernel spells the non-finite floats as `math.inf` and `math.nan` from `krn`: a lane that is zero stores NaN, which
compares unequal to itself inside the kernel, `x + math.inf` is infinite for every finite `x`, and a running minimum
starts from `math.inf` so the first element wins. The same value written as `float("inf")` is refused at capture, and
the message names the constants to write instead. Each result is checked against NumPy on every device.

Milestone: 1
Topics: infinity and NaN constants, NaN comparison, running minimum, refused float conversion
Needs: 204_numerics_round_len_and_infinity
"""

import logging

import numpy as np

import krn
from krn import items, kernel, math
from krn import types as T
from krn.errors import CaptureError

log = logging.getLogger("181_language_nan_and_inf_constants_in_kernels")


@kernel
def nan_lanes(x: T.vf32, out: T.vf32, is_nan: T.vu32) -> None:
    for i in items(out.shape[0]):
        out[i] = math.nan if x[i] == 0.0 else x[i]
        is_nan[i] = T.u32(out[i] != out[i])


@kernel
def shift_by_inf(x: T.vf32, out: T.vf32) -> None:
    for i in items(out.shape[0]):
        out[i] = x[i] + math.inf


@kernel
def running_min(x: T.vf32, out: T.vf32) -> None:
    for _ in items(1):
        low = math.inf
        for k in range(x.shape[0]):
            low = min(low, x[k])
            out[k] = low


@kernel
def float_inf(out: T.vf32) -> None:
    for i in items(out.shape[0]):
        out[i] = float("inf")


def main() -> None:
    for device in krn.devices():
        level = f"[device {device.target.arch}]"

        x = np.array([1, 0, 2], np.float32)
        out, is_nan = krn.zeros(3, dtype=T.f32, device=device), krn.zeros(3, dtype=T.u32, device=device)
        nan_lanes[device](krn.tensor(x, device=device), out, is_nan)
        np.testing.assert_array_equal(np.isnan(out.numpy()), np.array([False, True, False]))
        np.testing.assert_array_equal(is_nan.numpy(), np.array([0, 1, 0], np.uint32))
        log.info("%s math.nan lane stored NaN, and NaN != NaN inside the kernel: %s", level, is_nan.numpy().tolist())

        out = krn.zeros(3, dtype=T.f32, device=device)
        shift_by_inf[device](krn.tensor(np.array([-5, 0, 7], np.float32), device=device), out)
        np.testing.assert_array_equal(out.numpy(), np.array([np.inf, np.inf, np.inf], np.float32))
        log.info("%s x + math.inf is inf for every finite x: %s", level, out.numpy().tolist())

        values = np.array([3, 1, 2], np.float32)
        prefix = krn.zeros(3, dtype=T.f32, device=device)
        running_min[device](krn.tensor(values, device=device), prefix)
        np.testing.assert_array_equal(prefix.numpy(), np.minimum.accumulate(values))
        log.info("%s running minimum from +inf agrees with numpy: %s", level, prefix.numpy().tolist())

        try:
            float_inf[device](krn.zeros(1, dtype=T.f32, device=device))
        except CaptureError as error:
            assert "use `krn.math.inf` and `krn.math.nan` for non-finite constants" in str(error), str(error)
            log.info('%s float("inf") is refused and names krn.math.inf', level)
        else:
            raise AssertionError('float("inf") was admitted in a kernel')


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
