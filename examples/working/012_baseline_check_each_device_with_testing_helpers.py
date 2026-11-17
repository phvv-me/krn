"""Check kernels on every device with the testing helpers: tolerances in the element type's epsilon, refusals, a loop

`assert_close` compares krn tensors, NumPy arrays or Python numbers at the precision of the element type: the tolerance
is 4 eps sqrt(K) of the largest value, K the length of the sum that produced it, so a float32 result is judged at
float32 precision with no magic number. `refuses` replaces the try, except and else block: it fails when nothing is
raised, and it checks the message of the error it expects. `on_each_device` runs `main(device)` for every device krn can
launch on, with the report configured, and `label` names each device by its target in the report line. A kernel maps
each element to 3x + 1 on every device, checked against a float64 reference; a float64 array passed to a float32
parameter is refused.

Milestone: 0
Topics: testing helpers, tolerances in the element type's epsilon, accumulation length, refusals, devices in a loop
Needs: 003_baseline_identify_devices_by_alias_and_token
"""

import logging
import re

import numpy as np

import krn
from krn import host, items, kernel, testing
from krn import types as T

log = logging.getLogger("012_baseline_check_each_device_with_testing_helpers")


@kernel
def scale_and_shift(x: T.vf32, out: T.vf32) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] * 3 + 1


def check_helpers_on_the_host() -> None:
    testing.assert_close(np.array([1.0, 2.0, 3.0], np.float32), np.array([1.0, 2.0, 3.0]), dtype=T.f32)
    log.info("[inspect] three float32 values match their float64 reference at float32 precision")

    values = np.arange(300, dtype=np.float32) / 7  # 300 values, each a float32 with a rounding error
    testing.assert_close(
        np.sum(values, dtype=np.float32), values.astype(np.float64).sum(), dtype=T.f32, accumulation=300
    )
    log.info("[inspect] a float32 sum of 300 terms matches the float64 sum with K = 300 in the tolerance")

    one = np.float32(1.0)
    testing.assert_close(one + np.spacing(one), one, dtype=T.f32, ulp=1)
    log.info("[inspect] one float32 spacing above 1.0 is within 1 ulp of 1.0")

    with testing.refuses(AssertionError, match=re.escape("first mismatch at index (1,)")):
        testing.assert_close(np.array([1.0, 2.0], np.float32), np.array([1.0, 2.5], np.float32), dtype=T.f32)
    log.info("[inspect] values that differ by 0.5 fail at index (1,) with the value and the tolerance")

    with testing.refuses(AssertionError, match=re.escape("first mismatch at index (2,)")):
        testing.assert_close(np.array([1, 2, 3], np.int32), np.array([1, 2, 4], np.int32))
    with testing.refuses(AssertionError, match="shape"):
        testing.assert_close(np.zeros(2), np.zeros(3))
    log.info("[inspect] an integer mismatch and a shape mismatch are refused by name")

    with testing.refuses(AssertionError, match="nothing was raised"), testing.refuses(ValueError):
        pass
    log.info("[inspect] refuses fails when the block raises nothing")


def check_each_device() -> None:
    labels = [testing.label(device) for device in testing.each_device()]
    assert labels and len(set(labels)) == len(labels), labels
    assert all(label.startswith("[device ") and label.endswith("]") for label in labels), labels
    log.info("[inspect] each_device lists %s", ", ".join(labels))


@testing.on_each_device
def main(device: host.Device) -> None:
    level = testing.label(device)
    tiny = np.array([0.0, 1.0, 2.0], np.float32)
    out = krn.empty((3,), dtype=T.f32, device=device)
    scale_and_shift[device](krn.tensor(tiny, device=device), out)
    testing.assert_close(out, tiny.astype(np.float64) * 3 + 1, dtype=T.f32)
    log.info("%s 3x + 1 on [0, 1, 2] is %s", level, out.numpy().tolist())

    source = np.random.default_rng(7).standard_normal(300).astype(np.float32)  # seed 7
    out = krn.empty((300,), dtype=T.f32, device=device)
    scale_and_shift[device](krn.tensor(source, device=device), out)
    testing.assert_close(out, source.astype(np.float64) * 3 + 1, dtype=T.f32)
    log.info("%s 300 normal floats (seed 7) agree with float64 at float32 precision", level)

    with testing.refuses(TypeError, match=re.escape("its argument is f64")):
        scale_and_shift[device](source.astype(np.float64), out)
    log.info("%s a float64 array passed to the float32 parameter is refused before launch", level)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    check_helpers_on_the_host()
    check_each_device()
    main()
