"""A kernel launched under the native setting and under a repeatable request gives the same bits, each checked against
NumPy

`saxpy` runs first under the native setting, then under `reproducibility=REPEATABLE`, which asks for the same bits on
every run of this target and launch geometry. The request changes how the launch is compiled, so the second launch is
a new specialization, and both agree with NumPy's fused update, `0.5 * x + y` with one rounding, bit for bit. The same
arrays then run a second time under the request, so its result repeats. Not shown: the cache keys that the roadmap
names. A Metal build is not persisted on disk, so no artifact file exists to reject on this Mac.

Milestone: 2
Topics: reproducibility, specialization, fused multiply-add, compilation identity
Needs: 215_numerics_request_reproducible_sums
"""

import logging

import numpy as np

import krn
from krn import items, kernel, math
from krn import types as T

log = logging.getLogger("263_numerics_recompile_under_a_reproducibility_request")


@kernel
def saxpy(a: T.f32, x: T.vf32, y: T.vf32) -> None:
    for i in items(y.shape[0]):
        y[i] = math.fma(a, x[i], y[i])


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    rng = np.random.default_rng(0)
    x_host = rng.standard_normal(1000).astype(np.float32)
    y_host = rng.standard_normal(1000).astype(np.float32)
    want = np.float32(0.5) * x_host + y_host
    x = krn.tensor(x_host, device=device)

    # copy=True: the CPU shares the memory of a host array, so each launch needs its own copy of y_host
    native = krn.tensor(y_host, device=device, copy=True)
    saxpy(T.f32(0.5), x, native)
    np.testing.assert_array_equal(native.numpy(), want)

    with krn.configure(reproducibility=krn.Reproducibility.REPEATABLE):
        repeat = krn.tensor(y_host, device=device, copy=True)
        saxpy(T.f32(0.5), x, repeat)
        again = krn.tensor(y_host, device=device, copy=True)
        saxpy(T.f32(0.5), x, again)
    np.testing.assert_array_equal(repeat.numpy(), want)
    np.testing.assert_array_equal(again.numpy(), repeat.numpy())
    log.info("%s native and repeatable launches agree with numpy bit for bit, and the repeatable run repeats", level)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
