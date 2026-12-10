"""Read packed float4 codes: a parameter declared `T.f4e2m1x2` takes a host `float4_e2m1fn` array, which the launch
copies two codes to a byte, low nibble first. `x[i]` decodes one code through the E2M1 format, so `x[i].to(T.f32)` is
the value ml_dtypes gives that code, signed zero included.

The packed parameter is read-only: a store into it is refused by name, while an unpacked float4 array (one code a byte,
`T.f4e2m1`) keeps its stores.

Milestone: 1
Topics: sub-byte floats, packed storage, element loads, widening, named refusals
Needs: 197_language_read_packed_int4
"""

import logging

import ml_dtypes
import numpy as np

import krn
from krn import Items, Vector, items, kernel
from krn import types as T
from krn.errors import CaptureError

log = logging.getLogger("196_language_read_packed_fp4_codes")


@kernel
def widen(x: Vector[T.f4e2m1x2], out: T.vf32) -> None:
    for i in items(x):
        out[i] = x[i].to(T.f32)


@kernel
def store_packed(x: Vector[T.f4e2m1x2]) -> None:
    for i in items(x):
        x[i] = x[i]


def main() -> None:
    host = (np.arange(1001, dtype=np.uint8) % 16).view(ml_dtypes.float4_e2m1fn)
    want = host.astype(np.float32)
    for device in krn.devices():
        with device:
            out = np.zeros(host.size, np.float32)
            widen(host, out, launch=Items(host.size))
            np.testing.assert_array_equal(out, want, err_msg=str(device))
            np.testing.assert_array_equal(np.signbit(out), np.signbit(want), err_msg=str(device))
            log.info("[device %s] all 16 codes decode as ml_dtypes decodes them, two to a byte", device.target.arch)
            try:
                store_packed(host)
            except CaptureError as error:
                reason = str(error).split(": ", 1)[-1][:80]
                log.info("[device %s] a store into the packed parameter is refused: %s", device.target.arch, reason)
            else:
                raise AssertionError(f"{device.target.arch}: a store into the packed parameter was not refused")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
