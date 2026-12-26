"""
Device numbers are registered with the `numbers` ABCs without being ints or floats, and host arithmetic on them is
refused

`T.u8(3)` is an Integral and `T.f32(1.0)` is a Real, yet neither is an `int` or a `float`, so the host sees the number
protocols and not a Python number. `math.sqrt` and list indexing take a device number through those protocols, and
`T.is_instance` answers the question `isinstance` cannot ask of a subscripted alias. Arithmetic on a host box raises a
TypeError that says to compute in a kernel or convert with `int(x)` or `float(x)`. Inside a kernel the compiler writes
every conversion that loses no value (CONTRIBUTING rule 53): u8 with u32 adds in u32, which holds every u8. A
conversion that can change a value stays written: i32 with u32 is refused by name, and `T.u32(x)` is the spelling that
works. Both sums are checked against Python ints.

Milestone: 2
Topics: number protocols, numbers ABCs, host boxes, inferred widening, signedness refusal
Needs: 200_numerics_count_bits_and_use_scalar_math
"""

import logging
import math
import numbers

import numpy as np

import krn
from krn import Vector, items, kernel, testing
from krn import types as T
from krn.errors import CaptureError

log = logging.getLogger("207_numerics_number_protocols_on_the_host_and_in_kernels")


@kernel
def add[X: T.Integer](x: Vector[X], y: T.vu32, out: T.vu32) -> None:
    for i in items(x):
        out[i] = x[i] + y[i]


@kernel
def add_converted(x: T.vi32, y: T.vu32, out: T.vu32) -> None:
    for i in items(x):
        out[i] = T.u32(x[i]) + y[i]


@kernel
def float_in_kernel(x: T.vf32, out: T.vf32) -> None:
    for i in items(x):
        out[i] = float(x[i])


@testing.on_each_device
def main(device: krn.host.Device) -> None:
    with device:
        level = f"[device {device.target.arch}]"
        assert isinstance(T.u8(3), numbers.Integral)
        assert isinstance(T.f32(1.0), numbers.Real)
        assert not isinstance(T.u8(3), int)
        assert not isinstance(T.f32(1.0), float)
        assert math.sqrt(T.f16(9.0)) == 3.0
        assert [10, 20, 30][T.u8(1)] == 20
        assert T.u8(3) == 3
        assert T.is_instance(T.f32(1.0), T.f32)
        assert not T.is_instance(1.0, T.f32)
        log.info("%s numbers ABCs, math.sqrt, list indexing and T.is_instance agree with the protocols", level)

        with testing.refuses(TypeError, "Subscripted generics cannot be used with class and instance checks"):
            isinstance(1.0, T.f32)
        with testing.refuses(
            TypeError, "T.u8 values compute inside a kernel; use int(x) or float(x) for host arithmetic"
        ):
            T.u8(3) + 4

        x = np.array([200, 7], np.uint8)
        y = np.array([1, 2], np.uint32)
        out = np.zeros(2, np.uint32)
        add(x, y, out)
        np.testing.assert_array_equal(out, [201, 9])
        log.info("%s u8 with u32 adds in u32: %s, the Python ints", level, out.tolist())

        signed = np.array([200, 7], np.int32)
        out = np.zeros(2, np.uint32)
        with testing.refuses(CaptureError, "dtype mismatch in `+`: i32 and u32; convert one side"):
            add(signed, y, out)
        assert not out.any(), "a refused kernel wrote its output"
        add_converted(signed, y, out)
        np.testing.assert_array_equal(out, [201, 9])
        log.info("%s the converted sum equals the Python ints %s", level, out.tolist())

        with testing.refuses(CaptureError, "`T.f32(x)`"):
            float_in_kernel(np.zeros(2, np.float32), np.zeros(2, np.float32))


if __name__ == "__main__":
    main()
