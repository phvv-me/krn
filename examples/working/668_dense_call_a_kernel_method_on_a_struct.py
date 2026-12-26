"""A kernel method of a struct: its self calls and its `super()` resolve, and a changed field reaches the next launch

`Gain` is a struct with a kernel method `apply`, and `ShiftedGain` overrides `apply` and calls `super().apply` before
it adds its shift. A kernel that takes the struct as a parameter calls `gain.apply(x[i])`, and each result matches
NumPy for the factor and shift held by that instance. The same kernel, given an instance with another factor, computes
with that factor and no value from an earlier launch, so a runtime field never freezes into the compiled code. `scale`
is a kernel with its own loop, so Python launches it from an instance: `gain.scale(x, out)`. Not shown: a bound method
passed as a kernel argument, which krn refuses by name until its contract is admitted.

Milestone: 2
Topics: struct kernel methods, override resolution, super(), runtime fields, specialization
Needs: 660_dense_customize_attention_scores
"""

import logging

import numpy as np

import krn
from krn import items, kernel, struct
from krn import types as T

log = logging.getLogger("668_dense_call_a_kernel_method_on_a_struct")


@struct
class Gain:
    factor: T.f32

    @kernel
    def apply(self, value: T.f32) -> T.f32:
        return value * self.factor

    @kernel
    def scale(self, x: T.vf32, out: T.vf32) -> None:
        for i in items(x):
            out[i] = x[i] * self.factor


@struct
class ShiftedGain(Gain):
    shift: T.f32

    @kernel
    def apply(self, value: T.f32) -> T.f32:
        return super().apply(value) + self.shift


@kernel
def apply_gain(x: T.vf32, out: T.vf32, gain: Gain) -> None:
    for i in items(x):
        out[i] = gain.apply(x[i])


@kernel
def apply_shifted(x: T.vf32, out: T.vf32, gain: ShiftedGain) -> None:
    for i in items(x):
        out[i] = gain.apply(x[i])


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    values = np.array([2, 3, -1], np.float32)
    x = krn.tensor(values)

    out = krn.empty((3,), dtype=T.f32)
    apply_gain(x, out, Gain(factor=T.f32(3.0)))
    np.testing.assert_array_equal(out.numpy(), values * 3)

    out = krn.empty((3,), dtype=T.f32)
    Gain(factor=T.f32(4.0)).scale(x, out)
    np.testing.assert_array_equal(out.numpy(), values * 4)

    out = krn.empty((3,), dtype=T.f32)
    apply_shifted(x, out, ShiftedGain(factor=T.f32(2.0), shift=T.f32(1.0)))
    np.testing.assert_array_equal(out.numpy(), values * 2 + 1)

    out = krn.empty((3,), dtype=T.f32)
    apply_shifted(x, out, ShiftedGain(factor=T.f32(5.0), shift=T.f32(1.0)))
    np.testing.assert_array_equal(out.numpy(), values * 5 + 1)
    log.info("%s Gain and the overriding ShiftedGain agree with numpy; a changed factor reaches the next launch", level)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
