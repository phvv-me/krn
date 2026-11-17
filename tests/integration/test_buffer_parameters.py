"""A kernel with more buffer parameters than Metal binds to one kernel, on every device `krn.devices()` lists: forty
vectors are summed elementwise and checked against NumPy. On an Apple GPU the parameters past the bind limit reach the
kernel through the GPU address table, so the case runs that path there, and on NVIDIA the same parameters are
arguments."""

import numpy as np

import krn
from krn import Items, Vector, items, kernel
from krn import types as T

N = 4099  # not a multiple of the threadgroup width, so the last threadgroup is partly idle


@kernel
def sum_forty(
    a00: Vector[T.f32],
    a01: Vector[T.f32],
    a02: Vector[T.f32],
    a03: Vector[T.f32],
    a04: Vector[T.f32],
    a05: Vector[T.f32],
    a06: Vector[T.f32],
    a07: Vector[T.f32],
    a08: Vector[T.f32],
    a09: Vector[T.f32],
    a10: Vector[T.f32],
    a11: Vector[T.f32],
    a12: Vector[T.f32],
    a13: Vector[T.f32],
    a14: Vector[T.f32],
    a15: Vector[T.f32],
    a16: Vector[T.f32],
    a17: Vector[T.f32],
    a18: Vector[T.f32],
    a19: Vector[T.f32],
    a20: Vector[T.f32],
    a21: Vector[T.f32],
    a22: Vector[T.f32],
    a23: Vector[T.f32],
    a24: Vector[T.f32],
    a25: Vector[T.f32],
    a26: Vector[T.f32],
    a27: Vector[T.f32],
    a28: Vector[T.f32],
    a29: Vector[T.f32],
    a30: Vector[T.f32],
    a31: Vector[T.f32],
    a32: Vector[T.f32],
    a33: Vector[T.f32],
    a34: Vector[T.f32],
    a35: Vector[T.f32],
    a36: Vector[T.f32],
    a37: Vector[T.f32],
    a38: Vector[T.f32],
    a39: Vector[T.f32],
    out: Vector[T.f32],
) -> None:
    for i in items(out.shape[0]):
        out[i] = (
            a00[i]
            + a01[i]
            + a02[i]
            + a03[i]
            + a04[i]
            + a05[i]
            + a06[i]
            + a07[i]
            + a08[i]
            + a09[i]
            + a10[i]
            + a11[i]
            + a12[i]
            + a13[i]
            + a14[i]
            + a15[i]
            + a16[i]
            + a17[i]
            + a18[i]
            + a19[i]
            + a20[i]
            + a21[i]
            + a22[i]
            + a23[i]
            + a24[i]
            + a25[i]
            + a26[i]
            + a27[i]
            + a28[i]
            + a29[i]
            + a30[i]
            + a31[i]
            + a32[i]
            + a33[i]
            + a34[i]
            + a35[i]
            + a36[i]
            + a37[i]
            + a38[i]
            + a39[i]
        )


def test_forty_vector_parameters_sum_elementwise_on_every_device() -> None:
    rng = np.random.default_rng(0)
    inputs = [rng.standard_normal(N).astype(np.float32) for _ in range(40)]
    want = np.sum(np.stack(inputs).astype(np.float64), axis=0)
    for device in krn.devices():
        out = np.zeros(N, np.float32)
        sum_forty[device](*inputs, out, launch=Items(N))
        np.testing.assert_allclose(out.astype(np.float64), want, rtol=1e-5, atol=1e-4)
