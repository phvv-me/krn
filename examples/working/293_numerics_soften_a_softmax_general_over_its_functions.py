"""`soften` is the softmax general over its 2 functions: one mapped over the values, one over the normalized result

A softmax maps each value of a row through the exponential and divides by the sum of the row. `soften` takes that
map as a kernel, `by`, and a second one, `then`, for the result: `then(by(x) / sum(by(x)))`. The softmax is
`by=exp` with nothing after, the log softmax is `by=exp, then=log`, a tanh or a square in place of the exponential
is another `by`, and `by=square, then=sqrt` is each magnitude over the Euclidean norm of its row. One body serves
every function and every float type: a row is a tile read into f32, where the sum is held, and the result is stored
in the type of the output. The example checks 5 pairs of functions for f32, bf16 and an 8-bit float on every device
against NumPy in float64, each within 4 spacings of the output's type: 3 rounded f32 steps and the store.

Milestone: 1
Topics: kernels as arguments, fused map and normalization, one body over float types
Needs: 203_numerics_math_max_and_min_match_the_builtins
"""

import logging

import ml_dtypes
import numpy as np

import krn
from krn import Kernel, Matrix, Tile, items, kernel, math
from krn import types as T
from krn.errors import TargetError

TYPES = {
    "f32": (np.float32, 2.0**-23),
    "bf16": (ml_dtypes.bfloat16, 2.0**-7),
    "f8e4m3fn": (ml_dtypes.float8_e4m3fn, 2.0**-3),
}
log = logging.getLogger("293_numerics_soften_a_softmax_general_over_its_functions")


@kernel
def soften[E: T.fp](
    x: Matrix[E], y: Matrix[E], by: Kernel[[Tile[T.f32]], Tile[T.f32]], then: Kernel[[Tile[T.f32]], Tile[T.f32]]
) -> None:
    for r in items(x.shape[0]):
        mapped = by(x[r, :].to(T.f32))
        y[r, :] = then(mapped / mapped.sum())


@kernel
def exp_of(v: Tile[T.f32]) -> Tile[T.f32]:
    return math.exp(v, method="precise")


@kernel
def log_of(v: Tile[T.f32]) -> Tile[T.f32]:
    return math.log(v, method="precise")


@kernel
def tanh_of(v: Tile[T.f32]) -> Tile[T.f32]:
    return math.tanh(v, method="precise")


@kernel
def square_of(v: Tile[T.f32]) -> Tile[T.f32]:
    return v * v


@kernel
def root_of(v: Tile[T.f32]) -> Tile[T.f32]:
    return math.sqrt(v)


@kernel
def same(v: Tile[T.f32]) -> Tile[T.f32]:
    return v


def _check(device: krn.host.Device) -> None:
    """Each pair of functions on `device`, for every type, against the same pair in NumPy on float64."""
    pairs = {
        "softmax": (exp_of, same, np.exp, np.positive),
        "log softmax": (exp_of, log_of, np.exp, np.log),
        "tanh": (tanh_of, same, np.tanh, np.positive),
        "square": (square_of, same, np.square, np.positive),
        "magnitude over the norm": (square_of, root_of, np.square, np.sqrt),
    }
    values = np.random.default_rng(293).uniform(0.25, 2.0, (64, 256))
    for label, (host, spacing) in TYPES.items():
        if label == "bf16" and device.target.vendor == "intel":
            _check_refused(device, values.astype(host))
            continue
        x = values.astype(host)
        held = krn.tensor(x, device=device)
        out = krn.empty(x.shape, dtype=held.dtype, device=device)
        for name, (by, then, host_by, host_then) in pairs.items():
            soften(held, out, by, then)
            mapped = host_by(x.astype(np.float64))
            want = host_then(mapped / mapped.sum(axis=1, keepdims=True))
            off = np.abs(out.numpy().astype(np.float64) - want).max()
            allowed = 4 * spacing * max(1.0, float(np.abs(want).max()))
            assert off <= allowed, f"{device.target.arch} {label} {name}: {off} past {allowed}"
            log.info("[device %s] %s %s: within %.3g of float64", device.target.arch, label, name, off)


def _check_refused(device: krn.host.Device, x: np.ndarray) -> None:
    """The driver of an Intel GPU takes no bf16 value, so krn refuses the kernel by name."""
    try:
        with device:
            soften(x, np.empty_like(x), exp_of, same)
    except TargetError as refused:
        log.info("[device %s] bf16 is refused by name: %s", device.target.arch, refused.reason)
    else:
        raise AssertionError("bf16 ran on an Intel GPU")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for found in krn.devices():
        _check(found)
