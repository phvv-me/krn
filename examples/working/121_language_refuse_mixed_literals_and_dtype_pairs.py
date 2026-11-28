"""A float literal that meets an integer tensor converts the integer to f32, as C does, and a literal that does not
fit its tensor is refused by name at capture

`i32 + 1.5` is an f32 sum, as `i + 1.5f` is in CUDA: the integer converts before it adds. A literal that does not fit
the tensor's dtype is refused: `f16 + 70000.0` and `i8 + 200` raise before anything runs, and the message names both.
A literal that only rounds is accepted (`f16 + 2049` gives 2048), and `f16 + 1` keeps f16. The example checks each
case on every device the session lists.

Milestone: 1
Topics: literal adoption, a float literal meeting an integer, out-of-range literals, refusals by name
Needs: 127_language_promote_literals_and_refuse_mixed_types
"""

import logging
from collections.abc import Callable

import numpy as np

import krn
from krn import Vector, items, kernel
from krn import types as T
from krn.errors import CaptureError

log = logging.getLogger("121_language_refuse_mixed_literals_and_dtype_pairs")


@kernel
def plus_one_half(x: Vector[T.i32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] + 1.5


@kernel
def plus_big(x: Vector[T.f16], out: Vector[T.f16]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] + 70000.0


@kernel
def plus_200(x: Vector[T.i8], out: Vector[T.i8]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] + 200


@kernel
def plus_one(x: Vector[T.f16], out: Vector[T.f16]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] + 1


@kernel
def plus_2049(x: Vector[T.f16], out: Vector[T.f16]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] + 2049


def refused(level: str, name: str, fragment: str, launch: Callable[[], None]) -> None:
    """The launch must raise a CaptureError whose message holds `fragment`, before any device write."""
    try:
        launch()
    except CaptureError as error:
        assert fragment in str(error), str(error)
        log.info("%s %s refused at capture: %s", level, name, str(error).splitlines()[0].split(": error: ")[-1][:120])
    else:
        raise AssertionError(f"expected CaptureError for {name}")


def main() -> None:
    for device in krn.devices():
        check(device)


def check(device: krn.host.Device) -> None:
    level = f"[device {device.target.arch}]"
    halves = krn.zeros(2, dtype=T.f32, device=device)
    plus_one_half[device](krn.tensor(np.array([1, 2], np.int32), device=device), halves)
    np.testing.assert_array_equal(halves.numpy(), np.array([2.5, 3.5], np.float32))
    log.info("%s i32 + 1.5 converts the integer to f32: %s", level, halves.numpy().tolist())
    refused(
        level,
        "f16 + 70000.0",
        "70000.0 does not fit f16",
        lambda: plus_big[device](
            krn.tensor(np.zeros(2, np.float16), device=device), krn.zeros(2, dtype=T.f16, device=device)
        ),
    )
    refused(
        level,
        "i8 + 200",
        "200 does not fit i8",
        lambda: plus_200[device](
            krn.tensor(np.zeros(2, np.int8), device=device), krn.zeros(2, dtype=T.i8, device=device)
        ),
    )

    x = krn.tensor(np.array([1.5, 2.0], np.float16), device=device)
    out = krn.zeros(2, dtype=T.f16, device=device)
    plus_one[device](x, out)
    np.testing.assert_array_equal(out.numpy(), np.array([2.5, 3.0], np.float16))
    out = krn.zeros(1, dtype=T.f16, device=device)
    plus_2049[device](krn.tensor(np.zeros(1, np.float16), device=device), out)
    np.testing.assert_array_equal(out.numpy(), np.array([2048.0], np.float16))
    log.info("%s f16 + 1 keeps f16, and f16 + 2049 rounds to 2048, which is accepted", level)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
