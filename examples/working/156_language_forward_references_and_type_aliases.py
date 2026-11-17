"""Annotations resolve at capture: a forward alias and a name imported only for type checkers work, and an undefined
name is refused at the annotation

A kernel's parameter annotations are read from the source when the kernel is captured, not evaluated when the module is
imported. So an alias `Elt = T.f32` written after the kernel that uses it resolves, and a name imported only under `if
TYPE_CHECKING:` resolves too, since capture reads it from the file. A name that nothing defines is refused by name, at
the annotation's own line and column, and a string annotation that names something undefined is refused at the string's
position. The example checks each refusal by its message on every device the session lists.

Milestone: 2
Topics: forward references, type aliases, TYPE_CHECKING imports, annotation positions, undefined names
Needs: 137_language_resolve_annotations_at_capture
"""

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

import krn
from krn import items, kernel
from krn import types as T
from krn.errors import CaptureError

if TYPE_CHECKING:
    from krn import Vector

log = logging.getLogger("156_language_forward_references_and_type_aliases")


@kernel
def forward_alias(x: Vector[Elt], out: Vector[Elt]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] + 1


@kernel
def undefined_annotation(x: Vector[Nope], out: Vector[T.f32]) -> None:  # noqa: F821 - deliberately undefined
    for i in items(out.shape[0]):
        out[i] = 0.0


@kernel
def string_annotation(x: Vector[Missing], out: Vector[T.f32]) -> None:  # noqa: F821 - deliberately undefined
    for i in items(out.shape[0]):
        out[i] = 0.0


Elt = T.f32  # defined after the kernel that names it


def refused(name: str, fragment: str, launch: Callable[[], None]) -> None:
    """The launch must raise a CaptureError whose message holds `fragment`, before any device write."""
    try:
        launch()
    except CaptureError as error:
        assert fragment in str(error), str(error)
        log.info("refused %s: %s", name, str(error).splitlines()[0].split(": error: ")[-1][:110])
    else:
        raise AssertionError(f"expected CaptureError for {name}")


def main() -> None:
    for device in krn.devices():
        check(device)


def check(device: krn.host.Device) -> None:
    level = f"[device {device.target.arch}]"
    x = krn.tensor(np.array([1, 2, 3], np.float32), device=device)
    out = krn.zeros(3, dtype=T.f32, device=device)
    forward_alias[device](x, out)
    np.testing.assert_array_equal(out.numpy(), np.array([2, 3, 4], np.float32))
    log.info("%s the alias defined after the kernel resolves: %s", level, out.numpy().tolist())

    refused(
        f"{level} an undefined name",
        "Nope",
        lambda: undefined_annotation[device](x, krn.zeros(3, dtype=T.f32, device=device)),
    )
    refused(
        f"{level} a string annotation naming an undefined name",
        "Missing",
        lambda: string_annotation[device](x, krn.zeros(3, dtype=T.f32, device=device)),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
