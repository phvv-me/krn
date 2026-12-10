"""Annotations are read at capture, so a forward alias, a type-checker-only import and a string annotation all resolve

A kernel's annotations are not evaluated when it is defined or launched: capture reads them from the source. So an alias
written after the kernel (`Elt = T.f32`) resolves, a name imported only under `if TYPE_CHECKING:` resolves, and a string
annotation resolves too. An annotation naming nothing in the file or the krn imports is refused at capture, not at
launch, with the name and the annotation's own line and column, and so is a cycle of aliases, which names both aliases.

Milestone: 1
Topics: annotations, forward references, aliases, TYPE_CHECKING, refusals with positions
Needs: 128_language_name_vectors_and_matrices_in_signatures
"""

import logging
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

import krn
from krn import Vector, items, kernel
from krn import types as T
from krn.errors import CaptureError

if TYPE_CHECKING:
    from krn import Vector as CheckedVector

    CycleA = CycleB  # noqa: F821 - a deliberate alias cycle, refused by capture
    CycleB = CycleA

log = logging.getLogger("137_language_resolve_annotations_at_capture")
THIS = Path(__file__).resolve()


@kernel
def undefined_annotation(x: Nope, out: T.vf32) -> None:  # noqa: F821
    for i in items(x.shape[0]):
        out[i] = 1.0


@kernel
def forward_alias(x: Vector[Element], out: T.vf32) -> None:
    for i in items(x):
        out[i] = x[i] + 1


@kernel
def type_checking_import(x: CheckedVector[T.f32], out: T.vf32) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] * 2


@kernel
def string_annotation(x: "Vector[Missing]", out: T.vf32) -> None:  # noqa: F821, UP037 - a string on purpose
    for i in items(x.shape[0]):
        out[i] = 1.0


@kernel
def cyclic_alias(x: Vector[CycleA], out: T.vf32) -> None:
    for i in items(x):
        out[i] = 1.0


Element = T.f32


def refused(level: str, name: str, fragment: str, launch: Callable[[], None]) -> None:
    """The launch must raise CaptureError whose message holds `fragment`; the capture refusal names the source spot."""
    try:
        launch()
    except CaptureError as error:
        assert fragment in str(error), str(error)
        log.info("%s %s refused at capture: %s", level, name, str(error).split(": error: ", 1)[1])
    else:
        raise AssertionError(f"expected CaptureError for {name}")


def position_of(name: str, marker: str) -> str:
    """`line:column` of `name` on the line holding `marker`, counted the way the capture reports a source position."""
    for number, line in enumerate(THIS.read_text().splitlines(), 1):
        if marker in line:
            return f"{number}:{line.index(name) + 1}"
    raise AssertionError(f"no line holds {marker!r}")


def main() -> None:
    for device in krn.devices():
        check(device)


def check(device: krn.host.Device) -> None:
    with device:
        level = f"[device {device.target.arch}]"
        x = np.arange(4, dtype=np.float32)
        out = np.zeros(4, np.float32)
        refused(
            level,
            "an undefined annotation",
            f"{THIS.name}:{position_of('Nope', 'def undefined_annotation')}: "
            "error: undefined name `Nope` in an annotation",
            lambda: undefined_annotation(x, out),
        )
        quoted = '"Vector[Missing]"'
        refused(
            level,
            "a string annotation naming nothing",
            f"{THIS.name}:{position_of(quoted, 'def string_annotation')}: error: undefined name `Missing`",
            lambda: string_annotation(x, out),
        )
        refused(
            level,
            "a cycle of aliases",
            "type alias cycle `CycleA -> CycleB -> CycleA`",
            lambda: cyclic_alias(x, out),
        )
        forward_alias(x, out)
        np.testing.assert_array_equal(out, x + 1)
        log.info("%s the alias defined after the kernel resolves: %s", level, out.tolist())
        type_checking_import(x, out)
        np.testing.assert_array_equal(out, x * 2)
        log.info("%s a name imported only under TYPE_CHECKING resolves: %s", level, out.tolist())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
