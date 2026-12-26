"""Annotations are read at capture, so a forward alias, a type-checker-only import and a string annotation all resolve

A kernel's annotations are not evaluated when it is defined or launched: capture reads them from the source. So an alias
written after the kernel (`Elt = T.f32`) resolves, a name imported only under `if TYPE_CHECKING:` resolves, and a string
annotation resolves too. An annotation naming nothing in the file or the krn imports is refused at capture, not at
launch, with the name and the annotation's own line and column, and so is a cycle of aliases, which names both aliases.
A linter and a type checker refuse those three kernels as well, so the example holds them as text
(`krn.debug.from_text`).

Milestone: 1
Topics: annotations, forward references, aliases, TYPE_CHECKING, refusals with positions
Needs: 128_language_name_vectors_and_matrices_in_signatures
"""

import inspect
import logging
from typing import TYPE_CHECKING

import numpy as np

import krn
from krn import Vector, debug, items, kernel, testing
from krn import types as T
from krn.errors import CaptureError

if TYPE_CHECKING:
    from krn import Vector as CheckedVector

REFUSED = debug.from_text(
    """
    from typing import TYPE_CHECKING

    from krn import Vector, items, kernel
    from krn import types as T

    if TYPE_CHECKING:
        CycleA = CycleB
        CycleB = CycleA


    @kernel
    def undefined_annotation(x: Nope, out: T.vf32) -> None:
        for i in items(x.shape[0]):
            out[i] = 1.0


    @kernel
    def string_annotation(x: "Vector[Missing]", out: T.vf32) -> None:
        for i in items(x.shape[0]):
            out[i] = 1.0


    @kernel
    def cyclic_alias(x: Vector[CycleA], out: T.vf32) -> None:
        for i in items(x):
            out[i] = 1.0
    """,
    "refused_annotations",
)

log = logging.getLogger("137_language_resolve_annotations_at_capture")


@kernel
def forward_alias(x: Vector[Element], out: T.vf32) -> None:
    for i in items(x):
        out[i] = x[i] + 1


@kernel
def type_checking_import(x: CheckedVector[T.f32], out: T.vf32) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] * 2


Element = T.f32


def position_of(name: str, marker: str) -> str:
    """`line:column` of `name` on the line of the text holding `marker`, counted the way the capture reports it."""
    for number, line in enumerate(inspect.getsource(REFUSED).splitlines(), 1):
        if marker in line:
            return f"{number}:{line.index(name) + 1}"
    raise AssertionError(f"no line holds {marker!r}")


@testing.on_each_device
def main(device: krn.host.Device) -> None:
    with device:
        level = f"[device {device.target.arch}]"
        x = np.arange(4, dtype=np.float32)
        out = np.zeros(4, np.float32)
        with testing.refuses(
            CaptureError,
            f"refused_annotations.py:{position_of('Nope', 'def undefined_annotation')}: "
            "error: undefined name `Nope` in an annotation",
        ):
            REFUSED.undefined_annotation(x, out)
        quoted = '"Vector[Missing]"'
        with testing.refuses(
            CaptureError,
            f"refused_annotations.py:{position_of(quoted, 'def string_annotation')}: error: undefined name `Missing`",
        ):
            REFUSED.string_annotation(x, out)
        with testing.refuses(CaptureError, "type alias cycle `CycleA -> CycleB -> CycleA`"):
            REFUSED.cyclic_alias(x, out)
        forward_alias(x, out)
        np.testing.assert_array_equal(out, x + 1)
        log.info("%s the alias defined after the kernel resolves: %s", level, out.tolist())
        type_checking_import(x, out)
        np.testing.assert_array_equal(out, x * 2)
        log.info("%s a name imported only under TYPE_CHECKING resolves: %s", level, out.tolist())


if __name__ == "__main__":
    main()
