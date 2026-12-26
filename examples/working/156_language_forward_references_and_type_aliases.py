"""Annotations resolve at capture: a forward alias and a name imported only for type checkers work, and an undefined
name is refused at the annotation

A kernel's parameter annotations are read from the source when the kernel is captured, not evaluated when the module is
imported. So an alias `Elt = T.f32` written after the kernel that uses it resolves, and a name imported only under `if
TYPE_CHECKING:` resolves too, since capture reads it from the file. A name that nothing defines is refused by name, at
the annotation's own line and column, and a string annotation that names something undefined is refused at the string's
position. A linter and a type checker refuse those two kernels too, so the example holds them as text
(`krn.debug.from_text`), and it checks each refusal by its message on every device the session lists.

Milestone: 2
Topics: forward references, type aliases, TYPE_CHECKING imports, annotation positions, undefined names
Needs: 137_language_resolve_annotations_at_capture
"""

import logging
from typing import TYPE_CHECKING

import numpy as np

import krn
from krn import debug, items, kernel, testing
from krn import types as T
from krn.errors import CaptureError

if TYPE_CHECKING:
    from krn import Vector

REFUSED = debug.from_text(
    """
    from krn import Vector, items, kernel
    from krn import types as T


    @kernel
    def undefined_annotation(x: Vector[Nope], out: Vector[T.f32]) -> None:
        for i in items(out):
            out[i] = 0.0


    @kernel
    def string_annotation(x: "Vector[Missing]", out: Vector[T.f32]) -> None:
        for i in items(out):
            out[i] = 0.0
    """,
    "refused_forward_references",
)

log = logging.getLogger("156_language_forward_references_and_type_aliases")


@kernel
def forward_alias(x: Vector[Elt], out: Vector[Elt]) -> None:
    for i in items(x):
        out[i] = x[i] + 1


Elt = T.f32


@testing.on_each_device
def main(device: krn.host.Device) -> None:
    with device:
        level = f"[device {device.target.arch}]"
        x = krn.tensor(np.array([1, 2, 3], np.float32))
        out = krn.zeros(3, dtype=T.f32)
        forward_alias(x, out)
        np.testing.assert_array_equal(out.numpy(), np.array([2, 3, 4], np.float32))
        log.info("%s the alias defined after the kernel resolves: %s", level, out.numpy().tolist())

        with testing.refuses(CaptureError, "Nope"):
            REFUSED.undefined_annotation(x, krn.zeros(3, dtype=T.f32, device=device))
        with testing.refuses(CaptureError, "Missing"):
            REFUSED.string_annotation(x, krn.zeros(3, dtype=T.f32, device=device))


if __name__ == "__main__":
    main()
