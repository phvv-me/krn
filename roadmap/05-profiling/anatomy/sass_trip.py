"""One trip through a kernel's SASS: the instructions along a path through a loop's body or a whole kernel."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from sass_table import MEMORY_CLASSES, Instruction

ROLES = {
    "memory": (*MEMORY_CLASSES, "constant load"),
    "address": ("integer and address",),
    "float": ("fp32 math", "half math", "fp64 math", "convert", "matrix"),
    "special": ("special function",),
    "exchange": ("shuffle and vote", "atomic and reduce"),
    "control": ("branch", "barrier and fence", "other"),
}
ROLE_OF = {kind: role for role, kinds in ROLES.items() for kind in kinds}
# A path's weight, compared in order: global bytes under no predicate, global bytes, fewer global accesses (a vector
# path over the scalar fallback beside it, which moves the same bytes where a run is not whole), instructions.
type Weight = tuple[int, int, int, int]


def weight(body: Sequence[Instruction]) -> Weight:
    """The `Weight` of `body`."""
    moving = [each for each in body if each.kind in ("global load", "global store")]
    unguarded = sum(each.width for each in moving if not each.predicated)
    return unguarded, sum(each.width for each in moving), -len(moving), len(body)


@dataclass(frozen=True)
class Trip:
    """The instructions along one path through a loop's body, or through a whole kernel when `closed` is false."""

    body: tuple[Instruction, ...]
    closed: bool

    @property
    def memory(self) -> Counter[str]:
        """The trip's global and shared memory opcodes, with their widths and cache flags."""
        return Counter(each.opcode for each in self.body if each.kind in MEMORY_CLASSES)

    @property
    def roles(self) -> Counter[str]:
        """The trip's instructions counted by role."""
        return Counter(ROLE_OF.get(each.kind, "control") for each in self.body)

    @property
    def weight(self) -> Weight:
        """The path's weight, by which the heaviest path and the hot loop are chosen."""
        return weight(self.body)

    def moved(self, kind: str) -> int:
        """The bytes a thread's instructions of `kind` move a trip."""
        return sum(each.width for each in self.body if each.kind == kind)
