from contextlib import AbstractContextManager

from ... import Blocks, Kernel, Tensor
from ..._internals.dataclass import value
from ...structure import Decision, structure
from ...types.numbers.floating import name_of
from ..held import selected

PRICED = "the way that the numbers measured of the device price lowest"


@value
class Plan:
    """What `explain` and a trace say of a dense call that one kernel attends, in key ranges that a second folds.

    policy: why the shape was cut so. facts: what the kernel's own cut adds. merge: the second launch, if any."""

    algorithm: str
    policy: str
    kernel: Kernel
    launch: Blocks
    parts: int
    pinned: bool
    causal: bool
    facts: tuple[tuple[str, int | str], ...] = ()
    merge: tuple[Kernel, Blocks] | None = None

    def decided(self, start: int, operands: tuple[Tensor, ...], out: Tensor) -> AbstractContextManager[None]:
        """Keep the decision of the launches made inside."""
        batch, heads, rows, columns = out.shape
        workspace = 4 * batch * heads * rows * self.parts * (columns + 2) if self.parts > 1 else 0
        merged = ()
        if self.merge is not None:
            kernel, grid = self.merge
            merged = (("merge.kernel", kernel.name), *((f"merge.{name}", size) for name, size in grid.parameters()))
        parameters = (
            *self.facts,
            ("parts", self.parts),
            ("support", "causal" if self.causal else "full"),
            ("units", out.device.adapter.limits.compute_units or 0),
            ("workspace_bytes", workspace),
            *self.launch.parameters(),
            *merged,
        )
        return selected(
            start,
            Decision(
                operands=tuple(structure(x) for x in operands),
                target=out.device.target.arch,
                mode="pinned" if self.pinned else "auto",
                operation="attention",
                algorithm=self.algorithm,
                output_dtype=name_of(out.dtype),
                order=(self.kernel.name,),
                refused=(),
                policy="explicit schedule" if self.pinned else self.policy,
                implementation=self.kernel.name,
                bodies=(self.kernel.name, *((self.merge[0].name,) if self.merge else ())),
                parameters=parameters,
            ),
        )
