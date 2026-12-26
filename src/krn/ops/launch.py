"""One set of arguments for planning and executing a kernel in a multi-launch operation."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .. import Blocks, Kernel

if TYPE_CHECKING:
    from ..runtime.api import HostArgument


@dataclass(frozen=True, slots=True)
class Launch[R]:
    prefix: str
    kernel: Kernel
    args: tuple[HostArgument | Kernel[..., R], ...]
    grid: Blocks | None = None
    keywords: tuple[tuple[str, HostArgument], ...] = ()

    def __call__(self) -> None:
        self.kernel(*self.args, launch=self.grid, **dict(self.keywords))

    def parameters(self, *, shared: bool = False) -> tuple[tuple[str, str | int], ...]:
        """Describe the launch and optionally its compiler-planned shared memory."""
        blocks = self.grid
        size = None
        if shared or blocks is None or blocks.threads is None:
            planned = self.kernel.explain(*self.args, launch=blocks, **dict(self.keywords))
            (blocks,), (memory,) = planned.grids, planned.shared_bytes
            size = memory if shared else None
        return (
            (self.prefix + "kernel", self.kernel.name),
            *((self.prefix + k, v) for k, v in blocks.parameters()),
            *(((self.prefix + "shared_bytes", size),) if size is not None else ()),
        )
