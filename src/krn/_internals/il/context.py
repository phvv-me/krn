from abc import ABC, abstractmethod
from dataclasses import replace
from typing import TYPE_CHECKING

from ...errors import Span
from ...trees import Pins
from ..dataclass import node
from .ops import block_threads
from .regions import Dispatches, Kernel

if TYPE_CHECKING:
    from ...compiler.ir import Facts
    from ...facts.targets import Target
    from ...frontend.geometry import Geometry


class Refusal(Exception):
    """A piece cannot take a node yet. It names the node and why; the launcher then falls back to today's path and
    `explain()` prints both. Anything else a piece raises is a bug and propagates."""

    def __init__(self, node: str, why: str, span: Span | None = None) -> None:
        self.node = node
        self.why = why
        self.span = span
        where = f" at {span.file}:{span.line}:{span.col}" if span else ""
        super().__init__(f"IL refuses {node}{where}: {why}")


@node
class Context:
    """The target, the launch geometry and the threads of a block, which every pass reads, the trees a replay pins
    reductions to, the facts of each launch tensor, the most threads a launch of the plan has (0 for no such bound), and
    whether the call `named` its launch rather than leave it to krn."""

    target: Target
    geometry: Geometry
    threads: int
    trees: Pins = ()
    facts: tuple[Facts, ...] = ()
    most_threads: int = 0
    named: bool = False

    def launching(self, kernel: Kernel) -> Context:
        """This context with the threads `kernel` launches a block with, which a pass may have changed."""
        threads = block_threads(kernel)
        return self if threads is None or threads == self.threads else replace(self, threads=threads)


class Pass(ABC):
    """One step of the pipeline: a kernel in, a kernel out, in the stage the pass produces. A pass that cannot take a
    node raises `Refusal`."""

    @property
    def name(self) -> str:
        """The pass as its dumps and decisions name it: `TilesPass` is `tiles`."""
        return type(self).__name__.removesuffix("Pass").lower()

    @abstractmethod
    def run(self, kernel: Kernel, context: Context) -> Kernel | Dispatches: ...
