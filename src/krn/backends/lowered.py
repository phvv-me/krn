from functools import cached_property
from hashlib import sha256
from typing import TYPE_CHECKING

from .._internals.dataclass import value
from ..facts.targets import Target

if TYPE_CHECKING:
    from .._internals.il import Kernel as IlKernel
    from ..compiler.ir import Kernel


@value
class Phase:
    """One launch of a plan that holds several: the lowered kernel, and the legal IL kernel whose launch extents and
    workspace sizes the host evaluates on each call, since they depend on the arguments."""

    lowered: Lowered
    il: IlKernel


@value
class Lowered:
    """`lines` maps each line of `text` to the line of the source it came from, so errors name the user's file."""

    kernel: Kernel
    target: Target
    text: str
    lines: tuple[int, ...] = ()
    options: tuple[str, ...] = ()
    bound: tuple[tuple[str, type[BaseException]], ...] = ()
    threads: int = 0
    digest: str = ""
    dynamic_shared: int = 0
    decisions: tuple[tuple[str, str, str], ...] = ()
    phases: tuple[Phase, ...] = ()
    launch: IlKernel | None = None

    @cached_property
    def key(self) -> str:
        identity = (
            self.target.fingerprint,
            self.text,
            self.lines,
            self.options,
            self.threads,
            self.digest,
            self.dynamic_shared,
            tuple(phase.lowered.key for phase in self.phases),
        )
        return sha256(repr(identity).encode()).hexdigest()


def launch_digest(kernel: Kernel) -> str:
    """What a launch reads from the kernel beside its text, so a program cache keys it too: the parameter types with
    their signedness (u32 and i32 print the same NVVM), the tensors it writes and its error table."""
    errors = kernel.errors.digest if kernel.errors is not None else ""
    return sha256(repr((kernel.abi, sorted(kernel.written), errors)).encode()).hexdigest()
