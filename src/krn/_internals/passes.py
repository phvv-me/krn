"""The adapter passes a kernel crosses before a backend emits it, in the order `lower` runs them. Registration is
private: a pass joins `PASSES` here, and callers compile ordinary kernels.
"""

from ..compiler.boundary import AdapterPass
from ..compiler.exits import check_collectives
from ..compiler.ir import Kernel
from ..compiler.wellformed import check
from ..facts.targets import Target


class CheckWellFormed(AdapterPass):
    """The well-formedness rules of `wellformed.check`: the kernel comes back unchanged, or the rule raises."""

    name = "wellformed"

    def run(self, kernel: Kernel, target: Target) -> Kernel:
        check(kernel)
        return kernel


class CheckCollectives(AdapterPass):
    """The collectives every thread of their group must reach, refused before a backend emits them. Admission refuses
    a divergent collective through the same check, so no backend admits one."""

    name = "collectives"

    def run(self, kernel: Kernel, target: Target) -> Kernel:
        check_collectives(kernel, target.warp_size)
        return kernel


PASSES: tuple[AdapterPass, ...] = (CheckWellFormed(), CheckCollectives())
