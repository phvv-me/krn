"""The parameters of a printed kernel: the launch ABI's slots, in the order the runtime fills them, which the IL
kernel's origin names until the IL restates them. One place builds them from today's kernel, so the day the IL carries
its own ABI, one function changes. A launch with workspaces has them in its origin as one-dimensional tensor
parameters, named as the workspace pointers are, so they are slots like any other and bound by name."""

from ....compiler.ir import Kernel as IrKernel
from ...dataclass import node
from ...nvvm.argument_block import ArgumentBlock, split
from ...nvvm.dialect import Dialect
from ...nvvm.failure import buffer_parameter
from ...nvvm.kernel_printer import KernelPrinter
from ...nvvm.parameter import Parameter


@node
class Signature:
    """The slots of a launch in ABI order (`flat`), the parameters the dialect binds (`bound`), and the argument block
    that carries the numbers of an AIR kernel."""

    flat: tuple[Parameter, ...]
    bound: tuple[Parameter, ...]
    block: ArgumentBlock | None


class Abi(KernelPrinter):
    """The parameter list of `KernelPrinter`, which the legal IL's printer shares so a launch binds the same slots."""

    @classmethod
    def signature(cls, origin: IrKernel, dialect: Dialect) -> Signature:
        """The signature of the captured kernel `origin` on `dialect`: its slots, then the launch's error buffer when
        the kernel can fail."""
        flat = tuple(p for name, kind in origin.abi for p in cls._parameters(name, kind, origin, dialect))
        if origin.errors is not None:
            flat += (buffer_parameter(dialect),)
        bound, block = split(flat, dialect)
        return Signature(flat, bound, block)
