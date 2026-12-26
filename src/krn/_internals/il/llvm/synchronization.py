from collections.abc import Sequence

from ....compiler.dtypes import Dtype
from ....errors import Span
from .family import Family
from .operand import Operand

PROXY_FENCE = "llvm.nvvm.fence.proxy.async"


class Synchronization(Family):
    """Prints the fence between a thread's generic and async accesses, whose value is 0."""

    names = frozenset({"thread.fence_proxy_async"})

    def value(self, name: str, dtype: Dtype, operands: Sequence[Operand], span: Span | None) -> str:
        self.function.call(PROXY_FENCE, "void", ())
        return "0"
