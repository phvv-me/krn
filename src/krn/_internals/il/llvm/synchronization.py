from collections.abc import Sequence

from ....compiler.dtypes import Dtype
from ....errors import Span
from .family import Family
from .operand import Operand

PROXY_FENCE = "llvm.nvvm.fence.proxy.async"
FENCES = {
    "thread.fence_block": ("seq_cst", "block"),
    "thread.fence_device": ("seq_cst", "device"),
    "thread.fence_system": ("seq_cst", "system"),
    "thread.fence_acq_rel_block": ("acq_rel", "block"),
    "thread.fence_acq_rel_device": ("acq_rel", "device"),
    "thread.fence_acq_rel_system": ("acq_rel", "system"),
}


class Synchronization(Family):
    """Prints the fences and the sleep of a thread, whose value is 0."""

    names = frozenset({"sleep", "thread.fence_proxy_async", *FENCES})

    def value(self, name: str, dtype: Dtype, operands: Sequence[Operand], span: Span | None) -> str:
        match name:
            case "sleep":
                self.function.dialect.sleep(self.function, operands[0].text)
            case "thread.fence_proxy_async":
                self.function.call(PROXY_FENCE, "void", ())
            case _:
                self.function.dialect.fence(self.function, *FENCES[name])
        return "0"
