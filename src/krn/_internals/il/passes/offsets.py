"""Use a narrower address calculation when the entire launch view fits."""

from dataclasses import replace

from ....compiler.dtypes import I64, U32
from ....facts.targets import NV
from ..builder import Rewriter
from ..context import Context, Pass
from ..ops import CastKind, Load, Op, Store
from ..regions import Decision, Kernel
from ..types import PtrType, Space
from ..values import Value


class OffsetsPass(Pass):
    """Narrow final element offsets into the narrow vectors of an NVIDIA launch, after tiles and vectorization."""

    def run(self, kernel: Kernel, context: Context) -> Kernel:
        if kernel.origin is None or not isinstance(context.target, NV):
            return kernel
        ranks = {name: getattr(kind, "rank", 0) for name, kind in kernel.origin.params if "." not in name}
        vectors = {each.name for each in context.facts if each.narrow and ranks.get(each.name) == 1}
        found = {
            p
            for p in kernel.params
            if p.name in vectors and isinstance(p.type, PtrType) and p.type.space == Space.GLOBAL
        }
        if not found:
            return kernel
        rewrite = self.Rewrite(found)
        made = rewrite.run(kernel)
        return replace(made, decisions=(*made.decisions, *rewrite.used.values())) if rewrite.used else kernel

    class Rewrite(Rewriter):
        def __init__(self, vectors: set[Value]) -> None:
            self.vectors = vectors
            self.used: dict[Value, Decision] = {}

        def visit(self, op: Op) -> None:
            if isinstance(op, Load | Store) and op.ptr in self.vectors and op.index.type == I64:
                with self.builder.at(op.span):
                    index = self.builder.cast(op.index, U32, CastKind.WRAP)
                if op.ptr not in self.used:
                    self.used[op.ptr] = Decision(
                        "offsets",
                        f"{op.ptr.name} uses u32 element offsets",
                        "the layout bounds the final offset including the view origin and pointer alignment",
                        op.span,
                        value="u32",
                    )
                self.copy(replace(op, index=index))
            else:
                self.copy(op)
