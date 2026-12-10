import re

from ....errors import Span
from ...dataclass import node
from ...nvvm.argument_block import ArgumentBlock
from ...nvvm.dialect import Dialect
from ...nvvm.function import Function, Lines, Metadata
from ...nvvm.names import llvm_name
from ...nvvm.parameter import Parameter

TOKEN = re.compile(r"@@phi\.(?P<number>\d+)\.(?P<part>value|label)@@")


@node
class Phi:
    """One loop-carried phi: its name, and the number of the slot that its back edge fills."""

    name: str
    number: int


class SsaFunction(Function):
    """A function whose loops carry phis. With `returns` it is a helper: an internal function that returns a value."""

    def __init__(
        self,
        name: str,
        parameters: tuple[Parameter, ...] = (),
        lines: Lines | None = None,
        span: Span | None = None,
        *,
        dialect: Dialect,
        metadata: Metadata,
        block: ArgumentBlock | None = None,
        asynchronous: bool,
        returns: str | None = None,
        inline: str = "alwaysinline",
    ) -> None:
        super().__init__(name, parameters, lines, span, dialect=dialect, block=block, asynchronous=asynchronous)
        self.returns = returns
        self.inline = inline
        self.helpers: dict[str, SsaFunction] = {}
        self._metadata = metadata
        self._back: dict[int, tuple[str, str]] = {}
        self._phis = 0

    def unrolled(self) -> str:
        """The attachment of a loop's back edge that has LLVM unroll the loop whole: a distinct node, since a loop's
        metadata names that loop alone, holding `llvm.loop.unroll.full` (LLVM merges the equal property nodes)."""
        full = self._metadata.node('!{!"llvm.loop.unroll.full"}')
        loop = f"!{self._metadata.next_number}"
        self._metadata.node(f"distinct !{{{loop}, {full}}}")
        return f", !llvm.loop {loop}"

    def phi(self, llvm_type: str, entry: str, entry_label: str) -> Phi:
        """A phi at the head of the open block, taking `entry` from block `entry_label`; `close` fills its back edge."""
        self._phis += 1
        n, name = self._phis, self.fresh()
        self.emit(f"{name} = phi {llvm_type} [ {entry}, %{entry_label} ], [ @@phi.{n}.value@@, %@@phi.{n}.label@@ ]")
        return Phi(name, n)

    def close(self, phi: Phi, value: str) -> None:
        """Fills the back edge of `phi`: `value` arrives from the block open now, the end of the loop's body."""
        self._back[phi.number] = (value, self.here())

    def returning(self, llvm_type: str, value: str | None) -> None:
        """Ends the open block with the function's return."""
        self.emit("ret void" if value is None else f"ret {llvm_type} {value}")

    def local_base(self, name: str) -> str:
        """The operand of the local array `name` (declared by `array`), a pointer in the dialect's local space."""
        return self._spelled(name, "local")

    def declarations(self) -> tuple[str, ...]:
        """The declarations of this function and of every helper it calls."""
        helpers = (line for helper in self.helpers.values() for line in helper.declarations())
        return tuple(dict.fromkeys((*super().declarations(), *helpers)))

    def text(self, parameters: tuple[str, ...] = ()) -> str:
        """The helpers, then this function, with each phi's back edge filled."""
        if self.returns is not None:
            return TOKEN.sub(self._fill, self._helper())
        return "\n\n".join(
            [*(helper.text() for helper in self.helpers.values()), TOKEN.sub(self._fill, super().text(parameters))]
        )

    def _helper(self) -> str:
        spelled = ", ".join(f"{p.type} %{llvm_name(p.name)}" for p in self.arguments)
        lines = [f"define internal {self.returns} @{llvm_name(self.name)}({spelled}) {self.inline} {{"]
        for label, instructions in self._blocks:
            lines.extend([f"{label}:", *instructions])
        return "\n".join([*lines, "}"])

    def _fill(self, found: re.Match[str]) -> str:
        value, label = self._back[int(found["number"])]
        return value if found["part"] == "value" else label
