import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import fields
from enum import Enum

from . import ops
from .ops import FieldKind, Op, OpArg
from .regions import Dispatches, Kernel, Region
from .values import Value

HEADED: dict[type[Op], str] = {ops.Binary: "op", ops.Unary: "op", ops.Index: "kind", ops.VendorOp: "name"}
"""The attribute of an operation that its head states."""


def format_kernel(plan: Kernel | Dispatches) -> str:
    """The text of a kernel, or of the launches of a dispatch plan in order. It is read by people alone."""
    launches = plan.launches if isinstance(plan, Dispatches) else (plan,)
    return "\n".join(line for launch in launches for line in _Printer().kernel(launch)) + "\n"


class _Printer:
    """Prints a kernel one operation a line, as `%result: type = head<attribute=value>(%operand) [note = value]`, with
    the regions of an operation in braces after it, each opened by its arguments."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.names: dict[Value, str] = {}
        self.seen: Counter[str] = Counter()

    def name(self, value: Value | None) -> str:
        """The spelling of a value: its hint, with a number where another value has it, or a number alone."""
        if value is None:
            return "none"
        if value not in self.names:
            hint = re.sub(r"\W", "_", value.name or "")
            count = self.seen[hint]
            self.seen[hint] += 1
            self.names[value] = f"%{hint}.{count}" if hint and count else f"%{hint or count}"
        return self.names[value]

    def typed(self, values: Iterable[Value]) -> str:
        return ", ".join(f"{self.name(value)}: {value.type}" for value in values)

    def kernel(self, kernel: Kernel) -> list[str]:
        grid, block = (", ".join(map(self.name, extents)) for extents in (kernel.launch.grid, kernel.launch.block))
        order = "" if kernel.contract is None else f" order({kernel.contract.reduction_order})"
        self.lines.append(f"kernel {kernel.name}({self.typed(kernel.params)}) grid({grid}) block({block}){order} {{")
        for each in kernel.decisions:
            at = "" if each.span is None else f" at line {each.span.line}"
            chosen = f" = {each.value}" if each.value else ""
            self.lines.append(f"  decision {each.pass_name}: {each.what}{chosen}: {each.why}{at}")
        for workspace in kernel.workspaces:
            self.lines.append(f"  workspace {self.typed((workspace.ptr,))} [{self.name(workspace.count)}]")
        self.region(kernel.body, 1)
        self.lines.append("}")
        return self.lines

    def region(self, region: Region, depth: int) -> None:
        pad = "  " * depth
        for op in region.ops:
            defined = f"{self.typed(op.results)} = " if op.results else ""
            notes = f" [{', '.join(f'{key} = {value}' for key, value in op.attrs)}]" if op.attrs else ""
            self.lines.append(f"{pad}{defined}{self.expression(op)}{notes}")
            for inner in op.regions():
                self.lines[-1] += f" {{ {self.typed(inner.args)}".rstrip()
                self.region(inner, depth + 1)
                self.lines.append(f"{pad}}}")

    def expression(self, op: Op) -> str:
        """The head of an operation, its attributes that differ from their defaults and its operands."""
        defaults = {field.name: field.default for field in fields(op)}
        attributes = [
            f"{spec.name}={_attribute(getattr(op, spec.name))}"
            for spec in op.schema()
            if spec.kind is FieldKind.ATTR
            and spec.name != HEADED.get(type(op))
            and getattr(op, spec.name) != defaults[spec.name]
        ]
        operands = [
            self.operand(getattr(op, spec.name))
            for spec in op.schema()
            if spec.kind in (FieldKind.OPERAND, FieldKind.OPERANDS)
        ]
        stated = f"<{', '.join(attributes)}>" if attributes else ""
        return f"{op.head}{stated}({', '.join(operands)})"

    def operand(self, held: Value | tuple[Value | None, ...] | None) -> str:
        """A value, or the several of one field in brackets."""
        return f"[{', '.join(map(self.name, held))}]" if isinstance(held, tuple) else self.name(held)


def _attribute(value: OpArg) -> str:
    if isinstance(value, tuple):
        return f"[{', '.join(map(_attribute, value))}]"
    return str(value.value if isinstance(value, Enum) else value)
