"""The textual form of the IL, as docs/ir-grammar.md states it: `format_kernel` prints a kernel, a dispatch plan
included. `parse_kernel` in `il.parse` reads the text back, so `canonicalize(parse_kernel(format_kernel(k))) ==
canonicalize(k)`. This module needs no lark, so `explain()` prints the planned text without the parser's dependency.

The text is one operation a line over single-assignment values. An operation's result is `%name: type`, a constant, an
entry argument, a loop variable or a region argument is a bare `name`, and a value without a name hint is `%0`, `%1` and
so on. Two values that share a hint are told apart by a suffix (`acc`, `acc.1`), which the reader strips again. Every
operation prints its attributes inside `<>` and its operands inside `()` from the fields its class declares, so a new
operation, a vendor node of the legal stage included, needs no change here. A source span is not printed.

A hint is spelled as a name (every other character becomes `_`), so a hint such as `grid.x` reads back as `grid_x`: a
kernel whose hints are names round-trips exactly, and any kernel prints to text that is a fixed point of print, parse
and print. The printer refuses a region on an operation other than `for`, `if` and `while`.
"""

import json
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import MISSING, fields
from enum import Enum

from ...compiler.contract import Invariance, NumericContract
from ...errors import Span
from . import ops
from .ops import FieldKind, FieldSpec, Op
from .regions import Dispatches, Function, Inline, Kernel, Region
from .types import PtrType, Type, VecType
from .values import Value

RESERVED = frozenset({"true", "false", "none", "inf", "nan"})  # names the reader gives a meaning of their own
LAUNCH_AXES = "xyz"
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_PATH = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*")
SPECIAL_OPS = frozenset(
    {ops.Const, ops.Load, ops.Store, ops.Call, ops.For, ops.If, ops.While}
)  # printed by their own forms
_HEAD_FIELDS: dict[type[Op], frozenset[str]] = {
    ops.Binary: frozenset({"op"}),
    ops.Unary: frozenset({"op"}),
    ops.Index: frozenset({"kind", "axis"}),
}  # fields the printed head carries


def format_kernel(plan: Kernel | Dispatches) -> str:
    """The text of a kernel, or of the launches of a dispatch plan in order, each with its own stage line."""
    printer = _Printer()
    match plan:
        case Dispatches(name=name, launches=launches):
            printer.emit(f"dispatches {_name(name)} {{")
            printer.depth += 1
            for launch in launches:
                printer.unit(launch)
            printer.depth -= 1
            printer.emit("}")
        case Kernel():
            printer.unit(plan)
    return "\n".join(printer.lines) + "\n"


def _name(text: str) -> str:
    """A name or hint as the text can spell it: every character outside letters, digits and `_` becomes `_`, and a
    leading digit gets a `_` before it. A hint is only a hint, so a printer never fails on one; the reader gives back
    the sanitized spelling."""
    word = re.sub(r"[^A-Za-z0-9_]", "_", text)
    return f"_{word}" if word[:1].isdigit() else word


def _path(text: str) -> str:
    """A dotted path (a function's name, an operation's head) with each segment spelled as a name."""
    return ".".join(_name(segment) for segment in text.split("."))


def _word(text: str) -> str:
    """A string attribute as a path when it reads as one, else quoted: `none` and its kin are quoted, so they never read
    as the value they name."""
    return text if _PATH.fullmatch(text) and text not in RESERVED else json.dumps(text)


type Scalar = bool | int | float | str | Enum | Type | None  # what an attribute or a constant holds
type Attribute = Scalar | tuple[Attribute, ...]


def _scalar(value: Scalar) -> str:
    """One attribute or constant value: `none`, `true`, a number, an enum's value or a string."""
    match value:
        case None:
            return "none"
        case bool():
            return "true" if value else "false"
        case Enum():
            return _word(str(value.value))
        case int():
            return str(value)
        case float():
            return repr(value)
        case str():
            return _word(value)
    return str(value)  # a type node spells itself


def _attribute(value: Attribute) -> str:
    """An attribute of an operation: a scalar, or a tuple as a list."""
    if isinstance(value, tuple):
        return "[" + ", ".join(_attribute(item) for item in value) + "]"
    return _scalar(value)


def _span(span: Span) -> str:
    place = span.file if re.fullmatch(r'[^\s:@(),"]+', span.file) else json.dumps(span.file)
    return f"@{place}:{span.line}:{span.col}"


def _notes(attrs: tuple[tuple[str, int | str | bool], ...]) -> str:
    """The open notes of an operation, after it: `#! name = value, ...`."""
    if not attrs:
        return ""
    return "  #! " + ", ".join(
        f"{_name(key)} = {json.dumps(value) if isinstance(value, str) else _scalar(value)}" for key, value in attrs
    )


def _is_default(value: object, field_default: object) -> bool:
    return field_default is not MISSING and value == field_default


def flat_operands(specs: Sequence[FieldSpec]) -> bool:
    """Whether the operands print flat: one tuple field of operands, and it comes last (`call f(a, b, c)`)."""
    operand_specs = [spec for spec in specs if spec.kind in (FieldKind.OPERAND, FieldKind.OPERANDS)]
    tuples = [spec for spec in operand_specs if spec.kind is FieldKind.OPERANDS]
    return len(tuples) == 1 and operand_specs[-1] is tuples[0]


class _Names:
    """The spelling of every value of one function or kernel: its hint made unique, or the next number."""

    def __init__(self) -> None:
        self.spelling: dict[Value, str] = {}
        self._seen: Counter[str] = Counter()
        self._anonymous = 0

    def define(self, value: Value, *, bare: bool) -> None:
        if not value.name:
            spelled = f"%{self._anonymous}"
            self._anonymous += 1
        else:
            hint = _name(value.name)
            count = self._seen[hint] + (hint in RESERVED)
            self._seen[hint] += 1
            word = hint if count == 0 else f"{hint}.{count}"
            spelled = word if bare else f"%{word}"
        self.spelling[value] = spelled

    def assign(self, region: Region) -> None:
        """Names the region's arguments, then each operation's results, then the regions inside it, in text order."""
        for argument in region.args:
            self.define(argument, bare=True)
        for op in region.ops:
            for result in op.results:
                self.define(result, bare=isinstance(op, ops.Const))
            for inner in op.regions():
                self.assign(inner)


class _Printer:
    """Prints a kernel one operation a line, indented two spaces by region depth."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.depth = 0
        self.names = _Names()

    def emit(self, text: str) -> None:
        self.lines.append("  " * self.depth + text)

    def indented(self, body: Callable[[], object]) -> None:
        self.depth += 1
        body()
        self.depth -= 1

    def ref(self, value: Value | None) -> str:
        if value is None:
            return "none"
        try:
            return self.names.spelling[value]
        except KeyError:
            raise ValueError(
                f"the value {value} is read where no operation, parameter or region argument defines it, so the text "
                "cannot name it; the pass that built this kernel left it undefined"
            ) from None

    def typed(self, value: Value) -> str:
        return f"{self.ref(value)}: {value.type}"

    def unit(self, kernel: Kernel) -> None:
        target = f" target {_name(kernel.target)}" if kernel.target else ""
        self.emit(f"stage {kernel.stage}{target}")
        for function in kernel.functions:
            self.function(function)
        self.kernel(kernel)

    def function(self, function: Function) -> None:
        self.names = _Names()
        for parameter in function.params:
            self.names.define(parameter, bare=True)
        self.names.assign(function.body)
        params = ", ".join(self.typed(parameter) for parameter in function.params)
        match function.results:
            case ():
                signature = ""
            case (only,):
                signature = f" -> {only}"
            case several:
                signature = f" -> ({', '.join(map(str, several))})"
        inline = "" if function.inline is Inline.AUTO else f" inline {function.inline}"
        self.emit(f"func {_path(function.name)}({params}){signature}{inline} {{")
        self.indented(lambda: self.region_ops(function.body))
        self.emit("}")

    def kernel(self, kernel: Kernel) -> None:
        self.names = _Names()
        for parameter in kernel.params:
            self.names.define(parameter, bare=True)
        for workspace in kernel.workspaces:
            self.names.define(workspace.ptr, bare=True)
        self.names.assign(kernel.body)
        params = ", ".join(self.typed(parameter) for parameter in kernel.params)
        parts = [f"kernel {_name(kernel.name)}({params})"]
        if kernel.launch.grid:
            parts.append(f"grid({self.launch(kernel.launch.grid)})")
        if kernel.launch.block:
            parts.append(f"block({self.launch(kernel.launch.block)})")
        if kernel.dynamic_shared:
            parts.append(f"dynamic_shared({kernel.dynamic_shared})")
        if kernel.contract is not None:
            parts.append(_contract(kernel.contract))
        self.emit(" ".join(parts) + " {")
        self.indented(lambda: self.kernel_body(kernel))
        self.emit("}")

    def launch(self, extents: tuple[Value, ...]) -> str:
        if len(extents) > len(LAUNCH_AXES):
            raise ValueError(f"a launch has at most three extents, and this one has {len(extents)}")
        return ", ".join(f"{axis} = {self.ref(extent)}" for axis, extent in zip(LAUNCH_AXES, extents, strict=False))

    def kernel_body(self, kernel: Kernel) -> None:
        for decision in kernel.decisions:
            where = f" {_span(decision.span)}" if decision.span else ""
            chosen = f" value {json.dumps(decision.value)}" if decision.value else ""
            said = " ".join(json.dumps(words) for words in (decision.pass_name, decision.what, decision.why))
            self.emit(f"decision {said}{chosen}{where}")
        for workspace in kernel.workspaces:
            self.emit(f"workspace {self.typed(workspace.ptr)} [{self.ref(workspace.count)}]")
        self.region_ops(kernel.body)

    def region_ops(self, region: Region) -> None:
        for op in region.ops:
            self.op(op)

    def op(self, op: Op) -> None:
        match op:
            case ops.Const():
                self.const(op)
            case ops.For() | ops.If() | ops.While():
                self.structured(op)
            case _:
                results = ", ".join(self.typed(result) for result in op.results)
                prefix = f"{results} = " if results else ""
                self.emit(f"{prefix}{self.expression(op)}{_notes(op.attrs)}")

    def const(self, op: ops.Const) -> None:
        (result,) = op.results
        value = _scalar(op.value)
        self.emit(f"const {self.typed(result)} = {value}  # {op.provenance}{_notes(op.attrs)}")

    def structured(self, op: ops.For | ops.If | ops.While) -> None:
        results = ", ".join(self.typed(result) for result in op.results)
        prefix = f"{results} = " if results else ""
        match op:
            case ops.For(level=level, start=start, stop=stop, step=step, inits=inits, body=body):
                index, *carried = body.args
                carry = ""
                if inits:
                    carry = (
                        " carry("
                        + ", ".join(f"{self.ref(a)} = {self.ref(i)}" for a, i in zip(carried, inits, strict=True))
                        + ")"
                    )
                bounds = ", ".join(map(self.ref, (start, stop, step)))
                self.emit(f"{prefix}for {self.typed(index)} in {level}({bounds}){carry} {{")
                self.indented(lambda: self.region_ops(body))
                self.emit("}" + _notes(op.attrs))
            case ops.If(cond=cond, then=then, orelse=orelse):
                self.emit(f"{prefix}if {self.ref(cond)} {{")
                self.indented(lambda: self.region_ops(then))
                if orelse.ops:
                    self.emit("} else {")
                    self.indented(lambda: self.region_ops(orelse))
                self.emit("}" + _notes(op.attrs))
            case ops.While(inits=inits, cond=cond, body=body):
                carry = ", ".join(f"{self.ref(a)} = {self.ref(i)}" for a, i in zip(cond.args, inits, strict=True))
                self.emit(f"{prefix}while carry({carry}) {{")
                self.indented(lambda: self.region_ops(cond))
                self.emit(f"}} do({', '.join(map(self.ref, body.args))}) {{")
                self.indented(lambda: self.region_ops(body))
                self.emit("}" + _notes(op.attrs))

    def expression(self, op: Op) -> str:
        match op:
            case ops.Load(ptr=ptr, index=index):
                width = f" vec {op.results[0].type.n}" if isinstance(op.results[0].type, VecType) else ""
                return f"load {_space(ptr)} {self.ref(ptr)}[{self.ref(index)}]{width}"
            case ops.Store(ptr=ptr, index=index, value=value):
                width = f" vec {value.type.n}" if isinstance(value.type, VecType) else ""
                return f"store {_space(ptr)} {self.ref(ptr)}[{self.ref(index)}] = {self.ref(value)}{width}"
            case ops.Call(callee=callee, args=args):
                return f"call {_path(callee)}({', '.join(map(self.ref, args))})"
        if op.regions():
            raise ValueError(
                f"`{op.head}` holds a region, and only `for`, `if` and `while` have a textual form for one"
            )
        head, attrs, operands = _path(op.head), self.attributes(op), self.operands(op)
        if not attrs and not operands and op.results:
            return head
        return f"{head}{f'<{", ".join(attrs)}>' if attrs else ''}({', '.join(operands)})"

    def attributes(self, op: Op) -> list[str]:
        """The attributes after the head, without the trailing ones that hold their default."""
        own = {field.name: field for field in fields(op)}
        skip = _HEAD_FIELDS.get(type(op), frozenset())
        slots = [
            (getattr(op, spec.name), own[spec.name].default)
            for spec in op.schema()
            if spec.kind is FieldKind.ATTR and spec.name not in skip
        ]
        while slots and _is_default(*slots[-1]):
            slots.pop()
        return [_attribute(value) for value, _ in slots]

    def operands(self, op: Op) -> list[str]:
        """The operands in field order: a tuple of operands in brackets, or flat when it is the only one and comes last,
        and without the trailing optional operands that are absent."""
        specs = op.schema()
        flat = flat_operands(specs)
        own = {field.name: field for field in fields(op)}
        slots = [
            (spec, getattr(op, spec.name)) for spec in specs if spec.kind in (FieldKind.OPERAND, FieldKind.OPERANDS)
        ]
        while (
            slots
            and slots[-1][0].kind is FieldKind.OPERAND
            and slots[-1][1] is None
            and own[slots[-1][0].name].default is not MISSING
        ):
            slots.pop()
        texts: list[str] = []
        for spec, value in slots:
            if spec.kind is FieldKind.OPERAND:
                texts.append(self.ref(value))
            elif flat:
                texts.extend(map(self.ref, value))
            else:
                texts.append("[" + ", ".join(map(self.ref, value)) + "]")
        return texts


def _space(pointer: Value) -> str:
    if not isinstance(pointer.type, PtrType):
        raise ValueError(f"a load or store goes through a pointer, and {pointer} has the type {pointer.type}")
    return str(pointer.type.space)


def _contract(contract: NumericContract) -> str:
    flags = (
        "|".join(name.lower() for name, flag in Invariance.__members__.items() if flag in contract.invariance) or "none"
    )
    return (
        f"contract(reproducibility={contract.reproducibility}, invariance={flags}, "
        f"contraction={contract.contraction}, order={contract.reduction_order})"
    )
