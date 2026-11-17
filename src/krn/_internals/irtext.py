"""The textual form of the IR, as docs/ir-grammar.md states it: `format_program` prints kernels and `parse_program`
reads them back.

Printing and parsing are inverse. A parsed program equals the printed one, spans included, so a diagnostic taken from
the text names the source positions of the IR it came from. The printer refuses what the grammar cannot spell
unambiguously (a name the grammar reserves, a file with a delimiter in it, a named numeric type the IR does not carry);
the parser refuses what it does not recognise, and names the line and column where it stopped.
"""

import builtins
import json
import math
import re
from collections.abc import Callable, Sequence
from enum import StrEnum
from functools import cache
from pathlib import Path

from lark import Lark, Token, Tree
from lark.exceptions import UnexpectedCharacters, UnexpectedEOF, UnexpectedInput, UnexpectedToken
from lark.visitors import Interpreter

from krn.compiler.capture import CallSpan, element_dtype, zero_const
from krn.compiler.contract import Contraction, Invariance, NumericContract, ReductionOrder, Reproducibility
from krn.compiler.dtypes import (
    F32,
    FLOAT_NAMES,
    FNUZ_NAMES,
    PACKED_DTYPES,
    PY_FLOAT,
    PY_INT,
    Dtype,
    Kind,
    canonical,
    sint,
    uint,
)
from krn.compiler.ir import (
    IR_GRAMMAR_VERSION,
    Accumulate,
    Arange,
    Assign,
    Atomic,
    Axis,
    Binary,
    Bitcast,
    Blocked,
    Breakpoint,
    Cast,
    Chain,
    Const,
    Consume,
    Conv,
    CopyComplete,
    CopyIssue,
    Dim,
    Effect,
    Expr,
    Fill,
    Fn,
    For,
    FragmentRead,
    FromFragment,
    Handler,
    If,
    Intrinsic,
    Kernel,
    Load,
    Local,
    Math,
    Op,
    Pad,
    Param,
    ParamType,
    Print,
    Raise,
    Reduce,
    Reduction,
    Relayout,
    Release,
    Repeat,
    Reraise,
    Reshape,
    RingRead,
    Select,
    Serves,
    SliceExpr,
    SliceType,
    Stmt,
    Store,
    StructType,
    Sync,
    TensorRef,
    TensorType,
    TileAssign,
    TileLoad,
    TileStore,
    TileType,
    Transpose,
    Truncate,
    Try,
    Unary,
    Unfold,
    ValueType,
    Var,
    While,
)
from krn.compiler.lanes import Layout, LayoutKind
from krn.compiler.memory_model import Scope
from krn.errors import Span
from krn.exceptions.program import ProgramErrors
from krn.exceptions.sites import ErrorSiteTable, RaiseSite
from krn.exceptions.table import ErrorClassTable
from krn.frontend.atomic import AtomicOp, MemoryScope
from krn.frontend.blocks import BLOCK_TEMPLATES
from krn.frontend.memory import Space

RESERVED = frozenset({"true", "false", "inf", "nan"})  # words that stand alone as expressions
CALLS = {op.value: op for op in (Op.WADD, Op.WSUB, Op.WMUL, Op.MUL_OVERFLOWS)}  # printed as calls: f(a, b)
# calls with a form of their own, which an intrinsic of that name would read back as
CALL_WORDS = frozenset({
    "arange", "dim", "from_fragment", "fragment", "full", "layout", "neg", "param", "relayout", "reshape",
    "ring_read", "select", "slice", "transpose", "wrapping_cast", "zeros", *CALLS,
})  # fmt: skip
SPACES = {space.value: space for space in Space}
REDUCTIONS = {reduction.value: reduction for reduction in Reduction}
FNS = {fn.value: fn for fn in Fn}
SCOPES = {scope.value: scope for scope in Scope}
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class IRParseError(ValueError):
    """Text that is not a program of this grammar, with the line and column where reading stopped."""


@cache
def _grammar() -> Lark:
    """The grammar in irtext.lark beside this module, compiled once."""
    text = Path(__file__).with_suffix(".lark").read_text()
    return Lark(text, parser="lalr", start="program", propagate_positions=True, maybe_placeholders=True)


def _dtypes() -> dict[str, Dtype]:
    """Every dtype the IR can carry, by its printed name."""
    candidates = [
        PY_INT,
        PY_FLOAT,
        *(uint(bits) for bits in (1, 8, 16, 32, 64)),
        *(sint(bits) for bits in (8, 16, 32, 64)),
        *(canonical(Dtype(Kind.FLOAT, bits, man)) for bits, man in FLOAT_NAMES),
        *(canonical(Dtype(Kind.FLOAT, bits, man, fnuz=True)) for bits, man in FNUZ_NAMES),
        *PACKED_DTYPES.values(),
    ]
    return {str(dtype): dtype for dtype in candidates}


DTYPES = _dtypes()
type _Build = Callable[[ValueType, Span], Expr]


def format_program(kernels: Sequence[Kernel]) -> str:
    """The program text of `kernels`: the header, then each kernel."""
    printer = _Printer()
    printer.emit(f"krn-ir grammar {IR_GRAMMAR_VERSION}")
    for kernel in kernels:
        printer.kernel(kernel)
    return "\n".join(printer.lines) + "\n"


def parse_program(text: str) -> tuple[Kernel, ...]:
    """The kernels that `text` spells, equal to the ones `format_program` printed."""
    try:
        tree = _grammar().parse(text)
    except UnexpectedInput as error:
        raise _refusal(error, text) from error
    return _Reader().visit(tree)


def _check_name(name: str) -> str:
    if not _NAME.fullmatch(name) or name in RESERVED:
        raise ValueError(f"`{name}` cannot be printed: the grammar reserves it or it is not a name")
    return name


def _path(path: tuple[str, ...]) -> str:
    return ".".join(_check_name(part) for part in path)


def _intrinsic(name: str) -> str:
    """The call of an intrinsic by its catalog name, refused where the grammar would read the call as another node."""
    head, dotted, _ = name.partition(".")
    reads_as_node = head in ("math", "atomic", "reduce") or (dotted and head == "blocked")
    if reads_as_node or (not dotted and (name in DTYPES or name in CALL_WORDS)):
        raise ValueError(f"the intrinsic `{name}` cannot be printed: the grammar reads that call as another node")
    return _path(tuple(name.split(".")))


def _span(span: Span) -> str:
    if re.search(r"[\s:@(),]", span.file):
        raise ValueError(f"the file `{span.file}` cannot be printed: its name holds a delimiter of the span")
    text = f"@{span.file}:{span.line}:{span.col}"
    if type(span) is CallSpan:
        return f"{text} via ({', '.join(_span(caller) for caller in span.callers)})"
    if type(span) is not Span:
        raise ValueError(f"a span of type {type(span).__name__} has no textual form")
    return text


def _type(t: ValueType | ParamType) -> str:
    match t:
        case TileType(dtype=dtype, shape=shape, layout=kind):
            order = "" if kind is LayoutKind.CYCLIC else f",{kind}"
            return f"tile<{dtype},[{','.join(str(extent) for extent in shape)}]{order}>"
        case SliceType(extent=extent):
            return f"slice<{extent}>"
        case TensorType(dtype=dtype, rank=rank):
            return f"tensor<{dtype},{rank}>"
        case StructType(name=name, fields=fields):
            body = ", ".join(f"{field}: {_type(field_type)}" for field, field_type in fields)
            return f"struct {_check_name(name)} {{{body}}}"
        case _:
            return str(t)


def _constant(dtype: Dtype, value: int | float | bool, span: Span) -> Const:
    """A constant read from text as the element type it is printed with: a float dtype keeps its value as a float."""
    return Const(dtype, float(value) if dtype.is_float else value, span=span)


def _ints(values: tuple[int, ...]) -> str:
    return f"[{', '.join(str(value) for value in values)}]"


def _layout(layout: Layout) -> str:
    return f"layout(shape={_ints(layout.shape)}, lanes={layout.lanes}, registers={layout.registers}, {layout.kind})"


def _const(value: int | float | bool) -> str:
    match value:
        case bool():
            return "true" if value else "false"
        case int():
            return str(value)
        case float():
            return repr(value)
    raise ValueError(f"a constant of type {type(value).__name__} has no textual form")


def _exception(cls: type[BaseException]) -> str:
    if getattr(builtins, cls.__name__, None) is not cls:
        raise ValueError(f"`{cls.__qualname__}` is not a builtin exception, which the grammar can name")
    return cls.__name__


class _Printer:
    """Prints a program one line per statement, indented by block depth; every expression is printed on its line."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.depth = 0

    def emit(self, text: str) -> None:
        self.lines.append("    " * self.depth + text)

    def kernel(self, kernel: Kernel) -> None:
        if kernel.outputs:
            raise ValueError(
                f"`{kernel.outputs[0].name}` is a returned array, which has no textual form: the grammar does not "
                "spell result handles yet"
            )
        params = ", ".join(f"{_check_name(name)}: {_type(t)}" for name, t in kernel.params)
        parts = [f"kernel {_check_name(kernel.name)}({params})"]
        if kernel.tiled:
            parts.append("tiled")
        if kernel.cooperative:
            parts.append("cooperative")
        if kernel.written:
            parts.append("writes {" + ", ".join(sorted(_path(path) for path in kernel.written)) + "}")
        if kernel.space:
            parts.append("space (" + ", ".join(self.axis(axis) for axis in kernel.space) + ")")
        parts.append(f"arch {_check_name(kernel.arch)}")
        parts.append(self.contract(kernel.contract))
        if kernel.errors is not None:
            parts.append(self.failures(kernel, kernel.errors))
        self.emit(" ".join(parts) + " {")
        self.depth += 1
        for var in kernel.locals:
            self.emit(f"var {_check_name(var.name)}: {_type(var.type)} {_span(var.span)}")
        for var in kernel.tiles:
            self.emit(f"tile {_check_name(var.name)}: {_type(var.type)} {_span(var.span)}")
        for ref in kernel.shared:
            self.emit(f"shared {_path(ref.path)}[{ref.extent}]: {_type(ref.type)}")
        self.block(kernel.body)
        self.depth -= 1
        self.emit(f"}} {_span(kernel.span)}")

    def contract(self, contract: NumericContract) -> str:
        flags = (
            "|".join(name.lower() for name, flag in Invariance.__members__.items() if flag in contract.invariance)
            or "none"
        )
        return (
            f"contract(reproducibility={contract.reproducibility}, invariance={flags}, "
            f"contraction={contract.contraction}, order={contract.reduction_order})"
        )

    def failures(self, kernel: Kernel, errors: ProgramErrors) -> str:
        """The failure transport of a kernel that can fail: the record width, then the class table and the raise sites
        as the JSON each table dumps. The text spells the name and tiling once, so the transport shares them."""
        if errors.kernel != kernel.name or errors.tiled != kernel.tiled:
            raise ValueError(
                f"the failure transport of `{kernel.name}` names another kernel or tiling, which the text cannot spell"
            )
        classes, sites = json.dumps(errors.classes.dumps()), json.dumps(errors.sites.dumps())
        return f"errors slots {errors.slots} classes {classes} sites {sites}"

    def axis(self, axis: Axis) -> str:
        extents = ", ".join(self.expr(e) for e in axis.extents)
        strided = " strided" if axis.strided else ""
        return f"axis {_check_name(axis.grid)} tile {axis.tile} extents ({extents}){strided}"

    def block(self, body: tuple[Stmt, ...]) -> None:
        self.depth += 1
        for s in body:
            self.statement(s)
        self.depth -= 1

    def statement(self, s: Stmt) -> None:
        match s:
            case Assign(var=var, value=value) | TileAssign(var=var, value=value):
                self.emit(f"{_check_name(var.name)} = {self.expr(value)} {_span(s.span)}")
            case Store(tensor=ref, index=index, value=value):
                cells = ", ".join(self.expr(i) for i in index)
                self.emit(f"{self.tensor(ref)}[{cells}] = {self.expr(value)} {_span(s.span)}")
            case TileStore(tensor=ref, slices=slices, value=value):
                cells = ", ".join(self.expr(sl) for sl in slices)
                self.emit(f"{self.tensor(ref)}[{cells}] = {self.expr(value)} {_span(s.span)}")
            case Accumulate(acc=acc, lhs=lhs, rhs=rhs):
                self.emit(f"{_check_name(acc.name)} += {self.expr(lhs)} @ {self.expr(rhs)} [acc=f32] {_span(s.span)}")
            case For(var=var, lo=lo, hi=hi, step=step, body=body, pipelined=pipelined, stages=stages):
                if not pipelined and stages:
                    raise ValueError("a loop with stages but no pipelining has no textual form")
                pipe = f" pipelined(stages={stages})" if pipelined else ""
                header = (
                    f"for {_check_name(var.name)}: {_type(var.type)} {_span(var.span)} in range("
                    f"{self.expr(lo)}, {self.expr(hi)}, {step}){pipe} {{"
                )
                self.emit(header)
                self.block(body)
                self.emit(f"}} {_span(s.span)}")
            case While(cond=cond, body=body, items=items):
                marker = "" if items is None else f" items {_check_name(items.name)}"
                self.emit(f"while {self.expr(cond)}{marker} {{")
                self.block(body)
                self.emit(f"}} {_span(s.span)}")
            case If(cond=cond, then=then, orelse=orelse):
                self.emit(f"if {self.expr(cond)} {{")
                self.block(then)
                if orelse:
                    self.emit("} else {")
                    self.block(orelse)
                self.emit(f"}} {_span(s.span)}")
            case Sync():
                self.emit(f"sync {_span(s.span)}")
            case Effect(value=value):
                self.emit(f"effect {self.expr(value)} {_span(s.span)}")
            case CopyIssue(buffer=buffer, source=source, stage=stage, generation=gen, participants=scope):
                head = f"copy_issue {self.tensor(buffer)} from {self.expr(source)}"
                self.emit(f"{head} {self.stage(stage, gen, scope)} {_span(s.span)}")
            case CopyComplete(buffer=buffer, stage=stage, generation=gen, participants=scope):
                self.emit(f"copy_complete {self.tensor(buffer)} {self.stage(stage, gen, scope)} {_span(s.span)}")
            case Consume(buffer=buffer, stage=stage, generation=gen, participants=scope):
                self.emit(f"consume {self.tensor(buffer)} {self.stage(stage, gen, scope)} {_span(s.span)}")
            case Release(buffer=buffer, stage=stage, generation=gen, participants=scope):
                self.emit(f"release {self.tensor(buffer)} {self.stage(stage, gen, scope)} {_span(s.span)}")
            case Breakpoint():
                self.emit(f"breakpoint() {_span(s.span)}")
            case Print(parts=parts):
                items = ", ".join(json.dumps(part) if isinstance(part, str) else self.expr(part) for part in parts)
                self.emit(f"print({items}) {_span(s.span)}")
            case Raise(site=site, values=values, chain=chain, cause=cause, generated=generated, cond=cond):
                written = ", ".join(self.expr(value) for value in values)
                link = {Chain.CONTEXT: "", Chain.NONE: " from none"}.get(chain, f" from handler {cause}")
                flag = " generated" if generated else ""
                when = "" if cond is None else f" when {self.expr(cond)}"
                self.emit(
                    f"raise {json.dumps(json.dumps(site.to_dict()))}{when} ({written}){link}{flag} {_span(s.span)}"
                )
            case Try(body=body, handlers=handlers, orelse=orelse, final=final):
                self.emit("try {")
                self.block(body)
                self.emit("}")
                for handler in handlers:
                    self.handler(handler)
                if orelse:
                    self.emit("else {")
                    self.block(orelse)
                    self.emit("}")
                if final:
                    self.emit("finally {")
                    self.block(final)
                    self.emit("}")
                self.emit(_span(s.span))
            case Reraise(depth=depth, empty=empty):
                target = "none" if depth is None else str(depth)
                clause = "" if empty is None else f" empty {json.dumps(json.dumps(empty.site.to_dict()))}"
                self.emit(f"reraise {target}{clause} {_span(s.span)}")
            case _:
                raise ValueError(f"a {type(s).__name__} statement has no textual form")

    def handler(self, handler: Handler) -> None:
        classes = [_exception(cls) for cls in handler.classes]
        named = classes[0] if len(classes) == 1 else f"({', '.join(classes)})"
        alias = f" as {_check_name(handler.name)}" if handler.name else ""
        self.emit(f"except {named}{alias} {{")
        self.block(handler.body)
        self.emit(f"}} {_span(handler.span)}")

    def stage(self, stage: int, gen: Expr, scope: Scope) -> str:
        return f"at(stage={stage}, gen={self.expr(gen)}, scope={scope})"

    def tensor(self, ref: TensorRef) -> str:
        if ref.space is Space.SHARED:
            return f"shared[{ref.extent}].{_path(ref.path)}"
        return f"global.{_path(ref.path)}"

    def expr(self, e: Expr) -> str:
        return f"{self.core(e)}: {_type(e.type)} {_span(e.span)}"

    def core(self, e: Expr) -> str:
        match e:
            case Const(value=value):
                return _const(value)
            case Var(name=name):
                return _check_name(name)
            case Param(path=path):
                return f"param {_path(path)}"
            case Dim(tensor=ref, axis=axis):
                return f"dim({self.tensor(ref)}, {axis})"
            case Load(tensor=ref, index=index):
                return f"{self.tensor(ref)}[{', '.join(self.expr(i) for i in index)}]"
            case Intrinsic(name=name, args=args):
                return f"{_intrinsic(name)}({', '.join(self.expr(a) for a in args)})"
            case Atomic(op=op, tensor=ref, index=index, value=value, compare=compare, scope=scope):
                cells = ", ".join(self.expr(i) for i in index)
                operands = [f"{self.tensor(ref)}[{cells}]", self.expr(value)]
                if compare is not None:
                    operands.append(self.expr(compare))
                return f"atomic.{op}({', '.join(operands)})[scope={scope}]"
            case Unary(op=Op.NEG, operand=operand):
                return f"neg {self.expr(operand)}"
            case Unary(op=op, operand=operand):
                return f"{op}{self.expr(operand)}"
            case Math(fn=fn, args=args):
                return f"math.{fn}({', '.join(self.expr(a) for a in args)})"
            case Binary(op=op, lhs=lhs, rhs=rhs) if op.value in CALLS:
                return f"{op.value}({self.expr(lhs)}, {self.expr(rhs)})"
            case Binary(op=op, lhs=lhs, rhs=rhs):
                return f"({self.expr(lhs)} {op} {self.expr(rhs)})"
            case Truncate(operand=operand):
                return f"wrapping_cast({e.dtype}, {self.expr(operand)})"
            case Bitcast(operand=operand):
                return f"bitcast({e.dtype}, {self.expr(operand)})"
            case Cast(operand=operand):
                return f"{e.dtype}({self.expr(operand)})"
            case Select(cond=cond, then=then, orelse=orelse):
                return f"select({self.expr(cond)}, {self.expr(then)}, {self.expr(orelse)})"
            case Transpose(operand=operand):
                return f"transpose({self.expr(operand)})"
            case Local(name=name, value=value, body=body):
                return f"local({_check_name(name)}, {self.expr(value)}, {self.expr(body)})"
            case Arange(axis=axis, start=start):
                return f"arange(axis={axis}, start={self.expr(start)})"
            case SliceExpr(start=start, squeeze=squeeze, stop=stop):
                bound = "" if stop is None else f", stop={self.expr(stop)}"
                return f"slice(start={self.expr(start)}{bound}{', squeeze' if squeeze else ''})"
            case RingRead(buffer=buffer, stage=stage, generation=gen, tensor=ref, slices=slices):
                ring = f"ring_read {self.tensor(buffer)} at(stage={stage}, gen={self.expr(gen)})"
                return f"{ring} {self.tensor(ref)}[{', '.join(self.expr(sl) for sl in slices)}]"
            case TileLoad(tensor=ref, slices=slices):
                return f"{self.tensor(ref)}[{', '.join(self.expr(sl) for sl in slices)}]"
            case Fill(value=Const(value=value), space=space) if value == 0 and math.copysign(1, value) > 0:
                return "zeros()" if space is Space.REGISTERS else f"zeros({space.value})"
            case Fill(value=Const(value=value), space=space):
                return f"full({_const(value)}{'' if space is Space.REGISTERS else f', {space.value}'})"
            case Reduce(op=op, operand=operand, axis=axis, keepdims=keepdims, acc=acc, dtype=dtype, serves=serves):
                keep = "true" if keepdims else "false"
                named = "" if serves is None else f",serves={serves}"
                return (
                    f"reduce.{op}[acc={acc},dtype={dtype}{named}]({self.expr(operand)}, axis={axis}, keepdims={keep})"
                )
            case Blocked(template=template, operand=operand, block=block, step=step, dilation=dilation):
                sizes = f"block={_ints(block)}, step={_ints(step)}, dilation={_ints(dilation)}"
                return f"blocked.{_check_name(template)}[{sizes}]({self.expr(operand)})"
            case Pad(operand=operand, before=before, after=after, fill=fill):
                return f"pad[before={before}, after={after}, fill={_const(fill)}]({self.expr(operand)})"
            case Reshape(operand=operand):
                return f"reshape({self.expr(operand)})"
            case Unfold(operand=operand, size=size, step=step):
                return f"unfold[size={size}, step={step}]({self.expr(operand)})"
            case Repeat(operand=operand, factors=factors):
                return f"repeat[factors={_ints(factors)}]({self.expr(operand)})"
            case Conv(operand=operand, weight=weight, block=block):
                return f"conv[block={_ints(block)}]({self.expr(operand)}, {self.expr(weight)})"
            case FragmentRead(tile=tile, register=register, layout=layout):
                return f"fragment({self.expr(tile)}, register={register}, {_layout(layout)})"
            case FromFragment(values=values, layout=layout):
                return f"from_fragment({', '.join([_layout(layout), *(self.expr(v) for v in values)])})"
            case Relayout(operand=operand, source=source, layout=layout):
                return f"relayout({self.expr(operand)}, from={_layout(source)}, to={_layout(layout)})"
        raise ValueError(f"a {type(e).__name__} expression has no textual form")


def _error(at: Token | Tree, message: str) -> IRParseError:
    """A refusal at a token, or at the first token of a rule, as `line:column: message`."""
    line, column = (at.line, at.column) if isinstance(at, Token) else (at.meta.line, at.meta.column)
    return IRParseError(f"{line}:{column}: {message}")


def _refusal(error: UnexpectedInput, text: str) -> IRParseError:
    """The line and column where the grammar stopped, with what it met there."""
    match error:
        case UnexpectedEOF():
            line, column = text.count("\n") + 1, len(text) - text.rfind("\n")
            return IRParseError(f"{line}:{column}: unexpected end of text")
        case UnexpectedToken(token=token):
            return IRParseError(f"{token.line}:{token.column}: unexpected `{token.value}`")
        case UnexpectedCharacters(char=char):
            return IRParseError(f"{error.line}:{error.column}: unexpected character {char!r}")
    return IRParseError(f"{error.line}:{error.column}: {str(error).splitlines()[0]}")


def _member[E: StrEnum](cls: type[E], word: Token) -> E:
    """The member of `cls` that the word spells, refused at its position when none has that spelling."""
    try:
        return cls(word.value)
    except ValueError:
        raise _error(word, f"`{word.value}` is not a member of {cls.__name__}") from None


def _flag(word: Token) -> Invariance:
    """The invariance flag that the word spells, lower case as the printer writes it."""
    try:
        return Invariance[word.value.upper()]
    except KeyError:
        raise _error(word, f"`{word.value}` is not a member of Invariance") from None


def _token(branch: Tree | Token) -> Token:
    """The token that a rule holds at this position, which the grammar guarantees."""
    assert isinstance(branch, Token)
    return branch


def _int(branch: Tree | Token) -> int:
    return int(_token(branch))


def _string(branch: Tree | Token) -> str:
    return json.loads(_token(branch).value)


def _tile_index(indices: Tree) -> bool:
    """Whether an index list opens with `slice(...)`, which makes the reference a tile load or a tile store."""
    return bool(indices.children) and indices.children[0].children[0].data == "slice"


class _Reader(Interpreter):
    """Reads a parse tree top-down, in the order the text declares names, so that each use meets the tables the text
    before it filled: parameter types, block-shared arrays and variables. A rule is read by the method of its name."""

    def __init__(self) -> None:
        self.params: dict[str, ParamType] = {}
        self.shared: dict[tuple[str, ...], TensorRef] = {}
        self.vars: dict[str, Var] = {}

    def program(self, tree: Tree) -> tuple[Kernel, ...]:
        version, *kernels = tree.children
        if _int(version) != IR_GRAMMAR_VERSION:
            raise _error(version, f"the text is grammar {version} and this IR reads grammar {IR_GRAMMAR_VERSION}")
        return tuple(self.visit(kernel) for kernel in kernels)

    def kernel(self, tree: Tree) -> Kernel:
        self.params, self.shared, self.vars = {}, {}, {}
        name, parameters, tiled, cooperative, writes, space, arch, contract, errors, body, span = tree.children
        kernel_name = self.visit(name).value
        params = self.visit(parameters)
        written = self.visit(writes) if writes is not None else frozenset()
        axes = self.visit(space) if space is not None else ()
        arch_name, numeric = self.visit(arch), self.visit(contract)
        failures = self._failures(errors, kernel_name, tiled is not None) if errors is not None else None
        locals_, tiles, shared, statements = self.visit(body)
        return Kernel(
            kernel_name,
            params,
            locals_,
            tiles,
            shared,
            statements,
            written,
            tiled is not None,
            self.visit(span),
            space=axes,
            cooperative=cooperative is not None,
            contract=numeric,
            errors=failures,
            arch=arch_name,
        )

    def _failures(self, tree: Tree, kernel_name: str, tiled: bool) -> ProgramErrors:
        """The failure transport the printer wrote after a kernel's contract, read back as the tables it dumped."""
        slots, classes, sites = tree.children
        return ProgramErrors(
            kernel=kernel_name,
            classes=ErrorClassTable.loads(_string(classes)),
            sites=ErrorSiteTable.loads(_string(sites), RaiseSite.from_dict),
            slots=_int(slots),
            tiled=tiled,
        )

    def parameters(self, tree: Tree) -> tuple[tuple[str, ParamType], ...]:
        return tuple(self.visit(parameter) for parameter in tree.children)

    def parameter(self, tree: Tree) -> tuple[str, ParamType]:
        name, param_type = tree.children
        word, found = self.visit(name).value, self.visit(param_type)
        self.params[word] = found
        return word, found

    def writes(self, tree: Tree) -> frozenset[tuple[str, ...]]:
        return frozenset(self.visit(path) for path in tree.children)

    def space(self, tree: Tree) -> tuple[Axis, ...]:
        return tuple(self.visit(axis) for axis in tree.children)

    def axis(self, tree: Tree) -> Axis:
        grid, tile, extents, strided = tree.children
        return Axis(
            grid=self.visit(grid).value,
            tile=_int(tile),
            extents=tuple(self.visit(extents)),
            strided=strided is not None,
        )

    def arch(self, tree: Tree) -> str:
        return self.visit(tree.children[0]).value

    def contract(self, tree: Tree) -> NumericContract:
        reproducibility, invariance, contraction, order = tree.children
        return NumericContract(
            reproducibility=_member(Reproducibility, self.visit(reproducibility)),
            invariance=self.visit(invariance),
            contraction=_member(Contraction, self.visit(contraction)),
            reduction_order=_member(ReductionOrder, self.visit(order)),
        )

    def flags(self, tree: Tree) -> Invariance:
        words = [self.visit(word) for word in tree.children]
        if [word.value for word in words] == ["none"]:
            return Invariance(0)
        found = Invariance(0)
        for word in words:
            found |= _flag(word)
        return found

    def kernel_body(
        self, tree: Tree
    ) -> tuple[tuple[Var, ...], tuple[Var, ...], tuple[TensorRef, ...], tuple[Stmt, ...]]:
        locals_: list[Var] = []
        tiles: list[Var] = []
        shared: list[TensorRef] = []
        body: list[Stmt] = []
        for item in tree.children:
            if item.data in ("local_decl", "tile_decl", "shared_decl") and body:
                raise _error(item, "a declaration comes before the statements of its kernel")
            match item.data:
                case "local_decl":
                    locals_.append(self.visit(item))
                case "tile_decl":
                    tiles.append(self.visit(item))
                case "shared_decl":
                    shared.append(self.visit(item))
                case _:
                    body.append(self.visit(item))
        return tuple(locals_), tuple(tiles), tuple(shared), tuple(body)

    def _declare(self, tree: Tree) -> Var:
        name, value_type, span = tree.children
        word = self.visit(name).value
        var = Var(self.visit(value_type), name=word, span=self.visit(span))
        self.vars[word] = var
        return var

    local_decl = tile_decl = _declare

    def shared_decl(self, tree: Tree) -> TensorRef:
        path, extent, param_type = tree.children
        names = self.visit(path)
        found = self.visit(param_type)
        if not isinstance(found, TensorType):
            raise _error(param_type, "a block-shared array is typed by a tensor type")
        ref = TensorRef(names, found, _int(extent))
        self.shared[names] = ref
        return ref

    def block(self, tree: Tree) -> tuple[Stmt, ...]:
        return tuple(self.visit(statement) for statement in tree.children)

    def _variable(self, word: Token) -> Var:
        try:
            return self.vars[word.value]
        except KeyError:
            raise _error(word, f"`{word.value}` is not a declared variable") from None

    def assign(self, tree: Tree) -> Stmt:
        name, value, span = tree.children
        var = self._variable(self.visit(name))
        expression, stmt_span = self.visit(value), self.visit(span)
        if isinstance(var.type, TileType):
            return TileAssign(var=var, value=expression, span=stmt_span)
        return Assign(var=var, value=expression, span=stmt_span)

    def accumulate(self, tree: Tree) -> Stmt:
        name, lhs, rhs, acc, span = tree.children
        var = self._variable(self.visit(name))
        left, right = self.visit(lhs), self.visit(rhs)
        if self.visit(acc) != F32:
            raise _error(acc, "only the float32 accumulation of `Accumulate` is admitted")
        return Accumulate(acc=var, lhs=left, rhs=right, span=self.visit(span))

    def store(self, tree: Tree) -> Stmt:
        ref, indices, value, span = tree.children
        tensor = self.visit(ref)
        if _tile_index(indices):
            slices = self._slices(indices)
            return TileStore(tensor=tensor, slices=slices, value=self.visit(value), span=self.visit(span))
        index = tuple(self.visit(indices))
        return Store(tensor=tensor, index=index, value=self.visit(value), span=self.visit(span))

    def copy_issue(self, tree: Tree) -> Stmt:
        buffer, source, staging, span = tree.children
        ref = self.visit(buffer)
        load = self.visit(source)
        if not isinstance(load, TileLoad):
            raise _error(source, "expected a tile load after `from`")
        index, generation, scope = self.visit(staging)
        return CopyIssue(
            buffer=ref,
            source=load,
            stage=index,
            generation=generation,
            participants=scope,
            span=self.visit(span),
        )

    def copy_complete(self, tree: Tree) -> Stmt:
        buffer, staging, span = tree.children
        ref = self.visit(buffer)
        index, generation, scope = self.visit(staging)
        return CopyComplete(buffer=ref, stage=index, generation=generation, participants=scope, span=self.visit(span))

    def consume(self, tree: Tree) -> Stmt:
        buffer, staging, span = tree.children
        ref = self.visit(buffer)
        index, generation, scope = self.visit(staging)
        return Consume(buffer=ref, stage=index, generation=generation, participants=scope, span=self.visit(span))

    def release(self, tree: Tree) -> Stmt:
        buffer, staging, span = tree.children
        ref = self.visit(buffer)
        index, generation, scope = self.visit(staging)
        return Release(buffer=ref, stage=index, generation=generation, participants=scope, span=self.visit(span))

    def stage(self, tree: Tree) -> tuple[int, Expr, Scope]:
        index, gen, scope = tree.children
        generation = self.visit(gen)
        word = self.visit(scope)
        if word.value not in SCOPES:
            raise _error(word, f"`{word.value}` is not a participant scope")
        return _int(index), generation, SCOPES[word.value]

    def for_loop(self, tree: Tree) -> Stmt:
        name, dtype, var_span, lo, hi, step, pipe, body, span = tree.children
        word = self.visit(name).value
        var = Var(self.visit(dtype), name=word, span=self.visit(var_span))
        self.vars[word] = var
        low, high = self.visit(lo), self.visit(hi)
        stages = self.visit(pipe) if pipe is not None else None
        return For(
            var=var,
            lo=low,
            hi=high,
            step=_int(step),
            body=self.visit(body),
            pipelined=stages is not None,
            stages=stages or 0,
            span=self.visit(span),
        )

    def pipelined(self, tree: Tree) -> int:
        return _int(tree.children[0])

    def while_loop(self, tree: Tree) -> Stmt:
        cond, items, body, span = tree.children
        condition = self.visit(cond)
        index = self.visit(items) if items is not None else None
        return While(cond=condition, body=self.visit(body), items=index, span=self.visit(span))

    def items(self, tree: Tree) -> Var:
        return self._variable(self.visit(tree.children[0]))

    def if_stmt(self, tree: Tree) -> Stmt:
        cond, then, orelse, span = tree.children
        condition, then_body = self.visit(cond), self.visit(then)
        else_body = self.visit(orelse) if orelse is not None else ()
        return If(cond=condition, then=then_body, orelse=else_body, span=self.visit(span))

    def else_block(self, tree: Tree) -> tuple[Stmt, ...]:
        return self.visit(tree.children[0])

    def sync(self, tree: Tree) -> Stmt:
        return Sync(span=self.visit(tree.children[0]))

    def effect(self, tree: Tree) -> Stmt:
        value, span = tree.children
        return Effect(value=self.visit(value), span=self.visit(span))

    def breakpoint(self, tree: Tree) -> Stmt:
        return Breakpoint(span=self.visit(tree.children[0]))

    def print_stmt(self, tree: Tree) -> Stmt:
        printed, span = tree.children
        parts = tuple(self.visit(printed))
        return Print(parts=parts, span=self.visit(span))

    def printables(self, tree: Tree) -> list[str | Expr]:
        return [self.visit(part) for part in tree.children]

    def printable(self, tree: Tree) -> str | Expr:
        (part,) = tree.children
        return _string(part) if isinstance(part, Token) else self.visit(part)

    def raise_stmt(self, tree: Tree) -> Stmt:
        text, when, values, chain, generated, span = tree.children
        site = RaiseSite.from_dict(json.loads(_string(text)))
        cond = self.visit(when) if when is not None else None
        raised = tuple(self.visit(values))
        link, cause = self.visit(chain) if chain is not None else (Chain.CONTEXT, None)
        return Raise(
            site=site,
            values=raised,
            chain=link,
            cause=cause,
            generated=generated is not None,
            cond=cond,
            span=self.visit(span),
        )

    def when(self, tree: Tree) -> Expr:
        return self.visit(tree.children[0])

    def chain_none(self, tree: Tree) -> tuple[Chain, int | None]:
        return Chain.NONE, None

    def chain_handler(self, tree: Tree) -> tuple[Chain, int | None]:
        return Chain.CAUSE, _int(tree.children[0])

    def try_stmt(self, tree: Tree) -> Stmt:
        body, handlers, orelse, final, span = tree.children
        body_stmts = self.visit(body)
        handler_list = self.visit(handlers)
        else_body = self.visit(orelse) if orelse is not None else ()
        final_body = self.visit(final) if final is not None else ()
        return Try(body=body_stmts, handlers=handler_list, orelse=else_body, final=final_body, span=self.visit(span))

    def handlers(self, tree: Tree) -> tuple[Handler, ...]:
        return tuple(self.visit(handler) for handler in tree.children)

    def handler(self, tree: Tree) -> Handler:
        classes, alias, body, span = tree.children
        found = self.visit(classes)
        name = self.visit(alias) if alias is not None else None
        return Handler(classes=found, name=name, body=self.visit(body), span=self.visit(span))

    def classes(self, tree: Tree) -> tuple[type[BaseException], ...]:
        found: list[type[BaseException]] = []
        for path in tree.children:
            dotted = ".".join(self.visit(path))
            cls = getattr(builtins, dotted, None)
            if not (isinstance(cls, type) and issubclass(cls, BaseException)):
                raise _error(path, f"`{dotted}` is not a builtin exception class")
            found.append(cls)
        return tuple(found)

    def alias(self, tree: Tree) -> str:
        return self.visit(tree.children[0]).value

    def finally_block(self, tree: Tree) -> tuple[Stmt, ...]:
        return self.visit(tree.children[0])

    def reraise(self, tree: Tree) -> Stmt:
        depth, empty, span = tree.children
        target = self.visit(depth)
        site = self.visit(empty) if empty is not None else None
        stmt_span = self.visit(span)
        raised = None if site is None else Raise(site=site, values=(), span=stmt_span)
        return Reraise(depth=target, empty=raised, span=stmt_span)

    def depth(self, tree: Tree) -> int | None:
        return _int(tree.children[0]) if tree.children else None

    def empty(self, tree: Tree) -> RaiseSite:
        return RaiseSite.from_dict(json.loads(_string(tree.children[0])))

    def expr(self, tree: Tree) -> Expr:
        core, value_type, span = tree.children
        build = self.visit(core)
        return build(self.visit(value_type), self.visit(span))

    def binary(self, tree: Tree) -> _Build:
        lhs, op, rhs = tree.children
        left, operator, right = self.visit(lhs), self.visit(op), self.visit(rhs)
        return lambda t, s: Binary(t, op=operator, lhs=left, rhs=right, span=s)

    def binop(self, tree: Tree) -> Op:
        return Op(_token(tree.children[0]).value)

    def unary(self, tree: Tree) -> _Build:
        op, operand = tree.children
        operator, inner = self.visit(op), self.visit(operand)
        return lambda t, s: Unary(t, op=operator, operand=inner, span=s)

    def unary_op(self, tree: Tree) -> Op:
        return Op(_token(tree.children[0]).value)

    def const(self, tree: Tree) -> _Build:
        value = self.visit(tree.children[0])
        return lambda t, s: Const(t, value=value, span=s)

    def boolean(self, tree: Tree) -> bool:
        return _token(tree.children[0]).value == "true"

    def signed(self, tree: Tree) -> int | float:
        *sign, magnitude = tree.children
        value = self.visit(magnitude)
        return -value if sign else value

    def number(self, tree: Tree) -> int | float:
        token = _token(tree.children[0])
        return _int(token) if token.type == "INT" else float(token)

    def var(self, tree: Tree) -> _Build:
        word = self.visit(tree.children[0]).value
        return lambda t, s: Var(t, name=word, span=s)

    def zeros(self, tree: Tree) -> _Build:
        (space,) = tree.children
        target = Space.REGISTERS if space is None else _member(Space, self.visit(space))
        return lambda t, s: Fill(t, value=zero_const(element_dtype(t), s), space=target, span=s)

    def full(self, tree: Tree) -> _Build:
        value_tree, space = tree.children
        value = self.visit(value_tree)
        target = Space.REGISTERS if space is None else _member(Space, self.visit(space))
        return lambda t, s: Fill(t, value=_constant(element_dtype(t), value, s), space=target, span=s)

    def local(self, tree: Tree) -> _Build:
        name, bound, body = tree.children
        word = self.visit(name).value
        value, inner = self.visit(bound), self.visit(body)
        return lambda t, s: Local(t, name=word, value=value, body=inner, span=s)

    def wrapping_cast(self, tree: Tree) -> _Build:
        dtype, operand = tree.children
        target, inner = self.visit(dtype), self.visit(operand)
        return lambda t, s: Truncate(target, operand=inner, span=s)

    def bitcast(self, tree: Tree) -> _Build:
        dtype, operand = tree.children
        target, inner = self.visit(dtype), self.visit(operand)
        return lambda t, s: Bitcast(target, operand=inner, span=s)

    def neg(self, tree: Tree) -> _Build:
        operand = self.visit(tree.children[0])
        return lambda t, s: Unary(t, op=Op.NEG, operand=operand, span=s)

    def param(self, tree: Tree) -> _Build:
        path = self.visit(tree.children[0])
        return lambda t, s: Param(t, path=path, span=s)

    def reference(self, tree: Tree) -> _Build:
        ref, indices = tree.children
        tensor = self.visit(ref)
        if _tile_index(indices):
            slices = self._slices(indices)
            return lambda t, s: TileLoad(t, tensor=tensor, slices=slices, span=s)
        index = tuple(self.visit(indices))
        return lambda t, s: Load(t, tensor=tensor, index=index, span=s)

    def _slices(self, indices: Tree) -> tuple[SliceExpr, ...]:
        """The items of an index list read as slices, each refused at its position when it is not a `slice(...)`."""
        found: list[SliceExpr] = []
        for item in indices.children:
            built = self.visit(item)
            if not isinstance(built, SliceExpr):
                raise _error(item, "expected a slice of a tile reference")
            found.append(built)
        return tuple(found)

    def ring_read(self, tree: Tree) -> _Build:
        buffer, stage_no, gen, ref, slices = tree.children
        buffer_ref = self.visit(buffer)
        index = _int(stage_no)
        generation = self.visit(gen)
        tensor = self.visit(ref)
        items = self._slices(slices)
        return lambda t, s: RingRead(
            t, tensor=tensor, slices=items, buffer=buffer_ref, stage=index, generation=generation, span=s
        )

    def reduction(self, tree: Tree) -> _Build:
        op, acc_tree, dtype_tree, serving, operand, axis, keep = tree.children
        word = self.visit(op)
        if word.value not in REDUCTIONS:
            raise _error(word, f"`{word.value}` is not a reduction")
        acc, dtype = self.visit(acc_tree), self.visit(dtype_tree)
        serves = self.visit(serving) if serving is not None else None
        inner, axis_no, keepdims = self.visit(operand), _int(axis), self.visit(keep)
        operator = REDUCTIONS[word.value]

        def build(t: ValueType, s: Span) -> Expr:
            if element_dtype(t) != dtype:
                raise _error(tree, f"`{word.value}` names dtype {dtype}, its type is {element_dtype(t)}")
            if serves is not None and operator is not Reduction.COUNT:
                raise _error(tree, f"`serves` belongs to `count`, not `{word.value}`")
            return Reduce(
                t, op=operator, operand=inner, axis=axis_no, keepdims=keepdims, acc=acc, serves=serves, span=s
            )

        return build

    def serving(self, tree: Tree) -> Serves:
        return _member(Serves, self.visit(tree.children[0]))

    def atomic(self, tree: Tree) -> _Build:
        op, ref, indices, value, compare, scope = tree.children
        operator = _member(AtomicOp, self.visit(op))
        tensor = self.visit(ref)
        cells = tuple(self.visit(indices))
        operand = self.visit(value)
        extra = self.visit(compare) if compare is not None else None
        memory = _member(MemoryScope, self.visit(scope))
        return lambda t, s: Atomic(
            t, op=operator, tensor=tensor, index=cells, value=operand, compare=extra, scope=memory, span=s
        )

    def compare(self, tree: Tree) -> Expr:
        return self.visit(tree.children[0])

    def blocked(self, tree: Tree) -> _Build:
        template, block, step, dilation, operand = tree.children
        word = self.visit(template)
        if word.value not in BLOCK_TEMPLATES:
            raise _error(word, f"`{word.value}` is not a block template")
        sizes, steps, dilations = self.visit(block), self.visit(step), self.visit(dilation)
        inner = self.visit(operand)
        return lambda t, s: Blocked(
            t, template=word.value, operand=inner, block=sizes, step=steps, dilation=dilations, span=s
        )

    def pad(self, tree: Tree) -> _Build:
        before, after, fill, operand = tree.children
        low, high, value, inner = _int(before), _int(after), self.visit(fill), self.visit(operand)
        return lambda t, s: Pad(t, operand=inner, before=low, after=high, fill=value, span=s)

    def unfold(self, tree: Tree) -> _Build:
        size, step, operand = tree.children
        window, stride, inner = _int(size), _int(step), self.visit(operand)
        return lambda t, s: Unfold(t, operand=inner, size=window, step=stride, span=s)

    def repeat(self, tree: Tree) -> _Build:
        factors, operand = tree.children
        counts, inner = self.visit(factors), self.visit(operand)
        return lambda t, s: Repeat(t, operand=inner, factors=counts, span=s)

    def conv(self, tree: Tree) -> _Build:
        block, operand, weight = tree.children
        sizes, inner, kernel = self.visit(block), self.visit(operand), self.visit(weight)
        return lambda t, s: Conv(t, operand=inner, weight=kernel, block=sizes, span=s)

    def reshape(self, tree: Tree) -> _Build:
        operand = self.visit(tree.children[0])
        return lambda t, s: Reshape(t, operand=operand, span=s)

    def fragment(self, tree: Tree) -> _Build:
        tile, register, layout = tree.children
        source, index, shape = self.visit(tile), _int(register), self.visit(layout)
        return lambda t, s: FragmentRead(t, tile=source, register=index, layout=shape, span=s)

    def from_fragment(self, tree: Tree) -> _Build:
        layout, *values = tree.children
        shape = self.visit(layout)
        built = [self.visit(value) for value in values]
        return lambda t, s: FromFragment(t, values=tuple(built), layout=shape, span=s)

    def relayout(self, tree: Tree) -> _Build:
        operand, source, target = tree.children
        inner, before, after = self.visit(operand), self.visit(source), self.visit(target)
        return lambda t, s: Relayout(t, operand=inner, source=before, layout=after, span=s)

    def dim(self, tree: Tree) -> _Build:
        ref, axis = tree.children
        tensor, index = self.visit(ref), _int(axis)
        return lambda t, s: Dim(t, tensor=tensor, axis=index, span=s)

    def select(self, tree: Tree) -> _Build:
        cond, then, orelse = tree.children
        test, yes, no = self.visit(cond), self.visit(then), self.visit(orelse)
        return lambda t, s: Select(t, cond=test, then=yes, orelse=no, span=s)

    def transpose(self, tree: Tree) -> _Build:
        operand = self.visit(tree.children[0])
        return lambda t, s: Transpose(t, operand=operand, span=s)

    def arange(self, tree: Tree) -> _Build:
        axis, start = tree.children
        index, origin = _int(axis), self.visit(start)
        return lambda t, s: Arange(t, axis=index, start=origin, span=s)

    def slice(self, tree: Tree) -> _Build:
        start, stop, squeeze = tree.children
        origin = self.visit(start)
        bound = self.visit(stop) if stop is not None else None
        drop = squeeze is not None
        return lambda t, s: SliceExpr(t, start=origin, stop=bound, squeeze=drop, span=s)

    def stop(self, tree: Tree) -> Expr:
        return self.visit(tree.children[0])

    def call(self, tree: Tree) -> _Build:
        path, args = tree.children
        name = self.visit(path)
        values = self.visit(args)
        if name[0] == "math":
            if len(name) != 2 or name[1] not in FNS:
                raise _error(path, f"`{'.'.join(name)}` is not a math function")
            fn = FNS[name[1]]
            return lambda t, s: Math(t, fn=fn, args=tuple(values), span=s)
        if len(name) == 1 and name[0] in DTYPES:
            if len(values) != 1:
                raise _error(path, f"`{name[0]}` converts one value, not {len(values)}")
            operand = values[0]
            return lambda t, s: Cast(t, operand=operand, span=s)
        if len(name) == 1 and name[0] in CALLS:
            if len(values) != 2:
                raise _error(path, f"`{name[0]}` takes two values, not {len(values)}")
            operator, left, right = CALLS[name[0]], values[0], values[1]
            return lambda t, s: Binary(t, op=operator, lhs=left, rhs=right, span=s)
        intrinsic = ".".join(name)
        return lambda t, s: Intrinsic(t, name=intrinsic, args=tuple(values), span=s)

    def exprs(self, tree: Tree) -> list[Expr]:
        return [self.visit(item) for item in tree.children]

    def layout(self, tree: Tree) -> Layout:
        shape, lanes, registers, kind = tree.children
        return Layout(
            shape=self.visit(shape),
            lanes=_int(lanes),
            registers=_int(registers),
            kind=self.visit(kind),
        )

    def layout_kind(self, tree: Tree) -> LayoutKind:
        return LayoutKind(_token(tree.children[0]).value)

    def integers(self, tree: Tree) -> tuple[int, ...]:
        return tuple(_int(token) for token in tree.children)

    def tile_type(self, tree: Tree) -> TileType:
        dtype, shape, kind = tree.children
        element = self.visit(dtype)
        extents = self.visit(shape)
        layout = self.visit(kind) if kind is not None else LayoutKind.CYCLIC
        return TileType(element, extents, layout)

    def slice_type(self, tree: Tree) -> SliceType:
        return SliceType(_int(tree.children[0]))

    def tensor_type(self, tree: Tree) -> TensorType:
        dtype, rank = tree.children
        return TensorType(self.visit(dtype), _int(rank))

    def struct_type(self, tree: Tree) -> StructType:
        name, *fields = tree.children
        return StructType(self.visit(name).value, tuple(self.visit(field) for field in fields))

    def field(self, tree: Tree) -> tuple[str, Dtype | TensorType]:
        name, param_type = tree.children
        word, found = self.visit(name).value, self.visit(param_type)
        if not isinstance(found, Dtype | TensorType):
            raise _error(param_type, "a struct field is a dtype or a tensor")
        return word, found

    def dtype(self, tree: Tree) -> Dtype:
        word = self.visit(tree.children[0])
        try:
            return DTYPES[word.value]
        except KeyError:
            raise _error(word, f"`{word.value}` is not a dtype") from None

    def tensor_ref(self, tree: Tree) -> TensorRef:
        space, extent, *parts = tree.children
        word = self.visit(space)
        if word.value not in SPACES:
            raise _error(word, f"`{word.value}` is not a memory space")
        size = _int(extent) if extent is not None else 0
        path = tuple(self.visit(part).value for part in parts)
        if SPACES[word.value] is Space.SHARED:
            declared = self.shared.get(path)
            if declared is None or declared.extent != size:
                raise _error(word, f"`{'.'.join(path)}` is not a declared block-shared array of {size} elements")
            return declared
        if SPACES[word.value] is not Space.GLOBAL or size:
            raise _error(word, f"`{word.value}` is not a memory space this version of the IR admits for a reference")
        found: ParamType | None = self.params.get(path[0])
        for field in path[1:]:
            found = dict(found.fields).get(field) if isinstance(found, StructType) else None
        if not isinstance(found, TensorType):
            raise _error(word, f"`{'.'.join(path)}` is not a launch tensor parameter")
        return TensorRef(path, found)

    def path(self, tree: Tree) -> tuple[str, ...]:
        return tuple(self.visit(part).value for part in tree.children)

    def name(self, tree: Tree) -> Token:
        return _token(tree.children[0])

    def span(self, tree: Tree) -> Span:
        text, via = tree.children
        file, line, col = _token(text).value[1:].rsplit(":", 2)
        if via is None:
            return Span(file, int(line), int(col))
        return CallSpan(file, int(line), int(col), self.visit(via))

    def via(self, tree: Tree) -> tuple[Span, ...]:
        return tuple(self.visit(span) for span in tree.children)
