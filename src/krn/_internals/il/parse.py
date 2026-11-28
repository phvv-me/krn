"""The reader of the IL text, as docs/ir-grammar.md states it: `parse_kernel` reads what `text.format_kernel` printed,
so `canonicalize(parse_kernel(format_kernel(k))) == canonicalize(k)` for a kernel whose hints are names. Lark is a
development dependency, so only round-trip tools and tests import this module; `explain()` needs the printer alone.

The grammar is `parse.lark` beside this module. The reader refuses what it does not recognise and names the line and
column where it stopped.
"""

import json
import re
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import MISSING, fields, replace
from dataclasses import Field as DataclassField
from difflib import get_close_matches
from enum import Enum
from functools import cache
from pathlib import Path
from types import GenericAlias, NoneType, UnionType
from typing import Never, TypeAliasType, cast, get_args, get_origin

from lark import Lark, Token, Tree
from lark.exceptions import UnexpectedCharacters, UnexpectedEOF, UnexpectedInput, UnexpectedToken
from lark.visitors import Interpreter

from ...compiler import dtypes
from ...compiler.contract import Contraction, Invariance, NumericContract, ReductionOrder, Reproducibility
from ...compiler.dtypes import (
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
from ...errors import Span
from . import ops
from .ops import ARITH_BY_NAME, UNARY, Axis, FieldKind, FieldSpec, IndexKind, Op
from .regions import Decision, Dispatches, Function, Inline, Kernel, Launch, Region, Workspace
from .text import LAUNCH_AXES, SPECIAL_OPS, Attribute, flat_operands
from .types import (
    FactType,
    FragRole,
    FragType,
    Level,
    PtrType,
    Space,
    Stage,
    TileLayout,
    TileType,
    Type,
    VecType,
    VendorType,
    ViewType,
)
from .values import Ids, Provenance, ProvenanceKind, Value

_SUFFIX = re.compile(r"\.\d+$")
_NOTE = re.compile(r'\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(true|false|-?\d+|"(?:[^"\\]|\\.)*")\s*(?:,|$)')
_SPAN = re.compile(r'@(?:"((?:[^"\\]|\\.)*)"|([^\s:@(),"]+)):(\d+):(\d+)')


class ILParseError(ValueError):
    """Text that is not of this grammar, with the line and column where reading stopped."""


@cache
def _grammar() -> Lark:
    """The grammar in text.lark beside this module, compiled once."""
    text = Path(__file__).with_suffix(".lark").read_text()
    return Lark(text, parser="lalr", start="start", propagate_positions=True, maybe_placeholders=True)


@cache
def _dtypes() -> dict[str, Dtype]:
    """Every dtype the IL can carry, by its printed name."""
    named = [value for value in vars(dtypes).values() if isinstance(value, Dtype)]
    candidates = [
        PY_INT,
        PY_FLOAT,
        *named,
        *(uint(bits) for bits in (1, 8, 16, 32, 64)),
        *(sint(bits) for bits in (8, 16, 32, 64)),
        *(canonical(Dtype(Kind.FLOAT, bits, man)) for bits, man in FLOAT_NAMES),
        *(canonical(Dtype(Kind.FLOAT, bits, man, fnuz=True)) for bits, man in FNUZ_NAMES),
        *PACKED_DTYPES.values(),
    ]
    return {str(dtype): dtype for dtype in candidates}


def parse_kernel(text: str) -> Kernel | Dispatches:
    """The kernel that `text` spells, equal to the one `format_kernel` printed apart from source spans."""
    try:
        tree = _grammar().parse(text)
    except UnexpectedInput as error:
        raise _refusal(error, text) from error
    return _Reader().visit(tree)


type FieldValue = Attribute | Value | tuple[Value | None, ...]  # what one field of an operation holds
type Raw = int | float | _Quoted | list[Raw] | Tree | Token  # an attribute as the text wrote it
type Annotation = type | str | UnionType | GenericAlias | TypeAliasType  # the annotation of a dataclass field


def _error(at: Token | Tree, message: str) -> ILParseError:
    """A refusal at a token, or at the first token of a rule, as `line:column: message`."""
    line, column = (at.line, at.column) if isinstance(at, Token) else (at.meta.line, at.meta.column)
    return ILParseError(f"{line}:{column}: {message}")


def _refusal(error: UnexpectedInput, text: str) -> ILParseError:
    """The line and column where the grammar stopped, with what it met there."""
    match error:
        case UnexpectedEOF():
            line, column = text.count("\n") + 1, len(text) - text.rfind("\n")
            return ILParseError(f"{line}:{column}: unexpected end of text")
        case UnexpectedToken(token=token):
            return ILParseError(f"{token.line}:{token.column}: unexpected `{token.value}`")
        case UnexpectedCharacters(char=char):
            return ILParseError(f"{error.line}:{error.column}: unexpected character {char!r}")
    return ILParseError(f"{error.line}:{error.column}: {str(error).splitlines()[0]}")


def _token(node: Tree | Token) -> Token:
    """The token under a rule that wraps one (`ref`, `binder`, `vec`), which the grammar guarantees."""
    while isinstance(node, Tree):
        node = node.children[0]
    return node


class _Quoted(str):
    """A string that the text quoted, which never reads as a name such as `none`."""


@cache
def _heads() -> dict[str, tuple[type[Op], dict[str, FieldValue]]]:
    """Each operation head the text can spell, with the class it builds and the fields the head itself fixes. Read on
    every parse, since a vendor module registers its nodes when it is imported."""
    table: dict[str, tuple[type[Op], dict[str, FieldValue]]] = {}
    for name, member in ARITH_BY_NAME.items():
        table[name] = (ops.Unary if member in UNARY else ops.Binary, {"op": member})
    for kind in IndexKind:
        for axis in Axis if kind.has_axis else (Axis.X,):
            table[f"{kind}.{axis}" if kind.has_axis else str(kind)] = (ops.Index, {"kind": kind, "axis": axis})
    return table


def _construct(cls: type[Op], arguments: dict[str, FieldValue], results: tuple[Value, ...]) -> Op:
    """The operation of class `cls` with the fields the text gave, which the class's own schema has matched to its
    fields by name and position."""
    # the keyword arguments follow the dataclass fields of `cls`, which the checker cannot read from a class variable
    return cls(**cast(dict[str, Never], arguments), results=results)


def _operation_classes() -> dict[str, type[Op]]:
    return {cls.mnemonic: cls for cls in ops.all_ops() if cls.mnemonic and cls not in SPECIAL_OPS}


def _hint(spelled: str) -> str | None:
    """The name hint a spelling stands for: the word without its `%` and its uniqueness suffix, or none for a number."""
    word = spelled.removeprefix("%")
    return None if word.isdigit() else _SUFFIX.sub("", word)


class _Reader(Interpreter):
    """Reads a parse tree top-down, in the order the text defines names, so that each use meets the values defined
    before it. A rule is read by the method of its name."""

    def __init__(self) -> None:
        self.ids = Ids()
        self.scopes: list[dict[str, Value]] = [{}]
        self.blocks: list[list[Op]] = [[]]
        self.decisions: list[Decision] = []
        self.workspaces: list[tuple[Value, Tree | Token]] = []

    def start(self, tree: Tree) -> Kernel | Dispatches:
        return self.visit(tree.children[0])

    def dispatches(self, tree: Tree) -> Dispatches:
        name, *units = tree.children
        return Dispatches(str(name), tuple(self.visit(unit) for unit in units))

    def unit(self, tree: Tree) -> Kernel:
        stage, *functions, kernel = tree.children
        self.ids, self.decisions, self.workspaces = Ids(), [], []
        found = tuple(self.visit(function) for function in functions)
        self.scopes, self.blocks = [{}], [[]]
        stage_name, target = self.visit(stage)
        return self._kernel(kernel, stage_name, target, found)

    def stage(self, tree: Tree) -> tuple[Stage, str | None]:
        name, target = tree.children
        try:
            stage = Stage(str(name))
        except ValueError:
            raise _error(name, f"`{name}` is not a stage; the stages are {', '.join(Stage)}") from None
        return stage, None if target is None else str(target)

    def function(self, tree: Tree) -> Function:
        path, params, signature, inline, body = tree.children
        self.scopes, self.blocks = [{}], [[]]
        values = self.visit(params)
        results = () if signature is None else tuple(self.visit(t) for t in signature.children)
        mode = Inline.AUTO if inline is None else _member(Inline, str(inline.children[0]), inline)
        ops_ = self.visit(body)
        return Function(self.visit(path), values, results, Region((), ops_), mode)

    def _kernel(self, tree: Tree, stage: Stage, target: str | None, functions: tuple[Function, ...]) -> Kernel:
        name, params, grid, block, dynamic_shared, contract, body = tree.children
        values = self.visit(params)
        ops_ = self.visit(body)
        return Kernel(
            name=str(name),
            stage=stage,
            params=values,
            launch=Launch(self._launch(grid), self._launch(block)),
            body=Region((), ops_),
            functions=functions,
            target=target,
            contract=None if contract is None else self.visit(contract),
            decisions=tuple(self.decisions),
            workspaces=tuple(Workspace(ptr, self._lookup(count)) for ptr, count in self.workspaces),
            dynamic_shared=0 if dynamic_shared is None else int(_token(dynamic_shared)),
        )

    def _launch(self, clause: Tree | None) -> tuple[Value, ...]:
        if clause is None:
            return ()
        items = clause.children[0].children
        for position, item in enumerate(items):
            axis = item.children[0]
            if str(axis) != LAUNCH_AXES[position]:
                raise _error(
                    axis,
                    f"`{axis}` stands where `{LAUNCH_AXES[position]}` belongs: extents come in the order x, y, z",
                )
        return tuple(self._lookup(item.children[1].children[0]) for item in items)

    def contract(self, tree: Tree) -> NumericContract:
        reproducibility, flags, contraction, order = tree.children
        invariance = Invariance(0)
        words = [str(word) for word in flags.children]
        for word in () if words == ["none"] else words:
            try:
                invariance |= Invariance[word.upper()]
            except KeyError:
                raise _error(flags, f"`{word}` is not an invariance flag") from None
        return NumericContract(
            reproducibility=_member(Reproducibility, str(reproducibility), reproducibility),
            invariance=invariance,
            contraction=_member(Contraction, str(contraction), contraction),
            reduction_order=_member(ReductionOrder, str(order), order),
        )

    def params(self, tree: Tree) -> tuple[Value, ...]:
        return tuple(self.visit(param) for param in tree.children)

    def param(self, tree: Tree) -> Value:
        binder, type_ = tree.children
        return self._define(binder.children[0], self.visit(type_))

    def body(self, tree: Tree) -> tuple[Op, ...]:
        for statement in tree.children:
            self.visit(statement)
        return tuple(self.blocks[-1])

    def decision(self, tree: Tree) -> None:
        pass_name, what, why, value, span = tree.children
        self.decisions.append(
            Decision(
                _string(pass_name),
                _string(what),
                _string(why),
                None if span is None else _read_span(span),
                "" if value is None else _string(value),
            )
        )

    def workspace(self, tree: Tree) -> None:
        binder, type_, count = tree.children
        self.workspaces.append((self._define(binder.children[0], self.visit(type_)), count.children[0]))

    def const_decl(self, tree: Tree) -> None:
        binder, type_, literal, provenance, notes = tree.children
        found = self.visit(type_)
        if provenance is None:
            raise _error(
                tree,
                "a constant states why it is one: end the line with `# literal`, `# argument: name`, "
                "`# derived: expression` or `# target: fact`",
            )
        result = self._define(binder.children[0], found)
        self.blocks[-1].append(
            ops.Const(_const_value(literal), _provenance(provenance), results=(result,), attrs=_read_notes(notes))
        )

    def definition(self, tree: Tree) -> None:
        results, rhs, notes = tree.children
        made = [(token, self.visit(type_)) for token, type_ in (result.children for result in results.children)]
        values = tuple(self.ids.value(type_, _hint(str(token))) for token, type_ in made)
        op = self._expression(rhs, values)
        self.blocks[-1].append(replace(op, attrs=_read_notes(notes)))
        for (token, _), value in zip(made, values, strict=True):
            self._bind(token, value)

    def effect(self, tree: Tree) -> None:
        expression, notes = tree.children
        self.blocks[-1].append(replace(self._expression(expression, ()), attrs=_read_notes(notes)))

    region_stmt = effect

    def _expression(self, tree: Tree, results: tuple[Value, ...]) -> Op:
        build = getattr(self, f"_{tree.data}")
        return build(tree, results)

    def _load(self, tree: Tree, results: tuple[Value, ...]) -> Op:
        space, ptr, index, width = tree.children
        pointer = self._lookup(ptr.children[0])
        self._check_space(space, pointer)
        if width is not None and (not isinstance(results[0].type, VecType) or results[0].type.n != int(_token(width))):
            raise _error(width, f"`vec {width.children[0]}` does not match the result type {results[0].type}")
        return ops.Load(pointer, self._lookup(index.children[0]), results=results)

    def _store(self, tree: Tree, results: tuple[Value, ...]) -> Op:
        space, ptr, index, value, _width = tree.children
        pointer = self._lookup(ptr.children[0])
        self._check_space(space, pointer)
        return ops.Store(pointer, self._lookup(index.children[0]), self._lookup(value.children[0]), results=results)

    def _check_space(self, space: Tree | Token, pointer: Value) -> None:
        if not isinstance(pointer.type, PtrType) or str(pointer.type.space) != str(space):
            raise _error(
                space,
                f"the address space `{space}` does not match the pointer {pointer}, which has the type {pointer.type}",
            )

    def _call(self, tree: Tree, results: tuple[Value, ...]) -> Op:
        path, operands = tree.children
        return ops.Call(
            self.visit(path), tuple(self._lookup(o.children[0]) for o in operands.children), results=results
        )

    def _bare(self, tree: Tree, results: tuple[Value, ...]) -> Op:
        return self._operation(tree, tree.children[0], None, (), results)

    def _op(self, tree: Tree, results: tuple[Value, ...]) -> Op:
        path, attrs, operands = tree.children
        return self._operation(tree, path, attrs, operands.children, results)

    def _operation(
        self, at: Tree, path: Tree, attrs: Tree | None, operands: Sequence[Tree], results: tuple[Value, ...]
    ) -> Op:
        head = self.visit(path)
        if head in _heads():
            cls, preset = _heads()[head]
        elif head in (known := _operation_classes()):
            cls, preset = known[head], {}
        else:
            near = get_close_matches(head, [*_heads(), *known], n=3)
            raise _error(
                path,
                f"`{head}` is not an operation of the IL"
                + (f"; did you mean {', '.join(near)}?" if near else "; docs/ir-grammar.md lists them"),
            )
        arguments: dict[str, FieldValue] = dict(preset)
        specs = cls.schema()
        own = {field.name: field for field in fields(cls)}
        pending = [spec for spec in specs if spec.kind is FieldKind.ATTR and spec.name not in preset]
        written = [] if attrs is None else attrs.children
        positional = [a for a in written if len(a.children) == 1]
        keyed = {str(a.children[0]): a.children[1] for a in written if len(a.children) == 2}
        if len(positional) > len(pending):
            names = ", ".join(spec.name for spec in pending)
            raise _error(at, f"`{head}` takes {len(pending)} attributes ({names}) and the text gives {len(positional)}")
        for spec, node in zip(pending, positional, strict=False):
            arguments[spec.name] = self._attribute(own[spec.name], node.children[0])
        for key, node in keyed.items():
            if key not in own or key in arguments:
                raise _error(at, f"`{head}` has no attribute `{key}` left to name")
            arguments[key] = self._attribute(own[key], node)
        self._operands(at, head, cls, specs, own, operands, arguments)
        missing = [
            name
            for name, field in own.items()
            if name not in arguments and field.default is MISSING and field.default_factory is MISSING
        ]
        regions = [name for name in missing if any(s.name == name and s.kind is FieldKind.REGION for s in specs)]
        if missing:
            raise _error(
                at,
                f"`{head}` needs {', '.join(missing)}"
                + (" and holds a region, which only `for`, `if` and `while` can spell" if regions else ""),
            )
        return _construct(cls, arguments, results)

    def _operands(
        self,
        at: Tree,
        head: str,
        cls: type[Op],
        specs: Sequence[FieldSpec],
        own: dict[str, DataclassField],
        operands: Sequence[Tree],
        arguments: dict[str, FieldValue],
    ) -> None:
        """Binds the written operands to the class's operand fields in order, as `Printer.operands` laid them out."""
        flat = flat_operands(specs)
        items = list(operands)
        for spec in specs:
            if spec.kind is FieldKind.OPERAND:
                if items:
                    arguments[spec.name] = self._operand(items.pop(0))
                elif own[spec.name].default is MISSING:
                    raise _error(at, f"`{head}` is missing its operand `{spec.name}`")
            elif spec.kind is FieldKind.OPERANDS:
                if flat:
                    arguments[spec.name] = tuple(self._operand(item) for item in items)
                    items = []
                elif items:
                    group = items.pop(0)
                    if group.data != "operand_list":
                        raise _error(group, f"`{head}` takes a list `[...]` for `{spec.name}`")
                    arguments[spec.name] = tuple(self._operand(item) for item in group.children)
                else:
                    raise _error(at, f"`{head}` is missing its operand list `{spec.name}`")
        if items:
            count = len([spec for spec in specs if spec.kind in (FieldKind.OPERAND, FieldKind.OPERANDS)])
            raise _error(items[0], f"`{head}` takes {count} operand fields and the text gives more")

    def _operand(self, node: Tree) -> Value | None:
        token = node.children[0]
        return None if str(token) == "none" else self._lookup(token)

    def _attribute(self, field: DataclassField, node: Token | Tree) -> Attribute:
        return self._convert(field.type, _raw(node), node)

    def _convert(self, annotation: Annotation, raw: Raw, at: Token | Tree) -> Attribute:
        """The value of a field of type `annotation` that the written attribute `raw` stands for."""
        origin = get_origin(annotation)
        if origin is UnionType and NoneType in get_args(annotation):
            (inner,) = [arg for arg in get_args(annotation) if arg is not NoneType]
            return None if _is_none(raw) else self._convert(inner, raw, at)
        if origin is tuple:
            element = get_args(annotation)[0]
            if not isinstance(raw, list):
                raise _error(at, "a list `[...]` is expected here")
            return tuple(self._convert(element, item, at) for item in raw)
        if annotation is bool:
            word = _text(raw, at)
            if word not in ("true", "false"):
                raise _error(at, f"`{word}` is not a truth value; write `true` or `false`")
            return word == "true"
        if annotation is int:
            if isinstance(raw, bool) or not isinstance(raw, int):
                raise _error(at, "an integer is expected here")
            return raw
        if annotation is float:
            if not isinstance(raw, int | float):
                raise _error(at, "a number is expected here")
            return float(raw)
        if annotation is str:
            return _text(raw, at)
        if isinstance(annotation, type) and issubclass(annotation, Enum):
            return _member(annotation, _text(raw, at), at)
        if not isinstance(raw, Tree):
            raise _error(at, "a type is expected here")
        return self.visit(raw)

    def _for_expr(self, tree: Tree, results: tuple[Value, ...]) -> Op:
        binder, type_, level, start, stop, step, carry, body = tree.children
        bounds = [self._lookup(ref.children[0]) for ref in (start, stop, step)]
        carried = (
            []
            if carry is None
            else [(c.children[0].children[0], self._lookup(c.children[1].children[0])) for c in carry.children]
        )
        inits = tuple(init for _, init in carried)
        with self._region():
            index = self._define(binder.children[0], self.visit(type_))
            arguments = tuple(self._define(token, init.type) for token, init in carried)
            inner = self.visit(body)
        start, stop, step = bounds
        loop = Region((index, *arguments), inner)
        return ops.For(_member(Level, str(level), level), start, stop, step, inits, loop, results=results)

    def _if_expr(self, tree: Tree, results: tuple[Value, ...]) -> Op:
        cond, then, orelse = tree.children
        condition = self._lookup(cond.children[0])
        with self._region():
            then_ops = self.visit(then)
        with self._region():
            else_ops = () if orelse is None else self.visit(orelse)
        return ops.If(condition, Region((), then_ops), Region((), else_ops), results=results)

    def _while_expr(self, tree: Tree, results: tuple[Value, ...]) -> Op:
        carry, cond, binders, body = tree.children
        carried = [(c.children[0].children[0], self._lookup(c.children[1].children[0])) for c in carry.children]
        inits = tuple(init for _, init in carried)
        with self._region():
            arguments = tuple(self._define(token, init.type) for token, init in carried)
            cond_ops = self.visit(cond)
        tokens = [b.children[0] for b in binders.children]
        if len(tokens) != len(inits):
            raise _error(
                binders,
                f"`while` carries {len(inits)} values, and the text names {len(tokens)} arguments for its body",
            )
        with self._region():
            body_args = tuple(self._define(token, init.type) for token, (_, init) in zip(tokens, carried, strict=True))
            body_ops = self.visit(body)
        return ops.While(inits, Region(arguments, cond_ops), Region(body_args, body_ops), results=results)

    @contextmanager
    def _region(self) -> Generator[list[Op]]:
        self.scopes.append({})
        self.blocks.append([])
        try:
            yield self.blocks[-1]
        finally:
            self.scopes.pop()
            self.blocks.pop()

    def _make(self, node: Tree | Token, type_: Type) -> Value:
        return self.ids.value(type_, _hint(str(_token(node))))

    def _bind(self, node: Tree | Token, value: Value) -> None:
        token = _token(node)
        key = str(token)
        if any(key in scope for scope in self.scopes):
            raise _error(
                token, f"`{key}` is defined twice; a value is defined once, so give the second one another name"
            )
        self.scopes[-1][key] = value

    def _define(self, node: Tree | Token, type_: Type) -> Value:
        value = self._make(node, type_)
        self._bind(node, value)
        return value

    def _lookup(self, node: Tree | Token) -> Value:
        token = _token(node)
        key = str(token)
        for scope in reversed(self.scopes):
            if key in scope:
                return scope[key]
        visible = sorted({name for scope in self.scopes for name in scope})
        raise _error(
            token, f"`{key}` is not defined at this point; the names defined so far are {', '.join(visible) or 'none'}"
        )

    def path(self, tree: Tree) -> str:
        return ".".join(str(word) for word in tree.children)

    def type_ref(self, tree: Tree) -> Type:
        path, targs = tree.children
        head = self.path(path)
        if targs is None:
            try:
                return _dtypes()[head]
            except KeyError:
                raise _error(
                    path, f"`{head}` is not a type: write a dtype such as f32, or vec<4, f32>, ptr<global, f32>"
                ) from None
        arguments = [self._type_argument(argument) for argument in targs.children]
        return _build_type(path, head, arguments)

    def _type_argument(self, node: Token | Tree) -> Type | int | tuple[int, ...] | str:
        match node:
            case Token():
                return int(node)
            case Tree(data="ints"):
                return tuple(int(_token(i)) for i in node.children)
            case Tree(data="type_ref") if node.children[1] is None:
                head = self.path(node.children[0])
                return _dtypes().get(head, head)  # a dtype, or a word the type names (a space, a role, a layout)
            case _:
                return self.visit(node)


def _build_type(at: Tree, head: str, arguments: list[Type | int | tuple[int, ...] | str]) -> Type:
    """The type that `head<arguments>` spells: one of the IL's own, or a vendor's by its dotted name."""
    try:
        match head, arguments:
            case "vec", [int(n), Dtype() as dtype]:
                return VecType(n, dtype)
            case "ptr", [str(space), Dtype() as dtype]:
                return PtrType(Space(space), dtype)
            case "tile", [Dtype() as dtype, tuple() as shape]:
                return TileType(dtype, shape)
            case "tile", [Dtype() as dtype, tuple() as shape, str(layout)]:
                return TileType(dtype, shape, TileLayout(layout))
            case "view", [str(space), Dtype() as dtype, int(rank)]:
                return ViewType(Space(space), dtype, rank)
            case "frag", [str(role), int(rows), int(cols), Dtype() as dtype]:
                return FragType(FragRole(role), rows, cols, dtype)
            case "fact", [str(name)]:
                return FactType(name)
            case _, [Dtype() as dtype] if "." in head:
                return VendorType(head, dtype)
            case _, [Dtype() as dtype, tuple() as shape] if "." in head:
                return VendorType(head, dtype, shape)
    except ValueError as error:
        raise _error(at, f"`{head}<...>` has an argument that is not a member: {error}") from None
    given = ", ".join(map(str, arguments))
    raise _error(
        at,
        f"`{head}<{given}>` is not a type: the generic types are vec, ptr, tile, view, frag, fact and a vendor's name",
    )


def _member[E: Enum](cls: type[E], text: str, at: Token | Tree) -> E:
    """The member of `cls` that the word spells, refused at its position when none has that spelling."""
    try:
        return cls(text)
    except ValueError:
        members = ", ".join(str(member.value) for member in cls)
        raise _error(at, f"`{text}` is not a member of {cls.__name__}; the members are {members}") from None


def _string(node: Tree | Token) -> str:
    return json.loads(_token(node).value)


def _read_span(node: Tree | Token) -> Span:
    text = _token(node).value
    match = _SPAN.fullmatch(text)
    assert match is not None, f"the lexer matched {text} as a span"
    quoted, bare, line, col = match.groups()
    return Span(json.loads(f'"{quoted}"') if quoted is not None else bare, int(line), int(col))


def _read_notes(node: Tree | Token | None) -> tuple[tuple[str, int | str | bool], ...]:
    """The notes after an operation, `#! name = value, ...`, read back as the pairs the printer wrote."""
    if node is None:
        return ()
    token = _token(node)
    text = token.value.removeprefix("#!")
    found: list[tuple[str, int | str | bool]] = []
    position = 0
    while position < len(text.rstrip()):
        match = _NOTE.match(text, position)
        if match is None:
            raise _error(token, f"the note `{text[position:].strip()}` is not `name = value`")
        key, raw = match.groups()
        found.append((key, raw == "true" if raw in ("true", "false") else json.loads(raw)))
        position = match.end()
    return tuple(found)


def _provenance(node: Tree | Token) -> Provenance:
    token = _token(node)
    body = token.value.removeprefix("#").strip()
    kind, _, detail = body.partition(":")
    try:
        return Provenance(ProvenanceKind(kind.strip()), detail.strip())
    except ValueError:
        raise _error(
            token, f"`{kind}` is not a provenance; a constant is `literal`, `argument`, `derived` or `target`"
        ) from None


def _const_value(node: Tree | Token) -> bool | int | float | str:
    """The value a constant line spells, as the Python value it is written as: `1` is an int and `1.0` a float."""
    token = _token(node)
    text = str(token)
    match token.type:
        case "INT":
            value: bool | int | float | str = int(text)
        case "FLOAT":
            value = float(text)
        case "STRING":
            value = _string(token)
        case _ if text in ("true", "false"):
            value = text == "true"
        case _ if text in ("inf", "nan"):
            value = float(text)
        case _:
            value = text  # a member of the enum a fact type names
    return value


def _raw(node: Token | Tree) -> Raw:
    """An attribute as the text wrote it: a number, a quoted string, a list of these, or the tree of a name or type."""
    match node:
        case Token(type="INT"):
            return int(node)
        case Token(type="FLOAT"):
            return float(node)
        case Token(type="STRING"):
            return _Quoted(_string(node))
        case Tree(data="list"):
            return [_raw(item) for item in node.children]
    return node


def _is_none(raw: Raw) -> bool:
    return (
        isinstance(raw, Tree)
        and raw.data == "type_ref"
        and raw.children[1] is None
        and ".".join(map(str, raw.children[0].children)) == "none"
    )


def _text(raw: Raw, at: Token | Tree) -> str:
    """The word or the quoted string that an attribute is."""
    if isinstance(raw, _Quoted):
        return str(raw)
    if isinstance(raw, Tree) and raw.data == "type_ref" and raw.children[1] is None:
        return ".".join(map(str, raw.children[0].children))
    raise _error(at, "a name or a quoted string is expected here")
