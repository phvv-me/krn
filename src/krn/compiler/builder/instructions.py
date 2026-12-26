import ast
import inspect
from abc import abstractmethod
from collections.abc import Sequence
from types import FunctionType, UnionType
from typing import TypeAliasType, get_args, get_origin

from ..._internals import delegation, operation_source
from ..._internals.math_constant import MathConstant
from ..._internals.records import Message
from ...errors import CaptureError, Span
from ...facts import catalog
from ...facts.targets import Feature, all_targets
from ...frontend.atomic import ORDER_SENSITIVE, AtomicOp, Strategy, default_scope, plan
from ...frontend.memory import Space
from ...frontend.tile import Tile
from ...runtime.settings import current_settings
from ..blocks import KRN_PACKAGE
from ..constants import BULK_ALIGNMENT, BULK_COPY
from ..contract import Reproducibility
from ..dtypes import F32, F64, I32, I64, PY_INT, TOKEN, U1, U32, U64, Dtype, Kind, Sketch, from_sketch, is_sketch_type
from ..guarded import Guarded
from ..ir import Atomic, Binary, Const, Dim, Expr, Intrinsic, Load, Op, TensorRef, TensorType, TileType
from ..signature import group_of
from ..source import FuncOrClass, Module
from ..syntax import located, name_read, name_set
from .names import INTRINSICS
from .operations import Operations
from .sequences import names_none
from .values import Binding, CallSpan, Packed, Seq, TensorVal

COMPOSED_COLLECTIVES = {
    "block.sum": "block_sum",
    "block._max": "block_max",
    "block._min": "block_min",
    "block._prod": "block_prod",
}


COLLECTIVE_FILE = KRN_PACKAGE / "frontend" / "groups" / "cg.py"


def registers(kind: Sketch | None) -> tuple[Sketch, ...] | None:
    """The number types of a register tuple, `tuple[u32, u32]` or a `type` alias of one, else None."""
    if isinstance(kind, TypeAliasType):
        kind = kind.__value__
    items = get_args(kind)
    return items if get_origin(kind) is tuple and items and all(is_sketch_type(item) for item in items) else None


def open_registers(kind: Sketch | None) -> Sketch | None:
    """The number type of registers of any count, `list[f32]` or `tuple[f32, ...]`, else None."""
    if isinstance(alias := get_origin(kind), TypeAliasType):
        kind = alias.__value__[get_args(kind)]
    match get_args(kind):
        case (item,) if get_origin(kind) is list:
            return item
        case (item, last) if last is Ellipsis and get_origin(kind) is tuple:
            return item
    return None


DELEGATED_ITEM = "yielded item"


class Instructions(Operations):
    """The calls that name an instruction: of a warp, a block or a vendor, and the atomic updates."""

    @abstractmethod
    def call_function(self, found: tuple[Module, FuncOrClass], node: ast.Call) -> Binding | None: ...

    def intrinsic(
        self, path: str, args: Sequence[ast.expr], node: ast.AST, keywords: Sequence[ast.keyword] = ()
    ) -> Intrinsic:
        spec, entry = INTRINSICS[path], catalog.BY_NAME[path]
        self.available(entry, node)
        call = located(ast.Call(func=ast.parse(path, mode="eval").body, args=list(args), keywords=list(keywords)), node)
        given = self.arguments(call, spec.required, spec.optional)
        values: list[Expr] = []
        for parameter in spec.parameters:
            value = given.get(parameter)
            if parameter in spec.optional and (value is None or names_none(value)):
                lanes = spec.default_width or self.target.warp_size
                default = lanes if parameter == "width" else (1 << self.target.warp_size) - 1
                values.append(Const(PY_INT if parameter == "width" else U64, default, span=self.module.span(node)))
            else:
                assert value is not None
                values.append(self.expr(value))
        if spec.types and values[0].dtype not in spec.types:
            accepted = ", ".join(map(str, spec.types))
            raise self.error(node, f"`{path}` accepts {accepted}, got {values[0].dtype}")
        if "width" in spec.parameters:
            width = values[spec.parameters.index("width")]
            if isinstance(width, Const) and (
                not isinstance(width.value, int)
                or width.value <= 0
                or width.value > self.target.warp_size
                or width.value & (width.value - 1)
            ):
                raise self.error(node, f"`{path}` width must be a power of two up to {self.target.warp_size}")
        span = self.module.span(node)
        if path == "warp.active_mask" and self.call_sites:
            span = CallSpan(span.file, span.line, span.col, tuple(self.call_sites))
        self.helper_barrier(path)
        return Intrinsic(spec.dtype or values[0].type, path, tuple(values), span=span)

    def family(self, entry: catalog.Entry, node: ast.Call) -> Intrinsic | Packed | Seq:
        """Bind a catalog contract without widening typed kernel operands."""
        signature = entry.signature
        assert signature is not None
        given = self.arguments(node, tuple(p.name for p in signature.params))
        types = {str(t): t for t in (U32, I32, U64, I64, F32, F64, U1, TOKEN)}
        operands: list[Expr] = []
        for parameter in signature.params:
            argument, kind = given[parameter.name], parameter.kind.split()[-1]
            if kind == "const":
                operands.append(self.family_constant(parameter.name, argument, node))
                continue
            value = self.family_argument(parameter, argument, node)
            if kind == "T" and "T" not in types:
                types["T"] = types[signature.types[0]] if value.dtype.is_py and signature.types else value.dtype
                if str(types["T"]) not in signature.types:
                    raise self.error(node, f"`{entry.name}` accepts {', '.join(signature.types)}, got {value.dtype}")
            operands.append(self.exact(value, types[kind], node, f"argument `{parameter.name}`"))
        if entry.name == BULK_COPY:
            self.bulk_guards(entry.name, operands, node)
        span, result = self.module.span(node), types.get(signature.result, U32)
        if entry.parts:
            parts: list[Expr] = []
            for index, name in enumerate(entry.parts):
                self.available(catalog.BY_NAME[name], node)
                predicate = name.rpartition(".")[2].startswith("pred")
                dtype = U1 if predicate else I32 if entry.name == "libm.frexp" and index == 1 else result
                parts.append(Intrinsic(dtype, name, tuple(operands), span=span))
            return Packed(tuple(parts))
        self.available(entry, node)
        call = Intrinsic(result, entry.name, tuple(operands), span=span)
        if not entry.register_counts:
            return call
        width = operands[-1]
        assert isinstance(width, Const) and isinstance(width.value, int)
        count = dict(entry.register_counts).get(width.value)
        if count is None:
            allowed = ", ".join(str(n) for n, _ in entry.register_counts)
            raise self.error(node, f"`{entry.name}` requires {signature.params[-1].name} in {allowed}")
        return self.register_results(call, count, node)

    def family_argument(self, parameter: catalog.Param, argument: ast.expr, node: ast.Call) -> Expr:
        """The value of an argument of a catalog function, an element where its kind is a `ref` or an `out`."""
        access, *space = parameter.kind.split()[:-1] or [""]
        if access not in ("ref", "out"):
            return self.expr(argument)
        if not isinstance(argument, ast.Subscript):
            raise self.error(node, f"argument `{parameter.name}` must be a tensor element written t[i]")
        if not isinstance(value := self.expr(argument), Load):
            raise self.error(node, f"argument `{parameter.name}` must be a supported tensor element")
        if space and (value.tensor.space is Space.SHARED) != (space[0] == "shared"):
            raise self.error(node, f"argument `{parameter.name}` must be a {space[0]} tensor element")
        if access == "out":
            self.written.add(value.tensor.path)
        return value

    def family_constant(self, name: str, argument: ast.expr, node: ast.Call) -> Const:
        """An argument of a catalog function that is part of the instruction."""
        constant = self.const_value(argument, f"argument `{name}`")
        if not isinstance(constant, int):
            raise self.error(node, f"argument `{name}` must be a capture-time integer")
        return Const(PY_INT, constant, span=self.module.span(argument))

    def bulk_guards(self, name: str, operands: Sequence[Expr], node: ast.AST) -> None:
        """Fail a bulk copy before it starts where its size or an offset is no multiple of BULK_ALIGNMENT."""
        span = self.module.span(node)
        size = self.coerce(operands[2], PY_INT, node)
        self.guard_multiple(name, "nbytes", size, span)
        for role, reference in (("destination", operands[0]), ("source", operands[1])):
            assert isinstance(reference, Load)
            element = Const(PY_INT, reference.dtype.storage_bytes, span=span)
            offset = Binary(PY_INT, Op.MUL, self.element_offset(reference, node), element, span=span)
            self.guard_multiple(name, f"{role} byte offset", offset, span)

    def element_offset(self, reference: Load, node: ast.AST) -> Expr:
        """The element offset of `reference` in its tensor, as Horner's rule over the row-major extents."""
        indices = [self.coerce(index, PY_INT, node) for index in reference.index]
        if reference.tensor.space is Space.SHARED:
            return indices[0]
        offset = indices[0]
        for axis, index in enumerate(indices[1:], start=1):
            extent = Dim(PY_INT, reference.tensor, axis, span=offset.span)
            scaled = Binary(PY_INT, Op.MUL, offset, extent, span=offset.span)
            offset = Binary(PY_INT, Op.ADD, scaled, index, span=offset.span)
        return offset

    def guard_multiple(self, name: str, label: str, value: Expr, span: Span) -> None:
        """Fail `name` where the bytes `value` are no multiple of BULK_ALIGNMENT, unless that is ruled out."""
        remainder = Binary(PY_INT, Op.MOD, value, Const(PY_INT, BULK_ALIGNMENT, span=span), span=span)
        cond = Binary(U1, Op.NE, remainder, Const(PY_INT, 0, span=span), span=span)
        if Guarded(self.dominating(), self.filled).impossible(cond):
            return
        message = Message.of(
            f"`{name}` {label} must be a multiple of {BULK_ALIGNMENT} bytes, got {{}}", [self.scalar_tag(value, span)]
        )
        self.out.append(self.guard(cond, ValueError, span, (message, (value,)), generated=True))

    def available(self, entry: catalog.Entry, node: ast.AST) -> None:
        path = entry.name
        if not entry.available_on(self.target):
            supported = ", ".join(
                t.arch for t in all_targets() if (entry.feature is None or t.has(entry.feature)) and entry.lowers(t)
            )
            raise self.lacking(
                path,
                f"`{path}` has no lowering for target {self.target.arch}: {entry.note or 'no instruction'}",
                f"use a portable expression, or a target that has it: {supported or 'none'}",
                node,
            )

    def scaled_constant(self, node: ast.Call) -> Const | None:
        """`cte.ln2.scaled(62)`: a constant of `krn.math.cte` times a power of two, as an integer."""
        if not (isinstance(node.func, ast.Attribute) and node.func.attr == "scaled"):
            return None
        if not isinstance(constant := self.module.sketch(node.func.value), MathConstant):
            return None
        places = self.const_value(node.args[0], "the binary places of a scaled constant")
        return Const(PY_INT, constant.scaled(int(places)), span=self.module.span(node))

    def vendor_call(self, vendor: str, callee: FunctionType, node: ast.Call) -> Intrinsic | Seq:
        """A call of a `krn.lang.<vendor>` function as that instruction, or a tuple of its registers."""
        name, signature = f"{vendor}.{callee.__name__}", inspect.signature(callee)
        parameters = signature.parameters.values()
        given = self.arguments(
            node,
            tuple(p.name for p in parameters if p.default is p.empty),
            tuple(p.name for p in parameters if p.default is not p.empty),
        )
        if name == "nv.cp_async" and names_none(given.get("src_bytes", ast.Constant(None))):
            given["src_bytes"] = given["nbytes"]
        values = tuple(
            value
            for p in parameters
            for value in self.vendor_argument(callee, name, p, given.get(p.name) or ast.Constant(p.default))
        )
        if name.startswith(("nv.cp_async", "nv.ldmatrix_")):
            self.matrix_operands(name, values, node)
        span, result = self.module.span(node), signature.return_annotation
        if (items := registers(result)) is not None:
            call = Intrinsic(from_sketch(items[0]), name, values, span=span)
            return self.register_results(call, len(items), node)
        if (item := open_registers(result)) is not None:
            call = Intrinsic(from_sketch(item), name, values, span=span)
            return self.register_results(call, self.tile_share(given["n"]), node)
        if result is None:
            return Intrinsic(U32, name, values, span=span)
        if result in callee.__type_params__:
            return Intrinsic(values[0].type, name, values, span=span)
        if is_sketch_type(result):
            return Intrinsic(from_sketch(result), name, values, span=span)
        raise self.vendor_refusal(name, result, node)

    def vendor_argument(
        self, callee: FunctionType, name: str, parameter: inspect.Parameter, node: ast.expr
    ) -> tuple[Expr, ...]:
        """The operands of one argument of a vendor function.

        A parameter of `int` or `bool` is part of the opcode, so a constant; a number type or a register tuple takes the
        argument exactly; a type parameter or a union keeps its own type."""
        want, label = parameter.annotation, f"argument `{parameter.name}`"
        if want is int or want is bool:
            return (Const(PY_INT if want is int else U1, self.const_value(node, label), span=self.module.span(node)),)
        if is_sketch_type(want):
            return (self.exact(self.expr(node), from_sketch(want), node, label),)
        if (items := registers(want)) is not None:
            given = self.binding(node)
            if not (isinstance(given, Seq) and len(given.items) == len(items)):
                raise self.error(node, f"{label} of `{name}` is a tuple of {len(items)} registers")
            return tuple(
                self.exact(self.require_expr(item, node), from_sketch(kind), node, label)
                for item, kind in zip(given.items, items, strict=True)
            )
        if (item := open_registers(want)) is not None:
            if not isinstance(given := self.binding(node), Seq):
                raise self.error(node, f"{label} of `{name}` is a tuple of registers")
            held = tuple(self.require_expr(each, node) for each in given.items)
            if item in callee.__type_params__:
                return held
            return tuple(self.exact(each, from_sketch(item), node, label) for each in held)
        if want in callee.__type_params__ or get_origin(want) is UnionType:
            return (self.expr(node),)
        raise self.vendor_refusal(name, want, node)

    def vendor_refusal(self, name: str, kind: Sketch | None, node: ast.AST) -> CaptureError:
        return self.error(
            node,
            f"`{name}` takes or returns `{kind}`, which a captured kernel cannot hold yet: pointers and matrix "
            "blocks wait on the IR's types. Instead: write the portable operation, which the target "
            "lowers to the same instruction where it has one",
        )

    def cell(self, cell: ast.expr, node: ast.AST) -> Expr:
        """One index of an element access: an integer expression, whose literal adopts the index type."""
        value = self.expr(cell)
        return self.coerce(value, PY_INT, node) if value.dtype.is_py else value

    def atomic(self, name: str, node: ast.Call) -> Atomic:
        """`atomic.add(tensor, index, value)` and the other ten: the old value of the element."""
        op = AtomicOp(name.removesuffix("_"))
        names = ("tensor", "index", "expected", "value") if op is AtomicOp.CAS else ("tensor", "index", "value")
        args = self.arguments(node, names)
        ref = self.tensor(args["tensor"])
        cells = args["index"].elts if isinstance(args["index"], ast.Tuple) else [args["index"]]
        if len(cells) != ref.type.rank:
            raise self.error(
                node, f"`{ast.unparse(args['tensor'])}` has {ref.type.rank} axes, the index has {len(cells)}"
            )
        dtype = ref.type.dtype
        self.refuse_sub_byte(node, f"`atomic.{name}`", dtype)
        self.check_update(f"atomic.{op}", op, dtype, node)
        index = tuple(self.checked_indices(ref, [self.cell(c, node) for c in cells], node))
        value = self.exact(self.expr(args["value"]), dtype, node, f"the operand of atomic.{name}")
        compare = (
            self.exact(self.expr(args["expected"]), dtype, node, "the expected value") if op is AtomicOp.CAS else None
        )
        self.written.add(ref.path)
        return Atomic(
            dtype, op, ref, index, value, compare, scope=default_scope(ref.space), span=self.module.span(node)
        )

    def check_update(self, label: str, op: AtomicOp, dtype: Dtype, node: ast.AST) -> None:
        """Refuse an atomic this device cannot do on the element type, or whose sum has no fixed bits."""
        chosen = plan(op, str(dtype), self.target)
        if chosen.strategy is Strategy.REFUSED:
            raise self.lacking(label, chosen.reason, "use a supported atomic operand type or another target", node)
        self.refuse_unordered_float(label, op, dtype, node)

    def refuse_unordered_float(self, label: str, op: AtomicOp, dtype: Dtype, node: ast.AST) -> None:
        """Refuse a float add or sub in no fixed order when the contract asks for bits."""
        asked = current_settings().numerics.reproducibility
        if dtype.kind is Kind.FLOAT and op in ORDER_SENSITIVE and asked is not Reproducibility.NATIVE:
            raise self.lacking(
                f"{label} on {dtype}",
                f"under numerics.reproducibility={asked}, a floating sum depends on the order its updates arrive",
                "accumulate in an integer type, or sum in stages that combine in a fixed order",
                node,
            )

    def call_shared_array(self, node: ast.Call) -> TensorVal:
        size = int(self.const_value(node.args[1], "a shared array size"))
        if size <= 0:
            raise self.error(node, f"a shared array size must be positive, got {size}")
        if self.is_guarded():
            raise self.error(node, "a shared array belongs to the whole block: declare it outside every `if` and loop")
        dtype = self.dtype_arg(node.args[0])
        self.refuse_sub_byte(node, "a block-shared array", dtype)
        ref = TensorRef((f"shared{len(self.shared)}",), TensorType(dtype, 1), size, span=self.module.span(node))
        self.shared.append(ref)
        return TensorVal(ref)

    def composed_collective(self, path: str, node: ast.Call) -> Binding | None:
        """Inline the `cg` kernel of a composed collective, whose shuffles decide which targets have it."""
        if not self.target.has(Feature.WARP_SHUFFLE):
            raise self.lacking(
                path,
                f"`{path}` is a tree of warp shuffles, which target {self.target.arch} lacks",
                "reduce the values in one thread with a loop",
                node,
            )
        if path == "block.sum":
            value = self.expr(self.arguments(node, ("x",))["x"])
            counted = self.held_operand(self.numbered(Op.ADD, value, value, node), node)
            node = located(ast.Call(node.func, [counted], []), node)
        found = Module.read(COLLECTIVE_FILE).lookup(COMPOSED_COLLECTIVES[path])
        assert found is not None
        if not self.frames and self.is_guarded():
            self.join(path, group_of(path), self.module.span(node))
        return self.call_function(found, node)

    def delegated(self, base: Expr, name: str) -> FunctionType | None:
        """The operation that a method of `Tile` lowers as; None on a scalar, which takes the function form."""
        if not isinstance(base.type, TileType):
            return None
        target = delegation.delegate_target(Tile, name)
        return None if target is None else operation_source.named_function(target)

    def delegated_call(self, function: FunctionType, base: Expr, node: ast.Call) -> Expr:
        """`base.name(*args, **keywords)` as the operation the method delegates to, `base` its first operand."""
        call = located(ast.Call(node.func, [self.held_operand(base, node), *node.args], node.keywords), node)
        return self.operation_call(function, call)

    @staticmethod
    def _delegated(node: ast.YieldFrom) -> ast.For:
        """`yield from g(...)` as the loop it stands for, whose name holds a space, as none of a kernel does."""
        loop = ast.For(
            target=name_set(DELEGATED_ITEM),
            iter=node.value,
            body=[ast.Expr(ast.Yield(name_read(DELEGATED_ITEM)))],
            orelse=[],
        )
        return located(loop, node)
