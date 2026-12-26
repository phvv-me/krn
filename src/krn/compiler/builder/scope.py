import ast
import builtins
from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from types import FunctionType

from ..._internals import operation, operation_source
from ..._internals.math_constant import MathConstant
from ..._internals.operation import Key as OperationKey
from ..._internals.records import Message, MessageFormatError, Tag
from ...errors import CaptureError, ConstantOverflowError, Span, TargetError
from ...exceptions.device_safe import PAYLOAD_RULE
from ...exceptions.program import ProgramErrors
from ...exceptions.sites import ErrorSiteTable
from ...exceptions.table import ErrorClassTable
from ...facts.targets import Target
from ...frontend.memory import Space
from ...runtime.settings import current_settings
from ..around import Meanings
from ..blocks import is_library
from ..dtypes import (
    I32,
    PY_BOOL,
    PY_COMPLEX,
    PY_FLOAT,
    PY_INT,
    SUB_BYTE_INTEGERS,
    U1,
    U32,
    Arithmetic,
    Dtype,
    Kind,
    as_dtype,
    canonical,
)
from ..exceptions import LocalType, NeedsConstant
from ..exits import Join
from ..ir import (
    Assign,
    Atomic,
    Binary,
    Bitcast,
    Capture,
    Cast,
    Const,
    Dim,
    Expr,
    If,
    Intrinsic,
    Load,
    Local,
    Math,
    Op,
    Param,
    ParamType,
    Raise,
    Route,
    Select,
    Step,
    Stmt,
    StructType,
    TensorRef,
    TileAssign,
    TileType,
    Unary,
    ValueType,
    Var,
    WholeWarps,
    is_elementwise,
    mentions,
    reads_elementwise,
    substitute,
)
from ..source import Location, Module, Role, location_of
from ..space import nested
from ..syntax import all_of, located, name_read
from ..validity import children
from .values import (
    WHAT,
    Absent,
    Auto,
    Binding,
    Consumer,
    Inputs,
    Number,
    OperationVal,
    Payload,
    Seq,
    SequenceScope,
    Specialized,
    TensorVal,
    TypeVal,
    Weak,
)


def payload_tag(value: ValueType) -> Tag | None:
    """The record tag of a scalar that a raise passes, or None when a record cannot hold it."""
    if not isinstance(value, Dtype):
        return None
    match value.kind:
        case Kind.SINT | Kind.PY_INT:
            return Tag.INT
        case Kind.UINT:
            return Tag.BOOL if value == U1 else Tag.UINT
        case Kind.FLOAT:
            return Tag.FLOAT64 if value.bits == 64 else Tag.FLOAT32
        case Kind.PY_FLOAT:
            return Tag.FLOAT64
    return None


COMPARISONS = {Op.LT, Op.LE, Op.GT, Op.GE, Op.EQ, Op.NE}


LOGICAL = {Op.AND, Op.OR, Op.XOR, Op.LAND, Op.LOR}


FLAGS = {U1, PY_BOOL}


RESERVED = frozenset(
    {"bool", "breakpoint", "float", "format", "hasattr", "int", "min", "print", "range", "reversed", "tuple"}
    | {"np", "bfloat16", *(f"TYPE_{t}" for t in ("i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "int"))}
    | {f"TYPE_{t}" for t in SUB_BYTE_INTEGERS}
    | {"wrap", "intrinsic", "checked_int", "cx", "owners", "read", "write", "acopy", "bulk_copy", "once"}
    | {"accumulate", "atomic", "show", "rounding", "rounded_fold", "sequential_fold", "Layout", "LayoutKind"}
    | {"REDUCE", "AtomicOp", "Fn", "Reduction", "BlockRequest", "WarpRequest", "BarrierRequest"}
    | {"arange_tile", "load_tile", "store_tile", "tile_valid", "pad_tile", "repeat_tile", "unfold_tile", "conv_tile"}
    | {"lanes_below", "lane_reduce", "reduce_valid", "any_valid", "logical_valid", "unfold_valid", "conv_valid"}
    | {"tile_box", "reduce_box", "aligned_box", "meet_boxes", "product_box", "repeat_box", "conv_box", "unfold_box"}
    | {"reshape_box", "block_any", "block_fold", "block_keep", "fragment_read", "from_fragment"}
    | {f"_{field}{axis}" for field in ("b", "t", "g", "bd") for axis in "xyz"}
    | {"_block_id", "_thread_id", "_fail", "_reraise", "_block_done", "_barriers", "_visits"}
)


def retype(type: ValueType, dtype: Dtype) -> ValueType:
    return TileType(dtype, type.shape) if isinstance(type, TileType) else dtype


def entry_params(value: Expr, held: Mapping[str, tuple[str, ...]]) -> tuple[str, ...]:
    """The plain int entry arguments that a pure value reads in order; `held` has those of each local."""
    match value:
        case Param(type=ty, path=path) if ty == PY_INT:
            return (".".join(path),)
        case Var(name=name):
            return held.get(name, ())
        case Unary() | Cast() | Binary() | Select() | Math():
            return tuple(name for each in children(value) for name in entry_params(each, held))
    return ()


COUNT_AXES = ("block.index.", "thread.index.", "block.dim.", "grid.dim.")


COUNT_NAMES = frozenset(
    {
        "block.thread_rank",
        "block.num_threads",
        "warp.index",
        "warp.lane",
        "warp.size",
    }
)


class Scope(ABC):
    """What a statement may name and hold: names, temporaries, and refusals that show their line of the kernel."""

    def __init__(self, module: Module, inputs: Inputs) -> None:
        self.module, self.target = module, inputs.get("target") or Target.of("avx512")
        self.arith = inputs.get("arithmetic", Arithmetic.STRICT)
        self.filled, self.absent = inputs.get("filled", frozenset()), inputs.get("absent", frozenset())
        self.dtypes = {path: as_dtype(element) for path, element in (inputs.get("dtypes") or {}).items()}
        given = inputs.get("type_arguments") or {}
        self.type_arguments = {name: as_dtype(element) for name, element in given.items()}
        self.callees = inputs.get("callees") or {}
        self.classes = inputs.get("classes") or {}
        self.consts = inputs.get("consts") or {}
        self.methods = inputs.get("methods") or {}
        self.numbers = inputs.get("numbers") or {}
        self.ranks = inputs.get("ranks") or {}
        self.structs = inputs.get("structs") or {}
        self.values = inputs.get("values") or {}
        self.operands: list[tuple[str, ParamType]] = []
        self.error_classes = ErrorClassTable()
        self.errors = ErrorSiteTable()
        self.guards: list[Expr] = []
        self.item_bounds: list[Expr] = []
        self.passed: list[Expr] = []
        self.indexing = False
        self.joins: list[Join] = []
        self.whole_warps: WholeWarps | None = None
        self.entry: tuple[str, Span] | None = None
        self.entry_definition: ast.FunctionDef | None = None
        self.operations: list[tuple[FunctionType, OperationKey]] = []
        self.asked: dict[ast.Call, str] = {}
        self.conversions: dict[ast.Call, tuple[Expr, Dtype, ast.expr]] = {}
        self.fractions: dict[ast.Call, Expr] = {}
        self.versions: list[str] = []
        self.answered: set[ast.Call] = set()
        self.definitions: dict[tuple[Location, str], tuple[Module, ast.FunctionDef]] = {}
        self.verified: set[tuple[Location, str]] = set()
        self.bodies: set[ast.FunctionDef] = set()
        self.sites: dict[FunctionType, Location] = {}
        self.types: dict[str, Dtype] = {}
        self.fold_types: dict[str, Dtype] = {}
        self.env: dict[str, Binding] = {
            name: OperationVal(function) for name, function in (inputs.get("operations") or {}).items()
        }
        self.out: list[Stmt] = []
        self.steps: list[Step] = []
        self.routes: list[Route] = []
        self.locals: dict[str, Var] = {}
        self.tiles: dict[str, Var] = {}
        self.whole_tiles: frozenset[str] = frozenset()
        self.opening: dict[str, frozenset[int]] = {}
        self.shared: list[TensorRef] = []
        self.shared_names: dict[str, str] = {}
        self.shared_first: dict[tuple[str, ...], str] = {}
        self.written: set[tuple[str, ...]] = set()
        self.specializations: dict[Specialized, StructType] = {}
        self.names = set(RESERVED)
        self.suffixes: dict[str, int] = {}
        self.assigned: Counter[str] = Counter()
        self.function: ast.FunctionDef | None = None
        self.parts: dict[str, TensorVal] = {}
        self.around: list[list[Stmt]] = []
        self.loop_marks: list[tuple[int, int]] = []
        self.returned: Binding | None = None
        self.weak: dict[str, Weak] = {}
        self.augmenting: str | None = None
        self.widening: Dtype | Auto | None = None
        self.expected: Dtype | None = None
        self.launch_counts: set[str] = set()
        self.meanings = Meanings()
        self.passing: dict[str, tuple[Expr, Expr, int]] = {}
        self.consumer: Consumer | None = None
        self.closed: list[list[Stmt]] = []
        self.lane_guard: Expr | None = None
        self.sequences = SequenceScope()
        self.maybe_unbound: dict[str, str] = {}
        self.tiled = False
        self.call_sites: list[Span] = []
        self.frames: list[ast.FunctionDef] = []
        self.expanding: list[tuple[ast.FunctionDef, str | None, tuple[str, ...]]] = []
        self.roles: defaultdict[str, set[Role]] = defaultdict(set)
        self.item_loops: list[tuple[Expr, Var, tuple[tuple[Var, Expr], ...]]] = []
        self.item_grids: list[tuple[tuple[Expr, ...], int, bool]] = []
        self.row_lengths: list[str] = []
        self.owned: frozenset[str] = frozenset()
        self.updates: set[Span] = set()
        self.entry_names: frozenset[str] = frozenset()
        self.captures: dict[tuple[str, ...], Capture] = {}
        self.returned_dtypes: dict[str, Dtype] = {}
        self.returned_shapes: dict[str, tuple[Expr, ...]] = {}
        self.local_types: dict[Span, Dtype] = {}
        self.literal_sequences: dict[str, Span] = {}
        self.literal_vars: dict[str, list[int | float]] = {}
        self.held_params: dict[str, tuple[str, ...]] = {}
        self.owners: dict[str, str] = {}
        self.pending: frozenset[str] = frozenset()
        self.adopted: set[tuple[str, Dtype]] = set()

    @abstractmethod
    def checked(self, result: Expr, explicit: bool = False) -> Expr: ...

    @abstractmethod
    def lifted_complex(self, value: Expr, dtype: Dtype, node: ast.AST | Span) -> Expr | None: ...

    @abstractmethod
    def convert(self, dtype: Dtype, e: Expr, node: ast.AST) -> Expr: ...

    @abstractmethod
    def assign_name(self, name: str, value: Binding | None, node: ast.AST, span: Span) -> None: ...

    def error(self, node: ast.AST | Span, message: str, cls: type[CaptureError] = CaptureError) -> CaptureError:
        return cls(node if isinstance(node, Span) else self.module.span(node), message)

    def lacking(self, feature: str, reason: str, instead: str, node: ast.AST | Span) -> TargetError:
        """The refusal of a feature that the target does not have, and the way out."""
        return TargetError(feature, self.target.arch, reason, instead, span=self.site(node))

    def join(self, name: str, group: str, site: Span) -> None:
        """Note a barrier or a collective that a runtime branch or loop keeps some threads from."""
        self.joins.append(Join(site=site, name=name, group=group, guards=tuple(self.guards)))

    def is_guarded(self) -> bool:
        """Whether the program's own code here stands under a branch or loop that some threads may skip."""
        return bool(self.guards) and not is_library(self.module)

    def stored_only(self, op: str, dtype: Dtype, node: ast.AST) -> CaptureError:
        """The refusal of an operation on a type that is stored and converted but never computed on.

        That is a complex value of two narrow parts, or a block scale."""
        wide = "c64" if dtype.is_complex else "f32"
        return self.error(
            node, f"`{op}` on {dtype}, which is stored but not computed: convert with .to(T.{wide}) first"
        )

    def opaque_token(self, what: str, node: ast.AST) -> CaptureError:
        """The refusal of an operation on an mbarrier arrival token, whose bits are not a value."""
        return self.error(
            node,
            f"{what} on a token: an mbarrier arrival token is opaque, with no arithmetic and no comparison; it can "
            "only be passed to an mbarrier row that takes a token",
        )

    def element_arg(self, name: str) -> Dtype | None:
        """The element type of an array argument; a Python number or bool has none, so it binds nothing."""
        kind = self.dtypes.get(name)
        return None if kind is None or kind.is_py else kind

    def open_block(self, nodes: Sequence[ast.stmt]) -> list[Stmt]:
        """The statements of `nodes`, still a list, so a later sibling block can retype a local they set."""
        with self.collecting() as done:
            for item in nodes:
                self.stmt(item)
        return done

    @contextmanager
    def collecting(self) -> Generator[list[Stmt]]:
        """Capture into a list of its own; the list it leaves stays in `around` for `dominating`."""
        saved, self.out = self.out, []
        self.around.append(saved)
        try:
            yield self.out
        finally:
            self.around.pop()
            self.out = saved

    def dominating(self) -> list[Stmt]:
        """The statements that run before the next one in the same pass of the innermost loop, oldest first."""
        depth, start = self.loop_marks[-1] if self.loop_marks else (0, 0)
        lists = [*self.around, self.out]
        return [*lists[depth][start:], *(statement for each in lists[depth + 1 :] for statement in each)]

    def stmt(self, node: ast.stmt) -> None:
        getattr(self, f"stmt_{type(node).__name__}", self.unsupported)(node)

    def unsupported(self, node: ast.AST) -> None:
        raise self.error(node, f"unsupported construct `{type(node).__name__}`: {ast.unparse(node)[:60]}")

    def binding(self, node: ast.expr) -> Binding | None:
        """The value of `node`; an index and an argument keep their own types, whatever is expected around."""
        visit = getattr(self, f"visit_{type(node).__name__}", self.unsupported)
        if not isinstance(node, ast.Call | ast.Subscript):
            return visit(node)
        saved, self.expected = self.expected, None
        try:
            return visit(node)
        finally:
            self.expected = saved

    def expr(self, node: ast.expr) -> Expr:
        return self.require_expr(self.binding(node), node)

    def is_given(self, ref: TensorRef) -> bool:
        """Whether the launch passes a tensor, so that it knows the lengths of its axes."""
        return ref.space is Space.GLOBAL and ref.path[0] not in self.returned_shapes

    def require_expr(self, value: Binding | None, node: ast.AST) -> Expr:
        """`value` where a number or a tile is wanted; a vector named in a row of `items` is all of it."""
        if self.owned and isinstance(value, TensorVal) and isinstance(node, ast.expr) and value.ref.type.rank == 1:
            return self.require_expr(self.binding(all_of(node)), node)
        if isinstance(value, Absent):
            raise self.absent_read(node)
        if not isinstance(value, Expr):
            what = "nothing" if value is None else WHAT[type(value)]
            raise self.error(node, f"expected a value, got {what}: `{ast.unparse(node)}`")
        return value

    def const_value(self, node: ast.expr, what: str) -> Number | bool:
        value = self.expr(node)
        if not isinstance(value, Const):
            raise self.needs_constant(node, value, what)
        return value.value

    def needs_constant(self, node: ast.AST, value: Binding, what: str) -> CaptureError:
        """The refusal of a runtime value in a constant place, with the int arguments a launch can supply."""
        error = self.capture_constant(node, what)
        entries = self.entry_params(value) if isinstance(value, Expr) else ()
        return NeedsConstant(error, entries) if entries else error

    def entry_params(self, value: Expr) -> tuple[str, ...]:
        return entry_params(value, self.held_params)

    def capture_constant(self, node: ast.AST, what: str) -> CaptureError:
        return self.error(
            node,
            f"{what} must be a capture-time constant (known at capture), got the runtime value `{ast.unparse(node)}`; "
            "a literal, a target fact, a bool, or an int argument or field is known at capture",
        )

    def mask(self, node: ast.expr) -> Expr:
        """A u1 value that selects: a scalar test, or a tile mask, which `and`, `or` and a conditional take."""
        value = self.expr(node)
        if value.dtype != U1:
            raise self.error(node, f"condition must be u1, got {value.type}: `{ast.unparse(node)}`")
        return value

    def fresh(self, name: str) -> str:
        """A name no variable of the kernel has: `name`, else `name_2`, `name_3` and so on."""
        unique, count = name, self.suffixes.get(name, 1)
        while unique in self.names:
            count += 1
            unique = f"{name}_{count}"
        self.suffixes[name] = count
        self.names.add(unique)
        return unique

    def declare(self, name: str, type: ValueType, node: ast.AST, *, hoist: bool = True) -> Var:
        self.refuse_owned(name, node)
        var = Var(type, self.fresh(name), span=self.module.span(node))
        if hoist:
            (self.tiles if isinstance(type, TileType) else self.locals)[var.name] = var
        self.env[name] = var
        self.maybe_unbound.pop(name, None)
        return var

    def coerce(self, e: Expr, dtype: Dtype, node: ast.AST | Span) -> Expr:
        """`e` as `dtype`: a literal adopts it, and any other value is cast, checked where it narrows."""
        have = e.dtype
        if have == dtype:
            return e
        self.type_first_use(e, have, dtype)
        if isinstance(e, Param) and have.is_py and not dtype.is_py:
            self.adopted.add((".".join(e.path), dtype))
        if (literal := self.typed_literal(e, dtype, node)) is not None:
            return literal
        if isinstance(e, Select) and (have.is_py or have == PY_COMPLEX):
            then, orelse = self.coerce(e.then, dtype, node), self.coerce(e.orelse, dtype, node)
            return Select(retype(e.type, dtype), e.cond, then, orelse, span=e.span)
        return self.checked(Cast(retype(e.type, dtype), e, span=e.span))

    def type_first_use(self, e: Expr, have: Dtype, dtype: Dtype) -> None:
        """Capture again when a literal local in `e` meets its first typed use, `dtype`, outside an index."""
        if not have.is_py or dtype.is_py or self.indexing:
            return
        kind = PY_INT if dtype.is_int else PY_FLOAT if dtype.is_float else None
        for v in nested(e):
            if (
                isinstance(v, Var)
                and v.name in self.literal_vars
                and v.dtype == kind
                and v.span not in self.local_types
            ):
                raise LocalType(v.span, self.holding(v.name, dtype))

    def holding(self, name: str, dtype: Dtype) -> Dtype:
        """`dtype` widened within its signedness until it holds every literal the local `name` was given.

        So `state = 0xFFFFFFFF` that first meets a byte is a u32."""
        literals = self.literal_vars.get(name, [])
        while dtype.is_int and dtype.bits < 64 and not all(dtype.fits(value) for value in literals):
            dtype = canonical(Dtype(dtype.kind, dtype.bits * 2))
        return dtype

    def typed_literal(self, e: Expr, dtype: Dtype, node: ast.AST | Span) -> Expr | None:
        """An untyped literal as the element type `dtype`, or None for any other value."""
        have = e.dtype
        if isinstance(e, Const) and have.is_py:
            return self.literal_as(e, dtype, node)
        if have != PY_COMPLEX or isinstance(e, Select):
            return None
        lifted = self.lifted_complex(e, dtype, node) if dtype.is_complex else None
        if lifted is None:
            raise self.error(node, f"a complex literal cannot be a {dtype} value: write the real number it stands for")
        return lifted

    def literal_as(self, e: Const, dtype: Dtype, node: ast.AST | Span) -> Const:
        """A Python literal as the element type `dtype`."""
        if (reason := (dtype.part or dtype).literal_error(e.value)) is not None:
            raise self.error(node, reason, ConstantOverflowError)
        if isinstance(e.value, MathConstant) and dtype.is_float:
            return Const(dtype, e.value.rounded(dtype), span=e.span)
        return Const(dtype, float(e.value) if dtype.is_float or dtype.is_complex else int(e.value), span=e.span)

    def exact(self, e: Expr, type: ValueType, node: ast.AST, what: str) -> Expr:
        """Implicit conversion: a literal or a Python int adopts the type, and a value that it holds widens."""
        have = e.dtype
        if e.type == type:
            return e
        if isinstance(e, Const) and e.dtype.kind is Kind.PY_FLOAT and isinstance(type, Dtype) and type.is_int:
            return self.literal_as(e, type, node)
        adopts = isinstance(type, Dtype) and self.arith.common(have, type) == type
        if isinstance(type, Dtype) and (adopts or (have == PY_COMPLEX and type.is_complex)):
            return self.coerce(e, type, node)
        remedy = f": convert it with .to(T.{type})" if isinstance(type, Dtype) else ""
        if type == U1:
            remedy = ": test it, as in `!= 0`, or hold it in an i32"
        raise self.error(
            node,
            f"cannot use {e.type if isinstance(e.type, Dtype) else f'{have} tile'} as {what} of type {type}{remedy}",
        )

    def absent_read(self, node: ast.AST) -> CaptureError:
        """The refusal of a read of an optional operand that this call left as None."""
        text = ast.unparse(node)
        return self.error(node, f"`{text}` is None in this call: read it under `if {text} is not None:`")

    def owned_in_range(self, index: Expr, extent: Expr) -> bool:
        """Whether `index` is the item of a `for i in items(n)` loop whose `n` is the extent."""
        return any(var == index and bound == extent for bound, var, _ in self.item_loops)

    def held(self, expr: Expr) -> Expr:
        """The operation `expr` with each operand held in a variable, which its checks and it read once."""
        match expr:
            case Binary(lhs=lhs, rhs=rhs):
                return replace(expr, lhs=self.temporary(lhs), rhs=self.temporary(rhs))
            case Cast(operand=operand) | Bitcast(operand=operand) | Unary(operand=operand):
                return replace(expr, operand=self.temporary(operand))
        return expr

    @staticmethod
    def has_effect(value: Expr) -> bool:
        """Whether a second evaluation of `value` repeats an effect, as an atomic's or an mbarrier arrival's."""
        return any(
            isinstance(e, Atomic)
            or (isinstance(e, Intrinsic) and not is_elementwise(e) and operation.is_impure(e.name))
            for e in nested(value)
        )

    def is_changing(self, value: Expr) -> bool:
        """Whether a second evaluation of `value` may give another one."""
        return self.has_effect(value) or any(isinstance(e, Load) for e in nested(value))

    def temporary(self, expr: Expr) -> Expr:
        """`expr` held in a variable, so each check and the operation read it once.

        A leaf stays itself, and so does pure index arithmetic, whose shape the passes that prove accesses and tiles
        read."""
        if isinstance(expr, Var | Const | Param | Dim) or (isinstance(expr, Intrinsic) and not expr.args):
            return expr
        if (self.indexing or expr.shape) and not self.has_effect(expr):
            return expr
        var = Var(expr.type, self.fresh("checked"), span=expr.span)
        self.locals[var.name] = var
        self.out.append((TileAssign if expr.shape else Assign)(var, expr, span=expr.span))
        self.held_params[var.name] = self.entry_params(expr)
        if not expr.shape and not self.is_changing(expr):
            self.meanings[var.name] = expr
        if self.is_count(expr):
            self.launch_counts.add(var.name)
        return var

    def held_call(self, node: ast.Call, *values: Expr) -> ast.Call:
        """The call `node` on values already captured, each held under a name so the call reads it once."""
        return located(ast.Call(node.func, [self.held_operand(value, node) for value in values], []), node)

    def counts_passes(self, value: Expr) -> bool:
        """Whether a number is worked out from the index of a loop."""
        found = [each.name for each in nested(value) if isinstance(each, Var)]
        if any(name in self.owned or name in self.passing for name in found):
            return True
        return any(self.counts_passes(self.meanings[name]) for name in found if name in self.meanings)

    def numbered(self, op: Op, value: Expr, other: Expr, node: ast.AST) -> Expr:
        """`value` as the number 0 or 1 where it is a flag in arithmetic, as Python's `bool` is.

        It takes the type of the number it meets, and i32 where it meets none."""
        mine, theirs = value.dtype, other.dtype
        if mine not in FLAGS or op in LOGICAL or (op in COMPARISONS and theirs in FLAGS):
            return value
        if isinstance(value, Const):
            return Const(PY_INT, int(value.value), span=value.span)
        holds = theirs.bits > 1 and (theirs.is_int or theirs.is_float)
        return self.convert(theirs if holds else I32, value, node)

    def counted(self, value: Expr, other: Expr) -> Expr:
        """`value` as a signed integer where it is a count meeting one, or meeting a run-time Python int."""
        partner = other.dtype
        signed = partner.kind is Kind.SINT and partner.bits >= 32
        unsigned_literal = isinstance(other, Const) and isinstance(other.value, int) and other.value >= 0
        if value.dtype != U32 or not (signed or (partner == PY_INT and not unsigned_literal)):
            return value
        return Cast(partner if signed else I32, value, span=value.span) if self.is_count(value) else value

    def is_count(self, value: Expr) -> bool:
        """Whether `value` is a launch count, a non-negative integer a launch bounds."""
        match value:
            case Cast(operand=operand) if value.dtype.kind is not Kind.SINT or value.dtype.bits >= I32.bits:
                return self.is_count(operand)
            case Binary(op=Op.ADD | Op.MUL | Op.DIV | Op.MOD, lhs=lhs, rhs=rhs):
                return self.is_count(lhs) and self.is_count(rhs)
        return self.counts_alone(value)

    def counts_alone(self, value: Expr) -> bool:
        """Whether `value` is a count alone: a launch index, a local of one, an extent or a literal >= 0."""
        return (
            (isinstance(value, Intrinsic) and (value.name.startswith(COUNT_AXES) or value.name in COUNT_NAMES))
            or (isinstance(value, Var) and value.name in self.launch_counts)
            or isinstance(value, Dim)
            or (isinstance(value, Const) and type(value.value) is int and value.value >= 0)
        )

    def definition(self, site: Location, name: str) -> tuple[Module, ast.FunctionDef]:
        """The definition of a registered body, read once per capture."""
        if (site, name) not in self.definitions:
            self.definitions[site, name] = operation_source.definition_at(site, name)
        return self.definitions[site, name]

    def definition_of_function(self, function: FunctionType) -> tuple[Module, ast.FunctionDef]:
        if function not in self.sites:
            self.sites[function] = location_of(function)
        return self.definition(self.sites[function], function.__name__)

    def local_result(self, name: str, value: Expr, result: Binding | None) -> Binding | None:
        """The result of a helper whose tile argument `name` became a local, read as it where elementwise."""
        if not isinstance(result, Expr) or not mentions(result, name):
            return result
        if reads_elementwise(result, name):
            return Local(result.type, name, value, result, span=result.span)
        return substitute(result, name, value)

    def site(self, node: ast.AST | Span) -> Span:
        """Where a node or a span of the kernel is written."""
        return node if isinstance(node, Span) else self.module.span(node)

    def arguments(
        self, node: ast.Call, required: tuple[str, ...], optional: tuple[str, ...] = ()
    ) -> dict[str, ast.expr]:
        """The arguments of a call by parameter name: positional ones first, then keywords."""
        names, callee = (*required, *optional), ast.unparse(node.func)
        if len(node.args) > len(names):
            raise self.error(node, f"`{callee}` takes at most {len(names)} arguments ({', '.join(names)})")
        given = dict(zip(names, node.args, strict=False))
        for keyword in node.keywords:
            if keyword.arg not in names or keyword.arg in given:
                raise self.error(keyword.value, f"unexpected argument `{keyword.arg}` to `{callee}`")
            given[keyword.arg] = keyword.value
        if missing := [name for name in required if name not in given]:
            raise self.error(node, f"`{callee}` is missing {', '.join(missing)}")
        return given

    def call_type(self, node: ast.Call) -> TypeVal:
        args = self.arguments(node, ("value",))
        return TypeVal(self.expr(args["value"]).dtype)

    def call_int(self, node: ast.Call) -> Expr:
        args = self.arguments(node, ("value",))
        return self.convert(PY_INT, self.expr(args["value"]), node)

    def held_operand(self, value: Expr, node: ast.AST) -> ast.Name:
        """A value under a fresh name, so that an argument node can name it. It emits no statement."""
        name = self.fresh("_operand")
        self.env[name] = value
        return located(name_read(name), node)

    def refuse_owned(self, name: str, node: ast.AST) -> None:
        """Refuse to rebind the item of an `items(n)` loop around the statement, which the loop owns."""
        if isinstance(found := self.env.get(name), Var) and found.name in self.owned:
            raise self.error(
                node,
                f"`{name}` is the item of `for {name} in items(...)` and cannot be assigned: the loop owns it; "
                "bind the value to a new name",
            )

    def own(self, name: str, kind: ValueType, node: ast.AST) -> Var:
        """Declare the local that holds `name`, noted as its own where the function binds the name again."""
        var = self.declare(name, kind, node)
        if self.assigned[name] > 1:
            self.owners[var.name] = name
        return var

    @contextmanager
    def under(self, *conditions: Expr) -> Generator[None]:
        """Capture code that runs only where `conditions` hold, noted on the path of its collectives."""
        self.guards.extend(conditions)
        try:
            with self.scope("branch"):
                yield
        finally:
            del self.guards[len(self.guards) - len(conditions) :]

    @contextmanager
    def scope(self, kind: str) -> Generator[None]:
        """Capture code of a runtime `kind`, a branch or a loop body, which runs on one path or in one pass.

        A register sequence bound inside ends with it, keeping the entry ints a branch's conditions read: a launch that
        supplies them by value folds the branch, and the sequence lives on."""
        entry = dict(self.env)
        self.sequences.active.append((kind, entry))
        try:
            yield
        finally:
            self.sequences.active.pop()
            guards = self.guards if kind == "branch" else []
            entries = tuple(dict.fromkeys(name for guard in guards for name in self.entry_params(guard)))
            for name in [n for n, value in self.env.items() if n not in entry and isinstance(value, Seq)]:
                del self.env[name]
                self.sequences.ended[name] = (kind, entries)

    def names_here(self) -> tuple[dict[str, str], set[str]]:
        """The names that may be unbound at this place, and all those that have a value."""
        return dict(self.maybe_unbound), set(self.env)

    def new_error(self, node: ast.Raise, exc: ast.expr) -> Raise:
        """`raise C(args)`, or `raise C`."""
        if isinstance(exc, ast.Call):
            if exc.keywords or any(isinstance(argument, ast.Starred) for argument in exc.args):
                raise self.error(exc, f"`{ast.unparse(exc)}`: {PAYLOAD_RULE}")
            callee, arguments = exc.func, exc.args
        else:
            callee, arguments = exc, []
        cls = self.exception_class(callee)
        return self.raise_site(cls, self.module.span(node), [self.payload(argument) for argument in arguments])

    def payload(self, node: ast.expr) -> Payload:
        """One argument of a raise: a constant str, an f-string as a message over its scalars, or a scalar."""
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return Message.constant(node.value), ()
        if isinstance(node, ast.JoinedStr):
            scalars = [self.scalar(part.value) for part in node.values if isinstance(part, ast.FormattedValue)]
            try:
                message = Message.of(node, [tag for tag, _ in scalars])
            except MessageFormatError as error:
                raise self.error(node, str(error)) from error
            return message, tuple(value for _, value in scalars)
        tag, value = self.scalar(node)
        return tag, (value,)

    def scalar(self, node: ast.expr) -> tuple[Tag, Expr]:
        value = self.binding(node)
        if not isinstance(value, Expr):
            raise self.error(node, f"`{ast.unparse(node)}` cannot be a raise argument; {PAYLOAD_RULE}")
        return self.scalar_tag(value, self.module.span(node)), value

    def scalar_tag(self, value: Expr, span: Span) -> Tag:
        if (tag := payload_tag(value.type)) is None:
            raise CaptureError(span, f"a value of type {value.type} cannot be a raise argument; {PAYLOAD_RULE}")
        return tag

    def raise_site(
        self, cls: type[BaseException], span: Span, payloads: Sequence[Payload], generated: bool = False
    ) -> Raise:
        """The raise of cls at span, its site registered once with a tag per argument."""
        values = tuple(value for _, found in payloads for value in found)
        if (slots := current_settings().errors.slots) < len(values):
            raise CaptureError(
                span, f"this raise passes {len(values)} values, more than errors.slots={slots}: raise it or pass fewer"
            )
        assert self.entry is not None
        kernel, _ = self.entry
        site = self.errors.add(
            kernel=kernel,
            file=span.file,
            line=span.line,
            column=span.col,
            class_id=self.error_classes.register(cls),
            arg_tags=tuple(tag for tag, _ in payloads),
        )
        return Raise(site=site, values=values, span=span, generated=generated)

    def guard(
        self, cond: Expr, cls: type[BaseException], span: Span, *args: Expr | str | Payload, generated: bool = False
    ) -> If:
        """`if cond: raise cls(*args)`, each argument a scalar, constant text or a message with its values."""
        payloads = [self.as_payload(argument, span) for argument in args]
        return If(cond, (self.raise_site(cls, span, payloads, generated=generated),), (), span=span)

    def as_payload(self, argument: Expr | str | Payload, span: Span) -> Payload:
        match argument:
            case str():
                return Message.constant(argument), ()
            case tuple():
                return argument
            case _:
                return self.scalar_tag(argument, span), (argument,)

    def program_errors(self, name: str) -> ProgramErrors | None:
        """The failure transport of the kernel, or None when no raise was captured."""
        if not len(self.errors):
            return None
        slots = current_settings().errors.slots
        return ProgramErrors(kernel=name, classes=self.error_classes, sites=self.errors, slots=slots, tiled=self.tiled)

    def exception_class(self, node: ast.expr) -> type[BaseException]:
        """The exception class a raise names: one the kernel's module defines or imports, else a builtin."""
        if not isinstance(node, ast.Name):
            raise self.error(node, f"`{ast.unparse(node)}` is not a class name; import the class by name")
        found = self.classes.get(node.id) or getattr(builtins, node.id, None)
        if not (isinstance(found, type) and issubclass(found, BaseException)):
            raise self.error(
                node, f"cannot resolve exception class {node.id}; import it at module level of the kernel's file"
            )
        if (reason := self.error_classes.device_reason(found)) is not None:
            raise self.error(node, f"exception class {node.id} cannot be raised on a device: {reason.text}")
        return found

    @contextmanager
    def bindings(self, names: dict[str, Binding]) -> Generator[None]:
        """Bind the names a pattern captures while the block runs, and restore what they shadow."""
        saved = {name: self.env.get(name) for name in names}
        shadowed = {name: self.maybe_unbound.pop(name) for name in names if name in self.maybe_unbound}
        self.env.update(names)
        try:
            yield
        finally:
            for name, value in saved.items():
                if value is None:
                    self.env.pop(name, None)
                else:
                    self.env[name] = value
            self.maybe_unbound.update(shadowed)

    def hold(self, value: Expr, node: ast.AST, name: str) -> ast.Name:
        key = self.fresh(name)
        if isinstance(value, Const):
            self.env[key] = value
        else:
            self.assigned[key] = 1
            self.assign_name(key, value, node, self.module.span(node))
        return located(name_read(key), node)
