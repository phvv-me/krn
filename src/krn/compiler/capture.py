"""Capture: read a kernel from its source, type check it with the design's arithmetic and build the IR.

The builder walks the AST once. Each `visit_*` returns a typed IR expression (or a capture-time binding such as a
tensor, a struct, a slice or a number type) and each `stmt_*` appends IR statements, so the check and the lowering to
IR are one pass and every node keeps the span of the user's text.

Effects by when they run: at capture, `static_assert`, `static_warn`, `match` on facts, constant folding of foldable
`int` and `bool` helpers and `len` of register sequences; on the device, `print`, `assert`, `breakpoint`, `block.sync`,
atomics and stores; never, host I/O, randomness, time and module state (a module variable is refused, since a kernel
is captured from its source and its cache key is that source, `consts` and `dtypes`).
"""

import ast
import builtins
import copy
import dataclasses
import inspect
import logging
import math
import operator
import os
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Generator, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from enum import Enum
from fractions import Fraction
from functools import Placeholder, cache, partial
from itertools import chain
from pathlib import Path
from types import FunctionType, UnionType
from typing import NoReturn, get_args, get_origin

from .. import catalog
from .._internals import delegation, half, operation, operation_source
from .._internals.composites import is_composite
from .._internals.dataclass import node
from .._internals.floats import float_if_exact
from .._internals.math_constant import MathConstant
from .._internals.operation import Aligned as AlignedLowering
from .._internals.operation import Built as BuiltLowering
from .._internals.operation import Key as OperationKey
from .._internals.records import Message, MessageFormatError, Tag
from ..errors import (
    CaptureError,
    ConstantOverflowError,
    ConstantShiftError,
    ConstantValueError,
    ConstantZeroDivisionError,
    EinError,
    MethodNotImplemented,
    PerformanceWarning,
    PrecisionWarning,
    Span,
    TargetError,
    UnknownName,
)
from ..exceptions.device_safe import PAYLOAD_RULE
from ..exceptions.program import ProgramErrors
from ..exceptions.sites import ArgTag, ErrorSiteTable
from ..exceptions.table import ErrorClassTable
from ..exceptions.transport import slots_for
from ..facts.targets import REDUCTION_WARP, Feature, Target, all_targets, kernel_facts
from ..frontend import reductions
from ..frontend.atomic import (
    ORDER_SENSITIVE,
    AtomicOp,
    MemoryScope,
    Strategy,
    check_atomic,
    default_scope,
    plan,
)
from ..frontend.blocks import BLOCK_TEMPLATES, BlockKind, BlockTemplate, pure_name
from ..frontend.ein import REDUCTIONS, Elementwise, is_reduction, parse, solve
from ..frontend.ein import is_elementwise as combines
from ..frontend.memory import PingPong, Schedule, Space, Uniform, WarpSpecialized
from ..frontend.records import AUTO
from ..frontend.tensor import Tensor
from ..frontend.tile import Tile
from ..runtime.settings import current_settings, retained
from ..types.info import info
from ..types.numbers.floating import Accumulator, FloatingPoint, Selector, cfp, widens_to
from ..types.numbers.integer import sint, uint
from ..types.numbers.rational import frac
from ..types.rounding import Rounding
from . import branch_returns, loop_exits, tabled
from . import narrow as narrow_floats
from .admission import shared_array_bytes
from .arithmetic_spec import ArithmeticSpec, Family, Format
from .binding import BindingError, Source, assign, default_values, parameters, unsupported_call
from .blocks import DeclaredTile, alias_refusal, is_library, tile_annotation
from .bounds import unbounded_reason
from .checks import Check, Checks, has_invalid_lane
from .comprehension import lower_returned_comprehension
from .contract import NumericContract, ReductionOrder, Reproducibility
from .dtypes import (
    BF16,
    C32,
    C64,
    COMPLEX,
    F16,
    F32,
    F64,
    F128,
    FLOAT_OF,
    HALF,
    I32,
    I64,
    PY_BOOL,
    PY_COMPLEX,
    PY_FLOAT,
    PY_INT,
    Q64,
    STORED_COMPLEX,
    SUB_BYTE_INTEGERS,
    TOKEN,
    U1,
    U32,
    U64,
    Arithmetic,
    Dtype,
    Kind,
    Sketch,
    as_dtype,
    complex_of,
    denominator_of,
    from_sketch,
    is_sketch_type,
    part_of,
    to_sketch,
)
from .elementwise import fold_locals
from .exits import Join, check_exits
from .fold import fold as fold_expr
from .fold import operations
from .ir import (
    LIBM_PREFIX,
    Access,
    Accumulate,
    Arange,
    Assign,
    Atomic,
    Binary,
    Bitcast,
    BlockBody,
    Blocked,
    Breakpoint,
    Capture,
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
    Fallback,
    Fill,
    Fn,
    For,
    FragmentRead,
    FromFragment,
    Handle,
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
    Reverse,
    Route,
    Scan,
    ScanOp,
    Select,
    Serves,
    SingleBlock,
    SliceExpr,
    SliceType,
    Step,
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
    WholeWarps,
    describe,
    first_boundary,
    is_elementwise,
    mentions,
    reads_elementwise,
    ring_reads,
    substitute,
    substitute_statements,
    tile_shape,
)
from .lanes import Layout, LayoutKind, OwnershipError, exchange_layout, lane_map
from .layout import RING_NAME, SwizzleError, ring_layout
from .lifetime import check_shared_lifetime
from .matrix import FP8, pipeline_stages
from .memory_model import Scope
from .narrow import PRODUCT_REFUSED, is_narrow, refuse_product
from .numerics import (
    denormal_message,
    float64_refusal,
    float128_refusal,
    portable_refusal,
    refuse_float64,
    refuse_float128,
)
from .performance import warn_once
from .returns import (
    ALLOCATIONS,
    HELPER_ALLOCATION,
    HOST_FACTORIES,
    HOST_FACTORY,
    RETURNED_ALLOCATION,
    ReturnedArray,
    ReturnGrammar,
    is_shape,
)
from .signature import Signature, effects_of, group_of, signature_of
from .source import (
    KERNEL_DECORATORS,
    FieldDef,
    FuncOrClass,
    Location,
    Module,
    Role,
    StructDef,
    decorators,
    foldable,
    location_of,
)
from .space import ITEM_GRID, expressions, iteration_space, joins, joins_value, nested, synchronizes
from .touched import note as note_touched
from .validity import children, lane_exchange, walk
from .wellformed import runs_a_pass
from .whole_array import WHOLE_ARRAY_INDEX, lower_whole_array_return

log = logging.getLogger(__name__)

type Number = int | float
type ConstValue = Sketch | Schedule  # a Const field: a number, AUTO, a type, a selector or a schedule
type ConstValues = Mapping[str, Mapping[str, ConstValue]]
type Payload = tuple[ArgTag, tuple[Expr, ...]]  # one raise argument: its record tag, and the scalar values it writes
HOST_MODULE = "krn.runtime.host"  # the module a kernel may not name: its host-only objects are refused by name
BLOCK_SHARE_DENOMINATOR = 1000  # the largest denominator a float block share is read with, so 1/3 reads as 1/3
SHAPE_STEPS = frozenset({"pad", "reshape", "unfold", "repeat"})  # the subscripted steps that change a tile's shape
WHOLE_REDUCTIONS = frozenset({"sum", "prod", "mean", "max", "min"})  # the reductions of a whole tensor in a kernel
LAYOUT_ORDERS = {"blocked": LayoutKind.BLOCKED, "cyclic": LayoutKind.CYCLIC}  # contiguous runs or round-robin lanes
BOUND_WORDS = {  # a bound in an error
    "FloatingPoint": "float",
    "fp": "float",
    "Integer": "integer",
    "Ordered": "integer or float",
    "N": "natural (unsigned integer)",
    "Z": "integer",
    "R": "real (float or integer)",
    "C": "complex, float or integer",
    "B": "boolean",
}
PACKED_ROWS = {Op.ADD: "vadd", Op.SUB: "vsub", Op.EQ: "vcmpeq", Op.NE: "vcmpne"}
# the operators of a float of 8 bits or fewer, each by the name of its table (`krn.compiler.tabled`)
TABLED_OPERATORS = {
    Op.ADD: "add", Op.SUB: "sub", Op.MUL: "mul", Op.DIV: "div",
    Op.LT: "lt", Op.LE: "le", Op.GT: "gt", Op.GE: "ge", Op.EQ: "eq", Op.NE: "ne",
}  # fmt: skip
TABLED_COMPLEX = frozenset({Op.ADD, Op.SUB, Op.MUL, Op.DIV, Op.EQ, Op.NE})  # those of a complex value
ELEMENTWISE_OPERATORS = {"add": Op.ADD, "subtract": Op.SUB, "multiply": Op.MUL}  # the tile operators of `Tile.ein`
ORDERED_ROWS = {Op.LT: "lt", Op.LE: "le", Op.GT: "gt", Op.GE: "ge"}
MAX_TRY_DEPTH = 4  # Proposed: each depth holds one set of pending-record registers in the lowered kernel
UNBOUND_READS = {  # why a name bound only on some paths may be unbound, and the fix, by the kind that binds it so
    "branch": ("only one path of a runtime branch assigns it", "assign it before the branch"),
    "loop": ("the loop may run no pass", "assign it before the loop"),
    "try": ("a `try` body may raise before it assigns the name", "assign it before the try"),
    "target": ("a runtime loop sets its variable only when a pass runs", "read the variable inside the loop"),
}


def payload_tag(value: ValueType) -> Tag | None:
    """The record tag of a scalar a raise passes, or None when a record cannot hold it (tensors, tiles, packed)."""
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


def packed_row(op: Op, dtype: Dtype) -> str | None:
    """The SIMD row of a lane-wise operation on a packed word, or None when packed words do not have the operation.
    Float lanes have no SIMD row here, so an f16x2 word never reads as integer lanes."""
    if dtype.lane is None or not dtype.lane.is_int:
        return None
    if op in ORDERED_ROWS:
        stem = f"vcmp{ORDERED_ROWS[op]}{'s' if dtype.lane.kind is Kind.SINT else 'u'}"
    elif op in PACKED_ROWS:
        stem = PACKED_ROWS[op]
    else:
        return None
    return f"simd.{stem}{dtype.lanes}"


@dataclass(eq=False, slots=True)
class TensorVal:
    ref: TensorRef


@dataclass(eq=False, slots=True)
class StructVal:
    definition: StructDef
    fields: dict[str, Binding]
    types: dict[str, Dtype]


def fixed_kinds(e: Expr) -> frozenset[LayoutKind]:
    """The lane layouts that the elements of a tile expression are fixed in. A relayout, a fragment or a variable fixes
    them, and an elementwise step passes on the layouts of its tile operands, since it computes each element where its
    operands sit. Any other step produces elements that every layout can hold, so it fixes none."""
    match e:
        case Relayout(layout=layout) | FromFragment(layout=layout):
            return frozenset({layout.kind})
        case Var(type=TileType(layout=kind)):
            return frozenset({kind})
        case Local(value=value, body=body):
            return fixed_kinds(value) | fixed_kinds(body)
        case Binary() | Bitcast() | Unary() | Truncate() | Cast() | Select() | Math():
            return frozenset().union(*(fixed_kinds(child) for child in children(e) if isinstance(child.type, TileType)))
        case Intrinsic() if is_elementwise(e):
            return frozenset().union(*(fixed_kinds(child) for child in children(e) if isinstance(child.type, TileType)))
        case _:
            return frozenset()


def lambda_definition(node: ast.Lambda) -> ast.FunctionDef:
    """A `lambda` as a local `def` whose body is one `return`."""
    body = ast.copy_location(ast.Return(value=node.body), node.body)
    return ast.copy_location(
        ast.FunctionDef(name="lambda", args=node.args, body=[body], decorator_list=[], returns=None, type_params=[]),
        node,
    )


@dataclass(frozen=True, kw_only=True)
class BoundScalar:
    """A number a partial binds to a kernel argument: the body reads it as the constant a call would pass, of a Python
    kind (PY_BOOL, PY_INT or PY_FLOAT) or of the typed scalar's dtype."""

    value: Number
    dtype: Dtype


@dataclass(frozen=True, kw_only=True)
class BoundTensor:
    """A tensor a partial binds to a kernel argument: a runtime operand of the launch, named `name` in the entry."""

    name: str


type BoundArgument = BoundScalar | BoundTensor


@dataclass(frozen=True, kw_only=True)
class Callee:
    """A kernel passed as the argument `param`: the `@kernel` definition at `path` under `name`, and the arguments a
    partial binds to it, positional ones in order (None for a placeholder) then keywords. Its identity is this value."""

    param: str
    path: Path
    name: str
    args: tuple[BoundArgument | None, ...] = ()
    keywords: tuple[tuple[str, BoundArgument], ...] = ()

    def operands(self) -> tuple[str, ...]:
        """The names of the tensor operands the partial binds, in parameter order."""
        bound = (*self.args, *(value for _, value in self.keywords))
        return tuple(argument.name for argument in bound if isinstance(argument, BoundTensor))


@node
class FunctionVal:
    """A function as a value. A local `def` or `lambda` keeps the scope it was defined in, which its body reads at
    each call, so the enclosing names are late-bound as in Python. A kernel argument carries the values its partial
    binds, `None` for a placeholder."""

    module: Module
    definition: ast.FunctionDef
    enclosing: Mapping[str, Binding] | None = dataclass_field(default=None, compare=False)
    args: tuple[Binding | None, ...] = ()
    keywords: tuple[tuple[str, Binding], ...] = ()

    def signature(self, types: Mapping[str, Dtype]) -> Signature:
        """The declared types and effects of this function, for a call made where `types` binds the type parameters."""
        return signature_of(self, types)

    def callee(self, name: str) -> FunctionVal | None:
        """The device function a call to `name` in this body reaches: a `def` of the body, a `lambda` assigned to a name
        of the body, a local function of the scope it was defined in, or a function of its module. A parameter is not
        one of these, so its call is opaque."""
        for statement in self.definition.body:
            if isinstance(statement, ast.FunctionDef) and statement.name == name:
                return FunctionVal(self.module, statement, self.enclosing)
            if (
                isinstance(statement, ast.Assign)
                and isinstance(statement.value, ast.Lambda)
                and any(isinstance(target, ast.Name) and target.id == name for target in statement.targets)
            ):
                return FunctionVal(self.module, lambda_definition(statement.value), self.enclosing)
        if isinstance(bound := (self.enclosing or {}).get(name), FunctionVal):
            return bound
        if (found := self.module.lookup(name)) and isinstance(found[1], ast.FunctionDef):
            return FunctionVal(found[0], found[1])
        return None


class OperationVal:
    """A `krn.math` function held by a name or a parameter: a call of the name is a call of the function, expanded
    where it is made, so a helper that receives it is specialized by its identity. A plain class, since a checker
    reads a function-typed field of a record as a method."""

    def __init__(self, operation: FunctionType) -> None:
        self.operation = operation


@node
class CallSpan(Span):
    """The original source position plus the inline expansion that reached it."""

    callers: tuple[Span, ...]


@node
class TypeVal:
    """A number type known at capture: `T.f16`, a selector resolved for the target, `a.dtype`, a `Const` field."""

    dtype: Dtype


@node
class Packed:
    """Several values from one call, for unpacking: `rows, cols = block.tile(bm, bn)`."""

    items: tuple[Expr, ...]


@node
class Seq:
    """A list or tuple of a fixed length: each item a constant or a register that holds a snapshot, never storage.

    name: "list" or "tuple", which only decides what `+` may join.
    """

    items: tuple[Binding, ...]
    name: str


@node
class Stride:
    """The elements of a `range`: `count` values from `first` in signed constant steps (count is 0 when empty)."""

    first: Expr
    step: int
    count: Expr


@node
class TargetVal:
    """`target` as a `match` subject: the hardware of the capture, tested by family with class patterns."""

    target: Target


@node
class EnumVal:
    """A member of a krn enum known at capture, such as `target.matrix_unit`: a `match` subject or pattern, and an
    operand of `==`, which folds to a constant."""

    member: Enum


@node
class Auto:
    """`AUTO`: the compiler chooses, which on a target without the mechanism means nothing."""


AUTO_VALUE = Auto()


@node
class ScheduleVal:
    """A schedule held by a configuration field: `pipelined` checks it as it checks a spelled schedule."""

    schedule: Schedule


@dataclass(slots=True)
class Weak:
    """A local whose every value so far is a bare literal: it takes the type of the first typed value it meets.

    `sites` are the statements that set it, so that they can be rewritten when the type is known, and `read` says
    whether it was used before that, in which case its type was already needed and cannot change."""

    sites: list[tuple[list[Stmt], int]]
    read: bool = False


@node
class Consumer:
    """The `for` loop that iterates an inlined generator: the scope its body runs in, and what it binds and does."""

    env: dict[str, Binding]
    module: Module
    types: dict[str, Dtype]
    target: ast.expr
    body: list[ast.stmt]
    outer: Consumer | None
    frames: tuple[ast.FunctionDef, ...]  # the functions being expanded where the loop is, which its body runs in
    unbound: dict[str, str]  # the names unbound on some path where the loop is, by the kind that leaves them so


type Held = (
    TensorVal
    | StructVal
    | FunctionVal
    | OperationVal
    | TypeVal
    | Packed
    | Auto
    | ScheduleVal
    | Seq
    | TargetVal
    | EnumVal
)
type Binding = Expr | Held
WHAT: dict[type, str] = {
    TensorVal: "a tensor",
    StructVal: "a struct",
    TypeVal: "a type",
    Packed: "several values",
    Auto: "AUTO",
    ScheduleVal: "a schedule",
    Seq: "a sequence",
    TargetVal: "a target",
    EnumVal: "an enum member",
    FunctionVal: "a device function",
    OperationVal: "a krn.math function",
}


UNROLL_LIMIT = 256
GRID_BARRIER_INSTEAD = (
    "the CPU target has no cooperative launch, so no grid barrier can wait for every block; capture the kernel for a "
    "GPU target, whose cooperative launch schedules every block together"
)
FIXED_SEQUENCE = "a register sequence is fixed at capture: build a new one (`xs = [*xs, v]`)"
CAUGHT_TILE_FAILURE = "a handler cannot catch a lane's deferred tile failure; move it out of the try"
FINALLY_TILE_FAILURE = (
    "a try with only a finally block cannot hold a lane's deferred tile failure yet; move the checked operation out of "
    "the try"
)
NO_ACTIVE_ERROR = Message.constant("No active exception to reraise")  # the text CPython gives an empty bare raise

CELLS = (
    ("thread", "index"),
    ("block", "index"),
    ("block", "dim"),
    ("grid", "dim"),
    ("cluster", "dim_blocks"),
    ("cluster", "block_index"),
)


@node
class IntrinsicSpec:
    dtype: Dtype | None  # None: the type of the first argument
    required: tuple[str, ...] = ()
    optional: tuple[str, ...] = ()
    types: tuple[Dtype, ...] = ()
    default_width: int = 0  # the `width` a call leaves out; 0 is the target's warp

    @property
    def parameters(self) -> tuple[str, ...]:
        return (*self.required, *self.optional)

    @property
    def mask(self) -> int | None:
        return self.parameters.index("mask") if "mask" in self.parameters else None


VENDORS = {"krn.lang.apple": "apple", "krn.lang.nv.instructions": "nv"}  # the modules of pinned vendor instructions

# Composed collectives: `block.sum` has no instruction, so capture inlines the kernel of `cg` that spells it with
# shuffles (`cg.block_sum`), which then lowers wherever the target has shuffles.
COMPOSED_COLLECTIVES = {
    "block.sum": "block_sum",
    "block._max": "block_max",  # the block combine of a whole-tensor max, private to `x.max()`
    "block._min": "block_min",
    "block._prod": "block_prod",
}
# Under canonical numerics on a host, `block.sum` is the staged tree of `host_block_sum`: its one-lane warp has no
# shuffles to fold the 32-lane tree with.
HOST_COMPOSED = {"block.sum": "host_block_sum"}
COLLECTIVE_FILE = Path(__file__).resolve().parents[1] / "frontend" / "groups" / "cg.py"
# The kernels of a conversion with a rounding mode, by the side each rounds to: a float made whole, a float that
# becomes another float, and an integer that becomes a float.
ROUNDED_FILE = Path(__file__).resolve().parents[1] / "math" / "rounded_conversions.py"
WHOLE = {
    Rounding.DOWN: "whole_down",
    Rounding.UP: "whole_up",
    Rounding.NEAREST: "whole_even",
    Rounding.AWAY: "whole_away",
}
NARROWED = {Rounding.DOWN: "float_down", Rounding.UP: "float_up", Rounding.ZERO: "float_inward"}
SIDES = {"rd": Rounding.DOWN, "ru": Rounding.UP, "rz": Rounding.ZERO}  # the side a directed function's name ends in
COUNTED = {Rounding.DOWN: "counted_down", Rounding.UP: "counted_up", Rounding.ZERO: "counted_inward"}

INTRINSICS = {
    "cluster.block_rank": IntrinsicSpec(U32),
    "cluster.num_blocks": IntrinsicSpec(U32),
    "cluster.sync": IntrinsicSpec(U32),
    "cluster.arrive": IntrinsicSpec(U32),
    "cluster.wait": IntrinsicSpec(U32),
    "grid.thread_rank": IntrinsicSpec(U64),
    "grid.num_threads": IntrinsicSpec(U64),
    "grid.block_rank": IntrinsicSpec(U32),
    "grid.num_blocks": IntrinsicSpec(U32),
    "block.thread_rank": IntrinsicSpec(U32),
    "block.num_threads": IntrinsicSpec(U32),
    **{f"{scope}.{field}.{axis}": IntrinsicSpec(U32) for scope, field in CELLS for axis in "xyz"},
    "warp.size": IntrinsicSpec(PY_INT),
    "warp.lane": IntrinsicSpec(U32),  # where a thread is needs no hardware; talking to the other lanes does
    "warp.index": IntrinsicSpec(U32),
    **{
        f"warp.{name}": IntrinsicSpec(None, ("x", second), ("width", "mask"))
        for name, second in (
            ("shfl", "src"),
            ("shfl_up", "delta"),
            ("shfl_down", "delta"),
            ("shfl_xor", "lane_mask"),
        )
    },
    "warp.ballot": IntrinsicSpec(U64, ("predicate",), ("mask",)),
    **{
        f"warp.reduce_{name}": IntrinsicSpec(None, ("x",), ("mask",), types=(I32, U32))
        for name in ("add", "min", "max", "and", "or", "xor")
    },
    **{f"warp.{name}": IntrinsicSpec(U1, ("predicate",), ("mask",)) for name in ("all", "any", "eq")},
    **{f"warp.{name}": IntrinsicSpec(U64, ("x",), ("mask",)) for name in ("match_any", "match_all")},
    "warp.active_mask": IntrinsicSpec(U64),
    **{f"warp.lanemask_{suffix}": IntrinsicSpec(U64) for suffix in ("lt", "le", "eq", "ge", "gt")},
    "warp.sync": IntrinsicSpec(U32, (), ("mask", "width"), default_width=1),
    "block.sync": IntrinsicSpec(U32),
    "block.count": IntrinsicSpec(U32, ("predicate",)),
    "block.all": IntrinsicSpec(U1, ("predicate",)),
    "block.any": IntrinsicSpec(U1, ("predicate",)),
    "grid.sync": IntrinsicSpec(U32),
    **{f"thread.fence_{scope}": IntrinsicSpec(U32) for scope in ("block", "device", "system")},
    **{f"thread.fence_acq_rel_{scope}": IntrinsicSpec(U32) for scope in ("block", "device", "system")},
    "thread.fence_proxy_async": IntrinsicSpec(U32),
    "thread.clock": IntrinsicSpec(U32),
    "thread.clock64": IntrinsicSpec(U64),
    "thread.globaltimer": IntrinsicSpec(U64),
}
BINOPS: dict[type[ast.operator], Op] = {
    ast.Add: Op.ADD, ast.Sub: Op.SUB, ast.Mult: Op.MUL, ast.Div: Op.DIV, ast.FloorDiv: Op.DIV, ast.Mod: Op.MOD,
    ast.BitAnd: Op.AND, ast.BitOr: Op.OR, ast.BitXor: Op.XOR, ast.LShift: Op.SHL, ast.RShift: Op.SHR,
}  # fmt: skip
MATCH_FORMS = "literal, dtype, `None`/`True`/`False`, `|`, `as`, `_`, and target classes without arguments"
COMPARES: dict[type[ast.cmpop], Op] = {
    ast.Lt: Op.LT, ast.LtE: Op.LE, ast.Gt: Op.GT, ast.GtE: Op.GE, ast.Eq: Op.EQ, ast.NotEq: Op.NE,
}  # fmt: skip
FOLDS: dict[Op, Callable[[float, float], float | bool]] = {
    Op.ADD: operator.add, Op.SUB: operator.sub, Op.MUL: operator.mul, Op.MOD: operator.mod, Op.AND: operator.and_,
    Op.DIV: lambda a, b: a // b if isinstance(a, int) and isinstance(b, int) else a / b,
    Op.OR: operator.or_, Op.XOR: operator.xor, Op.SHL: operator.lshift, Op.SHR: operator.rshift, Op.LT: operator.lt,
    Op.LE: operator.le, Op.GT: operator.gt, Op.GE: operator.ge, Op.EQ: operator.eq, Op.NE: operator.ne,
    Op.LAND: lambda a, b: bool(a and b), Op.LOR: lambda a, b: bool(a or b),
}  # fmt: skip
INTEGER_ONLY = {Op.AND, Op.OR, Op.XOR, Op.SHL, Op.SHR, Op.MOD}
COMPARISONS = {Op.LT, Op.LE, Op.GT, Op.GE, Op.EQ, Op.NE}
MIRRORED = {Op.LT: Op.GT, Op.GT: Op.LT, Op.LE: Op.GE, Op.GE: Op.LE, Op.EQ: Op.EQ, Op.NE: Op.NE}  # `a < b` is `b > a`
WIDENING = Arithmetic.LOSSLESS  # a comparison of two integers joins them to the common wider type, which never narrows
COMPLEX_OPS = {Op.ADD, Op.SUB, Op.MUL, Op.DIV}  # the operators a complex value takes; the rest wait for their lowering
# the same operators on 2 untyped literals, folded as Python folds them
COMPLEX_FOLDS: dict[Op, Callable[[complex, complex], complex]] = {
    Op.ADD: operator.add, Op.SUB: operator.sub, Op.MUL: operator.mul, Op.DIV: operator.truediv,
}  # fmt: skip
COMPLEX_PARTS = {"real": Fn.REAL, "imag": Fn.IMAG}  # the attributes of a complex value, each a float of its parts
# a fraction is a pair as a complex value is: its numerator is the first part and its denominator the other
RATIONAL_PARTS = {"num": Fn.REAL, "den": Fn.IMAG}
RATIONAL_FILE = Path(__file__).resolve().parents[1] / "math" / "rational_rows.py"
DYADIC_FILE = Path(__file__).resolve().parents[1] / "math" / "core" / "_dyadic.py"  # a float as a fraction
REDUCED_FILES = frozenset({RATIONAL_FILE, DYADIC_FILE})  # their fractions are written in lowest terms
# the rows of a complex value of 2 narrow floats of a byte each, by the operator or the function each serves
STORED_FILE = Path(__file__).resolve().parents[1] / "math" / "stored_rows.py"
STORED_ROWS = {Op.ADD: "total", Op.SUB: "difference", Op.MUL: "product", Op.DIV: "quotient"}
STORED_FUNCTIONS = {"abs": "modulus", "absolute": "modulus", "conj": "conjugate", "conjugate": "conjugate"}
RATIONAL_ROWS = {Op.ADD: "total", Op.SUB: "difference", Op.MUL: "product", Op.DIV: "quotient"}
# a comparison of fractions: the row that answers it, whether its operands change places, whether it is negated
RATIONAL_ORDER = {
    Op.LT: ("less", False, False), Op.GT: ("less", True, False), Op.LE: ("less", True, True),
    Op.GE: ("less", False, True), Op.EQ: ("equal", False, False), Op.NE: ("equal", False, True),
}  # fmt: skip
RATIONAL_TAKES = "they take + - * /, unary - and the comparisons"
COMPLEX_TAKES = "they take + - * /, unary -, == and !=, and have no order"
TARGETS = tuple(Target.of(arch) for arch in ("sm_90a", "gfx942", "apple_m5", "avx512"))
# Names a kernel local may not keep: a local that takes one is renamed. The NVVM printer needs none of them, since its
# own values carry a dot (`%t.4`), which no Python name has.
RESERVED = frozenset({
    "bool", "breakpoint", "float", "format", "hasattr", "int", "min", "print", "range", "reversed", "tuple",
    "np", "wrap", "intrinsic", "checked_int", "cx", "arange_tile", "owners", "read", "write", "async_copy",
    "bulk_copy", "load_tile",
    "store_tile", "tile_valid", "lanes_below", "reduce_valid", "tile_box", "reduce_box", "aligned_box", "meet_boxes",
    "product_box", "rounded_fold", "lane_reduce", "rounding", "any_valid", "logical_valid", "block_any", "block_fold",
    "block_keep", "block_map", "sequential_fold", "pad_tile",
    "repeat_tile", "unfold_tile", "unfold_valid", "conv_tile", "conv_valid", "repeat_box", "conv_box", "unfold_box",
    "reshape_box", "Layout", "LayoutKind", "fragment_read", "from_fragment", "accumulate", "atomic", "show",
    "REDUCE",
    "AtomicOp", "Fn", "Reduction", "BlockRequest", "WarpRequest", "BarrierRequest", "bfloat16",
    *(f"TYPE_{t}" for t in ("i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "int")),
    *(f"TYPE_{t}" for t in SUB_BYTE_INTEGERS),
    "_bx", "_by", "_bz", "_tx", "_ty", "_tz", "_gx", "_gy", "_gz", "_bdx", "_bdy", "_bdz", "_block_id", "_thread_id",
    "_fail", "_reraise", "_block_done", "_barriers", "_cluster", "_visits", "once",
})  # fmt: skip
COMPTIME_BUILTINS = {"range": range, "len": len, "min": min, "max": max, "abs": abs, "int": int}
STDLIB_REPLACEMENTS = {
    "itertools": "use `krn.itertools` (explicit ranges: `pairwise(x, start, stop)`)",
    "functools": "use `krn.functools`",
    "hashlib": "use `krn.hashlib`",
    "operator": "write the operator, or pass a `@kernel` function",
}
ARITHMETIC = {"add": Op.ADD, "sub": Op.SUB, "mul": Op.MUL, "div": Op.DIV}
NORMALIZING = ("softmax", "log_softmax")  # take `axis` and keep the shape
FLOATS = (F32, F64)
PRINTED_FLOATS = (F16, BF16, F32, F64)  # the float types a libm name takes when it prints: the ones its rows name
ELEMENTWISE_METHODS = frozenset({"where"})  # the elementwise methods that are capture's own, not a delegated operation
STEPS = frozenset({*ARITHMETIC, *NORMALIZING, "map", "to", *ELEMENTWISE_METHODS})  # steps that have an in-place twin


def element_dtype(type: ValueType) -> Dtype:
    return type.dtype if isinstance(type, TileType) else type if isinstance(type, Dtype) else PY_INT


def retype(type: ValueType, dtype: Dtype) -> ValueType:
    return TileType(dtype, type.shape) if isinstance(type, TileType) else dtype


def _bit_castable(dtype: Dtype) -> bool:
    """Whether `bitcast` reads the bits of `dtype`: a float of at least 16 bits, or an integer; an 8-bit float is
    not."""
    return (dtype.kind is Kind.FLOAT and dtype.bits >= 16) or dtype.kind in (Kind.UINT, Kind.SINT)


def is_integer(value: Expr) -> bool:
    return isinstance(value.type, Dtype) and (value.type.is_int or value.type == PY_INT)


def type_limit(dtype: Dtype, name: str) -> float | None:
    """The fact `name` of an integer or a float type, as a kernel reads it from the type: `x.dtype.eps`, `D.bits`.

    It is the field of `T.info`: `bits`, `min`, `max`, and for a float `eps`, `tiny` and `resolution`. None for any
    other name or type."""
    return getattr(info(dtype), name, None) if dtype.is_int or dtype.is_float else None


def type_parameter(annotation: ast.expr) -> str | None:
    """The type parameter X of a parameter annotated `type[X]`, whose number type the call passes."""
    match annotation:
        case ast.Subscript(value=ast.Name(id="type"), slice=ast.Name(id=name)):
            return name
    return None


def union_members(annotation: ast.expr) -> list[ast.expr]:
    """The members of an annotation written as a union with `|`, flattened, or the constraints of a type parameter
    written `(c64, c128)`; any other annotation is its own member."""
    if isinstance(annotation, ast.BinOp) and isinstance(annotation.op, ast.BitOr):
        return [*union_members(annotation.left), *union_members(annotation.right)]
    return list(annotation.elts) if isinstance(annotation, ast.Tuple) else [annotation]


def bound_classes(module: Module, members: Sequence[ast.expr]) -> list[Sketch | None]:
    """The classes that the members of a type parameter's bound name, a union flattened into its members."""
    resolved = [module.sketch(member) for member in members]
    return [cls for bound in resolved for cls in (get_args(bound) if isinstance(bound, UnionType) else (bound,))]


def integer_result(module: Module, fn: ast.FunctionDef) -> bool:
    """Whether the return annotation of a function names an integer type, as `ilogb(x) -> i32` does."""
    return fn.returns is not None and any(
        is_sketch_type(found := module.sketch(part)) and from_sketch(found).is_int
        for part in ast.walk(fn.returns)
        if isinstance(part, ast.Name)
    )


def generic_union(fn: ast.FunctionDef, annotation: ast.expr | None) -> bool:
    """Whether an annotation is a union with a member that names a type parameter of `fn`, such as `F | Tile[F, R]`.
    No one dtype resolves such a union, so an argument of it is bound as it is and its type is the one it brings."""
    if annotation is None or len(members := union_members(annotation)) == 1:
        return False
    return any(element_name(member) in generic_names(fn) for member in members)


def python_callable_refusal[C](callee: C, written: str) -> str | None:
    """Why krn does not expand a Python callable that is not a @kernel function, with its way out, or None."""
    if isinstance(callee, FunctionType) and callee.__name__ == "<lambda>":
        return f"`{written}` is a lambda, which krn does not expand: write it as a def decorated with @kernel"
    if isinstance(callee, partial):
        return (
            f"`{written}` is a functools.partial, which krn does not expand: "
            "write a @kernel function that makes the call"
        )
    return None


def adopted_dtype(dtype: Dtype, typed: Dtype | None) -> Dtype:
    """The dtype a Python number takes from the typed operand of its call. A float never takes an integer type, so a
    float literal beside an integer stays a float, and no row of the operation takes it. Beside a complex operand a
    number is the complex value with that real part, and a complex literal takes the complex type."""
    if dtype == PY_COMPLEX and typed is not None and typed.is_complex:
        return typed
    if not dtype.is_py or typed is None or (dtype == PY_FLOAT and not (typed.is_float or typed.is_complex)):
        return dtype
    return typed


def wrap(dtype: Dtype, value: Number) -> Number:
    """The low bits of `value` in `dtype`: a packed word's lanes wrap, and floats stay floats."""
    if dtype.is_float:
        return float(value)
    bits = int(value) & ((1 << dtype.bits) - 1)
    return bits - (1 << dtype.bits) if dtype.kind is Kind.SINT and bits >> (dtype.bits - 1) else bits


def zero_const(dtype: Dtype, span: Span) -> Const:
    """The zero of an element type: 0.0 for a float, 0 otherwise."""
    return Const(dtype, 0.0 if dtype.is_float else 0, span=span)


def impure(node: Expr) -> bool:
    """Whether the node itself has an effect a second evaluation would repeat: an atomic update or a catalog row flagged
    impure, such as a collective or an mbarrier arrival."""
    if isinstance(node, Atomic):
        return True
    return isinstance(node, Intrinsic) and not is_elementwise(node) and operation.is_impure(node.name)


def convert_constant(dtype: Dtype, value: Number, span: Span) -> Number:
    """An explicit conversion of a constant: an integer must fit, and a float truncates toward zero, refusing NaN and
    infinity as the runtime conversion does. A Python integer has no width, so it takes the truncation whole."""
    if dtype.kind is not Kind.PY_INT and not dtype.is_int:
        return wrap(dtype, value)
    if isinstance(value, float) and math.isnan(value):
        raise ConstantValueError(span, "NaN has no integer value")
    if isinstance(value, float) and math.isinf(value):
        raise ConstantOverflowError(span, "infinity has no integer value")
    if dtype.kind is Kind.PY_INT:
        return int(value)
    if not dtype.fits(integer := int(value)):
        raise ConstantOverflowError(span, f"constant {value} does not fit {dtype}")
    return integer


def element_name(annotation: ast.expr | None) -> str | None:
    """`F` in the annotation `Matrix[F, M, K]`, `Vector[F]` or `F`."""
    match annotation:
        case (
            ast.Subscript(slice=ast.Tuple(elts=[ast.Name(id=name), *_]))
            | ast.Subscript(slice=ast.Name(id=name))
            | ast.Name(id=name)
        ):
            return name
    return None


def generic_names(fn: ast.FunctionDef) -> set[str]:
    """The names of the type variables a function declares, such as `F` in `def cbrt[F: FloatingPoint](x: F)`."""
    return {p.name for p in fn.type_params if isinstance(p, ast.TypeVar)}


def own_nodes(fn: ast.FunctionDef | ast.For | ast.While) -> Iterator[ast.AST]:
    """The nodes of `fn` itself, leaving out those of the functions and classes it defines."""
    pending: list[ast.AST] = list(fn.body)
    while pending:
        node = pending.pop()
        yield node
        if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda | ast.ClassDef):
            pending.extend(ast.iter_child_nodes(node))


def own_returns(fn: ast.FunctionDef) -> Iterator[ast.Return]:
    """The `return` statements of `fn`, leaving out those of the functions and classes it defines."""
    return (node for node in own_nodes(fn) if isinstance(node, ast.Return))


def terminates(statements: Sequence[ast.stmt]) -> bool:
    """Whether a block ends its path: a `raise`, `return`, `break` or `continue` among its statements leaves nothing
    after it on that path to bind a name."""
    return any(isinstance(statement, ast.Raise | ast.Return | ast.Break | ast.Continue) for statement in statements)


COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


class NeedsConstant(CaptureError):
    """A value that reads plain int entry arguments reached a place that needs a constant. The launch catches it,
    recaptures with those arguments' values, and keys the values in its cache (W3); nothing else catches it, so it reads
    as the refusal it names. A struct field that feeds such a place is not rescued yet: its refusal stays."""

    def __init__(self, error: CaptureError, entries: tuple[str, ...]) -> None:
        super().__init__(error.span, error.message)
        self.entries = entries


def entry_params(value: Expr) -> tuple[str, ...]:
    """The plain int entry arguments a pure value reads, in order: arithmetic, a cast, a select and a math function
    compute a constant from them, so each one is a candidate for the launch to supply."""
    match value:
        case Param(type=ty, path=path) if ty == PY_INT:
            return (".".join(path),)  # an entry argument, or a field of a struct argument, named `cfg.step`
        case Unary(operand=operand) | Cast(operand=operand):
            return entry_params(operand)
        case Binary(lhs=lhs, rhs=rhs):
            return (*entry_params(lhs), *entry_params(rhs))
        case Select(cond=cond, then=then, orelse=orelse):
            return (*entry_params(cond), *entry_params(then), *entry_params(orelse))
        case Math(args=args):
            return tuple(name for arg in args for name in entry_params(arg))
        case _:
            return ()


def first_store(fn: ast.FunctionDef, name: str) -> ast.Name | None:
    """The earliest store to `name` in the body of `fn` itself, or None: a `Const` parameter must not be stored."""
    stores = [n for n in own_nodes(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) and n.id == name]
    return min(stores, key=lambda n: (n.lineno, n.col_offset), default=None)


@cache
def loop_stored(fn: ast.FunctionDef) -> dict[str, ast.Name]:
    """The names that `fn` stores inside a `for` or `while` body, each with its first such store: a loop carries a name
    from pass to pass. A nested function, lambda or comprehension stores in a scope of its own, so it is not counted."""
    stores: dict[str, ast.Name] = {}
    for loop in own_nodes(fn):
        if isinstance(loop, ast.For | ast.While):
            # a `for` target and a `while` test run once per pass, so a store there is carried from pass to pass too
            head = loop.target if isinstance(loop, ast.For) else loop.test
            nodes = [*own_nodes(loop), *ast.walk(head)]
            comprehended = {id(n) for c in nodes if isinstance(c, COMPREHENSIONS) for n in ast.walk(c)}
            for node in nodes:
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and id(node) not in comprehended:
                    earlier = stores.get(node.id)  # the first store in the text, which the message names
                    if earlier is None or (node.lineno, node.col_offset) < (earlier.lineno, earlier.col_offset):
                        stores[node.id] = node
    return stores


def assigned_names(fn: ast.FunctionDef) -> Counter[str]:
    """How often `fn` assigns each name in its own scope: a local `def`, a `lambda` or a comprehension assigns in a
    scope of its own, so only the names bound outside them count."""
    nested = {id(n) for c in own_nodes(fn) if isinstance(c, COMPREHENSIONS) for n in ast.walk(c)}
    return Counter(
        n.id for n in own_nodes(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) and id(n) not in nested
    )


def outside_block_scope(found: Expr, placeholder: str) -> str | None:
    """What the node `found` of a block map's body is, when it lies outside the scope, or None when it lies inside. The
    body reads the block only, so a tile that is not the placeholder is outside; scalars, elementwise ops and reductions
    over the block's own axes are inside."""
    match found:
        case Var(name=name) if name != placeholder and isinstance(found.type, TileType):
            return f"the tile `{name}`"
        case Reduce(op=op, acc=acc) if op in (Reduction.SUM, Reduction.PROD) and acc.is_int:
            return "an integer sum or product, which a block map does not fold"
        case (
            Var()
            | Const()
            | Param()
            | Dim()
            | Local()
            | Unary()
            | Math()
            | Binary()
            | Bitcast()
            | Cast()
            | Select()
            | Reduce()
        ):
            return None
        case Intrinsic() if is_elementwise(found):
            return None
        case Intrinsic(name=name):
            return f"the call `{name}`"
        case Blocked(template=template):
            return f"the block template `{template}`"
        case Load() | TileLoad():
            return "a read from memory"
    return f"a `{type(found).__name__}`"


def step_name(name: str) -> bool:
    """Whether a method name is a fluent step: one of the name path, or a method of `Tile` that delegates to an
    operation. Without a receiver's type, a name that a tile method delegates stands for a step on any tile."""
    return name in STEPS or delegation.delegate_target(Tile, name) is not None


def names_a_variable(node: ast.expr) -> bool:
    """Whether an expression is a variable, or an in-place call on one: `v` and `v.exp_()` both stand for `v`."""
    match node:
        case ast.Name():
            return True
        case ast.Call(func=ast.Attribute(value=inner, attr=attr)):
            return attr.endswith("_") and step_name(attr.removesuffix("_")) and names_a_variable(inner)
    return False


def names_a_slice(node: ast.expr) -> bool:
    """Whether an expression is a slice of a tensor, or an in-place step on one: `x[r, c]` and `x[r, c].exp_()` both
    stand for that slice, so the step stores back into `x`."""
    match node:
        case ast.Subscript():
            return True
        case ast.Call(func=ast.Attribute(value=inner, attr=attr)):
            return attr.endswith("_") and step_name(attr.removesuffix("_")) and names_a_slice(inner)
    return False


def replace_operand(e: Expr, old: Expr, new: Expr) -> Expr:
    """`e` with the operand `old`, matched by identity, replaced by `new`: how a chain of in-place steps folds into the
    one store of its receiver."""
    if e is old:
        return new
    changed: dict[str, Expr | tuple[Expr, ...]] = {}
    for field in dataclasses.fields(e):
        value = getattr(e, field.name)
        if isinstance(value, Expr):
            changed[field.name] = replace_operand(value, old, new)
        elif isinstance(value, tuple) and value and all(isinstance(item, Expr) for item in value):
            changed[field.name] = tuple(replace_operand(item, old, new) for item in value)
    return _rebuilt(e, changed) if changed else e


def _rebuilt[E: Expr](e: E, changed: dict[str, Expr | tuple[Expr, ...]]) -> E:
    """`e` with the fields `changed` replaced, the node of its own kind."""
    return dataclasses.replace(e, **changed)


def reads_tensor(e: Expr, path: tuple[str, ...], skip: Expr) -> bool:
    """Whether `e` reads the tensor at `path`, one element or a tile, outside its operand `skip`: the receiver of an
    in-place chain is read by the fold itself, so only the other operands can read the stored values too early."""
    if e is skip:
        return False
    match e:
        case Load(tensor=tensor) | TileLoad(tensor=tensor) | Atomic(tensor=tensor) if tensor.path == path:
            return True
    return any(reads_tensor(child, path, skip) for child in children(e))


def dotted(node: ast.expr) -> str | None:
    match node:
        case ast.Name(id=name):
            return name
        case ast.Attribute(value=base, attr=attr) if head := dotted(base):
            return f"{head}.{attr}"
    return None


def _single_return(fn: ast.FunctionDef) -> bool:
    """Whether a helper's body is one `return` of an expression, after its docstring."""
    body = fn.body[1:] if ast.get_docstring(fn) is not None else fn.body
    return len(body) == 1 and isinstance(body[0], ast.Return) and body[0].value is not None


@retained
def capture(
    path: Path | str,
    name: str,
    *,
    consts: ConstValues | None = None,
    dtypes: Mapping[str, Dtype | Sketch] | None = None,
    ranks: Mapping[str, int] | None = None,
    structs: Mapping[str, str] | None = None,
    values: Mapping[str, Number] | None = None,
    target: Target | None = None,
    arithmetic: Arithmetic = Arithmetic.STRICT,
    classes: Mapping[str, type[BaseException]] | None = None,
    callees: Mapping[str, Callee] | None = None,
    type_arguments: Mapping[str, Dtype | Sketch] | None = None,
    operations: Mapping[str, FunctionType] | None = None,
    site: Location | None = None,
) -> Kernel:
    """The IR of the `@kernel` function `name` in the file at `path`, for `target`.

    site: the file and the line a specialization body starts at, since the bodies of one kernel are all named `_`.

    consts: the `Const` fields of struct arguments by argument name (the configuration of a kernel is its first
        struct); a field without a value falls back to its default.
    dtypes: element types by parameter path (`x`, `a.values`), binding kernel and struct type parameters; a dtype or a
        type of `krn.T` such as `T.f32`. A Python number parameter takes its kind here (`PY_INT`, `PY_FLOAT` or
        `PY_BOOL`).
    ranks: the rank of each array parameter, which types an unannotated one as a tensor of that rank.
    structs: the class of each struct argument by parameter name, which stands in for the annotation, so a kernel
        written against a base class (`a: Rows`) is captured once for each format it is launched with.
    values: the value of each `Const[int | float | bool]` parameter of the entry by name; it folds into the body.
    classes: the exception classes the kernel's module defines or imports, by name, which `except` and `raise` resolve.
    callees: the kernel arguments by parameter name, each with the function it names and what its partial binds.
    type_arguments: the type parameters the call names by keyword, such as `A=T.f16`, bound before any operand is read.
    operations: the krn.math functions passed as arguments by parameter name, which a call of the parameter names.
    """
    module = Module.read(Path(path))
    builder, kernel = _captured(
        module,
        name,
        lambda: Builder(
            module,
            target or Target.of("avx512"),
            arithmetic,
            consts or {},
            dtypes or {},
            ranks or {},
            structs or {},
            values or {},
            classes or {},
            callees or {},
            type_arguments=type_arguments or {},
            operations=operations or {},
        ),
        site,
    )
    refuse_float64(kernel, builder.target)
    refuse_float128(kernel, builder.target)
    note_touched(kernel)
    return fold_locals(kernel)  # the producer folds, so debug.capture and every launch read the same IR


def _captured(module: Module, name: str, make: Callable[[], Builder], site: Location | None) -> tuple[Builder, Kernel]:
    """The builder of `name` after its capture and the kernel it made: the type inference of the kernel's locals.

    A returned array written without `dtype=` takes the type of its first typed store, and a literal local read before
    its first typed value takes that value's type from its first assignment, so a capture that finds either starts
    again with every type found so far, until none is new."""
    found: dict[str, Dtype] = {}
    locals_found: dict[Span, Dtype] = {}
    definition = module.kernel(name) if site is None or "." in name else _body_at(module, name, site)
    while True:
        builder = make()
        builder.returned_dtypes, builder.local_types = dict(found), dict(locals_found)
        try:
            return builder, builder.kernel(definition)
        except ReturnedDtype as typed:
            assert typed.name not in found, f"`{typed.name}` was typed twice, so its store did not settle its type"
            found[typed.name] = typed.dtype
        except LocalType as typed:
            assert typed.site not in locals_found, f"the local at {typed.site} was typed twice"
            locals_found[typed.site] = typed.dtype


class LocalType(Exception):
    """A literal local read before its first typed value: the capture starts again with the local declared in that
    type from its first assignment. It is not a CaptureError, so no refusal along the way catches it."""

    def __init__(self, site: Span, dtype: Dtype) -> None:
        super().__init__(f"{site}: {dtype}")
        self.site, self.dtype = site, dtype


def _body_at(module: Module, name: str, site: Location) -> ast.FunctionDef:
    """The specialization body `name` whose definition starts at `site`, checked as a kernel of `module`."""
    _, fn = operation_source.definition_at(site, name)
    return module.kernel_definition(fn, name, specialized=True)


def roles(
    path: Path | str,
    name: str,
    *,
    consts: ConstValues | None = None,
    dtypes: Mapping[str, Dtype | Sketch] | None = None,
    ranks: Mapping[str, int] | None = None,
    structs: Mapping[str, str] | None = None,
    values: Mapping[str, Number] | None = None,
    target: Target | None = None,
    classes: Mapping[str, type[BaseException]] | None = None,
    callees: Mapping[str, Callee] | None = None,
    operations: Mapping[str, FunctionType] | None = None,
    type_arguments: Mapping[str, Dtype | Sketch] | None = None,
) -> dict[str, frozenset[Role]]:
    """The roles each function played in the capture of `name`, with the arguments of `capture`.

    `name` is an entry; a function it calls is a callee, a folded one when it was evaluated on constants; a function
    whose first parameter is a `@struct` with `Const` fields is configured. Methods are named `Struct.method`.
    """
    module = Module.read(Path(path))
    builder, _ = _captured(
        module,
        name,
        lambda: Builder(
            module,
            target or Target.of("avx512"),
            Arithmetic.STRICT,
            consts or {},
            dtypes or {},
            ranks or {},
            structs or {},
            values or {},
            classes or {},
            callees or {},
            type_arguments=type_arguments or {},
            operations=operations or {},
        ),
        None,
    )
    return {function: frozenset(found) for function, found in builder.roles.items()}


BULK_COPIES = ("bulk.copy", "bulk.store")
BULK_ALIGNMENT = 16  # bytes: a bulk copy's size, and the offset of each element it reads or writes, are multiples of it


class ReturnedDtype(Exception):
    """The first typed store to a returned array, which names its element type: the capture starts again with it. It is
    not a CaptureError, so no refusal along the way catches it."""

    def __init__(self, name: str, dtype: Dtype) -> None:
        super().__init__(f"{name}: {dtype}")
        self.name, self.dtype = name, dtype


# what an operation lowers to: the body to expand with its arguments, or the value of the call itself
type Lowered = tuple[Module, ast.FunctionDef, list[Binding | None]] | Binding


class _Services(operation.Services):
    """The services of one call, bound to its node: a builder asks for an operation, and the call makes it with the same
    temporaries, guards and conversions it makes its own."""

    def __init__(self, owner: Builder, node: ast.Call, key: OperationKey) -> None:
        self.owner = owner
        self.node = node
        self.key = key

    def binary(self, op: Op, lhs: Expr, rhs: Expr) -> Expr:
        return self.owner.binary(op, lhs, rhs, self.node)

    def bound(self, name: str) -> Dtype | None:
        return dict(self.key.binds).get(name)

    def checked(self, result: Expr, explicit: bool = False) -> Expr:
        return self.owner.checked(result, explicit)

    def math(self, fn: Fn, operands: Sequence[Expr]) -> Expr:
        return self.owner.math(fn, operands, self.node)

    def reduce(
        self,
        op: Reduction,
        operand: Expr,
        axis: int,
        keepdims: bool,
        dtype: Dtype | None = None,
        serves: Serves | None = None,
    ) -> Expr:
        return self.owner.reduce(op, operand, axis, keepdims, self.node, dtype, serves=serves)

    def row_maximum(self, operand: Expr, axis: int, name: str) -> Expr:
        return self.owner.row_maximum(operand, axis, self.node, name)

    def coerce(self, value: Expr, dtype: Dtype) -> Expr:
        return self.owner.coerce(value, dtype, self.node)

    def convert(self, dtype: Dtype, value: Expr) -> Expr:
        return self.owner.convert(dtype, value, self.node)

    def hold(self, value: Expr, name: str) -> Expr:
        return self.owner.expr(self.owner.hold(value, self.node, name))

    def lane_bits(self, value: Expr, lane: Dtype) -> Expr:
        return self.owner.lane_bits(value, lane, self.node)

    def lane_value(self, bits: Expr, lane: Dtype) -> Expr:
        return self.owner.lane_value(bits, lane, self.node)

    def temporary(self, value: Expr) -> Expr:
        return self.owner.temporary(value)


# the launch counts among the intrinsics: per-axis indices and extents, which a launch keeps below 2**31, and the
# counts inside a block, a cluster or a warp; a grid-wide rank or total can pass 2**31 and keeps its own type
COUNT_AXES = ("block.index.", "thread.index.", "block.dim.", "grid.dim.")
COUNT_NAMES = frozenset(
    {
        "block.thread_rank",
        "block.num_threads",
        "cluster.block_rank",
        "cluster.num_blocks",
        "warp.index",
        "warp.lane",
        "warp.size",
    }
)
FLAT_INDEX = "items()"  # the flat index of a `for b, c in items(n, m)` loop, which no Python name spells


def _product(factors: Sequence[Expr], span: Span) -> Expr:
    """The product of integer factors, left to right, wrapping as `*` does on i64."""
    product = factors[0]
    for factor in factors[1:]:
        product = Binary(I64, Op.MUL, product, factor, span=span)
    return product


def _parts(flat: Expr, counts: Sequence[Expr], span: Span) -> list[Expr]:
    """The index along each count of a row-major flat index: the last count varies fastest."""
    parts: list[Expr] = []
    for position, count in enumerate(counts):
        inner = counts[position + 1 :]
        quotient = Binary(I64, Op.DIV, flat, _product(inner, span), span=span) if inner else flat
        parts.append(quotient if position == 0 else Binary(I64, Op.MOD, quotient, count, span=span))
    return parts


STAGE_THREADS = 1024  # the most threads a host block takes in a canonical sum: its stage holds one value per thread


# The operators of `cg` by the name admission gives them, and the numerics row each one's rounding must be exact in. A
# sum and a product fold in a canonical tree; a maximum and a minimum pick one of their operands, so every order
# gives the same bits and they need no tree, only their own row.
OPERATOR_ROWS = {"cg.plus": "add", "cg.times": "mul", "cg.greater": "maximum", "cg.less": "minimum"}
TREE_OPERATORS = frozenset({"cg.plus", "cg.times"})


def canonical_refusal(target: Target, dtype: Dtype, operator: str) -> str | None:
    """Why `target` cannot run the canonical order of `operator` over `dtype` bit for bit. A sum or a product folds in a
    warp tree of exactly `REDUCTION_WARP` lanes, or in block-shared memory on a host, and its float rounding must be
    exact IEEE; a maximum or a minimum is plain, and only its own numerics row must hold. Every other operator has no
    measured row. None when the order can run."""
    if (row := OPERATOR_ROWS.get(operator)) is None:
        return f"`{operator}` has no measured rounding row on {target.arch}, so its canonical order is not built"
    if operator in TREE_OPERATORS:
        if not target.loop_blocks and not target.has(Feature.WARP_SHUFFLE):
            return f"the canonical tree folds {REDUCTION_WARP}-lane warps in shuffles, and {target.arch} has none"
        if not target.loop_blocks and target.warp_size != REDUCTION_WARP:
            return (
                f"the canonical tree folds {REDUCTION_WARP}-lane warps in shuffles, and {target.arch} has "
                f"{target.warp_size}-lane warps: its software tree is not built"
            )
    return portable_refusal(row, dtype, target)


def _identity(name: str, dtype: Dtype) -> int | float:
    """The start of a thread's fold: the identity of the operation, so a thread with no element leaves the result as it
    is. max and min start from the lowest and the highest value of the type, and an integer type has no infinity."""
    if name in ("sum", "mean", "prod"):
        value: int | float = 1 if name == "prod" else 0
    elif dtype.is_float:
        value = -math.inf if name == "max" else math.inf
    elif dtype.signed:
        value = -(1 << (dtype.bits - 1)) if name == "max" else (1 << (dtype.bits - 1)) - 1
    else:
        value = 0 if name == "max" else (1 << dtype.bits) - 1
    return float(value) if dtype.is_float else int(value)


class Builder:
    def __init__(
        self,
        module: Module,
        target: Target,
        arithmetic: Arithmetic,
        consts: ConstValues,
        dtypes: Mapping[str, Dtype | Sketch],
        ranks: Mapping[str, int],
        structs: Mapping[str, str],
        values: Mapping[str, Number],
        classes: Mapping[str, type[BaseException]],
        callees: Mapping[str, Callee],
        type_arguments: Mapping[str, Dtype | Sketch],
        operations: Mapping[str, FunctionType] | None = None,
    ) -> None:
        self.module, self.target, self.arith, self.consts = module, target, arithmetic, consts
        self.dtypes = {path: as_dtype(element) for path, element in dtypes.items()}
        self.type_arguments = {name: as_dtype(element) for name, element in type_arguments.items()}
        self.ranks = ranks
        self.structs = structs
        self.values = values
        self.classes = classes
        self.callees = callees  # the kernel arguments of the entry, by parameter name
        # the tensors those kernels' partials bind, which the entry takes after its parameters
        self.operands: list[tuple[str, ParamType]] = []
        self.error_classes = ErrorClassTable()
        self.handling: list[tuple[str | None, int]] = []  # (name, frame) of the enclosing handlers, outermost first
        self.finalizing: list[int] = []  # per enclosing finally block, how many handlers enclose it
        self.errors = ErrorSiteTable()  # the raise sites of the kernel, which its failure transport records
        self.tries = 0  # how many `try` statements enclose the statement being captured
        self.caught = 0  # how many `try` bodies with handlers enclose it, which no handler can catch a tile failure in
        self.finalized = (
            0  # how many `try` bodies with only a finally enclose it, which the NVVM printer cannot hold one in
        )
        self.handlers_captured = False  # a record holds a cause only when a handler is captured
        self.guards: list[Expr] = []  # the conditions of the runtime `if` statements around the code being captured
        self.indexing = False  # whether the expression being captured is an index, whose arithmetic keeps its shape
        self.joins: list[Join] = []  # the helper and composed calls that join a collective under such a guard
        self.whole_warps: WholeWarps | None = None  # the warp width a block collective of the body reads whole
        self.single_block: SingleBlock | None = None  # the first whole-tensor reduction, which needs one block
        self.entry: tuple[str, Span] | None = None  # the entry kernel's name and span, read before any inlining
        self.operations: list[tuple[FunctionType, OperationKey]] = []  # the registered calls being expanded, outermost
        self.asked: dict[ast.Call, str] = {}  # the version a call names with `method=`, until its key takes it
        self.fractions: dict[ast.Call, Expr] = {}  # the fraction operand a call computes in a float for
        self.versions: list[str] = []  # the version of each body being expanded, which its own calls inherit
        self.answered: set[ast.Call] = set()  # the calls whose named version a row answered
        self.definitions: dict[tuple[Location, str], tuple[Module, ast.FunctionDef]] = {}  # each body is read once
        self.verified: set[tuple[Location, str]] = set()  # the bodies whose source is checked against registration
        self.bodies: set[ast.FunctionDef] = set()  # the bodies of operations: the call's types chose each one
        self.sites: dict[FunctionType, Location] = {}  # where each registered function is defined, found once
        self.types: dict[str, Dtype] = {}
        self.fold_types: dict[str, Dtype] = {}
        self.env: dict[str, Binding] = {name: OperationVal(function) for name, function in (operations or {}).items()}
        self.out: list[Stmt] = []
        self.steps: list[Step] = []  # the fluent steps as written, in the order capture reaches them
        self.routes: list[Route] = []  # each operation call's lowering route, in the order capture reaches them
        self.element_steps: dict[str, FunctionType] = {}  # the fresh names a whole-tensor step calls on each element
        self.locals: dict[str, Var] = {}
        self.tiles: dict[str, Var] = {}
        # the tile variables of a helper's parameter it never reassigns, bound to a value with no invalid lane: each is
        # assigned only that value, so a reduction over one needs no empty-row check
        self.whole_tiles: frozenset[str] = frozenset()
        self.shared: list[TensorRef] = []
        self.shared_names: dict[str, str] = {}  # the name each block-shared array is bound to, for its messages
        self.shared_first: dict[tuple[str, ...], str] = {}  # the variable each block-shared array is first bound to
        self.written: set[tuple[str, ...]] = set()
        # One identity per struct class and its type arguments, shared by every argument of that type.
        self.specializations: dict[tuple[Span, tuple[Dtype, ...]], StructType] = {}
        self.names = set(RESERVED)
        self.suffixes: dict[str, int] = {}  # the last suffix `fresh` gave each name, where its search resumes
        self.assigned: Counter[str] = Counter()
        self.returned: Binding | None = None
        self.weak: dict[str, Weak] = {}
        self.augmenting: str | None = None  # the local whose `+=` is being read, which is not a use of its type
        self.widening: Dtype | Auto | None = None  # inside a `+=` update: the type its floats widen to (Auto: theirs)
        self.launch_counts: set[str] = set()  # the locals holding a launch count (`is_count`)
        self.consumer: Consumer | None = None
        self.closed: list[list[Stmt]] = []  # statement lists that became tuples, which can no longer be rewritten
        self.lane_guard: Expr | None = None  # the u1 lanes an arm of a `where` runs on: its failing lanes are these
        self.scopes: list[
            tuple[str, dict[str, Binding]]
        ] = []  # each enclosing runtime branch or loop, with its entry names
        self.ended_sequences: dict[str, str] = {}  # register sequences a runtime branch or loop bound, by its kind
        self.maybe_unbound: dict[str, str] = {}  # names bound on some paths only, by the code that binds them
        self.tiled = False
        self.in_map_body = False  # a block map's function is being captured, and its reductions skip the empty check
        self.call_sites: list[Span] = []
        self.frames: list[ast.FunctionDef] = []  # the functions being expanded, outermost first
        self.expanding: list[tuple[ast.FunctionDef, str | None]] = []  # each with the struct it runs on
        self.roles: defaultdict[str, set[Role]] = defaultdict(set)
        self.item_loops: list[tuple[Expr, Var]] = []  # the `n` and `i` of each `for i in items(n)` loop
        # for each of them, the two counts of a loop read from the grid and the run its threads walk
        self.item_grids: list[tuple[tuple[Expr, ...], int]] = []
        self.exact_items: set[str] = (
            set()
        )  # the variables of the whole-array loops, whose tensors must match their count
        self.owned: frozenset[str] = frozenset()  # the item variables of the `items(n)` loops around the statement
        self.captures: dict[tuple[str, ...], Capture] = {}  # the global tensors callables reach, by operand path
        self.returned_dtypes: dict[str, Dtype] = {}  # the element types of returned arrays that earlier captures found
        self.local_types: dict[Span, Dtype] = {}  # the types of literal locals by their first assignment, found earlier
        self.literal_vars: set[str] = set()  # the Python-number variables set from literals, typed by first use
        self.pending: frozenset[str] = (
            frozenset()
        )  # the returned arrays whose element type this capture finds, from a store
        self.adopted: set[tuple[str, Dtype]] = set()  # each Python-number parameter with the type it adopts at a use

    def kernel(self, fn: ast.FunctionDef) -> Kernel:
        fn = lower_returned_comprehension(fn, self.module)
        self.entry = (fn.name, self.module.span(fn))
        self.assigned = assigned_names(fn)
        self.types = self.bind_types(fn)
        self.require(fn)
        params = tuple((arg.arg, kind) for arg in parameters(fn) if (kind := self.bind(fn, arg)) is not None)
        params += tuple(self.operands)
        tensors = {n: t for n, t in params if isinstance(t, TensorType)}
        if (lowered := lower_whole_array_return(fn, self.module, tensors)) is not fn:
            fn = lowered
            self.assigned = assigned_names(fn)
        self.classify(fn, Role.ENTRY, next((self.env.get(arg.arg) for arg in parameters(fn)), None))
        self.check_returns(fn)
        self.check_none_returns(fn)
        returned = ReturnGrammar(self.module, fn, tensors, self.dtype_arg).check()
        self.pending = frozenset(a.name for a in returned if a.dtype is None and a.name not in self.returned_dtypes)
        outputs = tuple(self.returned_array(fn, array, tensors) for array in returned)
        body = self.block(self.unreturned(fn, {array.name for array in returned}) if returned else fn.body)
        if unsettled := [a.name for a in returned if a.name in self.pending]:
            raise self.error(
                fn, f"`{unsettled[0]}` never stores a typed value, so its element type is unknown; name it with dtype="
            )
        kernel = Kernel(
            fn.name, params, tuple(self.locals.values()), tuple(self.tiles.values()), tuple(self.shared), body,
            frozenset(self.written), self.tiled, self.module.span(fn),
            iteration_space(
                body,
                [(*loop, *grid) for loop, grid in zip(self.item_loops, self.item_grids, strict=True)],
                {name for name, _ in params},
                {h.name: h.shape for h in outputs},
                frozenset(self.exact_items),
            ),
            synchronizes(body),
            contract=NumericContract.of(current_settings().numerics), outputs=outputs,
            errors=self.program_errors(fn.name),
            captures=tuple(self.captures.values()),
            steps=tuple(self.steps),
            routes=tuple(self.routes),
            whole_warps=self.whole_warps,
            single_block=self.single_block,
            arch=self.target.arch,
            adopted=tuple(sorted(self.adopted, key=lambda pair: (pair[0], str(pair[1])))),
        )  # fmt: skip
        check_exits(kernel, tuple(self.joins))
        check_shared_lifetime(kernel, self.shared_first)
        return kernel

    def returned_array(self, fn: ast.FunctionDef, returned: ReturnedArray, tensors: Mapping[str, TensorType]) -> Handle:
        """Bind an array the grammar admits as a global tensor of the body, its shape read from the inputs. Its element
        type is the one the grammar gives, else one an earlier capture found, else a placeholder that the first typed
        store replaces by restarting the capture."""
        span = self.module.span(fn)
        self.names.add(returned.name)
        dtype = returned.dtype if returned.dtype is not None else self.returned_dtypes.get(returned.name, F32)
        shape = tuple(
            Const(PY_INT, extent, span=span)
            if isinstance(extent, int)
            else Dim(PY_INT, TensorRef((extent[0],), tensors[extent[0]]), extent[1], span=span)
            for extent in returned.shape
        )
        self.env[returned.name] = TensorVal(TensorRef((returned.name,), TensorType(dtype, len(shape))))
        return Handle(
            name=returned.name, dtype=dtype, shape=shape, space=Space.GLOBAL, simt=returned.simt, fill=returned.fill
        )

    def unreturned(self, fn: ast.FunctionDef, names: Collection[str]) -> list[ast.stmt]:
        """The body without what binds the returned arrays: each allocation, which is its top-level assignment, and the
        final return. The rest of the body is captured as written."""
        return [
            s
            for s in fn.body[:-1]
            if not (isinstance(s, ast.Assign) and isinstance(s.targets[0], ast.Name) and s.targets[0].id in names)
        ]

    def error(self, node: ast.AST | Span, message: str, cls: type[CaptureError] = CaptureError) -> CaptureError:
        return cls(node if isinstance(node, Span) else self.module.span(node), message)

    def stored_only(self, op: str, dtype: Dtype, node: ast.AST) -> CaptureError:
        """The refusal of an operation on a float of fewer than 16 bits that has no table of it, or on a type that
        is stored and converted but never computed on: a block scale, or a complex value of two narrow parts."""
        wide = "c64" if dtype.is_complex else "f32"
        if dtype in tabled.TABLED:
            reason = "a float of 8 bits or fewer computes `+ - * /`, the comparisons and the basic functions"
            return self.error(
                node, f"`{op}` on {dtype}: {reason} by tables, and `{op}` has none; convert with .to(T.{wide}) first"
            )
        return self.error(
            node,
            f"`{op}` on {dtype}: {dtype} values are stored and converted, not computed; "
            f"convert with .to(T.{wide}) first, as in x.to(T.{wide})",
        )

    def opaque_token(self, what: str, node: ast.AST) -> CaptureError:
        """The refusal of an operation on an mbarrier arrival token, which is opaque: its bits are not a value."""
        return self.error(
            node,
            f"{what} on a token: an mbarrier arrival token is opaque, with no arithmetic and no comparison; it can "
            "only be passed to an mbarrier row that takes a token",
        )

    def classify(
        self,
        fn: ast.FunctionDef,
        role: Role,
        first: Binding | None,
        owner: StructVal | None = None,
    ) -> None:
        """Record how `fn` is used, and that it is configured when its first parameter is a struct with `Const`s."""
        found = self.roles[f"{owner.definition.name}.{fn.name}" if owner else fn.name]
        found.add(role)
        if isinstance(first, StructVal) and any(field.is_const for field in first.definition.fields):
            found.add(Role.CONFIGURED)

    def require(self, fn: ast.FunctionDef) -> None:
        """Fail the capture when the target lacks a feature named by `@requires(...)`."""
        for decorator in fn.decorator_list:
            if isinstance(decorator, ast.Call) and dotted(decorator.func) == "requires":
                needed = {Feature[a.attr] for a in decorator.args if isinstance(a, ast.Attribute)}
                if missing := needed - self.target.features:
                    capable = [t.name for t in TARGETS if needed <= t.features]
                    names = ", ".join(sorted(f.name for f in missing))
                    raise self.error(
                        decorator,
                        f"target {self.target.name} lacks {names}; targets that have all: {capable}",
                    )

    def bind_types(self, fn: ast.FunctionDef) -> dict[str, Dtype]:
        """Bind tensor element parameters and positional struct parameters from the launched operands.

        A type argument the call names by keyword is bound first; an operand that disagrees with it is refused as a
        second binding. A parameter that neither binds takes its default, `[A: T.fp = T.f32]`, the type a kernel
        computes in unless the call names another (`k(x, y, A=T.f64)`)."""
        wanted = {p.name for p in fn.type_params if isinstance(p, ast.TypeVar)}
        for name in sorted(self.type_arguments.keys() - wanted):
            named = ", ".join(sorted(wanted)) or "none"
            raise self.error(
                fn,
                f"`{name}` is not a type parameter of `{fn.name}`, so the call cannot bind it by keyword; its type "
                f"parameters are {named}",
            )
        bound: dict[str, Dtype] = dict(self.type_arguments)
        for arg in parameters(fn):
            annotation = arg.annotation
            if annotation is None:
                continue
            head = ast.Name(id=self.structs[arg.arg]) if arg.arg in self.structs else annotation
            head = head.value if isinstance(head, ast.Subscript) else head
            found = self.module.lookup(head.id) if isinstance(head, ast.Name) else None
            pairs: list[tuple[str | None, Dtype | None]]
            if found and isinstance(found[1], ast.ClassDef):
                definition = found[0].struct(found[1])
                types = self.struct_types(arg, definition)
                arguments = (
                    (annotation.slice.elts if isinstance(annotation.slice, ast.Tuple) else [annotation.slice])
                    if isinstance(annotation, ast.Subscript)
                    else []
                )
                if arguments and len(arguments) != len(definition.type_params):
                    raise self.error(
                        arg,
                        f"{definition.name} needs {len(definition.type_params)} type arguments",
                    )
                pairs = [
                    (a.id if isinstance(a, ast.Name) else None, types[p])
                    for a, p in zip(arguments, definition.type_params, strict=False)
                ]
            else:
                pairs = [(element_name(annotation), self.element_arg(arg.arg))]
            for name, dtype in pairs:
                if name in wanted and dtype is not None and bound.setdefault(name, dtype) != dtype:
                    raise self.error(arg, f"type parameter `{name}` is {bound[name]} and `{arg.arg}` is {dtype}")
        for param in fn.type_params:
            if isinstance(param, ast.TypeVar) and param.name not in bound and param.default_value is not None:
                if not is_sketch_type(default := self.module.sketch(param.default_value)):
                    raise self.error(param, f"the default of type parameter `{param.name}` is not a number type")
                bound[param.name] = from_sketch(default)
        if unbound := wanted - bound.keys():
            raise self.error(
                fn,
                f"type parameter `{min(unbound)}` is unbound; pass dtypes={{...}} for the tensors it types",
            )
        return bound

    def struct_types(self, arg: ast.arg, definition: StructDef) -> dict[str, Dtype]:
        """Each struct parameter takes the dtype of its first typed field: a supplied tensor or scalar, or a `Const`
        that holds a number type. All other typed fields agree."""
        bound: dict[str, Dtype] = {}
        fields: dict[str, str] = {}
        for field in definition.fields:
            if (
                not field.is_const
                and isinstance(field.annotation, ast.Subscript)
                and getattr(definition.module.sketch(field.annotation.value), "__name__", None)
                not in ("Vector", "Matrix", "Tensor3")
            ):
                continue
            name = element_name(field.annotation)
            if name not in definition.type_params:
                continue
            assert name is not None
            fields.setdefault(name, field.name)
            if field.is_const:
                binding = self.const_field(arg, definition, field)
                dtype = binding.dtype if isinstance(binding, TypeVal) else None
            else:
                dtype = self.dtypes.get(f"{arg.arg}.{field.name}")
            if dtype is not None:
                if name in bound and bound[name] != dtype:
                    raise self.error(
                        arg,
                        f"struct parameter `{name}` disagrees: {arg.arg}.{fields[name]} is {bound[name]} "
                        f"and {arg.arg}.{field.name} is {dtype}",
                    )
                if name not in bound:
                    fields[name] = field.name
                bound[name] = dtype
        for name in definition.type_params:
            if name not in bound:
                field = fields.get(name, name)
                raise self.error(
                    arg,
                    f"struct parameter `{name}` is unbound; pass dtypes={{'{arg.arg}.{field}': ...}}",
                )
        return bound

    def bind(self, fn: ast.FunctionDef, arg: ast.arg) -> ParamType | None:
        span = self.module.span(arg)
        self.names.add(arg.arg)  # a local of an inlined function may not shadow the parameter in the emitted code
        if isinstance(self.env.get(arg.arg), OperationVal):  # a krn.math function passed as the argument: no operand
            return None
        if (callee := self.callees.get(arg.arg)) is not None:
            self.bind_callee(arg, callee)
            return None
        if arg.arg in self.structs:
            annotation: ast.expr = ast.copy_location(ast.Name(id=self.structs[arg.arg], ctx=ast.Load()), arg)
        elif arg.annotation is None:
            return self.infer(arg, span)
        elif (bound := type_parameter(arg.annotation)) is not None:
            self.env[arg.arg] = TypeVal(self.types[bound])  # a `type[X]` parameter is the type X is bound to
            return None
        else:
            annotation = arg.annotation
        match self.module.resolve(annotation, self.types):
            case Dtype() as dtype:
                if self.module.is_const(arg.annotation) and (store := first_store(fn, arg.arg)) is not None:
                    raise self.error(
                        store,
                        f"`{arg.arg}` is a `Const` parameter, stored at line {store.lineno}: a `Const` is a "
                        "constant, so the store would be ignored. Instead: drop `Const` from its annotation, or copy "
                        f"it into a local before the store (`{arg.arg}_local = {arg.arg}`)",
                    )
                self.env[arg.arg] = self.scalar_param(arg, dtype, span)
                return dtype
            case TensorType() as tensor:
                self.env[arg.arg] = TensorVal(TensorRef((arg.arg,), tensor))
                return tensor
            case StructDef() as definition:
                return self.bind_struct(arg, definition)

    def bind_callee(self, arg: ast.arg, callee: Callee) -> None:
        """Bind a kernel argument to its function, which a call of the parameter expands as a helper of the entry. Its
        partial's numbers are literals of the body, and its tensors are operands that the launch passes after the
        parameters. The parameter needs no annotation, since the call types the body; one that names a type names
        `Kernel`."""
        head = arg.annotation.value if isinstance(arg.annotation, ast.Subscript) else arg.annotation
        if head is not None and getattr(self.module.sketch(head), "__name__", None) != "Kernel":
            raise self.error(
                arg,
                f"parameter `{arg.arg}` receives a kernel, so its annotation names one, as "
                f"`{arg.arg}: Kernel[[T.f32], T.f32]`, or is left out",
            )
        span = self.module.span(arg)
        module = Module.read(callee.path)
        args = tuple(None if bound is None else self.bound(bound, span) for bound in callee.args)
        keywords = tuple((key, self.bound(bound, span)) for key, bound in callee.keywords)
        self.env[arg.arg] = FunctionVal(module, module.kernel(callee.name), args=args, keywords=keywords)

    def bound(self, bound: BoundArgument, span: Span) -> Binding:
        """A value a partial binds, as the call that passes it would: a number is a constant of its kind, and a tensor
        is an operand of the entry, which the launch passes after its parameters."""
        match bound:
            case BoundScalar(value=number, dtype=dtype):
                return Const(dtype, number, span=span)
            case BoundTensor(name=name):
                tensor = TensorType(self.dtypes[name], self.ranks[name])
                self.operands.append((name, tensor))
                return TensorVal(TensorRef((name,), tensor))

    def call_callable(self, callee: FunctionVal, node: ast.Call) -> Binding | None:
        """A call of a kernel argument. The values its partial bound join the call's own by Python's rules: a
        placeholder takes the next positional argument, the rest follow, and a keyword of the call overrides the
        partial's. Each bound value is named for this call and evaluated where it is, as a written argument is."""
        if not callee.args and not callee.keywords:
            return self.inline(callee.module, callee.definition, node, None, enclosing=callee.enclosing)
        if reason := unsupported_call(node):
            raise self.error(node, reason)
        names: dict[str, Binding] = {}
        given = iter(node.args)
        args: list[ast.expr] = []
        for index, bound in enumerate(callee.args):
            if bound is None:
                if (supplied := next(given, None)) is None:
                    raise self.error(
                        node,
                        f"`{callee.definition.name}` leaves positional argument {index + 1} to the partial's "
                        "placeholder, and this call gives none",
                    )
                args.append(supplied)
            else:
                args.append(self.bound_name(f"<bound {index}>", bound, names, node))
        args.extend(given)
        keywords: dict[str | None, ast.expr] = {
            key: self.bound_name(f"<bound {key}>", bound, names, node) for key, bound in callee.keywords
        }
        keywords |= {keyword.arg: keyword.value for keyword in node.keywords}
        call = ast.copy_location(
            ast.Call(node.func, args, [ast.keyword(arg=k, value=v) for k, v in keywords.items()]), node
        )
        with self.bindings(names):
            return self.inline(callee.module, callee.definition, call, None, enclosing=callee.enclosing)

    def bound_name(self, name: str, bound: Binding, names: dict[str, Binding], node: ast.Call) -> ast.Name:
        """A name for a value a partial bound, which the call reads from the scope `names` binds it in."""
        names[name] = bound
        return ast.copy_location(ast.Name(id=name, ctx=ast.Load()), node)

    def element_arg(self, name: str) -> Dtype | None:
        """The element type of an array argument; a Python number or bool has none, so it binds no type parameter."""
        kind = self.dtypes.get(name)
        return None if kind is None or kind.is_py else kind

    def infer(self, arg: ast.arg, span: Span) -> ParamType:
        """An unannotated entry parameter takes the type of its argument: a tensor its element type and rank, and a
        Python number a runtime scalar of its kind, which adopts the type it meets at each use as a literal does."""
        if (kind := self.dtypes.get(arg.arg)) is None:
            raise self.error(
                arg,
                f"parameter `{arg.arg}` needs a type annotation: its argument is not a NumPy array, a device tensor, a "
                "struct or a Python number, so it has no type to infer. Give krn.debug.capture a sample argument of "
                "its type, or dtypes= and ranks= for it",
            )
        if kind.is_py:
            # a target without 64-bit floats (Apple GPUs) takes a Python float as f32, as `a: T.f32` does, and a
            # Python bool is a u1 operand
            dtype = U1 if kind == PY_BOOL else F32 if kind == PY_FLOAT and F64 not in self.target.storage else kind
            self.env[arg.arg] = Param(dtype, (arg.arg,), span=span)
            return dtype
        try:
            rank = self.ranks[arg.arg]
        except KeyError:
            raise self.error(
                arg,
                f"parameter `{arg.arg}` is an array of {kind} with no rank, so it has no type to infer. Pass ranks= "
                f"with the rank of `{arg.arg}`, as ranks={{{arg.arg!r}: 1}} for a vector, or a sample argument of its "
                "type",
            ) from None
        tensor = TensorType(kind, rank)
        self.env[arg.arg] = TensorVal(TensorRef((arg.arg,), tensor))
        return tensor

    def scalar_param(self, arg: ast.arg, dtype: Dtype, span: Span) -> Binding:
        """A runtime operand, or a `Const` parameter folded to the value its call supplies. The value keeps its type:
        `Const[int]` takes an int, `Const[float]` an int or a float, `Const[bool]` a bool. Nothing is rounded to fit."""
        if not self.module.is_const(arg.annotation):
            # W3: a plain entry argument is a runtime operand, unless a recapture supplies its value because a constant
            # place needed it (`needs_constant` raised `NeedsConstant`); then it is that constant, unless it is stored
            if dtype == PY_INT and type(self.values.get(arg.arg)) is int and not self.assigned[arg.arg]:
                return Const(PY_INT, self.values[arg.arg], span=span, argument=arg.arg)
            return Param(U1 if dtype == PY_BOOL else dtype, (arg.arg,), span=span)
        if dtype not in (PY_BOOL, PY_FLOAT, PY_INT):
            raise self.error(
                arg,
                f"`Const` parameter `{arg.arg}` is {dtype}; a `Const` parameter takes int, float or bool, and a typed "
                "constant belongs in a `@struct` field",
            )
        if arg.arg not in self.values:
            raise self.error(
                arg, f"`Const` parameter `{arg.arg}` has no int, float or bool value; pass one as its argument"
            )
        value = self.values[arg.arg]
        if dtype == PY_BOOL and isinstance(value, bool):
            return Const(U1, value, span=span)
        if dtype == PY_FLOAT and isinstance(value, int | float) and not isinstance(value, bool):
            return Const(PY_FLOAT, self.exact_float(arg.arg, value, arg), span=span)
        if dtype == PY_INT and type(value) is int:
            return Const(PY_INT, value, span=span)
        raise self.error(arg, f"`Const` parameter `{arg.arg}` is {dtype}, but its value is {value!r}")

    def exact_float(self, name: str, value: int | float, node: ast.AST) -> float:
        """A `Const[float]` value as a float. An int that a float would round is refused, naming `name`."""
        if (folded := float_if_exact(value)) is None:
            raise self.error(node, f"Const `{name}` is float, and {value} is not exact as one; pass a float")
        return folded

    def bind_struct(self, arg: ast.arg, definition: StructDef) -> StructType:
        types = self.struct_types(arg, definition)
        if isinstance(annotation := arg.annotation, ast.Subscript):
            arguments = annotation.slice.elts if isinstance(annotation.slice, ast.Tuple) else [annotation.slice]
            declared = tuple(self.module.dtype(a, self.types) for a in arguments)
            actual = tuple(types[p] for p in definition.type_params)
            if declared != actual:
                have, want = (", ".join(map(str, values)) for values in (actual, declared))
                raise self.error(
                    arg,
                    f"parameter {arg.arg} is {definition.name}[{have}], the kernel declares {definition.name}[{want}]",
                )
        values: dict[str, Binding] = {}
        runtime: list[tuple[str, Dtype | TensorType]] = []
        for field in definition.fields:
            path = (arg.arg, field.name)
            if field.is_const:
                values[field.name] = self.const_field(arg, definition, field)
                continue
            resolved = definition.module.resolve(field.annotation, types)
            if isinstance(resolved, Dtype):
                key = ".".join(path)  # W3: an int field a recapture supplies is that constant, keyed by its dotted name
                if resolved == PY_INT and type(self.values.get(key)) is int:
                    values[field.name] = Const(PY_INT, self.values[key], span=field.span, argument=key)
                else:
                    values[field.name] = Param(resolved, path, span=field.span)
                runtime.append((field.name, resolved))
            elif isinstance(resolved, TensorType):
                values[field.name] = TensorVal(TensorRef(path, resolved))
                runtime.append((field.name, resolved))
            else:
                raise CaptureError(field.span, f"nested struct field `{field.name}` is not supported")
        self.env[arg.arg] = StructVal(definition, values, types)
        key = (definition.span, tuple(types[p] for p in definition.type_params))
        if key not in self.specializations:
            name = "_".join((definition.name, *(str(types[p]) for p in definition.type_params)))
            self.specializations[key] = StructType(self.fresh(name), tuple(runtime))
        return self.specializations[key]

    def const_field(self, arg: ast.arg, definition: StructDef, field: FieldDef) -> Binding:
        """A compile-time field: its value from the caller, else its default. A number folds into a `Const`, a type or
        a selector becomes a `TypeVal` for the target, a schedule becomes a `ScheduleVal`, and `AUTO` stays `AUTO`."""
        supplied = self.consts.get(arg.arg, {})
        if field.name in supplied:
            value = supplied[field.name]
        elif field.default is not None:
            value = definition.module.evaluate(field.default)
        else:
            hint = f"consts={{{arg.arg!r}: {{{field.name!r}: ...}}}}"
            raise self.error(
                arg,
                f"missing Const `{definition.name}.{field.name}` (declared at {field.span}, no default); pass {hint}",
            )
        if value is AUTO:
            return AUTO_VALUE
        if isinstance(value, Uniform | WarpSpecialized | PingPong):
            return ScheduleVal(value)
        if typed := self.typed(value, arg):
            return typed
        if field.is_bool != isinstance(value, bool):
            declared = ast.unparse(field.annotation)
            raise self.error(arg, f"Const `{definition.name}.{field.name}` is {declared}, but its value is {value!r}")
        if isinstance(value, bool):
            return Const(U1, value, span=field.span)
        if isinstance(value, int | float) and field.is_float:
            name = f"{definition.name}.{field.name}"
            return Const(PY_FLOAT, self.exact_float(name, value, arg), span=field.span)
        if type(value) is int:
            return Const(PY_INT, value, span=field.span)
        if isinstance(value, int | float):
            raise self.error(arg, f"Const `{definition.name}.{field.name}` is int, but its value is {value!r}")
        raise self.error(arg, f"Const `{definition.name}.{field.name}` is {value!r}, which a kernel cannot use")

    def block(self, nodes: Sequence[ast.stmt]) -> tuple[Stmt, ...]:
        done = self.open_block(nodes)
        self.closed.append(done)
        return tuple(done)

    def open_block(self, nodes: Sequence[ast.stmt]) -> list[Stmt]:
        """The statements of `nodes`, still a list, so a later sibling block can retype a local they set."""
        saved, self.out = self.out, []
        for item in nodes:
            self.stmt(item)
        done, self.out = self.out, saved
        return done

    def stmt(self, node: ast.stmt) -> None:
        getattr(self, f"stmt_{type(node).__name__}", self.unsupported)(node)

    def unsupported(self, node: ast.AST) -> None:
        raise self.error(node, f"unsupported construct `{type(node).__name__}`: {ast.unparse(node)[:60]}")

    def binding(self, node: ast.expr) -> Binding | None:
        return getattr(self, f"visit_{type(node).__name__}", self.unsupported)(node)

    def expr(self, node: ast.expr) -> Expr:
        return self.require_expr(self.binding(node), node)

    def require_expr(self, value: Binding | None, node: ast.AST) -> Expr:
        if isinstance(value, EnumVal):
            enum = type(value.member).__name__
            raise self.error(
                node,
                f"`{ast.unparse(node)}` is a {enum} member on {self.target.arch}, which a kernel cannot store or "
                f"compute with. Instead: branch on it with `match {ast.unparse(node)}:`, or compare it with a member, "
                "such as "
                f"`{enum}.{value.member.name}`",
            )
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
        """The refusal for a runtime value where a constant place needs one. Its plain int entry arguments are the
        ones a launch can supply (W3), so the refusal is `NeedsConstant`, and the launch recaptures with their values
        keyed in its cache. A value that reads none keeps the refusal as before."""
        error = self.capture_constant(node, what)
        entries = entry_params(value) if isinstance(value, Expr) else ()
        return NeedsConstant(error, entries) if entries else error

    def capture_constant(self, node: ast.AST, what: str) -> CaptureError:
        return self.error(
            node,
            f"{what} must be a capture-time constant (known at capture), got the runtime value `{ast.unparse(node)}`; "
            "a literal, a target fact or a `Const` field is known at capture",
        )

    def mask(self, node: ast.expr) -> Expr:
        """A u1 value that selects: a scalar test, or a tile mask, which `and`, `or` and a conditional take."""
        value = self.expr(node)
        if element_dtype(value.type) != U1:  # a tile condition is a tile of u1, so its element type decides
            raise self.error(node, f"condition must be u1, got {value.type}: `{ast.unparse(node)}`")
        return value

    def condition(self, node: ast.expr, written: ast.expr | None = None) -> Expr:
        """The test of a statement, which runs once for the whole block: one scalar u1, so a tile mask is refused. The
        refusal shows `written` when the test is a synthesized form of the user's expression, such as a match guard."""
        value = self.mask(node)
        if isinstance(value.type, TileType):
            raise self.error(
                node,
                f"a statement's condition takes one scalar u1, got a tile of u1: `{ast.unparse(written or node)}`; "
                "a branch runs "
                "once for the whole block, so select per element with where(mask, a, b)",
            )
        return value

    def fresh(self, name: str) -> str:
        """A name no variable of the kernel has: `name`, else `name_2`, `name_3` and so on. Names are never
        given back, so the search resumes after the last suffix the name got, and a body with thousands of
        temporaries does not try the taken ones again at each one."""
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
        """Make `e` the element type `dtype`: a literal adopts it, and any other join is a cast, checked when it
        narrows, so an out-of-range value fails as arithmetic does."""
        have = element_dtype(e.type)
        if have == dtype:
            return e
        self.type_first_use(e, have, dtype)
        if isinstance(e, Param) and have.is_py and not dtype.is_py:
            self.adopted.add((".".join(e.path), dtype))  # a Python number parameter adopts this type, checked at launch
        if (literal := self.typed_literal(e, dtype, node)) is not None:
            return literal
        # a conditional of literals is a literal of the type its arms take, and a tile where its test is one
        if isinstance(e, Select) and (have.is_py or have == PY_COMPLEX):
            then, orelse = self.coerce(e.then, dtype, node), self.coerce(e.orelse, dtype, node)
            return Select(retype(e.type, dtype), e.cond, then, orelse, span=e.span)
        return self.checked(Cast(retype(e.type, dtype), e, span=e.span))

    def type_first_use(self, e: Expr, have: Dtype, dtype: Dtype) -> None:
        """Capture again when a literal local in `e` meets its first typed use, `dtype`, outside an index.

        The local is then declared in that type from its first assignment. A Python int takes only an integer type and
        a Python float only a float type; once the local has its type, a later capture casts as before."""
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
                raise LocalType(v.span, dtype)

    def typed_literal(self, e: Expr, dtype: Dtype, node: ast.AST | Span) -> Expr | None:
        """An untyped literal as the element type `dtype`, or None for any other value.

        A Python number adopts the type by `literal_as`. A complex literal is its 2 parts, which only a complex type
        takes."""
        have = element_dtype(e.type)
        if isinstance(e, Const) and have.is_py:
            return self.literal_as(e, dtype, node)
        if have != PY_COMPLEX or isinstance(e, Select):  # each arm of a conditional takes the type on its own
            return None
        lifted = self.lifted_complex(e, dtype, node) if dtype.is_complex else None
        if lifted is None:
            raise self.error(node, f"a complex literal cannot be a {dtype} value: write the real number it stands for")
        return lifted

    def literal_as(self, e: Const, dtype: Dtype, node: ast.AST | Span) -> Const:
        """A Python literal as the element type `dtype`.

        It must fit, and it keeps its exact value. A complex type takes it as its real part, which must fit the type of
        the parts."""
        if (reason := (dtype.part or dtype).literal_error(e.value)) is not None:
            raise self.error(node, reason, ConstantOverflowError)
        if isinstance(e.value, MathConstant) and dtype.is_float:  # its digits rounded once, not its float64 again
            return Const(dtype, e.value.rounded(dtype), span=e.span)
        return Const(dtype, float(e.value) if dtype.is_float or dtype.is_complex else int(e.value), span=e.span)

    def exact(self, e: Expr, type: ValueType, node: ast.AST, what: str) -> Expr:
        """Implicit conversion for assignments, stores and arguments: only a literal or a Python int adopts a type."""
        have = element_dtype(e.type)
        if e.type == type:
            return e
        if isinstance(e, Const) and e.dtype.kind is Kind.PY_FLOAT and isinstance(type, Dtype) and type.is_int:
            return self.literal_as(e, type, node)  # refused with the literal rule's reason and its remedy
        adopts = have.is_py and isinstance(type, Dtype) and self.arith.common(have, type) == type
        if isinstance(type, Dtype) and (adopts or (have == PY_COMPLEX and type.is_complex)):
            return self.coerce(e, type, node)
        remedy = f": convert it with .to(T.{type})" if isinstance(type, Dtype) else ""
        raise self.error(
            node,
            f"cannot use {e.type if isinstance(e.type, Dtype) else f'{have} tile'} as {what} of type {type}{remedy}",
        )

    def visit_Constant(self, node: ast.Constant) -> Expr:
        span = self.module.span(node)
        match node.value:
            case bool():
                return Const(U1, node.value, span=span)
            case int():
                return Const(PY_INT, node.value, span=span)
            case float() if not math.isfinite(node.value):
                raise self.error(
                    node,
                    "float literal is beyond every float type and reads as infinity; write `krn.math.inf` for infinity",
                    ConstantOverflowError,
                )
            case float():
                return Const(PY_FLOAT, node.value, span=span)
            case complex() if math.isfinite(node.value.real) and math.isfinite(node.value.imag):
                return self.complex_literal(node.value, span)
            case complex():
                raise self.error(
                    node,
                    "complex literal has a part beyond every float type, which reads as infinity; build the value from "
                    "`krn.math.inf`, as `T.c64(0.0, math.inf)`",
                    ConstantOverflowError,
                )
        raise self.error(node, f"unsupported literal {node.value!r}")

    def visit_Name(self, node: ast.Name) -> Binding:
        if self.handled(node.id) is not None:
            raise self.error(
                node,
                f"the exception `{node.id}` of a handler is not a value: only `raise` and "
                f"`raise ... from {node.id}` take it",
            )
        if node.id in self.weak and node.id != self.augmenting:
            self.weak[node.id].read = True
        if node.id in self.env and node.id not in self.maybe_unbound:
            return self.env[node.id]
        if kind := self.ended_sequences.get(node.id):
            raise self.error(
                node,
                f"`{node.id}` is a register sequence bound inside a runtime {kind}, and it ends with that {kind}: its "
                "elements exist only where that code ran; bind each element before the statement and select between "
                "them, as `a = x[5] if c else x[0]`",
            )
        if kind := self.maybe_unbound.get(node.id):
            reason, fix = UNBOUND_READS[kind]
            raise self.error(node, f"`{node.id}` may be unbound here: {reason}; {fix}")
        if node.id in self.types:
            return TypeVal(self.types[node.id])
        if (found := self.module.lookup(node.id)) and isinstance(found[1], ast.FunctionDef):
            return FunctionVal(found[0], found[1])
        return self.package_value(node)

    def number_part(self, node: ast.Attribute) -> Expr | None:
        """A part of a complex value or of a fraction (`z.real`, `q.num`), or None for any other attribute."""
        if node.attr in COMPLEX_PARTS and (value := self.complex_value(node.value)) is not None:
            return self.complex_math(COMPLEX_PARTS[node.attr], value, node)
        if node.attr in RATIONAL_PARTS and (value := self.complex_value(node.value, Kind.RATIONAL)) is not None:
            part = self.complex_math(RATIONAL_PARTS[node.attr], value, node)
            return self.convert(denominator_of(value.dtype), part, node) if node.attr == "den" else part
        return None

    def visit_Attribute(self, node: ast.Attribute) -> Binding:
        if (
            isinstance(node.value, ast.Call)
            and getattr(self.module.sketch(node.value.func), "__name__", None) == "info"
        ):
            return self.info_field(node.value, node)
        if (
            node.attr == "lanes"
            and isinstance(base := self.binding(node.value), Expr)
            and base.dtype.kind is Kind.PACKED
        ):
            return self.unpacked(base, node)
        if (part := self.number_part(node)) is not None:
            return part
        if isinstance(node.value, ast.Call) and (cell := dotted(node.value.func)) in {f"{s}.{f}" for s, f in CELLS}:
            self.arguments(node.value, ())
            if node.attr not in "xyz" or len(node.attr) != 1:
                raise self.error(node, f"`{cell}()` has axes x, y and z")
            return self.intrinsic(f"{cell}.{node.attr}", [], node)
        path = dotted(node)
        root = (path or "").split(".")[0]
        if root not in self.env:
            cells = {f"{s}.{f}" for s, f in CELLS}
            if path and (path in INTRINSICS or path in cells):
                base, _, axis = path.rpartition(".")
                call = f"{base}().{axis}" if base in cells else f"{path}()"
                raise self.error(node, f"`{path}` is a function; write `{call}`")
            if root == "target" and isinstance(node.value, ast.Name):
                return self.target_fact(node)
            return self.package_value(node)
        base = self.binding(node.value)
        match base:
            case StructVal() if node.attr in base.fields:
                return base.fields[node.attr]
            case TensorVal(ref=ref) if node.attr == "dtype":
                return TypeVal(ref.type.dtype)
            case Expr() if node.attr == "dtype":
                return TypeVal(base.dtype)
            case TypeVal(dtype=dtype) if node.attr == "fp" and (wide := self.held_float(dtype)) is not None:
                return TypeVal(wide)  # the float a function of this integer or fraction type computes in
            case TypeVal(dtype=dtype) if (limit := type_limit(dtype, node.attr)) is not None:
                return Const(PY_FLOAT if isinstance(limit, float) else PY_INT, limit, span=self.module.span(node))
            case Expr() if node.attr == "lanes" and base.dtype.kind is Kind.PACKED:
                return self.unpacked(base, node)
        raise self.error(node, f"`{ast.unparse(node.value)}` has no attribute `{node.attr}`")

    def info_field(self, call: ast.Call, node: ast.Attribute) -> Const:
        """`T.info(x.dtype).max`: a limit of a number type, a weak number that adopts the type it meets."""
        (argument,) = call.args
        element = self.binding(argument)
        if not isinstance(element, TypeVal):
            raise self.error(argument, f"`T.info` takes a number type, got `{ast.unparse(argument)}`")
        limit = getattr(info(element.dtype), node.attr, None)
        if limit is None:
            raise self.error(node, f"`{ast.unparse(call)}` has no limit `{node.attr}`")
        return Const(PY_FLOAT if isinstance(limit, float) else PY_INT, limit, span=self.module.span(node))

    def target_fact(self, node: ast.Attribute) -> Const | EnumVal:
        """`target.warp_size`: a constant of the capture; `target.matrix_unit`: an enum member of the capture. Only the
        declared facts of `kernel_facts()` are read here, so a class variable is refused by name."""
        if node.attr not in kernel_facts():
            raise self.error(node, self.refused_fact(node.attr))
        value = getattr(self.target, node.attr, None)
        if isinstance(value, Enum):
            return EnumVal(value)
        if not isinstance(value, bool | int):
            raise self.error(node, self.refused_fact(node.attr))
        return Const(U1 if isinstance(value, bool) else PY_INT, value, span=self.module.span(node))

    def refused_fact(self, attr: str) -> str:
        """Why a target fact is refused on this target, and the form that reads it instead."""
        arch = self.target.arch
        if attr not in kernel_facts() and hasattr(self.target, attr):
            return (
                f"`target.{attr}` is not a fact a kernel reads on {arch}: a body reads the fields and public "
                "properties "
                "of `krn.facts.targets.Target`, such as `warp_size`, `shared_bytes` and `matrix_unit`. Instead: read "
                "one of those, or branch on the target's class with `match target:`"
            )
        if getattr(self.target, attr, None) is not None:
            return (
                f"`target.{attr}` is not a number, flag or enum member on {arch}, so a kernel cannot branch on it. "
                "Instead: branch on the target's class with `isinstance(target, <class>)` or `match target:`, or read "
                "`target.warp_size`, `target.shared_bytes` or `target.matrix_unit`"
            )
        owners = [
            cls
            for cls in Target.__subclasses__()
            if hasattr(cls, attr) or attr in {field.name for field in dataclasses.fields(cls)}
        ]
        if owners:
            owner = owners[0].__name__
            return (
                f"`target.{attr}` is not a fact of {arch}: `{attr}` belongs to {owner} targets only, so it is read "
                f"inside a branch on that class. Instead: write `if isinstance(target, {owner}) and "
                f"target.{attr} ...:` or `match target: case {owner}():`"
            )
        return (
            f"target {arch} has no fact `{attr}`: the facts are the attributes of `krn.facts.targets.Target`. "
            "Instead: check the name, such as `warp_size`, `shared_bytes` or `matrix_unit`"
        )

    def enum_member(self, node: ast.expr) -> Enum | None:
        """The enum member that an expression names at capture, or None for any other expression.

        A target fact, a local holding a member and a member such as `MatrixUnit.SIMDGROUP_8X8` name one. Any other
        expression is not evaluated here."""
        match node:
            case ast.Attribute(value=ast.Name(id="target"), attr=attr) if "target" not in self.env:
                if (
                    attr not in kernel_facts()
                ):  # no body reads an undeclared target fact, so it is refused here, by name
                    raise self.error(node, self.refused_fact(attr))
                return found if isinstance(found := getattr(self.target, attr, None), Enum) else None
            case ast.Name(id=name) if isinstance(bound := self.env.get(name), EnumVal):
                return bound.member
            case ast.Name() | ast.Attribute() if isinstance(found := self.module.sketch(node), Enum):
                return found
        return None

    def enum_compare(self, node: ast.Compare) -> Const | None:
        """Fold `==` and `!=` between enum members into a constant, or return None when neither side names a member.

        Both members are known at capture, so the comparison is a constant of the capture."""
        match self.enum_member(node.left), self.enum_member(node.comparators[0]):
            case None, None:
                return None
            case Enum() as left, Enum() as right if isinstance(node.ops[0], ast.Eq | ast.NotEq):
                return Const(U1, (left is right) == isinstance(node.ops[0], ast.Eq), span=self.module.span(node))
            case Enum() as left, Enum() as right:
                raise self.error(node, self.enum_refusal(node, left))
            case (Enum() as member, _) | (_, Enum() as member) if not isinstance(node.ops[0], ast.Eq | ast.NotEq):
                raise self.error(node, self.enum_refusal(node, member))
            case (Enum() as member, _) | (_, Enum() as member):
                enum = type(member).__name__
                raise self.error(
                    node,
                    f"`{ast.unparse(node)}` compares a {enum} member with a value that is not one, on "
                    f"{self.target.arch}. Instead: compare with a member of {enum}, such as `{enum}.{member.name}`, "
                    "or branch with `match`",
                )

    def enum_refusal(self, node: ast.Compare, member: Enum) -> str:
        """Why a comparison of enum members is refused on this target, and the comparison that folds instead."""
        enum, operator = type(member).__name__, node.ops[0]
        match operator:
            case ast.In() | ast.NotIn():
                why = f"a membership test over {enum} members is not a capture-time comparison"
            case ast.Is() | ast.IsNot():
                why = f"identity is not a capture-time comparison of {enum} members"
            case _:
                why = f"{enum} members have no order, so `{type(operator).__name__}` is refused"
        return (
            f"`{ast.unparse(node)}` compares {enum} members on {self.target.arch}, and {why}. Instead: compare with "
            f"`==` or `!=` against one member, such as `{enum}.{member.name}`, or branch with `match`"
        )

    def typed(self, found: Sketch | None, node: ast.AST) -> TypeVal | None:
        """The number type of a `krn` value: a type itself, or a selector resolved for the target."""
        if isinstance(found, Selector):
            try:
                found = found.resolve(self.target)
            except LookupError:
                raise TargetError(
                    ast.unparse(node),
                    self.target.arch,
                    "the target stores no float of that width",
                    "use a float of another width, or select a target that stores a float of that width",
                    span=self.module.span(node),
                ) from None
        return TypeVal(from_sketch(found)) if is_sketch_type(found) else None

    def package_value(self, node: ast.Name | ast.Attribute) -> Binding:
        """A name from `krn` used as a value: a number type, a selector or `AUTO`. `host` is never in a kernel."""
        self.reject_host(node)
        path, found = dotted(node) or ast.unparse(node), self.module.sketch(node)
        if found is AUTO:
            return AUTO_VALUE
        if isinstance(found, Enum):
            return EnumVal(found)
        if typed := self.typed(found, node):
            return typed
        if isinstance(found, FunctionType) and operation.registered(found):
            return OperationVal(found)
        if (function := self.source_function(found)) is not None and isinstance(function[1], ast.FunctionDef):
            return FunctionVal(function[0], function[1])
        if isinstance(found, float) and (math.isfinite(found) or path.rpartition(".")[2] in ("inf", "nan")):
            return Const(PY_FLOAT, found, span=self.module.span(node))
        if isinstance(found, int) and not isinstance(found, bool):  # an integer constant of a krn module
            return Const(PY_INT, found, span=self.module.span(node))
        if found is None and path in self.module.variables:
            return self.module_constant(path, node)
        if found is None and isinstance(written := self.module.imported_constant(path), ast.Constant | ast.UnaryOp):
            return self.expr(ast.copy_location(copy.deepcopy(written), node))
        if found is None:
            raise self.error(node, f"undefined name `{path}`{self.stdlib_hint(path)}")
        if self.is_complex_type(node):
            raise self.complex_refusal(node, f"the complex type `{path}` as a value, as in a conversion")
        raise self.error(node, f"`{path}` cannot be used as a value in a kernel")

    def module_constant(self, path: str, node: ast.AST) -> Expr:
        """The number a module constant writes, read from the text; another module variable is refused."""
        written = self.module.constants.get(path)
        if written is None or isinstance(written, ast.Tuple):
            raise self.error(
                node,
                f"module variable `{path}` is not visible in a kernel (kernels read their arguments, `Const` fields, "
                "other kernels, `krn` names and module constants written as number literals); pass it as an "
                "argument or a `Const` field",
            )
        return self.expr(ast.copy_location(copy.deepcopy(written), node))

    @staticmethod
    def stdlib_hint(path: str) -> str:
        """Why a name of the standard library is undefined in a kernel, and what stands in for it."""
        module = path.split(".")[0]
        if path == "float":
            return (
                "; use `krn.math.inf` and `krn.math.nan` for non-finite constants, "
                "`T.f32(x)` or `x.to(T.f32)` to convert"
            )
        if module == "math":
            return (
                "; the standard library's math returns Python floats, which would silently become f32: "
                "write `from krn import math`"
            )
        if module not in sys.stdlib_module_names:
            return ""
        replacement = STDLIB_REPLACEMENTS.get(module, "it has no equivalent in a kernel")
        return f"; the standard library is not available in a kernel: {replacement}"

    def reject_host(self, node: ast.expr) -> None:
        path = dotted(node) or ast.unparse(node)
        if inspect.ismodule(named := self.module.known(path.split(".")[0])) and named.__name__ == HOST_MODULE:
            raise self.error(node, f"`{path}` is host-only and cannot be used in a kernel")

    def refuse_sub_byte(self, node: ast.AST, what: str, dtype: Dtype) -> None:
        """Refuse `what` on elements of a sub-byte integer type. Those are packed by construction: a device array of
        them exists only as the packed image of a host copy (`krn.tensor`), so the element type states the physical
        packing. Unpacked f4e2m1 arrays (one code a byte) are not sub-byte and keep their tile and store paths."""
        if dtype.sub_byte:
            raise self.error(
                node,
                f"{what} is not built for {dtype} elements, which are packed two or four to a byte: load one element "
                "at a time with `x[i]`, or copy the values into an i8 or wider tensor",
            )

    def tensor(self, node: ast.expr) -> TensorRef:
        value = self.binding(node)
        if not isinstance(value, TensorVal):
            raise self.error(node, f"`{ast.unparse(node)}` is not a tensor")
        return value.ref

    def visit_Subscript(self, node: ast.Subscript) -> Binding:
        span = self.module.span(node)
        if isinstance(constant := self.module.sketch(node.value), MathConstant):
            return self.math_constant(constant, node)
        if isinstance(node.value, ast.Attribute) and node.value.attr == "shape":
            if isinstance(base := self.binding(node.value.value), Expr) and isinstance(base.type, TileType):
                axis = self.const_value(node.slice, "a shape index")
                if not isinstance(axis, int) or not 0 <= axis < len(base.shape):
                    name = ast.unparse(node.value.value)
                    raise self.error(node, f"`{name}` has {len(base.shape)} axes, no axis {axis}")
                return Const(PY_INT, base.shape[axis], span=span)
            ref, axis = (
                self.tensor(node.value.value),
                self.const_value(node.slice, "a shape index"),
            )
            if not isinstance(axis, int) or not 0 <= axis < ref.type.rank:
                raise self.error(
                    node,
                    f"`{ast.unparse(node.value.value)}` has {ref.type.rank} axes, no axis {axis}",
                )
            return self.axis_extent(ref, axis, span)
        base = self.binding(node.value)
        if isinstance(base, Seq):
            return self.sequence_index(base, node)
        if not isinstance(base, TensorVal):
            raise self.error(node.value, f"`{ast.unparse(node.value)}` is not a tensor")
        ref = base.ref
        items = self.indices(node.slice, ref, node)
        if any(isinstance(i, SliceExpr) for i in items):
            self.refuse_sub_byte(node, f"a tile of `{ast.unparse(node.value)}`", ref.type.dtype)
            slices = self.squeezed(items, ref)
            self.tiled = True
            return TileLoad(TileType(ref.type.dtype, tile_shape(slices)), ref, slices, span=span)
        return Load(ref.type.dtype.widened, ref, tuple(self.checked_indices(ref, items, node)), span=span)

    def indices(self, node: ast.expr, ref: TensorRef, whole: ast.expr) -> list[Expr]:
        """The index list of a subscript: all scalars (one element) or all slices (a tile)."""
        elements = node.elts if isinstance(node, ast.Tuple) else [node]
        if len(elements) != ref.type.rank:
            name = ".".join(ref.path)
            raise self.error(
                whole,
                f"tensor `{name}` has {ref.type.rank} axes but {len(elements)} indices were given",
            )
        saved, self.indexing = self.indexing, True
        try:
            items = [
                self.slice_expr(e, ref, axis) if isinstance(e, ast.Slice) else self.expr(e)
                for axis, e in enumerate(elements)
            ]
        finally:
            self.indexing = saved
        for item, element in zip(items, elements, strict=True):
            dtype = item.type
            if not isinstance(dtype, SliceType) and not (
                isinstance(dtype, Dtype) and (dtype.is_int or dtype == PY_INT)
            ):
                raise self.error(element, f"index must be an integer or a slice, got {dtype}")
            if isinstance(item, Const) and isinstance(item.value, int):
                if item.value < 0:
                    raise self.error(element, f"index {item.value} is negative; krn indices do not wrap")
                if ref.space is Space.SHARED and item.value >= ref.extent:
                    raise self.error(
                        element, f"index {item.value} is outside the extent {ref.extent} of a shared array"
                    )
        return items

    def squeezed(self, items: list[Expr], ref: TensorRef) -> tuple[SliceExpr, ...]:
        """Every axis of a subscript as a slice: a scalar index becomes a squeezed slice of extent 1, inside its axis
        when the index is an item of the loop over that extent."""
        return tuple(
            i
            if isinstance(i, SliceExpr)
            else SliceExpr(
                SliceType(1),
                i,
                span=i.span,
                squeeze=True,
                inside=self.owned_in_range(i, self.axis_extent(ref, axis, i.span)),
            )
            for axis, i in enumerate(items)
        )

    def axis_extent(self, ref: TensorRef, axis: int, span: Span) -> Expr:
        """The extent of `axis` of `ref`: a shared array's own, else the tensor's runtime dimension."""
        return Const(PY_INT, ref.extent, span=span) if ref.space is Space.SHARED else Dim(PY_INT, ref, axis, span=span)

    def slice_expr(self, node: ast.Slice | ast.Call, ref: TensorRef | None = None, axis: int = 0) -> SliceExpr:
        strided = node.step is not None if isinstance(node, ast.Slice) else len(node.args) > 2
        if strided:
            raise self.error(
                node, "a slice with a step is a strided view, which is not built yet; take the contiguous `start:stop`"
            )
        args = (node.lower, node.upper) if isinstance(node, ast.Slice) else tuple(node.args)
        lo, hi = args if len(args) == 2 and args[0] else (None, args[-1])
        span = self.module.span(node)
        start = self.expr(lo) if lo else Const(PY_INT, 0, span=span)
        stop = self.expr(hi) if hi else Const(PY_INT, self.whole_extent(ref, axis, node), span=span)
        match stop:
            case Const() if isinstance(start, Const):
                extent = int(stop.value - start.value)
            case Binary(op=Op.ADD, lhs=lhs, rhs=Const(value=int() as value)) if lhs == start:
                extent = value
            case _:
                raise self.error(
                    node,
                    f"slice extent must be a capture-time constant (known at capture), got the runtime value "
                    f"`{ast.unparse(hi or node)}`; a literal, a target fact or a `Const` field is known at capture. A "
                    "slice that ends at a runtime stop takes its capacity from `bounded(start, stop, C)`",
                )
        if extent <= 0:
            raise self.error(node, f"slice extent must be positive, got {extent}")
        return SliceExpr(SliceType(extent), start, span=span, inside=lo is None and hi is None)

    def whole_extent(self, ref: TensorRef | None, axis: int, node: ast.AST) -> int:
        """The extent of `axis` of `ref`, which a slice with no upper bound takes: a shared array's own, and a global
        tensor's once the launch supplies it by value (W3), which `NeedsConstant` asks it to."""
        if ref is None:
            raise self.error(node, "a slice needs an upper bound")
        if ref.space is Space.SHARED:
            return ref.extent
        name = ".".join(ref.path)
        if type(found := self.values.get(key := f"{name}.shape.{axis}")) is not int:
            message = (
                f"a slice with no upper bound reaches the end of axis {axis} of `{name}`, whose extent is a "
                "capture-time constant only where the launch supplies it from the array, and none did. Instead: write "
                "the upper bound, as `:n` with a `Const` n"
            )
            raise NeedsConstant(self.error(node, message), (key,))
        return found

    def element(self, node: ast.expr) -> Binding:
        value = self.binding(node)
        if value is None:
            raise self.error(node, "a sequence element must have a value")
        return value

    def snapshot(self, node: ast.expr) -> Binding:
        """An element of a sequence, evaluated once: a variable or an expression is copied into a fresh local."""
        value = self.element(node)
        if isinstance(value, FunctionVal | OperationVal):
            raise self.error(node, "a local function cannot be stored in a sequence: call it where it is defined")
        if isinstance(value, Expr) and not isinstance(value, Const):
            name = self.fresh("_element")
            self.assign_name(name, value, node, self.module.span(node))
            return self.env[name]
        return value

    def sequence_elements(self, elements: Sequence[ast.expr]) -> tuple[Binding, ...]:
        values: list[Binding] = []
        for element in elements:
            if isinstance(element, ast.Starred):
                value = self.binding(element.value)
                if not isinstance(value, Seq):
                    raise self.error(element, "a starred register sequence element must be a register sequence")
                values.extend(value.items)
            else:
                values.append(self.snapshot(element))
        return tuple(values)

    def visit_List(self, node: ast.List) -> Seq:
        return Seq(self.sequence_elements(node.elts), "list")

    def visit_Tuple(self, node: ast.Tuple) -> Seq:
        return Seq(self.sequence_elements(node.elts), "tuple")

    def sequence_length(self, node: ast.AST, name: str = "list") -> CaptureError:
        return self.error(
            node,
            f"a {name} needs a length known at capture, got the runtime length from `{ast.unparse(node)}`: "
            "use a Vector, a generator (`sum(... for ...)`) or a `Const` length; "
            "for a result allocated per launch see #return-contract",
        )

    def fixed_layout(self, node: ast.AST, name: str) -> None:
        raise self.error(
            node,
            f"a {name} has no fixed layout in registers: "
            "use a Vector, a generator (`sum(... for ...)`) or a `Const` length",
        )

    def visit_Set(self, node: ast.Set) -> None:
        self.fixed_layout(node, "set")

    def visit_SetComp(self, node: ast.SetComp) -> None:
        self.fixed_layout(node, "set")

    def visit_Dict(self, node: ast.Dict) -> None:
        self.fixed_layout(node, "dict")

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self.fixed_layout(node, "dict")

    def call_set(self, node: ast.Call) -> None:
        self.fixed_layout(node, "set")

    call_frozenset = call_set

    def call_dict(self, node: ast.Call) -> None:
        self.fixed_layout(node, "dict")

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        raise self.error(
            node,
            "a generator expression must be consumed by sum, min, max, any, all, tuple or list",
        )

    def sequence_index(self, sequence: Seq, node: ast.Subscript) -> Binding:
        index = node.slice
        if isinstance(index, ast.Slice):
            parts = [
                None if part is None else self.const_value(part, "a sequence slice")
                for part in (index.lower, index.upper, index.step)
            ]
            if any(part is not None and not isinstance(part, int) for part in parts):
                raise self.error(index, "a register sequence slice needs integer constants")
            lo, hi, step = (None if part is None else int(part) for part in parts)
            if step == 0:
                raise self.error(index, "a register sequence slice step must not be zero")
            return Seq(sequence.items[slice(lo, hi, step)], sequence.name)
        value = self.expr(index)
        if not isinstance(value, Const):
            raise self.error(
                index,
                "a register sequence is indexed by a capture-time constant, "
                f"got the runtime value `{ast.unparse(index)}`: "
                "iterate it (`for i, x in enumerate(xs)`) or use a Vector",
            )
        if not isinstance(value.value, int):
            raise self.error(index, "a register sequence index must be an integer")
        try:
            return sequence.items[value.value]
        except IndexError:
            raise self.error(
                index,
                f"register sequence index {value.value} is out of range for length {len(sequence.items)}",
            ) from None

    def known_constant(self, node: ast.expr) -> bool:
        """A side-effect-free eligibility check; evaluating an ineligible iterable must emit nothing."""
        match node:
            case ast.Constant():
                return True
            case ast.Name(id=name):
                return isinstance(self.env.get(name), Const)
            case ast.UnaryOp(operand=operand):
                return self.known_constant(operand)
            case ast.BinOp(left=left, right=right):
                return self.known_constant(left) and self.known_constant(right)
            case ast.Attribute(value=ast.Name(id="target")):
                return True
            case ast.Attribute(value=ast.Name(id=name), attr=attr):
                owner = self.env.get(name)
                return isinstance(owner, StructVal) and isinstance(owner.fields.get(attr), Const)
            case ast.Call(func=func, args=args, keywords=[]):
                if dotted(func) == "len" and len(args) == 1:
                    return self.sequence_candidate(args[0])
                if isinstance(func, ast.Name) and (found := self.module.lookup(func.id)):
                    return (
                        isinstance(found[1], ast.FunctionDef)
                        and foldable(found[1])
                        and all(self.known_constant(a) for a in args)
                    )
                return is_sketch_type(self.module.sketch(func)) and all(self.known_constant(a) for a in args)
        return False

    def sequence_candidate(self, node: ast.expr, *, ranges: bool = False) -> bool:
        if self.flatten_call(node):
            return True
        match node:
            case ast.Name(id=name):
                return isinstance(self.env.get(name), Seq)
            case ast.List() | ast.Tuple() | ast.ListComp():
                return True
            case ast.Subscript(value=value):
                return self.sequence_candidate(value, ranges=ranges)
            case ast.BinOp(left=left, right=right):
                return self.sequence_candidate(left, ranges=ranges) or self.sequence_candidate(right, ranges=ranges)
            case ast.Call(func=ast.Name(id="range"), args=args, keywords=[]):
                return ranges and all(self.known_constant(a) for a in args)
            case ast.Call(func=ast.Name(id=name), args=args) if name in ("list", "tuple"):
                return True
            case ast.Call(func=ast.Name(id=name), args=args) if name in (
                "zip",
                "enumerate",
                "reversed",
            ):
                count = 1 if name == "enumerate" else len(args)
                iterables = args[:count]
                return (
                    all(self.sequence_candidate(a, ranges=True) for a in iterables)
                    and (ranges or any(self.sequence_candidate(a) for a in iterables))
                    and (
                        name != "enumerate"
                        or (
                            all(self.known_constant(a) for a in args[1:])
                            and all(k.value is not None and self.known_constant(k.value) for k in node.keywords)
                        )
                    )
                )
        return False

    def compile_sequence(self, node: ast.expr, name: str = "list") -> Seq:
        if not self.sequence_candidate(node, ranges=True):
            raise self.sequence_length(node, name)
        if isinstance(node, ast.Call) and dotted(node.func) == "range":
            stride = self.range_stride(node)
            if not isinstance(stride.first, Const) or not isinstance(stride.count, Const):
                raise self.sequence_length(node, name)
            count = int(stride.count.value)
            if count > UNROLL_LIMIT:
                raise self.error(
                    node,
                    f"unrolling `{ast.unparse(node)}` would emit {count} copies; "
                    f"use a loop or a generator (the cap is {UNROLL_LIMIT})",
                )
            return Seq(
                tuple(
                    Const(
                        stride.first.type,
                        int(stride.first.value) + i * stride.step,
                        span=self.module.span(node),
                    )
                    for i in range(count)
                ),
                name,
            )
        value = self.binding(node)
        if not isinstance(value, Seq):
            raise self.sequence_length(node, name)
        return value

    def call_len(self, node: ast.Call) -> Expr:
        """A tensor's length is its first extent, `x.shape[0]`, and a register sequence's is its item count."""
        args = self.arguments(node, ("sequence",))
        value = self.binding(args["sequence"])
        if isinstance(value, TensorVal):
            extent = ast.parse(f"{ast.unparse(args['sequence'])}.shape[0]", mode="eval").body
            for part in ast.walk(extent):
                ast.copy_location(part, node)
            return self.expr(extent)
        if not isinstance(value, Seq):
            raise self.error(node, "`len` needs a tensor or a register sequence")
        return Const(PY_INT, len(value.items), span=self.module.span(node))

    def call_list(self, node: ast.Call) -> Seq:
        return self.sequence_call(node, "list")

    def call_tuple(self, node: ast.Call) -> Seq:
        return self.sequence_call(node, "tuple")

    def flatten_call(self, node: ast.expr) -> bool:
        return (
            isinstance(node, ast.Call)
            and (dotted(node.func) or "").split(".")[0] not in self.env
            and self.module.sketch(node.func) == chain.from_iterable
        )

    def flatten_sequence(self, node: ast.Call) -> Seq:
        """Flatten fixed register sequences in row order without a device iterator."""
        source = self.arguments(node, ("iterable",))["iterable"]
        rows = (
            self.comprehension(source, "tuple")
            if isinstance(source, ast.GeneratorExp)
            else self.compile_sequence(source)
        )
        items: list[Binding] = []
        for row in rows.items:
            if not isinstance(row, Seq):
                raise self.error(node, "`chain.from_iterable` needs register sequences for its rows")
            items.extend(row.items)
        return Seq(tuple(items), "tuple")

    def sequence_call(self, node: ast.Call, name: str) -> Seq:
        if not node.args and not node.keywords:
            return Seq((), name)
        args = self.arguments(node, ("iterable",))
        source = args["iterable"]
        if isinstance(source, ast.GeneratorExp):
            return self.comprehension(source, name)
        return Seq(self.compile_sequence(source, name).items, name)

    def visit_ListComp(self, node: ast.ListComp) -> Seq:
        return self.comprehension(node, "list")

    def comprehension(self, node: ast.ListComp | ast.GeneratorExp, name: str) -> Seq:
        outer = self.compile_sequence(node.generators[0].iter, name)
        names = {n.id for clause in node.generators for n in ast.walk(clause.target) if isinstance(n, ast.Name)}
        saved = {key: self.env.get(key) for key in names}
        weak = {key: self.weak.get(key) for key in names}
        shadowed = {key: self.maybe_unbound.pop(key) for key in names if key in self.maybe_unbound}
        for key in names:
            self.env.pop(key, None)
            self.weak.pop(key, None)
        try:
            values = self.comprehension_items(node, name, 0, outer)
        finally:
            for key, value in saved.items():
                if value is None:
                    self.env.pop(key, None)
                else:
                    self.env[key] = value
                self.weak.pop(key, None)
                if (previous := weak[key]) is not None:
                    self.weak[key] = previous
            self.maybe_unbound.update(shadowed)
        return Seq(values, name)

    def comprehension_items(
        self, node: ast.ListComp | ast.GeneratorExp, name: str, level: int, outer: Seq
    ) -> tuple[Binding, ...]:
        if level == len(node.generators):
            return self.sequence_elements([node.elt])
        clause = node.generators[level]
        if clause.is_async:
            raise self.error(clause, "async comprehensions are not supported")
        sequence = outer if level == 0 else self.compile_sequence(clause.iter, name)
        values: list[Binding] = []
        for item in sequence.items:
            self.unpack(clause.target, item, clause.target, unrolled=True)
            accepted = True
            for condition in clause.ifs:
                value = self.condition(condition)
                if not isinstance(value, Const):
                    raise self.sequence_length(condition, name)
                if not value.value:
                    accepted = False
                    break
            if accepted:
                values.extend(self.comprehension_items(node, name, level + 1, outer))
        return tuple(values)

    def call_enumerate(self, node: ast.Call) -> Seq:
        args = self.arguments(node, ("iterable",), ("start",))
        sequence = self.compile_sequence(args["iterable"])
        start = self.expr(args["start"]) if "start" in args else Const(PY_INT, 0, span=self.module.span(node))
        if not isinstance(start, Const):
            raise self.needs_constant(args["start"], start, "an unrolled enumerate start")
        if not isinstance(start.value, int):
            raise self.error(node, "an enumerate start must be an integer")
        return Seq(
            tuple(
                Seq((Const(start.type, i, span=self.module.span(node)), value), "tuple")
                for i, value in enumerate(sequence.items, start.value)
            ),
            "tuple",
        )

    def call_reversed(self, node: ast.Call) -> Seq:
        args = self.arguments(node, ("sequence",))
        value = self.compile_sequence(args["sequence"])
        return Seq(value.items[::-1], value.name)

    def call_zip(self, node: ast.Call) -> Seq:
        self.zip_keywords(node)
        sequences = [self.compile_sequence(a).items for a in node.args]
        return Seq(tuple(Seq(tuple(items), "tuple") for items in zip(*sequences, strict=False)), "tuple")

    def zip_keywords(self, node: ast.Call) -> None:
        for keyword in node.keywords:
            if keyword.arg != "strict" or self.const_value(keyword.value, "zip strict") is not False:
                raise self.error(
                    node,
                    "kernel `zip` stops at the shortest iterable; only `strict=False` is supported",
                )

    def visit_BinOp(self, node: ast.BinOp) -> Binding:
        if isinstance(node.op, ast.MatMult):
            return self.product(node)
        lhs, rhs = self.binding(node.left), self.binding(node.right)
        if isinstance(lhs, Seq) or isinstance(rhs, Seq):
            if isinstance(node.op, ast.Add) and isinstance(lhs, Seq) and isinstance(rhs, Seq):
                if lhs.name != rhs.name:
                    raise self.error(node, f"cannot concatenate {lhs.name} and {rhs.name} register sequences")
                return Seq(lhs.items + rhs.items, lhs.name)
            sequence, count = (lhs, rhs) if isinstance(lhs, Seq) else (rhs, lhs)
            if isinstance(node.op, ast.Mult) and isinstance(sequence, Seq):
                if isinstance(count, Const) and isinstance(count.value, int):
                    return Seq(sequence.items * count.value, sequence.name)
                raise self.sequence_length(node, sequence.name)
            raise self.error(node, f"operator `{ast.unparse(node.op)}` is not defined for a register sequence")
        return self.operate(
            type(node.op),
            self.require_expr(lhs, node.left),
            self.require_expr(rhs, node.right),
            node,
        )

    def operate(self, op: type[ast.operator], lhs: Expr, rhs: Expr, node: ast.AST) -> Expr:
        if self.widening is not None:
            lhs, rhs = self.accumulated(lhs, node), self.accumulated(rhs, node)
        if op is ast.Pow:
            return self.power(lhs, rhs, node)
        result = self.binary(BINOPS[op], lhs, rhs, node)
        dtype = element_dtype(result.type)
        if op is ast.Div and dtype.kind in (Kind.UINT, Kind.SINT, Kind.PY_INT):
            raise self.error(node, "`/` is for floats; use `//` for integer division")
        if op is ast.FloorDiv and not dtype.is_int and dtype != PY_INT:
            raise self.error(node, "`//` is for integers; use `/` for floats")
        return self.checked(result)

    def accumulated(self, value: Expr, node: ast.AST) -> Expr:
        """`value` inside a `+=` update, a float narrower than the accumulator widened to it exactly.

        The accumulator is the one in place, else the accumulator of the value's own type (`acc(f16)` is f32)."""
        dtype = element_dtype(value.type)
        if not dtype.is_float:
            return value
        wide = self.accumulator(dtype, node) if isinstance(self.widening, Auto) else self.widening
        return self.convert(wide, value, node) if isinstance(wide, Dtype) and wide.bits > dtype.bits else value

    def checked(self, result: Expr, explicit: bool = False) -> Expr:
        """The operation `result` after its failure checks: each check is a guard before the operation, which then runs
        on the operands the guards read, so a failing lane raises before it computes or stores anything. `explicit` adds
        the overflow checks of `checked_*`. An integer conversion keeps the low bits, so it is a `Truncate`, which never
        raises."""
        held = result
        checks = Checks(result, explicit=explicit, whole=self.whole_tiles).conditions()
        if checks:
            held = self.held(result)
            for check in Checks(held, explicit=explicit, whole=self.whole_tiles).conditions():
                self.out.append(self.failure(check, held.span))
        if isinstance(held, Cast) and held.dtype.is_int and (held.operand.dtype.is_int or held.operand.dtype == PY_INT):
            return Truncate(held.type, held.operand, span=held.span)
        return held

    def failure(self, check: Check, span: Span) -> Stmt:
        """The statement that fails where `check` holds: an `if` for a scalar operation, and for a tile one masked raise
        whose lanes are the elements that fail, each reported by the lane that owns it. Inside an arm of a `where`, the
        check fails only on the lanes that arm runs on."""
        if self.lane_guard is not None:
            check = dataclasses.replace(check, cond=self.conjunction(check.cond, self.lane_guard, span))
        if not check.cond.shape:
            return self.guard(check.cond, check.cls, span, check.message, generated=True)
        if self.caught:  # a masked raise is deferred, so no handler of its try ever catches it
            raise CaptureError(span, CAUGHT_TILE_FAILURE)
        if self.finalized:
            raise CaptureError(span, FINALLY_TILE_FAILURE)
        raised = self.raise_site(check.cls, span, [self.as_payload(check.message, span)], generated=True)
        return dataclasses.replace(raised, cond=check.cond)

    def checked_indices(self, ref: TensorRef, items: list[Expr], node: ast.AST) -> list[Expr]:
        """The indices of a scalar element access, each checked against its extent on the CPU before the access: an
        index past the extent, or below zero, raises IndexError naming the tensor, the axis, the index and the extent,
        and the lane stops there. A host process cannot take an out-of-bounds store, so every scalar element access on
        the CPU is checked. A tile slice takes no check: by contract a slice past its edge is masked, reading zero and
        storing nothing for those lanes (the invalid-lane rule), so it raises nothing and writes nothing past the
        extent. An item of an `items(extent)` loop over the same extent is in range by construction, and so is a
        constant index of a shared array (the capture refused an out-of-range one), so those take no check. The other
        targets keep their lowering until their checked lowering lands (roadmap/01-language/language.md, #bounds)."""
        if not self.target.loop_blocks or any(isinstance(index, SliceExpr) for index in items):
            return items
        span = self.module.span(node)
        name = self.shared_names.get(ref.path[0], ref.path[0]) if ref.space is Space.SHARED else ".".join(ref.path)
        checked = []
        for axis, index in enumerate(items):
            extent = self.axis_extent(ref, axis, span)
            if (isinstance(index, Const) and ref.space is Space.SHARED) or self.owned_in_range(index, extent):
                checked.append(index)
                continue
            held = self.temporary(index) if any(impure(part) for part in nested(index)) else index
            # compared as i64: an extent adopts the type it is compared with, and 256 as a u8 index's type is 0
            wide = held if held.type == PY_INT or held.dtype.bits >= I64.bits else self.widened(held, I64)
            below = self.binary(Op.LT, wide, Const(PY_INT, 0, span=span), node)
            beyond = self.binary(Op.GE, wide, extent, node)
            cond = self.binary(Op.LOR, below, beyond, node)
            message = Message.of(
                f"index {{}} is out of bounds for axis {axis} of `{name}` with extent {{}}",
                [self.scalar_tag(held, span), self.scalar_tag(extent, span)],
            )
            self.out.append(self.failure(Check(cond, IndexError, (message, (held, extent))), span))
            checked.append(held)
        return checked

    def owned_in_range(self, index: Expr, extent: Expr) -> bool:
        """Whether `index` is the item of a `for i in items(n)` loop whose `n` is the extent: such an item is in
        range."""
        return any(var == index and bound == extent for bound, var in self.item_loops)

    def held(self, expr: Expr) -> Expr:
        """The operation `expr` with each operand held in a variable, so its checks and the operation read it once."""
        match expr:
            case Binary(lhs=lhs, rhs=rhs):
                return dataclasses.replace(expr, lhs=self.temporary(lhs), rhs=self.temporary(rhs))
            case Cast(operand=operand) | Bitcast(operand=operand) | Unary(operand=operand):
                return dataclasses.replace(expr, operand=self.temporary(operand))
        return expr

    def temporary(self, expr: Expr) -> Expr:
        """`expr` held in a variable, so each check and the operation read it once and an operator chain stays linear in
        its size. A leaf stays itself, and so does pure index arithmetic, whose shape the passes that prove accesses and
        tiles read. An operand with an atomic or a collective is held even in an index, so it runs once."""
        if isinstance(expr, Var | Const | Param | Dim) or (isinstance(expr, Intrinsic) and not expr.args):
            return expr
        if not any(impure(node) for node in nested(expr)) and (self.indexing or expr.shape):
            return expr  # a tile is read again at each element, so a pure one stays an expression
        var = Var(expr.type, self.fresh("checked"), span=expr.span)
        self.locals[var.name] = var
        self.out.append(TileAssign(var, expr, span=expr.span) if expr.shape else Assign(var, expr, span=expr.span))
        if self.is_count(expr):  # a count held for its check is still a count
            self.launch_counts.add(var.name)
        return var

    def power(self, base: Expr, exponent: Expr, node: ast.AST) -> Expr:
        """Integer powers are repeated multiplication, checked like `*`; large or nonintegral float powers use libm."""
        dtype, span = element_dtype(base.type), self.module.span(node)
        if isinstance(base, Const) and isinstance(exponent, Const) and dtype.is_py and exponent.dtype.is_py:
            value = base.value**exponent.value
            if isinstance(value, complex):
                raise self.error(node, "a constant power must be real; convert the base to T.f32 for IEEE NaN")
            folded = PY_INT if dtype == PY_INT and isinstance(exponent.value, int) and exponent.value >= 0 else PY_FLOAT
            return Const(folded, value, span=span)
        if isinstance(exponent, Const) and isinstance(exponent.value, int):
            n = exponent.value
            if n < 0 and (dtype.is_int or dtype == PY_INT):
                raise self.error(
                    node,
                    "negative integer powers return a Python float; convert the base to T.f32",
                )
            if n >= 0 and (not dtype.is_float or n <= 8):
                if n == 0:
                    one = Const(dtype, 1.0 if dtype.is_float else 1, span=span)
                    return (
                        self.binary(Op.ADD, Fill(base.type, value=zero_const(base.dtype, span), span=span), one, node)
                        if isinstance(base.type, TileType)
                        else one
                    )
                if not isinstance(base.type, TileType):
                    base = self.temporary(base)  # every product reads the base, so an atomic in it runs once
                result: Expr | None = None
                while n:
                    if n & 1:
                        result = base if result is None else self.operate(ast.Mult, result, base, node)
                    n >>= 1
                    if n:
                        base = self.operate(ast.Mult, base, base, node)
                assert result is not None
                return result
        if dtype.is_int or dtype == PY_INT:
            exponent_dtype = element_dtype(exponent.type)
            if exponent_dtype.is_float or exponent_dtype.kind is Kind.PY_FLOAT:
                raise self.error(
                    node,
                    f"`**` on an integer base takes an integer exponent, got {exponent_dtype}: convert the base to a "
                    "float first, as `base.to(T.f32) ** exponent` or `f32(2) ** exponent` for a literal",
                )
            match node:
                case ast.BinOp(right=source) | ast.AugAssign(value=source) | ast.Call(args=[_, source]):
                    pass
                case _:
                    source = node
            raise self.needs_constant(source, exponent, "an integer exponent")
        if not isinstance(base.type, TileType) and not (base.dtype.is_float or base.dtype.kind is Kind.PY_FLOAT):
            raise self.error(node, f"`pow` is not defined for {base.type}")
        call = ast.copy_location(
            ast.Call(
                ast.Name("pow", ast.Load()), [self.held_operand(base, node), self.held_operand(exponent, node)], []
            ),
            node,
        )
        return self.operation_call(operation_source.named_function("krn.math.pow"), call)

    def visit_Compare(self, node: ast.Compare) -> Expr:
        """`a < b < c` is `a < b and b < c`: each operand is evaluated once, in order, and each comparator only where
        the comparisons before it hold, as Python evaluates them."""
        if len(node.ops) == 1:
            if (folded := self.enum_compare(node)) is not None:
                return folded
            return self.binary(COMPARES[type(node.ops[0])], self.expr(node.left), self.expr(node.comparators[0]), node)
        first = self.hold(self.expr(node.left), node.left, "_operand")
        return self._chain(self.expr(first), tuple(zip(node.ops, node.comparators, strict=True)), node)

    def _chain(self, left: Expr, pairs: tuple[tuple[ast.cmpop, ast.expr], ...], node: ast.Compare) -> Expr:
        """The comparisons of `left` with the operator and comparator of each pair. The first comparator is evaluated
        here, since its comparison always runs, and each later comparator in the arm of the comparisons before it."""
        (op, comparator), rest = pairs[0], pairs[1:]
        if not rest:
            return self.binary(COMPARES[type(op)], left, self.expr(comparator), node)
        right = self.expr(self.hold(self.expr(comparator), comparator, "_operand"))
        test = self.binary(COMPARES[type(op)], left, right, node)
        return self._short_circuit(Op.LAND, test, lambda: self._chain(right, rest, node), node)

    def visit_BoolOp(self, node: ast.BoolOp) -> Expr:
        op = Op.LAND if isinstance(node.op, ast.And) else Op.LOR
        value = self.mask(node.values[0])
        for operand in node.values[1:]:
            value = self._short_circuit(op, value, lambda operand=operand: self.mask(operand), node)
        return value

    def _short_circuit(self, op: Op, value: Expr, operand: Callable[[], Expr], node: ast.AST) -> Expr:
        """`value op operand`, where `operand` is captured only when `value` does not decide the result. A pure operand
        stays one expression; one with statements runs them in an arm that a flag guards. A tile is decided element by
        element, so a tile operand runs its statements in order and combines both sides elementwise."""
        if isinstance(value, Const) and bool(value.value) == (op is Op.LOR):
            return value
        saved, self.out = self.out, []
        right = operand()
        body, self.out = self.out, saved
        if not body or isinstance(value.type, TileType) or isinstance(right.type, TileType):
            self.out.extend(body)
            return self.binary(op, value, right, node)
        flag = self.declare(self.fresh("short_circuit"), U1, node)
        self.out.append(Assign(flag, value, span=self.module.span(node)))
        body.append(Assign(flag, right, span=self.module.span(node)))
        self.closed.append(body)
        self.out.append(
            If(
                flag,
                tuple(body) if op is Op.LAND else (),
                tuple(body) if op is Op.LOR else (),
                span=self.module.span(node),
            )
        )
        return flag

    def visit_UnaryOp(self, node: ast.UnaryOp) -> Expr:
        operand, span = self.expr(node.operand), self.module.span(node)
        dtype = element_dtype(operand.type)
        if dtype.kind is Kind.TOKEN:
            raise self.opaque_token("a unary operator", node)
        match node.op:
            case ast.Not() if dtype == U1:
                return (
                    Const(U1, not operand.value, span=span)
                    if isinstance(operand, Const)
                    else Unary(operand.type, Op.NOT, operand, span=span)  # a tile of answers negates to a tile
                )
            case ast.USub() if dtype in tabled.PAIRS:
                return self.call_row(STORED_FILE, "negative", [operand], node)
            case ast.USub() if dtype in tabled.TABLED or dtype in tabled.COMPLEX:
                return self.table_read("negative", dtype, [operand], node)
            case ast.USub() if self.untabled(dtype):  # times -1, which keeps the sign of a zero
                return self.held_binary(Op.MUL, dtype, operand, Const(PY_FLOAT, -1.0, span=span), node)
            case ast.USub() if not dtype.arithmetic:
                raise self.stored_only("-", dtype, node)
            case ast.USub() if dtype.is_rational:
                return self.call_row(RATIONAL_FILE, "negative", [operand], node)
            case ast.USub() if dtype == PY_COMPLEX and (literal := self.literal_value(operand)) is not None:
                return self.complex_literal(-literal, span)
            case ast.USub() if dtype.is_float or dtype.is_py or dtype.is_complex or dtype.kind is Kind.SINT:
                if not isinstance(operand, Const):
                    return self.checked(Unary(operand.type, Op.NEG, operand, span=span))
                if dtype.kind is Kind.SINT and not dtype.fits(-operand.value):
                    raise self.error(node, f"constant -({operand.value}) does not fit {dtype}", ConstantOverflowError)
                return Const(dtype, -operand.value, span=span)
            case ast.Invert() if dtype.is_int:
                return Unary(operand.type, Op.INVERT, operand, span=span)
            case ast.USub() if dtype.kind is Kind.PACKED and dtype.lane is not None and dtype.lane.is_int:
                row = f"simd.vneg{dtype.lanes}"
                self.available(catalog.BY_NAME[row], node)
                return Intrinsic(operand.type, row, (operand,), span=span)
        raise self.error(node, f"unary `{type(node.op).__name__}` is not defined for {dtype}")

    def value_arm(self, node: ast.expr) -> Expr:
        """A branch of a runtime conditional, which must be a value: a device function cannot be chosen at run time."""
        value = self.binding(node)
        if isinstance(value, FunctionVal | OperationVal):
            raise self.error(
                node,
                f"a runtime condition cannot select `{ast.unparse(node)}`, a device function: choose it with a "
                "capture-time constant, or branch with if/else and assign the function in each arm",
            )
        return self.require_expr(value, node)

    def visit_IfExp(self, node: ast.IfExp) -> Binding | None:
        cond = self.mask(node.test)
        if isinstance(cond, Const):  # a capture-time test keeps one branch, which may be a device function or operator
            return self.binding(node.body if cond.value else node.orelse)
        saved, self.out = self.out, []
        then = self.value_arm(node.body)
        then_body, self.out = self.out, []
        orelse = self.value_arm(node.orelse)
        else_body, self.out = self.out, saved
        self.refuse_joined_arms(then, orelse, then_body, else_body, node)
        if any(isinstance(e.type, TileType) for e in (cond, then, orelse)):  # a tile conditional is `where`
            if then_body or else_body:
                raise self.error(
                    node,
                    "a tile conditional cannot hold statements: a branch that emits one must be named before the "
                    "conditional, as `value = ...`",
                )
            return self.where(cond, then, orelse, self.module.span(node))
        return self.branch_value(cond, then, then_body, orelse, else_body, node)

    def refuse_joined_arms(
        self, then: Expr, orelse: Expr, then_body: list[Stmt], else_body: list[Stmt], node: ast.AST
    ) -> None:
        """Refuse an arm that holds a barrier, a collective or an mbarrier arrival: only its own threads reach it."""
        if any(joins_value(e) for e in (then, orelse)) or joins((*then_body, *else_body)):
            raise self.error(
                node,
                "a barrier or a collective sits in one arm of a conditional expression, so only the threads of that "
                "arm reach it: compute it before the conditional and select its result",
            )
        if any(element_dtype(e.type).kind is Kind.TOKEN for e in (then, orelse)):
            raise self.error(
                node,
                "an mbarrier arrival sits in one arm of a conditional expression, and its token joins with nothing: "
                "bind each arrival to a name before the conditional",
            )

    def branch_value(
        self, cond: Expr, then: Expr, then_body: list[Stmt], orelse: Expr, else_body: list[Stmt], node: ast.AST
    ) -> Expr:
        """The value of a scalar conditional from its captured arms: a select when neither arm holds statements, else a
        result that an If assigns, so each arm's statements run only where its side of `cond` holds. The arms take C's
        usual arithmetic conversions first, as `?:` does: a count meeting a signed arm, an integer meeting a float."""
        then, orelse = self.counted(then, orelse), self.counted(orelse, then)
        then, orelse = self.floated(then, orelse, node), self.floated(orelse, then, node)
        dtype = self.arith.common(element_dtype(then.type), element_dtype(orelse.type))
        if dtype is None:
            raise self.error(node, f"branches of a conditional have types {then.type} and {orelse.type}")
        then, orelse = self.coerce(then, dtype, node), self.coerce(orelse, dtype, node)
        span = self.module.span(node)
        if not then_body and not else_body:
            return Select(dtype, cond, then, orelse, span=span)
        result = self.declare(self.fresh("conditional"), dtype, node)
        then_body.append(Assign(result, then, span=span))
        else_body.append(Assign(result, orelse, span=span))
        self.closed.extend((then_body, else_body))
        self.out.append(If(cond, tuple(then_body), tuple(else_body), span=span))
        return result

    def where_call(self, function: FunctionType, node: ast.Call) -> Binding | None:
        """`where(c, x, y)` with each arm captured under its side of `c`, as the arms of a conditional are. An arm that
        holds statements runs only where its side holds: a scalar `where` is an If that assigns the result, and a tile
        `where` keeps its statements in order with each failing lane masked by its side, so a lane that does not take
        an arm never raises from it. Arms with no statements are the operation as before."""
        args = self.arguments(node, ("condition", "x", "y"))
        condition = self.mask(args["condition"])
        span = self.module.span(node)
        then, then_body = self.arm(condition, args["x"], node)
        orelse, else_body = self.arm(Unary(condition.type, Op.NOT, condition, span=span), args["y"], node)
        if not then_body and not else_body:
            return self.expand_operation(function, self.held_call(node, condition, then, orelse))
        if any(isinstance(e.type, TileType) for e in (condition, then, orelse)):
            self.out.extend((*then_body, *else_body))
            return self.expand_operation(function, self.held_call(node, condition, then, orelse))
        self.refuse_joined_arms(then, orelse, then_body, else_body, node)
        return self.branch_value(condition, then, then_body, orelse, else_body, node)

    def polyval_call(self, node: ast.Call) -> Expr:
        """`polyval(x, (c0, c1, ..., cn))` is c0 + c1 x + ... + cn x**n by Horner's rule, (cn x + c(n-1)) x + ....

        Each step is one fused multiply-add for an f32 or an f64, which every target has as an instruction: one
        rounding a coefficient, and the same result on every device. Another type, such as a half on a CPU, has
        no such instruction everywhere and takes the product and the sum. A coefficient is a literal of the type
        of x."""
        x, coefficients = self.series_operands("polyval", node)
        fused = element_dtype(self.expr(x).type) in (F32, F64)
        total = coefficients[-1]
        for coefficient in reversed(coefficients[:-1]):
            step = ast.BinOp(ast.BinOp(total, ast.Mult(), x), ast.Add(), coefficient)
            total = self.fused_step(x, total, coefficient, node) if fused else step
        return self.expr(ast.fix_missing_locations(ast.copy_location(total, node)))

    def fused_step(self, x: ast.Name, total: ast.expr, coefficient: ast.expr, node: ast.Call) -> ast.Name:
        """One step of Horner's rule, `fma(x, total, coefficient)`, computed and read back through a name."""
        fma = operation_source.named_function("krn.math.fma")
        call = ast.fix_missing_locations(ast.copy_location(ast.Call(node.func, [x, total, coefficient], []), node))
        return self.held_operand(self.require_expr(self.call_operation(fma, call), node), node)

    def chebval_call(self, node: ast.Call) -> Expr:
        """`chebval(x, (c0, c1, ..., cn))` is the Chebyshev series c0 T0(x) + ... + cn Tn(x) by Clenshaw's
        recurrence b(k) = c(k) + 2 x b(k+1) - b(k+2), from b(n+1) = b(n+2) = 0 down to c0 + x b(1) - b(2). The two
        zeros are x * 0.0, so a NaN or an infinite x gives NaN, and each b is held once."""
        x, coefficients = self.series_operands("chebval", node)
        first = second = self.series_term(ast.BinOp(x, ast.Mult(), ast.Constant(0.0)), node)
        for coefficient in reversed(coefficients[1:]):
            twice = ast.BinOp(ast.BinOp(ast.Constant(2.0), ast.Mult(), x), ast.Mult(), first)
            step = ast.BinOp(ast.BinOp(coefficient, ast.Add(), twice), ast.Sub(), second)
            first, second = self.series_term(step, node), first
        last = ast.BinOp(ast.BinOp(coefficients[0], ast.Add(), ast.BinOp(x, ast.Mult(), first)), ast.Sub(), second)
        return self.expr(ast.fix_missing_locations(ast.copy_location(last, node)))

    def series_operands(self, name: str, node: ast.Call) -> tuple[ast.Name, list[ast.expr]]:
        """The value and the coefficients of a `polyval` or `chebval` call: the value held under a name, so
        each term reads it once, and the coefficients as the call writes them, the constant term first. They are a
        tuple written at the call, since the terms are captured as the kernel's own arithmetic."""
        args = self.arguments(node, ("x", "c"))
        written = self.named_series(args["c"])
        match written:
            case ast.Tuple(elts=[_, _, *_] as coefficients) if not any(
                isinstance(c, ast.Starred) for c in coefficients
            ):
                return self.series_term(args["x"], node), coefficients
        raise self.error(
            args["c"],
            f"`{name}` takes its coefficients as a tuple of 2 or more written at the call or named by a module "
            f"constant, the constant term first: `{name}(x, (c0, c1, c2))`",
        )

    def named_series(self, written: ast.expr) -> ast.expr:
        """The tuple a name stands for where coefficients are named, else the expression as written.

        A module constant is read from the text of its module, and a tuple of `krn`, such as one of
        `krn.math.cte`, from the package."""
        if isinstance(written, ast.Name) and written.id in self.module.constants:
            return copy.deepcopy(self.module.constants[written.id])
        found = self.module.sketch(written) if isinstance(written, ast.Name | ast.Attribute) else None
        if isinstance(found, Sequence) and found and all(isinstance(part, int | float) for part in found):
            parts: list[ast.expr] = [ast.Constant(part) for part in found]
            return ast.fix_missing_locations(ast.copy_location(ast.Tuple(parts, ast.Load()), written))
        return written

    def series_term(self, written: ast.expr, node: ast.Call) -> ast.Name:
        """The value of an expression of a series, computed once and read back through a name."""
        located = ast.fix_missing_locations(ast.copy_location(written, node))
        return self.held_operand(self.temporary(self.expr(located)), node)

    def arm(self, side: Expr, node: ast.expr, site: ast.AST) -> tuple[Expr, list[Stmt]]:
        """An arm of a `where`, its value and its statements, captured with the lanes `side` admits: the lanes of an
        enclosing arm narrow it further, so a nested `where` is predicated by every side around it."""
        saved, self.out = self.out, []
        outer, span = self.lane_guard, self.module.span(site)
        self.lane_guard = side if outer is None else self.conjunction(outer, side, span)
        value = self.expr(node)
        self.lane_guard = outer
        body, self.out = self.out, saved
        return value, body

    def conjunction(self, a: Expr, b: Expr, span: Span) -> Expr:
        """`a and b` lane by lane: a u1 tile where either side is one, aligned as the operands of a tile step are."""
        shape = self.broadcast(a.type, b.type, span)
        lhs, rhs = self.aligned((a, b), span)
        return Binary(U1 if shape is None else TileType(U1, shape), Op.LAND, lhs, rhs, span=span)

    def held_call(self, node: ast.Call, condition: Expr, x: Expr, y: Expr) -> ast.Call:
        """A call of `where` on three values already captured, each held under a name so the call reads it once."""
        return ast.copy_location(ast.Call(node.func, [self.held_operand(v, node) for v in (condition, x, y)], []), node)

    def check_broadcast_effects(
        self, operands: Sequence[Expr], shape: tuple[int, ...] | None, node: ast.AST | Span
    ) -> None:
        def atomic(expression: Expr) -> bool:
            return (
                isinstance(expression, Atomic)
                or (
                    isinstance(expression, Intrinsic)
                    and not is_elementwise(expression)
                    and catalog.BY_NAME[expression.name].atomic is not None
                )
                or any(atomic(child) for child in children(expression))
            )

        if shape is not None and any(not operand.shape and atomic(operand) for operand in operands):
            raise self.error(
                node,
                "bind scalar atomic results to local variables before broadcasting over a tile; "
                "the scalar emitter would otherwise repeat the atomic for each lane",
            )

    def complex_operands(self, op: Op, lhs: Expr, rhs: Expr, node: ast.AST) -> tuple[Expr, Expr]:
        """The operands of `+ - * /` as two values of one complex type.

        A Python number, or a real value of the type of the parts, becomes the complex value with a zero imaginary
        part, as NumPy promotes it. Two complex types, or a real value of another type, are refused: nothing converts
        between float types silently."""
        if op not in COMPLEX_OPS:
            raise self.error(node, f"`{op}` is not defined for complex values: {COMPLEX_TAKES}")
        first, second = self.complex_pair(lhs, rhs, node)
        if not first.dtype.arithmetic:
            raise self.stored_only(str(op), first.dtype, node)
        return first, second

    def complex_equality(self, op: Op, lhs: Expr, rhs: Expr, node: ast.AST) -> Expr:
        """`lhs == rhs` or `lhs != rhs` of complex values, from their parts, as NumPy compares them.

        2 values are equal when both parts are, so a NaN part makes them unequal. 2 literals fold as Python folds
        them, and each operand is read once."""
        a, b = self.literal_value(lhs), self.literal_value(rhs)
        if a is not None and b is not None:
            # a Python integer compares by its own value: as a complex it would round past 2**53
            exact = [side.value if isinstance(side, Const) else value for side, value in ((lhs, a), (rhs, b))]
            return Const(U1, (exact[0] == exact[1]) == (op is Op.EQ), span=self.module.span(node))
        first, second = (self.temporary(value) for value in self.complex_pair(lhs, rhs, node))
        real, imag = (
            self.binary(op, self.complex_math(fn, first, node), self.complex_math(fn, second, node), node)
            for fn in (Fn.REAL, Fn.IMAG)
        )
        return self.binary(Op.LAND if op is Op.EQ else Op.LOR, real, imag, node)

    def complex_pair(self, lhs: Expr, rhs: Expr, node: ast.AST) -> tuple[Expr, Expr]:
        """2 operands, one of them complex, as two values of one complex type."""
        left, right = element_dtype(lhs.type), element_dtype(rhs.type)
        dtype = self.complex_type(left, right, node)
        first, second = self.lifted_complex(lhs, dtype, node), self.lifted_complex(rhs, dtype, node)
        if first is None or second is None:
            part = part_of(dtype)
            raise self.error(
                node,
                f"complex arithmetic takes values of one complex type, its {part} parts or Python numbers, got "
                f"{left} and {right}: convert the other operand with .to({part})",
            )
        return first, second

    def complex_type(self, left: Dtype, right: Dtype, node: ast.AST) -> Dtype:
        """The complex type 2 operands compute in.

        It is the type of the complex operand, or, beside a complex literal, the complex type whose parts have the type
        of the float operand."""
        typed = next((dtype for dtype in (left, right) if dtype.is_complex and dtype != PY_COMPLEX), None)
        if typed is not None:
            return typed
        real = right if left == PY_COMPLEX else left
        if complex_of(real) not in COMPLEX:
            raise self.error(
                node,
                f"a complex literal beside a {real} value has no complex type to take: the parts of one are f16 (c32), "
                "f32 (c64) or f64 (c128), so convert the value with .to(T.f32) first",
            )
        return complex_of(real)

    def lifted_complex(self, value: Expr, dtype: Dtype, node: ast.AST | Span) -> Expr | None:
        """`value` as the complex type `dtype`, or None where that type does not take it.

        A value of the type is itself, a complex literal gives its 2 parts, and a Python number or a real value of the
        type of the parts is the complex value with a zero imaginary part."""
        own = element_dtype(value.type)
        if own == dtype:
            return value
        if own == PY_COMPLEX and isinstance(value, Math):
            return self.complex_of_parts(dtype, value.args[0], value.args[1], node)
        if own == part_of(dtype) or (isinstance(value, Const) and own.is_py):
            return self.complex_of_parts(dtype, value, Const(PY_FLOAT, 0.0, span=self.site(node)), node)
        return None

    def folded_complex(self, op: Op, lhs: Expr, rhs: Expr, node: ast.AST) -> Expr | None:
        """`lhs op rhs` of 2 untyped literals, folded as Python folds it, or None where an operand has a type."""
        a, b = self.literal_value(lhs), self.literal_value(rhs)
        if a is None or b is None:
            return None
        if op not in COMPLEX_FOLDS:
            raise self.error(node, f"`{op}` is not defined for complex values: {COMPLEX_TAKES}")
        try:
            folded = COMPLEX_FOLDS[op](a, b)
        except ZeroDivisionError:
            raise self.error(node, "a complex literal is divided by zero") from None
        if not (math.isfinite(folded.real) and math.isfinite(folded.imag)):
            raise self.error(
                node,
                f"`{op}` of 2 complex literals has a part beyond every float type, which reads as infinity; build the "
                "value from `krn.math.inf`, as `T.c64(0.0, math.inf)`",
                ConstantOverflowError,
            )
        return self.complex_literal(folded, self.module.span(node))

    @staticmethod
    def complex_literal(value: complex, span: Span) -> Math:
        """A Python complex literal: its 2 parts as Python floats, with no type until an operand gives it one."""
        parts = (Const(PY_FLOAT, value.real, span=span), Const(PY_FLOAT, value.imag, span=span))
        return Math(PY_COMPLEX, Fn.COMPLEX, parts, span=span)

    @staticmethod
    def literal_value(e: Expr) -> complex | None:
        """The number an untyped literal holds, as a Python complex, or None for a typed value."""
        match e:
            case Math(type=Dtype() as dtype, args=(Const(value=real), Const(value=imag))) if dtype == PY_COMPLEX:
                return complex(real, imag)
            case Const(dtype=dtype, value=value) if dtype in (PY_INT, PY_FLOAT):
                if abs(value) <= sys.float_info.max:
                    return complex(value)
                return complex(math.inf if value > 0 else -math.inf)  # an integer past every float: a fold refuses it
        return None

    def complex_refusal(self, node: ast.AST, what: str) -> CaptureError:
        """The refusal of a complex form whose lowering is not built: it names the feature and what a complex value
        takes today."""
        return self.error(
            node,
            f"{what} is not built yet (#complex-arithmetic): build a complex value from two parts, as "
            "`c64(real, imag)`, or convert a real one with `.to(T.c64)`",
        )

    def complex_from_parts(self, dtype: Dtype, node: ast.Call) -> Expr:
        """`c64(real, imag)`: a complex value of two real parts of its component type. A literal adopts that type; a
        part of another float type is refused, since a complex value does not convert implicitly."""
        args = self.arguments(node, ("real", "imag"))
        part = part_of(dtype)
        parts = [self.expr(args[name]) for name in ("real", "imag")]
        for value in parts:
            if not (isinstance(value, Const) and value.dtype.is_py) and element_dtype(value.type) != part:
                raise self.error(
                    node,
                    f"`{ast.unparse(node.func)}` takes two {part} parts, got {element_dtype(value.type)}: convert "
                    f"the part with .to({part})",
                )
        return self.complex_of_parts(dtype, parts[0], parts[1], node)

    def complex_conversion(self, dtype: Dtype, e: Expr, node: ast.AST) -> Expr:
        """An explicit conversion to a complex type.

        A real value takes a zero imaginary part, and a complex value of the other width converts each part as a float
        converts. A complex value has no conversion to a real type, as Python's `float(z)` has none, since `.real`,
        `.imag` and `abs` are three different real numbers."""
        source = element_dtype(e.type)
        if not dtype.is_complex:
            raise self.error(
                node,
                f"a {source} value does not convert to {dtype}: take its `.real`, its `.imag` or `abs` of it, which "
                "say which real number is meant",
            )
        part = part_of(dtype)
        if not source.is_complex:
            zero = Const(PY_FLOAT, 0.0, span=self.module.span(node))
            return self.complex_of_parts(dtype, self.convert(part, e, node), zero, node)
        real, imag = (self.convert(part, self.complex_math(fn, e, node), node) for fn in (Fn.REAL, Fn.IMAG))
        return self.complex_of_parts(dtype, real, imag, node)

    def complex_of_parts(self, dtype: Dtype, real: Expr, imag: Expr, node: ast.AST | Span) -> Expr:
        """The complex value of `dtype` whose parts are `real` and `imag`.

        Each part is a value of the part type, or a Python number, which takes that type."""
        part = part_of(dtype)
        real, imag = self.aligned([self.coerce(value, part, node) for value in (real, imag)], node)
        shape = self.broadcast(real.type, imag.type, node)
        self.check_broadcast_effects((real, imag), shape, node)
        return Math(
            TileType(dtype, shape) if shape is not None else dtype,
            Fn.COMPLEX,
            (real, imag),
            span=self.site(node),
        )

    def complex_math(self, fn: Fn, value: Expr, node: ast.AST) -> Expr:
        """A part, the conjugate or the modulus of a complex value, elementwise: the parts and the modulus are floats of
        the component type, and the conjugate keeps the complex type."""
        dtype = value.dtype if fn is Fn.CONJ else part_of(value.dtype)
        return Math(
            TileType(dtype, value.shape) if value.shape else dtype,
            fn,
            (value,),
            span=self.module.span(node),
        )

    def complex_value(self, node: ast.expr, kind: Kind = Kind.COMPLEX) -> Expr | None:
        """The complex value an expression of the kernel is, or the fraction for `Kind.RATIONAL`, else None. A
        name that is not a local of the kernel is left to its own refusal, so that a module name such as `np` keeps
        its message."""
        local = isinstance(node, ast.Name) and node.id in self.env
        if not (local or isinstance(node, (ast.Subscript, ast.BinOp, ast.UnaryOp))):
            return None
        value = self.binding(node)
        return value if isinstance(value, Expr) and value.dtype.kind is kind else None

    def floated(self, value: Expr, other: Expr, node: ast.AST) -> Expr:
        """`value` converted to a float where it is a fixed-width integer meeting one, as C's arithmetic does.

        It takes a typed float partner's type, and f32 beside a Python float (CUDA's `0.5f`); a Python int already
        adopts its partner's type, and a bool stays a bool."""
        mine, theirs = element_dtype(value.type), element_dtype(other.type)
        if not mine.is_int or mine == U1 or not (theirs.is_float or theirs == PY_FLOAT):
            return value
        return self.convert(theirs if theirs.is_float else F32, value, node)

    def counted(self, value: Expr, other: Expr) -> Expr:
        """`value` as a signed integer where it is a count meeting one, or meeting a run-time Python int.

        A count takes a signed partner's type of 32 bits or more, and i32 beside a Python int of unknown sign (a field,
        a parameter, an extent) or a negative literal; a non-negative literal still takes the count's type. A launch
        keeps every axis below 2**31 blocks, so the count fits exactly: `block.index().x * 64 + offset` takes no
        cast."""
        partner = element_dtype(other.type)
        signed = partner.kind is Kind.SINT and partner.bits >= 32
        unsigned_literal = isinstance(other, Const) and isinstance(other.value, int) and other.value >= 0
        if element_dtype(value.type) != U32 or not (signed or (partner == PY_INT and not unsigned_literal)):
            return value
        return Cast(partner if signed else I32, value, span=value.span) if self.is_count(value) else value

    def is_count(self, value: Expr) -> bool:
        """Whether `value` is a launch count, a non-negative integer a launch bounds.

        It is a block or thread index, a local holding one, or counts, tensor extents and non-negative literals added,
        multiplied, divided or reduced modulo one another."""
        match value:
            case Cast(operand=operand):
                return self.is_count(operand)
            case Binary(op=Op.ADD | Op.MUL | Op.DIV | Op.MOD, lhs=lhs, rhs=rhs):
                return self.is_count(lhs) and self.is_count(rhs)
        return self.counts_alone(value)

    def counts_alone(self, value: Expr) -> bool:
        """Whether `value` is a count alone: a launch index, a local holding one, an extent or a literal >= 0."""
        return (
            (isinstance(value, Intrinsic) and (value.name.startswith(COUNT_AXES) or value.name in COUNT_NAMES))
            or (isinstance(value, Var) and value.name in self.launch_counts)
            or isinstance(value, Dim)
            or (isinstance(value, Const) and type(value.value) is int and value.value >= 0)
        )

    def is_complex_type(self, node: ast.expr) -> bool:
        """Whether the name or dotted name is a complex number type, `c64` or `c128`, of `krn`."""
        return get_origin(self.module.sketch(node)) is cfp

    def binary(self, op: Op, lhs: Expr, rhs: Expr, node: ast.AST) -> Expr:
        """Type check `lhs op rhs` with the design's arithmetic and build the node, folding literals."""
        if Kind.TOKEN in (element_dtype(lhs.type).kind, element_dtype(rhs.type).kind):
            raise self.opaque_token(f"`{op}`", node)
        lhs, rhs = self.aligned((lhs, rhs), node)
        lhs, rhs = self.counted(lhs, rhs), self.counted(rhs, lhs)
        if op not in INTEGER_ONLY:
            lhs, rhs = self.floated(lhs, rhs, node), self.floated(rhs, lhs, node)
        if Kind.PACKED in (element_dtype(lhs.type).kind, element_dtype(rhs.type).kind):
            return self.packed_binary(op, lhs, rhs, node)
        if op in COMPARISONS and self.mixed_integers(lhs, rhs):
            return self.compare_integers(op, lhs, rhs, node)
        left, right = element_dtype(lhs.type), element_dtype(rhs.type)
        if Kind.RATIONAL in (left.kind, right.kind):
            return self.rational_binary(op, lhs, rhs, node)
        if Kind.COMPLEX in (left.kind, right.kind):
            if (left in tabled.PAIRS or right in tabled.PAIRS) and op in STORED_ROWS:
                return self.call_row(STORED_FILE, STORED_ROWS[op], list(self.complex_pair(lhs, rhs, node)), node)
            if (left in tabled.COMPLEX or right in tabled.COMPLEX) and op in TABLED_COMPLEX:
                stored = left if left in tabled.COMPLEX else right
                return self.table_read(TABLED_OPERATORS[op], stored, self.complex_pair(lhs, rhs, node), node)
            if op in (Op.EQ, Op.NE):
                return self.complex_equality(op, lhs, rhs, node)
            if (folded := self.folded_complex(op, lhs, rhs, node)) is not None:
                return folded
            lhs, rhs = self.complex_operands(op, lhs, rhs, node)
            left, right = element_dtype(lhs.type), element_dtype(rhs.type)
        shift = op in (Op.SHL, Op.SHR)
        # a shift keeps its left operand's type whatever the count's; a Python integer on the left has none, so it takes
        # the count's, as a literal beside any other operator does
        keeps = shift and not left.is_py and (right.is_int or right == PY_INT)
        dtype = left if keeps else self.arith.common(left, right)
        if dtype is None:
            hint = "int to float is never implicit; " if left.is_float != right.is_float else ""
            raise self.error(
                node,
                f"dtype mismatch in `{op}`: {left} and {right}; {hint}convert one side: {left}(x) or x.to({left})",
            )
        if op in INTEGER_ONLY and not (dtype.is_int or dtype == PY_INT):
            raise self.error(node, f"`{op}` is only defined for integers, got {dtype}")
        shape = self.broadcast(lhs.type, rhs.type, node)
        self.check_broadcast_effects((lhs, rhs), shape, node)
        compare = op in (Op.LT, Op.LE, Op.GT, Op.GE, Op.EQ, Op.NE, Op.LAND, Op.LOR)
        if op in (Op.LAND, Op.LOR) and dtype != U1:
            raise self.error(node, f"`{op}` needs u1 operands, got {dtype}")
        if dtype in tabled.TABLED and op in TABLED_OPERATORS:
            return self.table_read(TABLED_OPERATORS[op], dtype, [lhs, rhs], node)
        if self.untabled(dtype) and op in TABLED_OPERATORS:
            return self.held_binary(op, dtype, lhs, rhs, node)
        if not dtype.arithmetic:
            raise self.stored_only(op, dtype, node)
        lhs, rhs = self.coerce(lhs, dtype, node), (rhs if shift else self.coerce(rhs, dtype, node))
        result: Dtype = U1 if compare else dtype
        span = self.module.span(node)
        if shift and isinstance(rhs, Const) and rhs.value < 0:
            raise self.error(node, f"shift by a negative constant {rhs.value}", ConstantShiftError)
        if isinstance(lhs, Const) and isinstance(rhs, Const) and (dtype.is_py or compare) and op in FOLDS:
            if op in (Op.DIV, Op.MOD) and rhs.value == 0:
                raise self.error(node, "division by a constant zero", ConstantZeroDivisionError)
            return Const(result, FOLDS[op](lhs.value, rhs.value), span=span)
        return Binary(TileType(result, shape) if shape is not None else result, op, lhs, rhs, span=span)

    def held_binary(self, op: Op, dtype: Dtype, lhs: Expr, rhs: Expr, node: ast.AST) -> Expr:
        """`lhs op rhs` of a narrow float with no table of its own: the operator of the float that holds the type
        (`narrow.holder`), on its operands converted exactly, with the result rounded once back to the type. A
        comparison is the holder's answer."""
        wide = narrow_floats.holder(dtype)
        first, second = (self.convert(wide, self.coerce(value, dtype, node), node) for value in (lhs, rhs))
        result = self.binary(op, first, second, node)
        return result if element_dtype(result.type) == U1 else self.convert(dtype, result, node)

    @staticmethod
    def mixed_integers(lhs: Expr, rhs: Expr) -> bool:
        """Whether two scalar integers differ in width or signedness, neither a literal: their comparison
        widens."""
        if not (isinstance(lhs.type, Dtype) and isinstance(rhs.type, Dtype)):
            return False
        left, right = lhs.type, rhs.type
        literal = (isinstance(lhs, Const) and left.is_py) or (isinstance(rhs, Const) and right.is_py)
        integers = all(d.standard and (d.is_int or d == PY_INT) for d in (left, right))
        return integers and not literal and left != right

    def compare_integers(self, op: Op, lhs: Expr, rhs: Expr, node: ast.AST) -> Expr:
        """A comparison of integers that differ in width or signedness, exact by construction: both sides widen to the
        common wider integer, and a Python int that is not a literal is an i64. An unsigned 64-bit value and a
        signed one share no integer type, so `sign_first` decides them."""
        span = self.module.span(node)
        if isinstance(lhs, Const) and isinstance(rhs, Const):
            return Const(U1, FOLDS[op](lhs.value, rhs.value), span=span)
        lhs, rhs = self.integer_operand(lhs), self.integer_operand(rhs)
        common = WIDENING.common(lhs.dtype, rhs.dtype)
        if common is None:
            return self.sign_first(op, lhs, rhs, node)
        return Binary(U1, op, self.widened(lhs, common), self.widened(rhs, common), span=span)

    def integer_operand(self, e: Expr) -> Expr:
        return Cast(I64, e, span=e.span) if e.type == PY_INT else e

    @staticmethod
    def widened(e: Expr, dtype: Dtype) -> Expr:
        """`e` as `dtype`, which holds every value of its type, so the conversion needs no check."""
        return e if e.dtype == dtype else Cast(dtype, e, span=e.span)

    def sign_first(self, op: Op, lhs: Expr, rhs: Expr, node: ast.AST) -> Expr:
        """A comparison of an unsigned 64-bit value with a signed one. A negative signed value is below every unsigned
        value, and a non-negative one converts to unsigned exactly, so the sign decides first and the magnitudes compare
        as unsigned. The operands are held, so each is evaluated once."""
        span = self.module.span(node)
        lhs, rhs = self.temporary(lhs), self.temporary(rhs)
        if lhs.dtype.kind is Kind.SINT:
            lhs, rhs, op = rhs, lhs, MIRRORED[op]
        zero = Const(rhs.dtype, 0, span=span)
        exact = Binary(U1, op, lhs, Cast(lhs.dtype, rhs, span=span), span=span)
        if op in (Op.LT, Op.LE, Op.EQ):
            return Binary(U1, Op.LAND, Binary(U1, Op.GE, rhs, zero, span=span), exact, span=span)
        return Binary(U1, Op.LOR, Binary(U1, Op.LT, rhs, zero, span=span), exact, span=span)

    def broadcast(self, a: ValueType, b: ValueType, node: ast.AST | Span) -> tuple[int, ...] | None:
        """numpy broadcasting of tile shapes, aligned from the right; None when both are scalars."""
        shapes = [t.shape for t in (a, b) if isinstance(t, TileType)]
        if not shapes:
            return None
        width = max(len(s) for s in shapes)
        padded = [(1,) * (width - len(s)) + s for s in shapes]
        merged = tuple(max(dims) for dims in zip(*padded, strict=True))
        if any(d not in (1, m) for dims, m in zip(zip(*padded, strict=True), merged, strict=True) for d in dims):
            raise self.error(node, f"tile shapes {shapes[0]} and {shapes[-1]} do not broadcast")
        return merged

    def convert(self, dtype: Dtype, e: Expr, node: ast.AST) -> Expr:
        """An explicit conversion: u64(x), f32(x), x.to(T). Literals fold and must fit; a float truncates to zero."""
        if dtype == F64 and not self.target.has(Feature.FLOAT64):
            raise float64_refusal(self.target, self.module.span(node))
        if element_dtype(e.type) == dtype:
            return e
        source = element_dtype(e.type)
        if Kind.TOKEN in (dtype.kind, source.kind):
            raise self.opaque_token("a conversion", node)
        if Kind.RATIONAL in (dtype.kind, source.kind):
            return self.rational_conversion(dtype, e, node)
        if Kind.COMPLEX in (dtype.kind, source.kind):
            return self.complex_conversion(dtype, e, node)
        if Kind.PACKED in (dtype.kind, source.kind) and not all(
            d.kind is Kind.PACKED or (d.is_int and d.bits == 32) for d in (dtype, source)
        ):
            raise self.error(
                node,
                f"a packed word converts only to or from a 32-bit integer; from {source} to {dtype}; use pack(...)",
            )
        narrow = is_narrow(dtype) or is_narrow(source)  # a narrow constant rounds in the printer, not here
        if isinstance(e, Const) and not narrow:
            return Const(dtype, convert_constant(dtype, e.value, self.module.span(node)), span=e.span)
        return Cast(retype(e.type, dtype), e, span=self.module.span(node))

    def call_row(self, file: Path, name: str, args: Sequence[Expr | ast.expr], node: ast.AST) -> Expr:
        """Call the kernel `name` of a file of rows that the compiler itself calls, as a composed collective
        is called.

        A value already captured is bound to a fresh name for the call, and an argument still in source is read where
        the call was written."""
        bound = {self.fresh("row"): arg for arg in args if isinstance(arg, Expr)}
        names = iter(bound)
        written = [ast.Name(id=next(names), ctx=ast.Load()) if isinstance(arg, Expr) else arg for arg in args]
        module = Module.read(file)
        function = module.defs.get(name)
        if not isinstance(function, ast.FunctionDef):
            raise self.error(node, f"`{name}` has no kernel in `{file.stem}` to inline")
        call = ast.Call(func=ast.Name(id=name, ctx=ast.Load()), args=written, keywords=[])
        self.env.update(bound)
        site = ast.fix_missing_locations(ast.copy_location(call, node))
        try:
            return self.require_expr(self.inline(module, function, site, None), node)
        finally:
            for key in bound:
                self.env.pop(key, None)

    def rational_from_parts(self, dtype: Dtype, node: ast.Call) -> Expr:
        """`q64(num, den)`: the fraction of two integers, in lowest terms with its sign on the numerator.

        The denominator is of the unsigned type of the fraction, and its bits are stored in the second part of the
        pair. One written as a signed integer or a Python integer is stored as written, and the row `lowest` moves
        its sign to the numerator. A row of `rational_rows` writes its result this way too, and there the parts
        are taken as written, since each row keeps that form itself."""
        args = self.arguments(node, ("num", "den"))
        num, den = (self.expr(args[name]) for name in ("num", "den"))
        unsigned = element_dtype(den.type) == denominator_of(dtype)
        written = self.complex_of_parts(dtype, num, self.convert(part_of(dtype), den, node) if unsigned else den, node)
        if self.module.path.resolve() in REDUCED_FILES:
            return written
        return self.call_row(RATIONAL_FILE, "reduced" if unsigned else "lowest", [written], node)

    def lifted_rational(self, value: Expr, dtype: Dtype, node: ast.AST) -> Expr:
        """`value` as the rational type `dtype`: a fraction of the type is itself, and an integer of the type
        of its parts or a Python integer is that number over one. Nothing else converts silently."""
        own, part = element_dtype(value.type), part_of(dtype)
        if own == dtype:
            return value
        if own == part or (isinstance(value, Const) and own == PY_INT):
            return self.complex_of_parts(dtype, value, Const(PY_INT, 1, span=self.site(node)), node)
        raise self.error(
            node,
            f"fraction arithmetic takes values of one rational type, its {part} parts or Python integers, got {own}: "
            f"convert the operand with .to({dtype})",
        )

    def rational_binary(self, op: Op, lhs: Expr, rhs: Expr, node: ast.AST) -> Expr:
        """`lhs op rhs` where an operand is a fraction, by the row of `rational_rows` for the operator.

        A comparison is the row `less` or `equal`, with the operands in the order and the answer of the sign the
        operator names."""
        dtype = next(found for found in (element_dtype(lhs.type), element_dtype(rhs.type)) if found.is_rational)
        first, second = (self.lifted_rational(value, dtype, node) for value in (lhs, rhs))
        if op in RATIONAL_ROWS:
            return self.call_row(RATIONAL_FILE, RATIONAL_ROWS[op], [first, second], node)
        if op not in RATIONAL_ORDER:
            raise self.error(node, f"`{op}` is not defined for fractions: {RATIONAL_TAKES}")
        row, swapped, negated = RATIONAL_ORDER[op]
        answer = self.call_row(RATIONAL_FILE, row, [second, first] if swapped else [first, second], node)
        return Unary(answer.type, Op.NOT, answer, span=self.module.span(node)) if negated else answer

    def rational_conversion(self, dtype: Dtype, e: Expr, node: ast.AST) -> Expr:
        """An explicit conversion to or from a fraction.

        An integer is the fraction over one, a fraction of another width converts each part as an integer converts,
        and a fraction becomes a float as the quotient of its parts, each converted first. A float has no conversion
        to a fraction, which would have to choose a denominator."""
        source = element_dtype(e.type)
        if dtype.is_rational and (source.is_int or source == PY_INT):
            one = Const(PY_INT, 1, span=self.site(node))
            return self.complex_of_parts(dtype, self.convert(part_of(dtype), e, node), one, node)
        wanted = part_of(dtype) if dtype.is_rational else dtype
        if not source.is_rational or not (dtype.is_rational or (dtype.is_float and dtype.arithmetic)):
            raise self.error(
                node,
                f"a {source} value does not convert to {dtype}: a fraction converts to a float or to a fraction of "
                "another width, and an integer to a fraction",
            )
        held = self.temporary(e)
        num = self.convert(wanted, self.complex_math(Fn.REAL, held, node), node)
        under = self.convert(denominator_of(source), self.complex_math(Fn.IMAG, held, node), node)
        if dtype.is_rational:  # the denominator converts as an unsigned integer, and its bits are stored
            den = self.convert(wanted, self.convert(denominator_of(dtype), under, node), node)
            return self.complex_of_parts(dtype, num, den, node)
        return self.binary(Op.DIV, num, self.convert(dtype, under, node), node)

    def user_convert(self, dtype: Dtype, e: Expr, node: ast.AST) -> Expr:
        """A conversion the program wrote, checked as an operation is; the compiler's own conversions use `convert`."""
        return self.checked(self.convert(dtype, e, node))

    def dtype_arg(self, node: ast.expr) -> Dtype:
        """A number type argument: `T.f32`, `T.fp.mmax(16)`, `T.acc(a.dtype)`, `c.dtype`, or a `Const` type field."""
        value = self.binding(node)
        if not isinstance(value, TypeVal):
            raise self.error(node, f"expected a number type like T.f32, got `{ast.unparse(node)}`")
        return value.dtype

    def intrinsic(
        self,
        path: str,
        args: Sequence[ast.expr],
        node: ast.AST,
        keywords: Sequence[ast.keyword] = (),
    ) -> Intrinsic:
        spec, entry = INTRINSICS[path], catalog.BY_NAME[path]
        self.available(entry, node)
        call = ast.copy_location(
            ast.Call(func=ast.parse(path, mode="eval").body, args=list(args), keywords=list(keywords)),
            node,
        )
        given = self.arguments(call, spec.required, spec.optional)
        values: list[Expr] = []
        for parameter in spec.parameters:
            value = given.get(parameter)
            if parameter in spec.optional and (
                value is None or (isinstance(value, ast.Constant) and value.value is None)
            ):
                lanes = spec.default_width or self.target.warp_size
                default = lanes if parameter == "width" else (1 << self.target.warp_size) - 1
                values.append(
                    Const(
                        PY_INT if parameter == "width" else U64,
                        default,
                        span=self.module.span(node),
                    )
                )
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

    def helper_barrier(self, name: str) -> None:
        """Record a block, cluster or grid barrier that a helper of the user's makes under a runtime `if` or loop whose
        branch lies inside the helper, for `check_exits`: the call that starts the helper is refused, as for a join at
        the call. A barrier the kernel body makes itself is judged at backend admission, where its branches are known,
        and krn's own helpers are not refused here (`is_library`)."""
        barrier = name.partition(".")[0] in ("block", "grid", "cluster") and operation.is_collective(name)
        if barrier and self.frames and self.guards and not is_library(self.module):
            outermost = self.frames[0]
            self.joins.append(
                Join(site=self.call_sites[0], name=outermost.name, group=group_of(name), guards=tuple(self.guards))
            )

    def family(self, entry: catalog.Entry, node: ast.Call) -> Intrinsic | Packed:
        """Bind a catalog contract without widening typed kernel operands."""
        signature = entry.signature
        assert signature is not None
        given = self.arguments(node, tuple(p.name for p in signature.params))
        types = {str(t): t for t in (U32, I32, U64, I64, F32, F64, U1, TOKEN)}
        operands: list[Expr] = []
        generic: Dtype | None = None
        for parameter in signature.params:
            argument, kind = given[parameter.name], parameter.kind
            if kind == "const":
                constant = self.const_value(argument, f"argument `{parameter.name}`")
                if not isinstance(constant, int):
                    raise self.error(node, f"argument `{parameter.name}` must be a capture-time integer")
                if entry.name == "async_copy.copy" and constant not in (1, 2, 4):
                    raise self.error(node, "argument `count` must be 1, 2, or 4 elements")
                if entry.name == "async_copy.wait" and not 0 <= constant <= 7:
                    raise self.error(node, "argument `pending` must be between 0 and 7")
                operands.append(Const(PY_INT, constant, span=self.module.span(argument)))
                continue
            words = kind.split()
            reference = words[0] in ("ref", "out")
            access = words[0] if reference else ""
            space = words[1] if len(words) == 3 else ""
            kind = words[-1]
            if reference and not isinstance(argument, ast.Subscript):
                raise self.error(node, f"argument `{parameter.name}` must be a tensor element written t[i]")
            value = self.expr(argument)
            if reference and (not isinstance(value, Load) or str(value.dtype) == "f16"):
                raise self.error(node, f"argument `{parameter.name}` must be a supported tensor element")
            if reference and isinstance(value, Load):
                shared = value.tensor.space is Space.SHARED
                if space and shared != (space == "shared"):
                    raise self.error(node, f"argument `{parameter.name}` must be a {space} tensor element")
                if access == "out":
                    self.written.add(value.tensor.path)
            if kind == "T":
                if generic is None:
                    generic = value.dtype
                    if generic.is_py and signature.types:
                        generic = types[signature.types[0]]
                    if str(generic) not in signature.types:
                        raise self.error(
                            node,
                            f"`{entry.name}` accepts {', '.join(signature.types)}, got {value.dtype}",
                        )
                dtype = generic
            else:
                dtype = types[kind]
            operands.append(self.exact(value, dtype, node, f"argument `{parameter.name}`"))
        if entry.name in BULK_COPIES:
            self.bulk_guards(entry.name, operands, node)
        span = self.module.span(node)
        result = generic if signature.result == "T" else types.get(signature.result, U32)
        assert result is not None
        if entry.atomic is not None:
            op, scope = entry.atomic
            choice = plan(op, str(result), self.target)
            if choice.strategy is Strategy.REFUSED:
                raise TargetError(
                    entry.name,
                    self.target.arch,
                    choice.reason,
                    "use a supported atomic operand type or another target",
                    span=span,
                )
            self.refuse_unordered_float(entry.name, op, result, node)
            self.check_scope(entry.name, operands[0], op, MemoryScope(scope), node)
            if MemoryScope(scope) is MemoryScope.SYSTEM and not self.target.has(Feature.SYSTEM_ATOMICS):
                raise TargetError(
                    entry.name,
                    self.target.arch,
                    f"a system-scope atomic reaches host memory coherently, and the {self.target.arch} row does not "
                    "list that capability; no row claims it until a card measures it",
                    "use a block or device-scope atomic, which the target does list",
                    span=span,
                )
        if entry.parts:
            parts: list[Expr] = []
            for index, name in enumerate(entry.parts):
                self.available(catalog.BY_NAME[name], node)
                predicate = name.rpartition(".")[2].startswith("pred")
                dtype = U1 if predicate else I32 if entry.name == "libm.frexp" and index == 1 else result
                parts.append(Intrinsic(dtype, name, tuple(operands), span=span))
            return Packed(tuple(parts))
        self.available(entry, node)
        return Intrinsic(result, entry.name, tuple(operands), span=span)

    def bulk_guards(self, name: str, operands: Sequence[Expr], node: ast.AST) -> None:
        """Fail a bulk copy before it copies anything, as a ValueError, when its size or the offset of an element it
        reads or writes is not a multiple of BULK_ALIGNMENT bytes. A shared array is flat; a global tensor's offset is
        row-major over its extents, exact for a contiguous view. The strides and storage offset of a launch view travel
        with the launch and are not in the IR, so a strided view is not checked."""
        span = self.module.span(node)
        size = self.coerce(operands[2], PY_INT, node)
        self.out.append(self.multiple_guard(name, "nbytes", size, span))
        for role, reference in (("destination", operands[0]), ("source", operands[1])):
            assert isinstance(reference, Load)
            element = Const(PY_INT, reference.dtype.storage_bytes, span=span)
            offset = Binary(PY_INT, Op.MUL, self.element_offset(reference, node), element, span=span)
            self.out.append(self.multiple_guard(name, f"{role} byte offset", offset, span))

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

    def multiple_guard(self, name: str, label: str, value: Expr, span: Span) -> Stmt:
        """The guard that fails `name` when `value`, a byte count or offset, is not a multiple of BULK_ALIGNMENT."""
        remainder = Binary(PY_INT, Op.MOD, value, Const(PY_INT, BULK_ALIGNMENT, span=span), span=span)
        cond = Binary(U1, Op.NE, remainder, Const(PY_INT, 0, span=span), span=span)
        message = Message.of(
            f"`{name}` {label} must be a multiple of {BULK_ALIGNMENT} bytes, got {{}}", [self.scalar_tag(value, span)]
        )
        return self.guard(cond, ValueError, span, (message, (value,)), generated=True)

    def available(self, entry: catalog.Entry, node: ast.AST) -> None:
        path = entry.name
        if not entry.available_on(self.target):
            supported = ", ".join(
                t.arch for t in all_targets() if (entry.feature is None or t.has(entry.feature)) and entry.lowers(t)
            )
            reason = (
                f"needs {entry.feature.name}, which target {self.target.arch} lacks"
                if entry.feature is not None and not self.target.has(entry.feature)
                else f"has no lowering for target {self.target.arch}: {entry.note or 'no instruction'}"
            )
            if path.startswith("warp.reduce_") and entry.feature is not None and not self.target.has(entry.feature):
                reason += f"; {entry.note}"
            if path == "grid.sync" and self.target.loop_blocks:
                reason += f"; {GRID_BARRIER_INSTEAD}"
            raise TargetError(
                path,
                self.target.arch,
                f"`{path}` {reason}; targets that have it: {supported or 'none'}",
                "use a portable expression, or a target that has it" if supported else "use a portable expression",
                span=self.module.span(node),
            )

    def math_constant(self, constant: MathConstant, node: ast.Subscript) -> Const:
        """`cte.ln2[x.dtype]`: a constant of `krn.math.cte` rounded once to the float type that indexes it."""
        index = self.binding(node.slice)
        if not isinstance(index, TypeVal) or not index.dtype.is_float:
            raise self.error(node.slice, f"`{ast.unparse(node.value)}` is indexed by a float type, such as `x.dtype`")
        return Const(index.dtype, constant.rounded(index.dtype), span=self.module.span(node))

    def scaled_constant(self, node: ast.Call) -> Const | None:
        """`cte.ln2.scaled(62)`: a constant of `krn.math.cte` times a power of two, as an integer of the capture."""
        if not (isinstance(node.func, ast.Attribute) and node.func.attr == "scaled"):
            return None
        if not isinstance(constant := self.module.sketch(node.func.value), MathConstant):
            return None
        places = self.const_value(node.args[0], "the binary places of a scaled constant")
        return Const(PY_INT, constant.scaled(int(places)), span=self.module.span(node))

    def visit_Call(self, node: ast.Call) -> Binding | None:
        if (scaled := self.scaled_constant(node)) is not None:
            return scaled
        if isinstance(node.func, ast.Name) and node.func.id in self.element_steps:
            return self.operation_call(self.element_steps[node.func.id], node)
        if (
            isinstance(node.func, ast.Subscript)
            and isinstance(node.func.value, ast.Attribute)
            and pure_name(node.func.value.attr) in BLOCK_TEMPLATES
            and isinstance(base := self.binding(node.func.value.value), Expr)
        ):
            return self.block_call(base, node.func, node)
        if (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "ein"
            and isinstance(base := self.binding(node.func.value), Expr)
            and isinstance(base.type, TileType)
        ):
            return self.tile_ein(base, node)
        if operation.any_registered() and (function := self.registered_call(node)) is not None:
            return self.call_operation(function, node)
        path, func = dotted(node.func), node.func
        if isinstance(func, ast.Name) and func.id in self.fold_types:
            return self.fold_term(node.args[0], self.fold_types[func.id])
        if (
            isinstance(func, ast.Subscript)
            and isinstance(func.value, ast.Name)
            and (found := self.module.lookup(func.value.id))
            and isinstance(found[1], ast.ClassDef)
            and found[0].struct(found[1]).type_params
        ):
            raise self.error(node, f"construct generic struct {found[1].name} on the host")
        if isinstance(func, ast.Call):
            value = self.binding(func)
            if isinstance(value, TypeVal):
                args = self.arguments(node, ("value",))
                return self.user_convert(value.dtype, self.expr(args["value"]), node)
        if isinstance(func, ast.Name) and isinstance(value := self.env.get(func.id), FunctionVal):
            return self.call_callable(value, node)
        if isinstance(func, ast.Name) and func.id in self.types:
            args = self.arguments(node, ("value",))
            return self.user_convert(self.types[func.id], self.expr(args["value"]), node)
        if isinstance(func, ast.Name) and isinstance(dtype := self.env.get(func.id), TypeVal):
            args = self.arguments(node, ("value",))
            return self.user_convert(dtype.dtype, self.expr(args["value"]), node)
        if (
            isinstance(func, ast.Subscript)
            and isinstance(func.value, ast.Attribute)
            and func.value.attr in SHAPE_STEPS
            and isinstance(base := self.binding(func.value.value), Expr)
        ):
            return self.shape_call(base, func, node)
        if (
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Subscript)
            and isinstance(func.value.value, ast.Attribute)
            and func.value.value.attr == "slide"
            and func.attr.removesuffix("_") in BLOCK_TEMPLATES
            and isinstance(base := self.binding(func.value.value.value), Expr)
        ):
            return self.slide_call(base, func, node)
        if self.user_function(node):
            return self.user_call(node)
        if (path or "").split(".")[0] not in self.env:
            if path in {f"{s}.{f}" for s, f in CELLS}:
                raise self.error(node, f"`{path}()` needs an axis; write `{path}().x`, `.y` or `.z`")
            if path == "warp.size":
                self.arguments(node, ())
                return Const(PY_INT, self.target.warp_size, span=self.module.span(node))
            if path in COMPOSED_COLLECTIVES:
                return self.composed_collective(path, node)
            if path in INTRINSICS:
                value = self.intrinsic(path, node.args, node, node.keywords)
                if path == "warp.match_all":
                    mask = self.declare(self.fresh("match_mask"), U64, node)
                    self.out.append(Assign(mask, value, span=self.module.span(node)))
                    return Packed((mask, self.binary(Op.NE, mask, Const(U64, 0, span=mask.span), node)))
                return value
            if path in catalog.FUNCTIONS:
                return self.family(catalog.FUNCTIONS[path], node)
            if path == "block.tile":
                return self.block_tile(node)
            if path and path.startswith("atomic."):
                return self.atomic(path.removeprefix("atomic."), node)
            if path == "target.has":
                return self.target_has(node)
            if path in ALLOCATIONS:
                raise self.error(node, HELPER_ALLOCATION if self.call_sites else RETURNED_ALLOCATION)
            if path in HOST_FACTORIES:
                raise self.error(node, HOST_FACTORY)
            if isinstance(func, ast.Name) and (found := self.module.lookup(func.id)):
                return self.call_function(self.undecorated(found, node), node)
            callee = self.module.sketch(func)
            if self.flatten_call(node):
                return self.flatten_sequence(node)
            if path and path.startswith(("thread.", "block.", "grid.", "warp.")) and callee is not None:
                raise self.error(
                    node,
                    f"`{path}` has no lowering for target {self.target.arch}; targets that have it: none",
                )
            if isinstance(func, ast.Name) or callee is not None or self.undefined_receiver(func):
                return self.call_package(callee, node)
        if isinstance(func, ast.Attribute):
            if isinstance(func.value, ast.Call) and ast.unparse(func.value.func) == "super":
                return self.super_call(func.attr, func.value, node)
            base = self.binding(func.value)
            if isinstance(base, Seq) and func.attr in (
                "append",
                "extend",
                "insert",
                "pop",
                "clear",
                "remove",
            ):
                raise self.error(node, FIXED_SEQUENCE)
            if isinstance(base, StructVal) and func.attr in base.definition.methods:
                if func.attr in ("inclusive_scan", "inclusive_scan_pair"):
                    self.refuse_portable_scan(node, func.attr)
                name = self.host_method(base, func.attr)
                return self.inline(base.definition.module, base.definition.methods[name], node, base)
            if isinstance(base, Expr):
                if base.dtype.kind is Kind.COMPLEX and func.attr in COMPLEX_PARTS:
                    raise self.error(node, f"`{func.attr}` is an attribute of a complex value: write `z.{func.attr}`")
                if self.is_step(base, func.attr.removesuffix("_")):
                    self.steps.append(Step(func.attr, Span.of_method(self.module.file, node)))
                if method := getattr(self, f"method_{func.attr}", None):
                    return method(base, node)
                if self.is_step(base, func.attr.removesuffix("_")):
                    return self.fluent(func.attr, base, node)
                if isinstance(base.type, Dtype):
                    raise self.scalar_method_refusal(func.attr.removesuffix("_"), base, node)
            if isinstance(base, TensorVal) and func.attr in WHOLE_REDUCTIONS:
                return self.whole_reduction(func.attr, base, node)
            if isinstance(base, TensorVal) and self.whole_tensor_step(func.attr.removesuffix("_")):
                return self.whole_tensor(func.attr, base, func.value, node)
        raise self.error(node, f"unsupported call `{ast.unparse(node.func)}(...)`")

    def super_call(self, name: str, sup: ast.Call, node: ast.Call) -> Binding | None:
        """`super().name(...)` in a method: the method of the base that the running method's class inherits, expanded
        on the same receiver. The class is the one whose body defines the running method, so the base is fixed at
        capture."""
        if sup.args or sup.keywords:
            raise self.error(sup, "`super` takes no arguments here: write `super().name(...)` inside a struct method")
        owner = self.env.get("self")
        defining = owner.definition.defining(self.frames[-1]) if isinstance(owner, StructVal) and self.frames else None
        if not isinstance(owner, StructVal) or defining is None or defining.base is None:
            raise self.error(node, f"`super().{name}(...)` is only in a method of a struct that has a base")
        if name not in defining.base.methods:
            raise self.error(node, f"`{defining.base.name}` has no method `{name}` for `super().{name}(...)`")
        return self.inline(defining.base.module, defining.base.methods[name], node, owner)

    def undefined_receiver(self, func: ast.expr) -> bool:
        """`np.exp` where nothing defines `np`: the call is unsupported, as `foo(x)` is, not an undefined name."""
        match func:
            case ast.Attribute(value=ast.Name() as root):
                return (
                    root.id not in self.types
                    and self.module.lookup(root.id) is None
                    and self.module.sketch(root) is None
                )
        return False

    def call_package(self, callee: Sketch | None, node: ast.Call) -> Binding | None:
        """A call of a `krn` function, a number type (a conversion), or a Python builtin such as `abs`."""
        self.reject_host(node.func)
        if get_origin(callee) is cfp:
            return self.complex_from_parts(self.module.sketch_dtype(node.func), node)
        if get_origin(callee) is frac:
            return self.rational_from_parts(self.module.sketch_dtype(node.func), node)
        if dtype := self.typed(callee, node.func):
            return self.user_convert(dtype.dtype, self.expr(node.args[0]), node)
        name = getattr(callee, "__name__", None) or dotted(node.func)
        module = getattr(callee, "__module__", None)
        builtin = getattr(builtins, node.func.id, None) if isinstance(node.func, ast.Name) else None
        if (function := operation.aliased(callee if callee is not None else builtin)) is not None:
            return self.call_operation(function, node)
        if (vendor := VENDORS.get(module or "")) is not None and isinstance(callee, FunctionType):
            return self.vendor_call(vendor, callee, node)
        if module == "krn.lang.nv" and name is not None and f"simd.{name}" in catalog.FUNCTIONS:
            return self.raw_intrinsic(name, node)
        if method := getattr(self, f"call_{name}", None):
            return method(node)
        if (found := self.source_function(callee)) is not None:
            return self.call_function(found, node)
        raise self.unsupported_call(node)

    def vendor_call(self, vendor: str, callee: FunctionType, node: ast.Call) -> Intrinsic:
        """A call of a `krn.lang.<vendor>` function is that instruction: `Intrinsic("<vendor>.<function>", args)`, the
        arguments in the order of its public signature and the result of its return type, or an effect where it has
        none. A target without the instruction refuses it by name where the call is legalized, so capture checks the
        shape of the call alone."""
        name, signature = f"{vendor}.{callee.__name__}", inspect.signature(callee)
        parameters = signature.parameters.values()
        given = self.arguments(
            node,
            tuple(p.name for p in parameters if p.default is p.empty),
            tuple(p.name for p in parameters if p.default is not p.empty),
        )
        values = tuple(
            self.vendor_argument(callee, name, p, given.get(p.name) or ast.Constant(p.default)) for p in parameters
        )
        match result := signature.return_annotation:
            case None:
                dtype = U32  # no result, so the call is an effect, as `warp.sync` is
            case _ if result in callee.__type_params__:
                dtype = values[0].type
            case _ if is_sketch_type(result):
                dtype = from_sketch(result)
            case _:
                raise self.vendor_refusal(name, result, node)
        return Intrinsic(dtype, name, values, span=self.module.span(node))

    def vendor_argument(self, callee: FunctionType, name: str, parameter: inspect.Parameter, node: ast.expr) -> Expr:
        """One argument of a vendor function. A parameter of `int` or `bool` is part of the instruction's opcode, so a
        constant; a number type takes the argument exactly; a type parameter or a union keeps its own type."""
        want, label = parameter.annotation, f"argument `{parameter.name}`"
        if want is int or want is bool:
            return Const(PY_INT if want is int else U1, self.const_value(node, label), span=self.module.span(node))
        if is_sketch_type(want):
            return self.exact(self.expr(node), from_sketch(want), node, label)
        if want in callee.__type_params__ or get_origin(want) is UnionType:
            return self.expr(node)
        raise self.vendor_refusal(name, want, node)

    def vendor_refusal(self, name: str, kind: Sketch | None, node: ast.AST) -> CaptureError:
        return self.error(
            node,
            f"`{name}` takes or returns `{kind}`, which a captured kernel cannot hold yet: pointers, register tuples "
            "and matrix blocks wait on the IR's types. Instead: write the portable operation, which the target "
            "lowers to the same instruction where it has one",
        )

    def unsupported_call(self, node: ast.Call) -> CaptureError:
        """The refusal of a call that is no krn function, no number type and no kernel of the module."""
        path = ast.unparse(node.func)
        if (reason := python_callable_refusal(operation_source.named_object(self.module, node.func), path)) is not None:
            return self.error(node, reason)
        message = f"unsupported call `{path}(...)`{self.stdlib_hint(path)}"
        if isinstance(node.func, ast.Name):
            return UnknownName(self.module.span(node), message, node.func.id)
        return self.error(node, message)

    @staticmethod
    def source_function(callee: Sketch | None) -> tuple[Module, FuncOrClass] | None:
        """The source of a `@kernel` function or a `@struct` that `krn` or a file it imports defines."""
        if not (inspect.isfunction(callee) or inspect.isclass(callee)):
            return None
        try:
            file = inspect.getsourcefile(callee)
        except TypeError:
            return None  # builtin classes have no Python source
        if file is None:
            return None
        module = Module.read(Path(file))
        found = module.lookup(callee.__name__)
        if found and (KERNEL_DECORATORS | {"struct"}) & set(decorators(found[1])):
            return found
        return None

    def registered_call(self, node: ast.Call) -> FunctionType | None:
        """The operation a call names, by the function object its callee is in the caller's namespace, so an alias, a
        renamed import, a factory closure and a user body that shares a builtin's name reach their own row. A name the
        kernel binds itself shadows the module's, so it is no operation (N1). A parameter that a krn.math function was
        passed to names that function."""
        if isinstance(node.func, ast.Name) and isinstance(held := self.env.get(node.func.id), OperationVal):
            return held.operation
        if self.bound_here(node.func):
            return None
        function = operation_source.function_named(self.module, node.func)
        if function is None:  # a file that no loaded module runs under, such as a notebook cell, reads its imports
            function = self.module.sketch(node.func)
        return function if isinstance(function, FunctionType) and operation.registered(function) else None

    def bound_here(self, func: ast.expr) -> bool:
        """Whether the root name of a callee is a local of the kernel or a parameter, which shadows any module name. A
        name the body assigns anywhere is local for the whole body, as in Python, so a call before its assignment is an
        error and never the module's name (N1)."""
        root = func
        while isinstance(root, ast.Attribute):
            root = root.value
        return isinstance(root, ast.Name) and (root.id in self.env or self.assigned[root.id] > 0)

    def user_function(self, node: ast.Call) -> bool:
        """Whether a call names a plain Python function of a module other than krn's. Such a name is never a krn
        operation or a builtin of the same name, so no name-based dispatch takes it (N2)."""
        if self.bound_here(node.func):
            return False
        function = operation_source.function_named(self.module, node.func)
        return function is not None and function.__module__.partition(".")[0] != "krn"

    def user_call(self, node: ast.Call) -> Binding | None:
        """A call of a plain Python function of the program, expanded where it is defined. The function object in the
        caller's namespace names its definition, wherever it is imported from, so a helper named like a builtin runs its
        own body and never the builtin (N2). The object must be its own definition under the name the call writes: a
        decorator returns another function, so a decorated helper is refused by name, never expanded undecorated."""
        written = ast.unparse(node.func)
        function = operation_source.function_named(self.module, node.func)
        # The object is its own definition when it is a module-level def, whatever name the caller imported it under: an
        # alias (`from m import f as g`) names the same function, and a decorator's wrapper is a closure, never a def.
        if function is not None and not hasattr(function, "__wrapped__") and function.__qualname__ == function.__name__:
            try:
                definition = operation_source.definition_of(function)
            except OSError:  # exec text or a notebook cell has no file to read: the refusal below names it
                definition = None
            if definition is not None and function.__code__.co_name == function.__name__:
                return self.call_function(definition, node)
        if (reason := python_callable_refusal(function, written)) is not None:
            raise self.error(node, reason)
        message = f"`{written}(...)` is a Python function that krn does not expand, or a decorated one"
        raise self.error(node, f"{message}: decorate it with @kernel")

    def adopted_literals(
        self, module: Module, fn: ast.FunctionDef, args: list[Binding | None], skip: int, node: ast.Call
    ) -> list[Binding | None]:
        """A Python number argument of a helper, or of an operation's expanded body, takes a type from the typed numbers
        beside it, by the rule that chooses an operation's row (M-4), so the body computes in the type its call was
        keyed by.

        A parameter annotated with a type parameter takes the type that parameter is bound to, and stays a Python
        number when no argument binds it: `x: F` beside `n: i32` never becomes an i32. Any other parameter takes the
        first typed number. A parameter that declares a number type keeps its own conversion, an `int` parameter never
        takes a float, and a condition is no number, so it gives no type."""
        annotations = [parameter.annotation for parameter in parameters(fn)[skip:]]
        numbers = [
            arg.dtype if isinstance(arg, Expr) and not arg.dtype.is_py and arg.dtype not in (U1, PY_COMPLEX) else None
            for arg in args
        ]
        if not any(numbers):
            return args
        generic = generic_names(fn)
        named = [
            next((name for member in union_members(a) if (name := element_name(member)) in generic), None)
            if a
            else None
            for a in annotations
        ]
        bound = {name: dtype for name, dtype in zip(named, numbers, strict=False) if name and dtype}
        adopted: list[Binding | None] = []
        for index, arg in enumerate(args):
            annotation = annotations[index] if index < len(annotations) else None
            declared = annotation is not None and (
                self.declared_dtype(module, annotation) is not None or module.is_const(annotation)
            )  # a `Const[int]` parameter keeps its own kind, so a typed sibling does not adopt it
            name = named[index] if index < len(named) else None
            source = bound.get(name) if name else next(filter(None, numbers))
            literal = isinstance(arg, Expr) and (arg.dtype.is_py or arg.dtype == PY_COMPLEX)
            if isinstance(arg, Expr) and literal and not declared and source is not None:
                target = adopted_dtype(arg.dtype, source)
                counted = isinstance(annotation, ast.Name) and annotation.id == "int"  # a count stays an integer
                if target != arg.dtype and not (counted and (target.is_float or target.is_complex)):
                    arg = self.coerce(arg, target, node)
            adopted.append(arg)
        return adopted

    def undecorated(self, found: tuple[Module, FuncOrClass], node: ast.Call) -> tuple[Module, FuncOrClass]:
        """The definition a name of the program binds, when no decorator other than the kernel's stands in front of it.
        A decorator returns another function, so a decorated definition is refused by name, never expanded bare."""
        wrapping = [d for d in decorators(found[1]) if d not in KERNEL_DECORATORS | {"struct", "on"}]
        if wrapping:
            names = ", ".join(wrapping)
            message = (
                f"`{found[1].name}` is decorated with {names}, which krn does not expand: decorate it with @kernel"
            )
            raise self.error(node, message)
        return found

    def refuse_portable_float(self, node: ast.Call, what: str, operator: str) -> None:
        """A float operand of a canonical tree under reproducibility=portable, named by `what` and folded by `operator`,
        is admitted where `canonical_refusal` admits that operator's tree, and refused by name everywhere else, so every
        canonical sum and scan, tile or block, shares one admission."""
        if not self.canonical_numerics():
            return
        operand = element_dtype(self.expr(node.args[0]).type)
        if operand.is_float and (reason := canonical_refusal(self.target, operand, operator)) is not None:
            raise self.error(
                node,
                f"a floating {what} of {operand} with `{operator}` under reproducibility=portable on "
                f"{self.target.arch}: {reason}. Instead: request reproducibility=native or repeatable, or use integers",
            )

    def refuse_portable_scan(self, node: ast.Call, method: str) -> None:
        """A scan method's float operand under reproducibility=portable, judged by the operator the call names: the
        second argument, or the third for a pair scan (see `refuse_portable_float`)."""
        if not self.canonical_numerics():
            return
        pair = method == "inclusive_scan_pair"
        operator = self.operator_name(node.args[2 if pair else 1])
        self.refuse_portable_float(node, "pair scan" if pair else "scan", operator)

    def operator_name(self, node: ast.expr) -> str:
        """The name of an operator argument: `cg`'s own operators as `cg.<name>`, and a user's function by its name."""
        binding = self.binding(node)
        if isinstance(binding, FunctionVal) and isinstance(binding.definition, ast.FunctionDef):
            if binding.module.path.resolve() == COLLECTIVE_FILE:
                return f"cg.{binding.definition.name}"
            return binding.definition.name
        return ast.unparse(node)

    def canonical_numerics(self) -> bool:
        return NumericContract.of(current_settings().numerics).reduction_order is ReductionOrder.CANONICAL

    def host_canonical(self) -> bool:
        """Whether a block collective runs the staged tree of a host: canonical numerics on a CPU target, whose one-lane
        warp has no shuffles to fold the 32-lane tree with."""
        return self.target.loop_blocks and self.canonical_numerics()

    def host_method(self, base: StructVal, name: str) -> str:
        """The method a call on a struct runs: a block's inclusive scan is `host_inclusive_scan` on a host under
        canonical numerics."""
        if name == "inclusive_scan" and base.definition.name == "ThreadBlock" and self.host_canonical():
            return "host_inclusive_scan"
        return name

    def call_operation(self, function: FunctionType, node: ast.Call) -> Binding | None:
        """Expand a registered body at the call site, or capture a `where` whose arms are checked apart from it. A
        collective operation under a runtime `if` or loop joins its group here, at the outermost call: `check_block`
        judges a helper that holds one, and a library body is exempt."""
        if (
            (joined := operation.collective_of(function)) is not None
            and self.guards
            and not self.frames
            and not is_library(self.module)
        ):
            self.joins.append(
                Join(site=self.module.span(node), name=joined.name, group=joined.group, guards=tuple(self.guards))
            )
        if len(node.args) > 4 and function is operation_source.named_function("krn.math.fma"):
            return self.expr(self.fused_chain(node))  # before the mode, which is the 4th of 4 operands
        if (routed := self.routed(function, node)) is not None:  # before the mode, which reads every keyword
            return routed
        function, node = self.selected(function, node)
        if function is operation_source.named_function("krn.math.where"):
            return self.where_call(function, node)
        captured = {
            "krn.math._native_row": self.native_row_call,
            "krn.math.polyval": self.polyval_call,
            "krn.math.chebval": self.chebval_call,
        }  # the functions capture reads itself, each by the name its call is written with
        for name, call in captured.items():
            if function is operation_source.named_function(name):
                return call(node)
        return self.expand_operation(function, node)

    def fused_chain(self, node: ast.Call) -> ast.Call:
        """`fma(a, b, c, d, e, ...)` as fused steps in the order written: `fma(fma(a, b, c), d, e)` and so on.

        After the first 3 operands each pair is the multiplier and the term of the next step, so a polynomial
        with mixed factors is one call with no nesting. Such a call names its rounding mode by keyword, which
        every step takes: 4 operands are 3 and a mode."""
        if len(node.args) % 2 == 0:
            reason = "takes 3 operands and then pairs, a multiplier and a term; name a mode with `rounding=`"
            raise self.error(node, f"`fma` {reason}")
        folded = ast.Call(node.func, node.args[:3], node.keywords)
        for multiplier, term in zip(node.args[3::2], node.args[4::2], strict=True):
            folded = ast.Call(node.func, [ast.copy_location(folded, node), multiplier, term], node.keywords)
        return ast.fix_missing_locations(ast.copy_location(folded, node))

    def routed(self, function: FunctionType, node: ast.Call) -> Binding | None:
        """The value of a call that says by keyword how it computes, or None for a call that says nothing.

        `tanh(x, method="precise")` is that version of a function that has versions, which takes no other keyword.
        Of a function that has none, `exp10(x, via=T.f64)` computes in that float type and converts the result back
        to the type of x, and `exp10(x, approx=True)` is the function of that name in `krn.fast.math`. All are
        constants of the capture, and `via` is applied outside `approx`."""
        named = {keyword.arg: keyword for keyword in node.keywords}
        if operation.has_versions(function) and named.keys() & {"approx", "via"}:
            reason = 'picks its version with `method="approx"` or `method="precise"`, and takes no other keyword'
            raise self.error(node, f"`{function.__name__}` {reason}")
        if "via" in named:
            return self.via_call(node, named["via"])
        if "approx" in named:
            return self.approx_call(function, node, named["approx"])
        return self.method_call(function, node, named["method"]) if "method" in named else None

    def approx_call(self, function: FunctionType, node: ast.Call, approx: ast.keyword) -> Binding | None:
        """The call `node` as its approximate form where `approx` is True, and as it is where it is False."""
        rest = [keyword for keyword in node.keywords if keyword.arg != "approx"]
        plain = ast.copy_location(ast.Call(node.func, node.args, rest), node)
        if self.const_value(approx.value, "`approx`") is not True:
            return self.call_operation(function, plain)
        try:
            twin = operation_source.named_function(f"krn.fast.math.{function.__name__}")
        except AttributeError:
            raise self.error(node, f"`{function.__name__}` has no approximate form: call it without `approx`") from None
        return self.call_operation(twin, plain)

    def method_call(self, function: FunctionType, node: ast.Call, method: ast.keyword) -> Binding | None:
        """The call `node` in the version `method` names with a string literal.

        The name goes to the key of this call alone, by the identity of its node, so a call inside the body it
        expands takes its own version."""
        rest = [keyword for keyword in node.keywords if keyword.arg != "method"]
        plain = ast.copy_location(ast.Call(node.func, node.args, rest), node)
        if isinstance(method.value, ast.Constant) and method.value.value is None:  # no version is named
            return self.call_operation(function, plain)
        if not (isinstance(method.value, ast.Constant) and isinstance(method.value.value, str)):
            raise self.error(method.value, '`method` names a version with a string literal, such as `method="precise"`')
        if method.value.value not in (known := operation.methods(function)):
            names = " and ".join(f"`{name}`" for name in known)
            reason = f"has {names}, not `{method.value.value}`" if known else "has one version and takes no `method`"
            raise self.error(method.value, f"`{function.__name__}` {reason}")
        self.asked[plain] = method.value.value
        result = self.call_operation(function, plain)
        self.one_version(function, plain, self.asked.pop(plain))
        return result

    def one_version(self, function: FunctionType, node: ast.Call, named: str) -> None:
        """Refuse a version named for a call that no row answered, which has the precise version alone.

        A float of 8 bits or fewer reads a table of every code, so it has no native and no approximate path."""
        if node not in self.answered and named != operation.PRECISE:
            reason = (
                f"`{function.__name__}` has no `{named}` version of this operand: it has `precise`, one table or path"
            )
            raise self.error(node, reason, MethodNotImplemented)
        self.answered.discard(node)

    def via_call(self, node: ast.Call, via: ast.keyword) -> Binding | None:
        """The call `node` with its first operand converted to the type `via` names and its result converted back to
        the type of that operand: `f(x, via=T.f64)` as `f(x.to(T.f64)).to(x.dtype)`, the operand read once.

        A float does not convert to an integer or a fraction by `.to`, so each gets its own way back to its type:
        an integer the value rounded to the nearest integer, checked, and a fraction the value on a power-of-two
        denominator (`_dyadic`), which keeps more bits of an f64 value than of the f32 one the plain call places."""
        operand = self.require_expr(self.binding(node.args[0]), node)
        held = self.held_operand(operand, node)
        wide = ast.Call(ast.Attribute(held, "to", ast.Load()), [via.value], [])
        rest = [keyword for keyword in node.keywords if keyword.arg != "via"]
        inner = ast.fix_missing_locations(ast.copy_location(ast.Call(node.func, [wide, *node.args[1:]], rest), node))
        dtype = element_dtype(operand.type)
        if dtype.is_rational:
            return self.call_row(DYADIC_FILE, "_dyadic", [inner, held], node)
        if dtype.is_int:
            return self.whole_of(inner, dtype, node)
        back = ast.Call(ast.Attribute(inner, "to", ast.Load()), [ast.Attribute(held, "dtype", ast.Load())], [])
        return self.binding(ast.fix_missing_locations(ast.copy_location(back, node)))

    def whole_of(self, value: ast.expr, dtype: Dtype, node: ast.Call) -> Expr:
        """The float `value` rounded to the nearest integer of `dtype`, which raises where the type does not hold it."""
        rint = operation_source.named_function("krn.math.rint")
        rounded = self.call_operation(rint, ast.copy_location(ast.Call(node.func, [value], []), node))
        return self.user_convert(dtype, self.require_expr(rounded, node), node)

    def selected(self, function: FunctionType, node: ast.Call) -> tuple[FunctionType, ast.Call]:
        """The operation that the mode of a call selects, and the call without its mode.

        `add(a, b, T.rd)` is the directed sum of `(a, b)`. The mode is a constant of `krn.types`, written after the
        operands or by keyword. The operands are bound by the names of the function the user called and forwarded by
        position, since the operation a mode selects may name its operands otherwise."""
        selection = operation.selection_of(function)
        if selection is None:
            return function, node
        _, definition = self.definition_of_function(function)
        names = [parameter.arg for parameter in parameters(definition)]
        written = self.mode_argument(function, selection.parameter, len(names), node)
        mode = selection.default if written is None else self.constant_mode(written)
        if not isinstance(mode, selection.kind):
            given = "no value" if written is None else f"`{ast.unparse(written)}`"
            raise self.error(
                written or node,
                f"`{function.__name__}` reads `{selection.parameter}` when the kernel is captured, so it is a constant "
                f"of krn.types ({selection.kind.__name__}), got {given}",
            )
        try:
            chosen, constants = selection.choose(mode)
        except KeyError:
            raise self.error(
                written or node, f"`{function.__name__}` has no row for `{selection.parameter}` {mode.name}"
            ) from None
        operands = self.operands_in_order(function, names, selection.parameter, node)
        added = [ast.keyword(arg=name, value=ast.Constant(value)) for name, value in constants.items()]
        call = ast.Call(node.func, operands, added)
        return chosen or function, ast.fix_missing_locations(ast.copy_location(call, node))

    def mode_argument(self, function: FunctionType, parameter: str, operands: int, node: ast.Call) -> ast.expr | None:
        """The argument a call gives the mode `parameter`: the one after the operands, or the keyword, and not both."""
        after = node.args[operands:]
        named = [keyword.value for keyword in node.keywords if keyword.arg == parameter]
        if len(after) + len(named) > 1:
            raise self.error(
                (after + named)[1],
                f"`{function.__name__}` takes {operands} operands and `{parameter}`, and this call gives more",
            )
        return next(iter(after + named), None)

    def constant_mode(self, written: ast.expr) -> Sketch | None:
        """The value of a mode written with constants of `krn.types`, or None where it names a value of the kernel or
        is no such constant."""
        if any(isinstance(part, ast.Name) and part.id in self.env for part in ast.walk(written)):
            return None
        try:
            return self.module.evaluate(written)
        except CaptureError, ValueError:
            return None

    def operands_in_order(
        self, function: FunctionType, names: Sequence[str], parameter: str, node: ast.Call
    ) -> list[ast.expr]:
        """The operands of a call of a function with a mode, in the order of its parameters."""
        given = dict(zip(names, node.args, strict=False))
        for keyword in node.keywords:
            if keyword.arg == parameter:
                continue
            if keyword.arg is None or keyword.arg not in names or keyword.arg in given:
                name = "**" if keyword.arg is None else keyword.arg
                raise self.error(keyword.value, f"`{function.__name__}` got an unexpected argument `{name}`")
            given[keyword.arg] = keyword.value
        if missing := [name for name in names if name not in given]:
            raise self.error(node, f"`{function.__name__}` needs a value for `{missing[0]}`")
        return [given[name] for name in names]

    def native_row_call(self, node: ast.Call) -> Binding | None:
        """`_native_row(x)`: the printed row of the operation whose body is being expanded, on the operands the call
        gives. A composed body's guard calls it for the native form that it keeps below its bound, so the body never
        recurses into its own row (the same operation with the same operands)."""
        if not self.operations:
            raise self.error(node, "`_native_row` is called outside the body of an operation")
        function, _ = self.operations[-1]
        args = [self.binding(argument) for argument in node.args]
        key = self.operation_key(function, args)
        native = operation.native_lowering(key)
        if native is None:
            reason = f"has no printed row on {self.target.arch}, so a composed body has no native form to keep"
            raise self.error(node, f"`{function.__qualname__}` {reason}")
        return self.printed(function.__qualname__, native.name, args, node, key.operands, native.result)

    def expand_operation(self, function: FunctionType, node: ast.Call) -> Binding | None:
        """Expand a registered body at the call site, with the caller's span and its arguments bound as a call binds."""
        module, definition = self.definition_of_function(function)
        if definition.args.vararg is not None and len(node.args) != len(definition.args.args):
            if len(node.args) == 1:
                return self.fold(node, function.__name__)
            return self.expr(self.left_fold(node))
        pushed: list[tuple[FunctionType, OperationKey]] = []
        narrowed: list[Dtype] = []  # the narrow float the call computes in f32 for, whose result is rounded back
        if definition.args.vararg is not None:  # a call of the binary form binds its two named operands, and no more
            definition = copy.copy(definition)
            definition.args = copy.copy(definition.args)
            definition.args.vararg = None

        try:
            result = self.inline(
                module,
                definition,
                node,
                None,
                lower=lambda args: self.narrow_call(function, args, node, pushed, narrowed),
            )
        finally:
            for _ in pushed:
                self.operations.pop()
                self.versions.pop()
        back = self.back_type(narrowed, result)
        if back is None or not isinstance(result, Expr):
            return self.as_fraction(node, result)
        return self.narrowed_back(function, back, result, node)

    def as_fraction(self, node: ast.Call, result: Binding | None) -> Binding | None:
        """The result of a call that computed in a float for a fraction operand, placed back as a fraction.

        A function returns the type of its operand, so a float function with no body for a fraction places its
        value on a power-of-two denominator (`_dyadic`). Any other result is returned as it is."""
        like = self.fractions.pop(node, None)
        if like is None or not isinstance(result, Expr) or not element_dtype(result.type).is_float:
            return result
        return self.call_row(DYADIC_FILE, "_dyadic", [result, like], node)

    @staticmethod
    def wider(dtype: Dtype) -> Dtype:
        """The type a call computes in for an operand type its function has no form for: `c64` for a `c32`, and
        f32 for a half or a float of 8 bits with tables; a `c8` and a `c16` compute in `c64` too. A narrower float
        with no table of its own computes in the 8-bit float that holds it (`narrow.holder`)."""
        if dtype.is_complex:
            return C64
        return narrow_floats.holder(dtype) if Builder.untabled(dtype) else F32

    @staticmethod
    def untabled(dtype: Dtype) -> bool:
        """Whether `dtype` is a float below 8 bits with no table of every code: it computes in the float that holds
        it."""
        return dtype in narrow_floats.FORMATS and dtype not in tabled.TABLED

    def back_type(self, narrowed: list[Dtype], result: Binding | None) -> Dtype | None:
        """The type the result of a call computed in a wider type is rounded back to, or None where it is kept.

        A result of the wider type takes the type of the operand, and the real result of a call on a complex
        operand, such as a size, the type of a part of it."""
        if not narrowed or not isinstance(result, Expr):
            return None
        held, got = narrowed[0], element_dtype(result.type)
        if got == self.wider(held) or (got == F32 and self.untabled(held)):
            return held
        return part_of(held) if held.is_complex and got == F32 else None

    def narrowed_back(self, function: FunctionType, dtype: Dtype, result: Expr, node: ast.Call) -> Expr:
        """The f32 result of an emulated call rounded once to its type.

        A directed function (`sqrt_rd`) rounds toward the side it names, so the result stays on that side of
        the exact value; any other rounds to nearest."""
        side = SIDES.get(function.__qualname__.rsplit("_", 1)[-1])
        if side is None:
            return self.user_convert(dtype, result, node)
        return self.call_rounded(NARROWED[side], [result, TypeVal(dtype)], node)

    def lower_floats(
        self,
        function: FunctionType,
        args: list[Binding | None],
        node: ast.Call,
        pushed: list[tuple[FunctionType, OperationKey]],
    ) -> Lowered:
        """The call of `function` on its rows, its integer operands converted to the float it takes."""
        floats = self.float_arguments(function, args, node)
        return self.lower_operation(function, floats, node, pushed)

    def narrow_call(
        self,
        function: FunctionType,
        args: list[Binding | None],
        node: ast.Call,
        pushed: list[tuple[FunctionType, OperationKey]],
        narrowed: list[Dtype],
    ) -> Lowered:
        """The lowering of a call, which a type the target has no form of the function for computes in a wider
        one: f32, or `c64` for a complex type.

        That is an operand of a float of 8 bits or fewer, or of a complex type of 2 of them, where the function
        has no table of every code, or a half precision or `c32` one where the function has no row for it on
        the target. The operands of the type, and the literals beside them, become values of the wider type
        and the function is that type's; the type is noted in `narrowed`, and the caller rounds the result
        once to it. Any other call lowers as it is: a narrow float with a table reads it."""
        if not self.target.has(Feature.FLOAT128) and any(
            isinstance(arg, Expr) and element_dtype(arg.type) == F128 for arg in args
        ):  # the type is what the device lacks, whatever rows the function has
            raise float128_refusal(self.target, self.module.span(node))
        args = self.float_arguments(function, args, node)  # an integer operand takes its float type first
        held = [
            element_dtype(arg.type) for arg in args if isinstance(arg, Expr) and not isinstance(arg.type, SliceType)
        ]
        narrow = next((dtype for dtype in held if self.is_emulated(dtype)), None)
        if narrow is not None and self.has_table(function.__name__, narrow, len(held)):
            narrow = None  # the table of every code is the function's form in the type
        narrow = narrow or self.half_without_row(function, args, held, node)
        narrow = narrow or self.stored_without_table(function, held)
        if narrow is None or function.__name__ in tabled.SELECTING:
            return self.table_call(function, args, node) or self.lower_floats(function, args, node, pushed)
        floats = (narrow, PY_FLOAT)
        target = self.wider(narrow)
        if target in tabled.TABLED and not self.has_table(function.__name__, target, len(held)):
            target = F32  # the 8-bit float has no table of this function, which computes through f32 as its own does
        wide = [
            self.emulated(narrow, [arg], node, target)[0]
            if isinstance(arg, Expr) and element_dtype(arg.type) in floats
            else arg
            for arg in args
        ]
        narrowed.append(narrow)
        return self.table_call(function, wide, node) or self.lower_floats(function, wide, node, pushed)

    @staticmethod
    def has_table(name: str, dtype: Dtype, operands: int) -> bool:
        """Whether the function `name` of `operands` values of the narrow float `dtype` has a table of every code."""
        data = tabled.table(tabled.TABLED[dtype], name) if dtype in tabled.TABLED else None
        return data is not None and len(data) == (1 << dtype.bits) ** operands

    @staticmethod
    def is_emulated(dtype: Dtype) -> bool:
        """Whether a float of 8 bits or fewer can compute in a wider type: every one, since a device converts
        each to f32 and back, by an instruction or by the conversion composed in software."""
        return dtype in narrow_floats.FORMATS

    def emulated(self, dtype: Dtype, operands: Sequence[Expr], node: ast.AST, wide: Dtype | None = None) -> list[Expr]:
        """The operands of a narrow float, a half or a `c32` as values of the wider type the call computes in,
        with the warning that the type is emulated.

        A function with no table and no row for the type is the function of the wider type with one rounding
        back to the type (owner, 2026-11-18: a type the hardware lacks is emulated, with a warning when the
        kernel is compiled). A literal first takes the type, as it does beside any typed operand."""
        self.warn_emulated(dtype, node)
        wide = wide or self.wider(dtype)
        return [self.user_convert(wide, self.coerce(operand, dtype, node), node) for operand in operands]

    def half_without_row(
        self, function: FunctionType, args: list[Binding | None], held: Sequence[Dtype], node: ast.Call
    ) -> Dtype | None:
        """The half precision type, or `c32`, among the operands of a call whose function has no row for it on
        the target and one for the wider type.

        Such a call computes in f32, or in `c64`, and rounds once, which is what NVIDIA's own headers do for
        the half functions with no instruction (`htanh` is `tanhf` and one rounding)."""
        found = next((dtype for dtype in held if dtype in HALF or dtype == C32), None)
        if found is None:
            return None
        key = self.operation_key(function, self.defaulted(function, args, node), node)
        return found if half.wider_of(key, found) == self.wider(found) else None

    def stored_without_table(self, function: FunctionType, held: Sequence[Dtype]) -> Dtype | None:
        """The `c8` or `c16` type among the operands of a call whose function has no table for it and has a
        `c64` form: such a call computes in `c64` and rounds each part once."""
        found = next((dtype for dtype in held if dtype in STORED_COMPLEX), None)
        if found is None or self.stored_table(function.__name__, found, len(held)):
            return None
        return found if operation.names_type(function, C64, type(self.target)) else None

    @staticmethod
    def stored_table(name: str, dtype: Dtype, operands: int) -> bool:
        """Whether the function `name` of `operands` values of a `c8` or a `c16` has a table, or a row on its
        parts."""
        if dtype in tabled.PAIRS:
            tables = tabled.part_tables(tabled.PAIRS[dtype], name)
            return operands == 1 and (name in STORED_FUNCTIONS or tables is not None)
        data = tabled.complex_table(tabled.COMPLEX[dtype], name)
        return data is not None and len(data) == (1 << dtype.bits) ** operands

    def warn_emulated(self, dtype: Dtype, node: ast.AST) -> None:
        """Warn a kernel once for each function that has no form for `dtype` on its target, so computes wider."""
        if self.entry is None:
            return
        kernel, anchor = self.entry
        name = ast.unparse(node.func) if isinstance(node, ast.Call) else "a function"
        message = (
            f"{name} has no {dtype} form on {self.target.arch}: it computes in {self.wider(dtype)} and rounds once "
            f"to {dtype}"
        )
        span = self.module.span(node)
        warn_once(kernel, self.target.arch, f"emulated:{dtype}:{name}", message, PerformanceWarning, span, anchor)

    def table_call(self, function: FunctionType, args: Sequence[Binding | None], node: ast.Call) -> Expr | None:
        """The read of the table of `function` for operands of a float of 8 bits or fewer, or None for any
        other operands, which take the rows of the function."""
        operands = [arg for arg in args if isinstance(arg, Expr) and not isinstance(arg.type, SliceType)]
        tables = (tabled.TABLED, tabled.COMPLEX, tabled.PAIRS)
        narrow = next(
            (dtype for arg in operands if any((dtype := element_dtype(arg.type)) in table for table in tables)), None
        )
        if narrow is None or len(operands) != len(args) or function.__name__ in tabled.SELECTING:
            return None
        return self.table_read(function.__name__, narrow, operands, node)

    def table_read(self, name: str, dtype: Dtype, operands: Sequence[Expr], node: ast.AST) -> Expr:
        """The result of the function or the operator `name` of operands of the narrow float `dtype`, read
        from the table of every code that `krn.compiler.tabled` builds: the type computes in itself, and nothing is
        decoded to a wider float. A function with no table, or one of more operands than a table holds, is refused by
        name."""
        if dtype in tabled.PAIRS:
            return self.pair_read(name, dtype, operands, node)
        paired = dtype in tabled.COMPLEX
        data = tabled.complex_table(tabled.COMPLEX[dtype], name) if paired else tabled.table(tabled.TABLED[dtype], name)
        if data is None or len(data) != (1 << dtype.bits) ** len(operands):
            raise TargetError(
                f"{name} of a {dtype} operand",
                self.target.arch,
                f"{name} has no table for {dtype}: a float of 8 bits or fewer computes by the tables of the basic "
                "functions of one or 2 operands, and of 3 where the type has 6 bits or fewer, and krn computes no "
                "function in a wider type for its caller",
                f"convert the operand with .to(T.{'c64' if paired else 'f32'}) and the result back with .to(T.{dtype})",
                span=self.module.span(node),
            )
        coerced = tuple(self.coerce(operand, dtype, node) for operand in operands)
        shape = self.shape_of(coerced, node)
        whole = dtype.part if paired and name in tabled.COMPLEX_REAL and dtype.part is not None else dtype
        result = U1 if name in tabled.TESTS or name in tabled.ORDERS or name == "signbit" else whole
        kind = TileType(result, shape) if shape is not None else result
        return Intrinsic(kind, tabled.intrinsic(dtype.bits, data), coerced, span=self.module.span(node))

    def pair_read(self, name: str, dtype: Dtype, operands: Sequence[Expr], node: ast.AST) -> Expr:
        """The function `name` of a complex value of 2 narrow floats of a byte each, such as a `c16`.

        `abs` and `conj` are rows on the parts. Any other function of one value is 2 tables read by the 2 codes of
        the operand, one for each part of the result, and a function with no table is refused by name."""
        if name in STORED_FUNCTIONS and len(operands) == 1:
            return self.call_row(STORED_FILE, STORED_FUNCTIONS[name], list(operands), node)
        fmt = tabled.PAIRS[dtype]
        tables = tabled.part_tables(fmt, name) if len(operands) == 1 else None
        if tables is None:
            raise TargetError(
                f"{name} of a {dtype} operand",
                self.target.arch,
                f"{name} has no table for {dtype}: a complex value of 2 narrow floats computes `+ - * /` on its parts "
                "and the basic functions of one value by tables",
                f"convert the operand with .to(T.c64) and the result back with .to(T.{dtype})",
                span=self.module.span(node),
            )
        held, part = self.temporary(operands[0]), part_of(dtype)
        codes = tuple(self.complex_math(fn, held, node) for fn in (Fn.REAL, Fn.IMAG))
        kind = TileType(part, held.shape) if held.shape else part
        real, imag = (
            Intrinsic(kind, tabled.intrinsic(part.bits, table), codes, span=self.module.span(node)) for table in tables
        )
        return self.complex_of_parts(dtype, real, imag, node)

    def float_arguments(
        self, function: FunctionType, args: list[Binding | None], node: ast.Call
    ) -> list[Binding | None]:
        """The arguments of a float function whose bound refuses an integer or a fraction operand, each such operand
        converted to the float that `float_of` gives it, the widest of them for every operand of the call. Where
        that is f64 on a device with none the call is refused by name: no narrower float stands in for it. A call
        with a float operand of another type, a row of its own for the operand's type, or an integer result keeps
        its arguments and its refusal."""
        module, definition = self.definition_of_function(function)
        if integer_result(module, definition):
            return args
        typevars = {p.name: p for p in definition.type_params if isinstance(p, ast.TypeVar)}
        site, family = self.module.span(node), type(self.target)
        found = []
        for index, (param, value) in enumerate(zip(parameters(definition), args, strict=True)):
            if isinstance(value, Expr) and (bound := self.element_binding(module, param, value, set(typevars), site)):
                found.append((index, value, *bound))
        integers = [
            (index, value, dtype)
            for index, value, name, dtype in found
            if (wide := self.held_float(dtype)) is not None
            and not self.admits(module, typevars[name], dtype)
            and self.admits(module, typevars[name], wide)
            and not operation.has_row_for(function, dtype, family)
            and not operation.refuses_type(function, dtype, family)
        ]
        if not integers:
            return args
        target = max(filter(None, (self.held_float(dtype) for _, _, dtype in integers)), key=lambda wide: wide.bits)
        if any(dtype.is_float and dtype != target for _, _, _, dtype in found):
            return args
        source = integers[0][2]
        if target == F64 and not self.target.has(Feature.FLOAT64) and not source.is_rational:  # a fraction's own
            raise self.error(  # conversion refuses the type by name, as a body written for it would
                node,
                f"`{function.__name__}` of the {source} operand computes in {target}, and {self.target.arch} has no "
                f"{target}; convert the operand with `x.to(T.f32)`",
            )
        converted = list(args)
        for index, value, _ in integers:
            converted[index] = self.float_operand(value, target, node)
        sources = ", ".join(sorted({str(dtype) for _, _, dtype in integers}))
        text = f"{function.__qualname__} on {self.target.arch}: converted {sources} to {target}"
        self.routes.append(Route(name=function.__qualname__, kind="converted", text=text, span=site))
        return converted

    @staticmethod
    def float_of(dtype: Dtype) -> Dtype | None:
        """The float a function of the reals computes an integer or a fraction in, or None for any other type.

        An integer takes the float of its width, as `FLOAT_OF` lists them. A fraction takes the narrowest float
        that holds its parts exactly: f32 for parts of 16 bits or fewer, and f64 for wider ones. An RTX 5080
        measured the reason (2026-11-20): the sine of a `q64` computed in f32 was up to 36,000 steps of its
        denominator off, since the quotient was rounded to 24 bits before the function saw it, and in f64 it is
        within one."""
        if dtype.is_rational:
            return F64 if part_of(dtype).bits > 16 else F32
        return FLOAT_OF.get(dtype) if dtype.is_int else None

    def held_float(self, dtype: Dtype) -> Dtype | None:
        """`float_of` on this target: a `q64` computes in f32 on a device with no f64, which keeps 24 of the 31
        bits of a part, and a `q128` is refused there by name."""
        return F32 if dtype == Q64 and not self.target.has(Feature.FLOAT64) else self.float_of(dtype)

    def float_operand(self, value: Expr, target: Dtype, node: ast.Call) -> Expr:
        """An integer or a fraction operand converted to the float `target` of its call.

        Where the float has fewer significant bits than the integer has value bits, the conversion is checked: the
        float converts back, and a value that does not come back as itself raises OverflowError. A fraction is
        the quotient of its parts rounded once, as `x.to(T.f32)` gives it: few fractions are a float exactly."""
        if value.dtype.is_rational:
            self.fractions.setdefault(node, value)  # its result goes back to a fraction (`as_fraction`)
            return self.user_convert(target, value, node)
        digits = value.dtype.bits - int(value.dtype.kind is Kind.SINT)
        if digits <= target.man + 1:  # the float holds every value of the integer type
            return self.convert(target, value, node)
        span = self.module.span(node)
        operand = self.temporary(value)
        wide = self.temporary(self.convert(target, operand, node))
        back = Cast(operand.type, wide, span=span)
        changed = Binary(retype(operand.type, U1), Op.NE, back, operand, span=span)
        message = f"{value.dtype} value is not held exactly by {target}"
        for cond in (
            *(check.cond for check in Checks(back, explicit=True).conditions()),
            changed,
        ):  # out of range first
            self.out.append(self.failure(Check(cond, OverflowError, message), span))
        return wide

    def lower_operation(
        self,
        function: FunctionType,
        args: Sequence[Binding | None],
        node: ast.Call,
        pushed: list[tuple[FunctionType, OperationKey]],
    ) -> Lowered:
        """What a call of an operation lowers to, given its bound arguments: a printed name or built IR, or the body to
        expand with the arguments the operation's defaults fill. A body is pushed on `pushed`, and the caller pops it
        when the expansion ends."""
        args = self.defaulted(function, args, node)
        key = self.operation_key(function, args, node)
        version = key.route or operation.PRECISE  # the version of the row that answers, which the body's calls inherit
        self.refuse_whole_tensor(function, key, args, node)
        if (function, key) in self.operations:
            message = f"`{function.__qualname__}` calls itself with the same operands: a body cannot recurse"
            raise self.error(node, message)
        span = self.module.span(node)
        lowering = operation.lower_at(key, span)
        self.routes.append(
            Route(name=function.__qualname__, kind=operation.lowering_kind(key), text=operation.explain(key), span=span)
        )
        if isinstance(lowering, operation.Native):
            return self.printed(function.__qualname__, lowering.name, args, node, key.operands, lowering.result)
        if isinstance(lowering, operation.Built | AlignedLowering):
            return self.built(key, lowering, args, node)
        if (lowering.site, lowering.name) not in self.verified:
            operation.verify(lowering, span)
            self.verified.add((lowering.site, lowering.name))
        if is_composite(function) and lowering.name.startswith("_"):
            self.composite_flush(function, span)
        self.enter_body(function, key, version, pushed)
        module, definition = self.definition(lowering.site, lowering.name)
        self.bodies.add(definition)
        return module, definition, self.adopted_literals(module, definition, list(args), 0, node)

    def refuse_whole_tensor(
        self, function: FunctionType, key: OperationKey, args: Sequence[Binding | None], node: ast.Call
    ) -> None:
        """Refuse by name a function given a whole tensor where its rows are written for numbers.

        A call with no typed operand matches every row that names operand types, so without this its refusal would be
        the reason of whichever row ranked first, about a type the call never had."""
        if key.operands or not any(isinstance(arg, TensorVal) for arg in args):
            return
        try:
            resolved = operation.resolve(key)
        except operation.ShapeError:  # the call itself is malformed, which its own lowering reports
            return
        typed_row = isinstance(resolved, operation.Body) and operation.names_operands(key)
        if isinstance(resolved, operation.Refused) or typed_row:
            raise self.function_of_tensor(function.__name__, node)

    def function_of_tensor(self, name: str, node: ast.AST) -> CaptureError:
        """The refusal of an elementwise function called on a whole tensor, with the 2 forms that work."""
        return self.error(
            node,
            f"`{name}` of a whole tensor is not built yet: a function takes the elements of a tile, as "
            f"`{name}(x[rows, cols])`, or one element in a loop over `items(n)`",
        )

    def defaulted(self, function: FunctionType, args: Sequence[Binding | None], node: ast.AST) -> list[Binding | None]:
        """The arguments with each one that the call leaves out, or passes as None, filled with the default the
        operation declares for it on this target, checked as a literal of the parameter's type. A row receives concrete
        operands, so the operation never sees a missing argument it has a default for (B6a)."""
        fills = operation.defaults_for(function, self.target)
        if not fills:
            return list(args)
        module, definition = self.definition_of_function(function)
        named = parameters(definition)
        filled: list[Binding | None] = []
        # a delegated call binds its receiver first, so the arguments and the parameters line up by position
        for index, arg in enumerate(args):
            parameter = named[index] if index < len(named) else None
            if arg is None and parameter is not None and parameter.arg in fills:
                fill = fills[parameter.arg]
                declared = self.declared_dtype(module, parameter.annotation) if parameter.annotation else None
                literal = Const(PY_FLOAT if isinstance(fill, float) else PY_INT, fill, span=self.module.span(node))
                arg = literal if declared is None else self.literal_as(literal, declared, node)  # a literal's rules
            filled.append(arg)
        return filled

    def composite_flush(self, function: FunctionType, span: Span) -> None:
        """A composite of `krn.math` warns once, at its call, that a flushing target reads a subnormal operand as zero.
        Its primitives' flushes inside the body are covered by its documented bound
        (numerics.composite_intermediate)."""
        flushes = self.target.denormal_flushes
        if flushes is not None and not flushes:  # measured as keeping denormals: nothing to say
            return
        if not current_settings().warn.warn_denormal_flush or self.entry is None:
            return
        kernel, anchor = self.entry
        if flushes is None:  # unmeasured: say so, since nothing is known about its subnormals
            message = (
                f"{function.__name__} on {self.target.arch}: the subnormal behavior of {self.target.arch} is "
                "unmeasured, "
                "so a device run may differ from an exact run for subnormal inputs; measure the target, or disable "
                "warn.warn_denormal_flush"
            )
        elif function.__name__ in flushes:  # the table names the function: its own statement, whatever lowers it
            message = denormal_message(function.__name__, self.target)
        else:
            message = (
                f"{function.__name__} reads a subnormal float32 operand as zero on {self.target.arch}, so a device run "
                "differs from an exact run for subnormal inputs; keep values normal, or disable "
                "warn.warn_denormal_flush"
            )
        warn_once(
            kernel, self.target.arch, f"composite-flush:{function.__name__}", message, PrecisionWarning, span, anchor
        )

    @staticmethod
    def left_fold(node: ast.Call) -> ast.Call:
        """`f(a, b, c)` as `f(f(a, b), c)`: a variadic operation is its binary form, folded from the left."""
        folded = ast.copy_location(ast.Call(node.func, node.args[:2], []), node)
        for operand in node.args[2:]:
            folded = ast.copy_location(ast.Call(node.func, [folded, operand], []), node)
        return folded

    def operation_key(
        self, function: FunctionType, args: Sequence[Binding | None], node: ast.Call | None = None
    ) -> OperationKey:
        """The signature of a call, in the version its `node` names with `method=`.

        It holds the dtypes of the operands, where a Python number takes the type its parameter declares, or else
        the type of the first typed operand it meets, by the kernel-literal rule (M-4), so `2.0` meets an f32 row
        as an f32 and `pow(x, 2.0)` takes the type of `x` for its `F | float` parameter."""
        module, definition = self.definition_of_function(function)
        operands, plain = self.declared_operands(module, definition, args)
        # a condition is no number, and a complex literal has no type to give
        typed = next((dtype for dtype in operands if not dtype.is_py and dtype not in (U1, PY_COMPLEX)), None)
        adopted = [dtype if keep else adopted_dtype(dtype, typed) for dtype, keep in zip(operands, plain, strict=True)]
        bound = {
            parameter.arg: arg.dtype
            for parameter, arg in zip(parameters(definition), args, strict=False)
            if isinstance(arg, TypeVal)
        }  # a type argument binds the type parameter its annotation names, as `to=` binds `I` in `checked_cast`
        selectors = [i for i, (dtype, keep) in enumerate(zip(adopted, plain, strict=True)) if keep and dtype == PY_INT]
        # the container of the call: a tile operand makes it a tile call, else a tensor operand a tensor call
        types = [arg.type for arg in args if isinstance(arg, Expr)]
        kind = next(
            (
                container
                for container, held in ((operation.Container.TILE, TileType), (operation.Container.TENSOR, TensorType))
                if any(isinstance(found, held) for found in types)
            ),
            operation.Container.SCALAR,
        )
        key = operation.signature(
            function,
            self.target,
            adopted,
            binds=bound,
            inferred=self.inferred_types(definition, args, adopted),
            reproducibility=current_settings().numerics.reproducibility,
            selectors=selectors,
            kind=kind,
        )
        return self.on_version(function, key, node)

    def on_version(self, function: FunctionType, key: OperationKey, node: ast.Call | None) -> OperationKey:
        """`key` in the version in force.

        A version the call names must have a path for its operand on the target, and is not implemented where
        it has none. One inherited from the body around the call leaves the call precise where it has none."""
        named = self.asked.get(node) if node else None
        found = operation.on_route(key, self.version_in_force(function, node))
        if found is None and node is not None and named:
            has = " and ".join(f"`{name}`" for name in operation.available(key))
            operand = ", ".join(str(dtype) for dtype in key.operands)
            reason = f"`{function.__name__}` has no `{named}` version of {operand} on {self.target.arch}: it has {has}"
            raise self.error(node, reason, MethodNotImplemented)
        if node is not None and named:
            self.answered.add(node)
        return found or key

    def version_in_force(self, function: FunctionType, node: ast.Call | None) -> str:
        """The version a call takes: the one it names, else that of the body it is written in, else its own.

        So a body never mixes versions by accident: the calls of a precise function are precise, and those of a
        function called for its approximate version are approximate where they have such a version."""
        named = self.asked.get(node) if node else None
        return operation.version(function, named or (self.versions[-1] if self.versions else None))

    def enter_body(
        self, function: FunctionType, key: OperationKey, version: str, pushed: list[tuple[FunctionType, OperationKey]]
    ) -> None:
        """Note that the body of a call is being expanded, in the version that the calls it makes inherit."""
        self.operations.append((function, key))
        self.versions.append(version)
        pushed.append((function, key))

    def declared_operands(
        self, module: Module, definition: ast.FunctionDef, args: Sequence[Binding | None]
    ) -> tuple[list[Dtype], list[bool]]:
        """The type of each operand of a call, and whether its parameter is a plain `int`.

        A Python number takes the type its parameter declares. A parameter annotated plain `int` keeps a Python
        number as it is, so it adopts no type."""
        annotations = [parameter.annotation for parameter in parameters(definition)]
        operands: list[Dtype] = []
        plain: list[bool] = []
        for index, arg in enumerate(args):
            if not isinstance(arg, Expr):
                continue
            annotation = annotations[index] if index < len(annotations) else None
            declared = self.declared_dtype(module, annotation) if arg.dtype.is_py and annotation is not None else None
            operands.append(declared or arg.dtype)
            plain.append(isinstance(annotation, ast.Name) and annotation.id == "int")
        return operands, plain

    @staticmethod
    def inferred_types(
        definition: ast.FunctionDef, args: Sequence[Binding | None], adopted: Sequence[Dtype]
    ) -> dict[str, Dtype]:
        """The type each bare type parameter takes from the operand that is annotated with it.

        So a row can name the type of that one operand (`binds={"F": {F16}}`) in a function whose other operands
        are of other types."""
        generic = {parameter.name for parameter in definition.type_params if isinstance(parameter, ast.TypeVar)}
        typed = zip(
            (parameter for parameter, arg in zip(parameters(definition), args, strict=False) if isinstance(arg, Expr)),
            adopted,
            strict=False,
        )
        inferred: dict[str, Dtype] = {}
        for parameter, dtype in typed:
            if isinstance(parameter.annotation, ast.Name) and parameter.annotation.id in generic:
                inferred.setdefault(parameter.annotation.id, dtype)
        return inferred

    @staticmethod
    def declared_dtype(module: Module, annotation: ast.expr) -> Dtype | None:
        """The number type a parameter declares: the first member of its annotation, which may be a union such as
        `i32 | int`, that is a number type; None when no member is."""
        return next((from_sketch(s) for s in map(module.sketch, union_members(annotation)) if is_sketch_type(s)), None)

    def definition(self, site: Location, name: str) -> tuple[Module, ast.FunctionDef]:
        """The definition of a registered body, read once per capture."""
        if (site, name) not in self.definitions:
            self.definitions[site, name] = operation_source.definition_at(site, name)
        return self.definitions[site, name]

    def definition_of_function(self, function: FunctionType) -> tuple[Module, ast.FunctionDef]:
        if function not in self.sites:
            self.sites[function] = location_of(function)
        return self.definition(self.sites[function], function.__name__)

    def call_function(self, found: tuple[Module, FuncOrClass], node: ast.Call) -> Binding | None:
        module, fn = found
        if isinstance(fn, ast.FunctionDef):
            module.check_decorators(fn)
        if isinstance(fn, ast.ClassDef):
            if "struct" not in decorators(fn):
                raise self.error(node, f"`{fn.name}` is not a @struct")
            definition = module.struct(fn)
            if definition.type_params:
                raise self.error(node, f"construct generic struct {fn.name} on the host")
            fields = definition.fields
            given = self.arguments(node, (), tuple(f.name for f in fields))
            values: dict[str, Binding] = {}
            for field in fields:
                expression = given.get(field.name)
                if expression is None and field.default is None:
                    raise self.error(node, f"`{fn.name}` is missing {field.name}")
                if expression is not None:
                    value = self.binding(expression)
                else:
                    saved = self.module
                    self.module = module
                    try:
                        assert field.default is not None
                        value = self.binding(field.default)
                    finally:
                        self.module = saved
                if value is None:
                    raise self.error(node, f"field `{field.name}` needs a value")
                if field.is_const and not isinstance(value, Const | TypeVal | Auto | ScheduleVal):
                    raise self.capture_constant(node, f"Const field `{field.name}`")
                if not field.is_const and isinstance(value, Expr):
                    dtype = module.resolve(field.annotation, self.types)
                    if isinstance(dtype, Dtype) and dtype not in (PY_INT, PY_FLOAT):
                        value = self.exact(value, dtype, node, f"field `{field.name}`")
                if isinstance(value, Expr) and not isinstance(value, Const | Var):
                    value = self.expr(self.hold(value, node, field.name))
                values[field.name] = value
            return StructVal(definition, values, {})
        if isinstance(fn, ast.AsyncFunctionDef):
            raise self.error(node, f"`{fn.name}` is async, and async functions are not lowered in this slice")
        if (
            foldable(fn)
            and not node.keywords
            and len(node.args) == len(fn.args.args)
            and all(self.known_constant(a) for a in node.args)
        ):
            self.roles[fn.name] |= {Role.CALLEE, Role.FOLDED}
            return self.folded(module, fn, node)
        return self.inline(module, fn, node, None)

    def target_has(self, node: ast.Call) -> Const:
        """`target.has(Feature.TENSOR_CORE)`: a flag of the capture, so a branch on it folds."""
        feature = self.module.evaluate(node.args[0])
        if not isinstance(feature, Feature):
            raise self.error(node, f"`target.has` takes a Feature, got `{ast.unparse(node.args[0])}`")
        return Const(U1, self.target.has(feature), span=self.module.span(node))

    def call_partial(self, node: ast.Call) -> FunctionVal:
        """`partial(f, ...)` in a body: the @kernel function `f` with the values it binds, which every call reads where
        it is made, as a local function reads its scope. A `Placeholder` leaves its positional slot to the call."""
        if reason := unsupported_call(node):
            raise self.error(node, reason)
        target = self.binding(node.args[0]) if node.args else None
        if not isinstance(target, FunctionVal) or target.args or target.keywords:
            raise self.error(
                node,
                f"`{ast.unparse(node)}` is not a partial of one @kernel function, the only form a body expands. "
                "Instead: write a @kernel function that makes the call and pass that",
            )
        args = tuple(
            None if operation_source.named_object(self.module, arg) is Placeholder else self.element(arg)
            for arg in node.args[1:]
        )
        keywords = tuple((keyword.arg, self.element(keyword.value)) for keyword in node.keywords if keyword.arg)
        return dataclasses.replace(target, args=args, keywords=keywords)

    def call_isinstance(self, node: ast.Call) -> Const:
        """`isinstance(target, targets.CPU)`: the family of the target, a constant of the capture."""
        subject, family = node.args
        kind = self.module.evaluate(family)
        if not (isinstance(subject, ast.Name) and subject.id == "target" and isinstance(kind, type)):
            raise self.error(node, "only `isinstance(target, <target class>)` is a capture-time test")
        return Const(U1, isinstance(self.target, kind), span=self.module.span(node))

    def folded(self, module: Module, fn: ast.FunctionDef, node: ast.Call) -> Const:
        """Evaluate a foldable function (one `return <expression>` over `int`s and `bool`s) on constant arguments."""
        (expression,) = (s.value for s in fn.body if isinstance(s, ast.Return) and s.value is not None)
        args = [self.const_value(a, f"an argument of the folded `{fn.name}`") for a in node.args]
        scope = dict(zip((a.arg for a in fn.args.args), args, strict=True))
        value = eval(
            compile(ast.Expression(expression), module.file, "eval"),
            {"__builtins__": COMPTIME_BUILTINS},
            scope,
        )
        return Const(U1 if isinstance(value, bool) else PY_INT, value, span=self.module.span(node))

    def inline(
        self,
        module: Module,
        fn: ast.FunctionDef,
        node: ast.Call,
        owner: StructVal | None,
        consumer: Consumer | None = None,
        enclosing: Mapping[str, Binding] | None = None,
        lower: Callable[[list[Binding | None]], Lowered] | None = None,
    ) -> Binding | None:
        """Bind the arguments of a call to the parameters by Python's rules, evaluating each in the caller's scope in
        the order it is written, then expand the function at the call site. `lower` chooses the function from the bound
        arguments first, which an operation does by the signature of its operands, and returns the arguments it filled
        with the operation's defaults; it may instead return the value of the call itself, a printed name, when there is
        no body to expand."""
        if reason := unsupported_call(node):
            raise self.error(node, reason)
        skip = 1 if owner else 0
        keywords = {keyword.arg: keyword.value for keyword in node.keywords if keyword.arg}
        try:
            sources = assign(
                fn, callee=ast.unparse(node.func), positional=len(node.args), keywords=list(keywords), skip=skip
            )
        except BindingError as error:
            raise self.error(node, str(error)) from error
        by_source = {
            source: param for param, source in zip(parameters(fn)[skip:], sources, strict=True) if source is not None
        }
        given: dict[Source, Binding | None] = {}
        spans: dict[Source, Span] = {}
        for source, value in [*enumerate(node.args), *keywords.items()]:
            omitted = lower is not None and isinstance(value, ast.Constant) and value.value is None
            given[source] = None if omitted else self.argument(by_source[source], value)  # None takes the default
            spans[source] = self.module.span(value)
        site = self.module.span(node)
        args = [None if source is None else given[source] for source in sources]
        if lower is None:
            args = self.adopted_literals(module, fn, args, skip, node)
            if owner is None and (chosen := self.routed_definition(module, node, fn, args)) is not None:
                module, fn = chosen
        if lower is not None:
            lowered = lower(args)
            if not isinstance(lowered, tuple):
                return lowered
            module, fn, args = lowered
        arg_spans = [site if source is None else spans[source] for source in sources]
        return self.expand(module, fn, args, arg_spans, site, owner=owner, consumer=consumer, enclosing=enclosing)

    def routed_definition(
        self, module: Module, node: ast.Call, fn: ast.FunctionDef, args: list[Binding | None]
    ) -> tuple[Module, ast.FunctionDef] | None:
        """The definition of the specialization a called `@kernel` helper routes to for this target and the dtypes its
        arguments bind, or None for the helper's own definition. The route is chosen at each caller's capture: the table
        it reads is recorded, so a registration after the capture makes the capture stale."""
        if not isinstance(node.func, ast.Name):
            return None
        callee = module.known(node.func.id) or module.namespace.get(node.func.id)  # a kernel of this file is not bound
        function = getattr(callee, "fn", None)
        if not isinstance(function, FunctionType) or not operation.routed(function):
            return None
        wanted = {param.__name__ for param in function.__type_params__}
        binds: dict[str, Dtype] = {}
        for param, value in zip(parameters(fn), args, strict=False):
            if value is not None and (
                bound := self.element_binding(module, param, value, wanted, self.module.span(node))
            ):
                binds.setdefault(bound[0], bound[1])
        ranks = {
            param.arg: value.ref.type.rank if isinstance(value, TensorVal) else len(value.shape)
            for param, value in zip(parameters(fn), args, strict=False)
            if isinstance(value, TensorVal) or (isinstance(value, Expr) and isinstance(value.type, TileType))
        }
        body = operation.kernel_route(function, self.target, binds, current_settings().numerics.reproducibility, ranks)
        return None if body is None else operation_source.definition_at(body.site, body.name)

    def element_binding(
        self, module: Module, param: ast.arg, value: Binding | None, wanted: set[str], site: Span
    ) -> tuple[str, Dtype] | None:
        """The type parameter an argument binds through its annotation and the dtype it binds, or None when it binds
        none. A union annotation is matched member by member, and the first member that fits binds: the bare type
        parameter takes a scalar, `Tile[F, ...]` a tile and `Tensor[F, ...]` a tensor. A Python number fits the bare
        member or an `int` or `float` member and binds nothing, since it adopts the type of its operand."""
        annotation = param.annotation
        if annotation is None or len(members := union_members(annotation)) == 1:
            name = element_name(annotation)
            dtype = (
                value.dtype  # a type argument binds the parameter its annotation names, as `to: type[N]` binds N
                if isinstance(value, Expr | TypeVal)
                else value.ref.type.dtype
                if isinstance(value, TensorVal)
                else None
            )
            if name is None or name not in wanted or dtype is None:
                return None
            return name, dtype
        if value is None or not any(element_name(member) in wanted for member in members):
            return None
        for member in members:
            name = element_name(member)
            if isinstance(value, Expr) and value.dtype.is_py:
                if module.python_number(member) or (isinstance(member, ast.Name) and name in wanted):
                    return None
                continue
            if name not in wanted:
                continue
            head = module.sketch(member.value) if isinstance(member, ast.Subscript) else None
            if isinstance(value, TensorVal) and head is Tensor:
                return name, value.ref.type.dtype
            if isinstance(value, Expr) and isinstance(value.type, TileType) and head is Tile:
                return name, value.dtype
            if isinstance(value, Expr) and isinstance(value.type, Dtype) and isinstance(member, ast.Name):
                return name, value.dtype
        raise self.error(site, f"argument `{param.arg}` matches no member of `{ast.unparse(annotation)}`")

    def check_bound(
        self, module: Module, fn: ast.FunctionDef, param: ast.arg, name: str, dtype: Dtype, site: Span
    ) -> None:
        """Refuse an argument whose number type its type parameter's bound excludes: `FloatingPoint` admits floats,
        `Integer` integers, `Ordered` both and `Scalar` any, and a union bound admits either member. A Python number
        adopts the type of its operand, so it is never refused here."""
        typevar = next(p for p in fn.type_params if isinstance(p, ast.TypeVar) and p.name == name)
        if typevar.bound is None or self.admits(module, typevar, dtype):
            return
        members = union_members(typevar.bound)
        bounds = bound_classes(module, members)
        admitted = " or ".join(BOUND_WORDS.get(ast.unparse(member), ast.unparse(member)) for member in members)
        named = [str(from_sketch(bound)) for bound in bounds if is_sketch_type(bound)]
        hint = (
            named[0]
            if named
            else "f32"
            if any(isinstance(bound, type) and issubclass(bound, FloatingPoint) for bound in bounds)
            else "u32"
            if uint in bounds and sint not in bounds
            else "u1"
            if set(bounds) <= {bool, to_sketch(U1)}
            else "i32"
        )
        raise self.error(
            site,
            f"{fn.name} takes {param.arg}: {name} bound to {ast.unparse(typevar.bound)}, which admits {admitted} types "
            f"only; the argument is {dtype}. Instead: {self.complex_remedy(dtype) or f'convert it with .to(T.{hint})'}",
        )

    @staticmethod
    def complex_remedy(dtype: Dtype) -> str:
        """What to do with a complex argument that a function does not take, or "" for any other type: a stored
        type converts to the one that computes, and a computed one has no conversion to a real number."""
        if not dtype.is_complex:
            return ""
        if not dtype.arithmetic:
            return "convert it with .to(T.c64), since a stored type computes nothing"
        return "pass its .real, its .imag or abs of it, which say which real number is meant"

    def admits(self, module: Module, typevar: ast.TypeVar, dtype: Dtype) -> bool:
        """Whether the bound of a type parameter admits the number type `dtype`, or no bound is written."""
        if typevar.bound is None or dtype.is_py:
            return True
        sketch = to_sketch(dtype)
        for bound in bound_classes(module, union_members(typevar.bound)):
            if get_origin(bound) is not None and sketch == bound:  # a parameterized member such as u32 is one dtype
                return True
            if isinstance(bound, type) and issubclass(get_origin(sketch) or sketch, bound):
                return True
        return False

    def expand(
        self,
        module: Module,
        fn: ast.FunctionDef,
        args: Sequence[Binding | None],
        spans: Sequence[Span],
        site: Span,
        *,
        owner: StructVal | None = None,
        consumer: Consumer | None = None,
        enclosing: Mapping[str, Binding] | None = None,
    ) -> Binding | None:
        """Expand a kernel function or a struct method with its arguments already bound: its parameters become locals
        or aliases. `args` holds one binding per parameter (None where a default fills it), and `spans` says where each
        argument was written; `site` is the call.

        A generator (a function with `yield`) is expanded inside the `for` loop that consumes it, whose body runs at
        each `yield`. Parameters with defaults may be left out. `enclosing` is the scope of a local function, whose
        names the body reads where a parameter does not shadow them."""
        module.check_decorators(fn)
        written, fn = fn, branch_returns.single(fn)
        if written in self.bodies:  # the body of an operation stays one once its returns are rewritten
            self.bodies.add(fn)
        expansion = (fn, owner.definition.name if owner is not None else None)
        if expansion in self.expanding:
            raise self.error(
                site, f"`{fn.name}` calls itself: recursion is not supported, since a helper is expanded at each call"
            )
        # `ThreadBlock.reduce` reads one slot per warp, so a partial warp's total drops out; the scans are not refused.
        if (
            owner
            and owner.definition.name == "ThreadBlock"
            and fn.name == "reduce"
            and module.path.resolve() == COLLECTIVE_FILE
        ):
            self.whole_warps = WholeWarps(self.target.arch, self.target.warp_size)
        skip = 1 if owner else 0
        params, defaults = parameters(fn)[skip:], default_values(fn)[skip:]
        types = {name: dtype for name, dtype in owner.types.items()} if owner else {}
        wanted = {p.name for p in fn.type_params if isinstance(p, ast.TypeVar)}
        types = {name: dtype for name, dtype in types.items() if name not in wanted}
        for param, value in zip(params, args, strict=True):
            if (bound := self.element_binding(module, param, value, wanted, site)) is None:
                continue
            name, dtype = bound
            self.check_bound(module, fn, param, name, dtype, site)
            if types.setdefault(name, dtype) != dtype:
                raise self.error(site, f"type parameter `{name}` is {types[name]} and `{param.arg}` is {dtype}")
        if unbound := wanted - types.keys():
            raise self.error(site, f"type parameter `{min(unbound)}` is unbound")
        generator = any(isinstance(n, ast.Yield) for n in ast.walk(fn))
        if generator and consumer is None:
            raise self.error(
                site,
                f"`{fn.name}` has `yield`: iterate it with `for ... in {fn.name}(...)` or `sum(...)`",
            )
        assigned = assigned_names(fn)
        self.check_block(module, fn, list(zip(params, args, spans, strict=True)), site, enclosing)
        caller_unbound = self.maybe_unbound
        saved = (self.env, self.module, self.returned, self.consumer, self.types, self.assigned, caller_unbound)
        # as in Python, a name the function assigns is its own local, so an enclosing binding of it stays unchanged
        inherited = {name: value for name, value in (enclosing or {}).items() if name not in assigned}
        scope: dict[str, Binding] = {**inherited, **({"self": owner} if owner else {})}
        self.env, self.module, self.returned = scope, module, None
        # a closure reads the enclosing names it inherits as the caller left them; a parameter shadows its own name
        parameter_names = {param.arg for param in params}
        self.maybe_unbound = {
            name: kind for name, kind in caller_unbound.items() if name in inherited and name not in parameter_names
        }
        self.types = types
        self.assigned = assigned
        self.consumer = consumer if generator else self.consumer
        self.call_sites.append(site)
        self.frames.append(fn)
        self.expanding.append(expansion)
        try:
            self.record_captures(fn, enclosing, owner, assigned)
            pure = not self.may_write(module, fn) and not any(isinstance(arg, FunctionVal | StructVal) for arg in args)
            pending: list[tuple[str, Expr]] = []  # the tile arguments that became locals, with the value each reads
            bound = len(self.out)
            for param, default, arg, span in zip(params, defaults, args, spans, strict=True):
                if arg is None and default is not None:
                    arg = self.binding(default)
                if local := self.bind_argument(fn, param, arg, span, pure):
                    pending.append(local)
            self.classify(fn, Role.CALLEE, scope.get(params[0].arg) if params else None, owner)
            self.check_returns(fn)
            start = len(self.out)
            for statement in fn.body:
                self.stmt(statement)
            for name, value in pending:  # a statement the body emitted reads the argument where the body does
                self.out[start:] = substitute_statements(self.out[start:], name, value)
            result = self.returned
            if "fused" in decorators(fn):  # the body's own steps first: a named step forces its arguments into names
                self.check_fused(fn, [*self.out[start:], *self.out[bound:start]], result)
            # a union return keeps the type its body made, so only a single-member annotation is checked against it
            single = fn.returns is not None and len(union_members(fn.returns)) == 1
            if fn.returns is not None and (declared := self.declared(fn, fn.returns)) is not None:
                self.check_tile_result(fn, fn.returns, declared, result)
            elif (
                fn.returns is not None
                and single
                and isinstance(result, Expr)
                and not self.generic_tile(module, fn, result)
            ):
                returns = module.dtype(fn.returns, self.types)
                if returns not in (
                    PY_INT,
                    PY_FLOAT,
                ):  # `-> int` and `-> Idx` return whatever type the body made
                    result = self.exact(result, returns, fn.returns, f"the result of `{fn.name}`")
            elif single and isinstance(result, TensorVal):
                self.tensor_result(module, fn, result.ref.type)
            elif not single and fn.returns is not None and isinstance(result, Expr | TensorVal):
                self.union_result(module, fn, fn.returns, result)
            for name, value in pending:
                result = self.local_result(name, value, result)
        except CaptureError as error:
            message = error.message
            if module.file != saved[1].file:
                message += f", called from {site}"
            if isinstance(error, TargetError):
                context = message.removeprefix(error.message)
                raise TargetError(
                    error.feature, error.target, error.reason + context, error.instead, span=error.span
                ) from None
            if isinstance(error, NeedsConstant):  # the launch recaptures with its entries, so a helper passes them on
                raise NeedsConstant(CaptureError(error.span, message), error.entries) from None
            raise CaptureError(error.span, message) from None
        finally:
            self.call_sites.pop()
            self.frames.pop()
            self.expanding.pop()
            self.env, self.module, self.returned, self.consumer, self.types, self.assigned, self.maybe_unbound = saved
        return result

    def record_captures(
        self,
        fn: ast.FunctionDef,
        enclosing: Mapping[str, Binding] | None,
        owner: StructVal | None,
        assigned: Counter[str],
    ) -> None:
        """Record the global tensors `fn` reaches without an argument: a name of its enclosing scope bound to a tensor,
        a tensor field of a struct read through its name or `self`, or a struct it passes on whole. As in Python, a
        parameter or an assignment of `fn` shadows the enclosing name. A use is a read only when it indexes the tensor
        or reads its `shape`; any other use may store into it, so it makes the capture read-write."""
        skip = 1 if owner else 0
        shadowed = {arg.arg for arg in parameters(fn)[skip:]} | set(assigned)
        scope = {**(enclosing or {}), **({"self": owner} if owner else {})}
        visible = {name: value for name, value in scope.items() if name not in shadowed}
        loads = {id(n.value) for n in ast.walk(fn) if isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Load)}
        loads |= {id(n.value) for n in ast.walk(fn) if isinstance(n, ast.Attribute) and n.attr == "shape"}
        attributes = {id(n.value) for n in ast.walk(fn) if isinstance(n, ast.Attribute)}
        for item in ast.walk(fn):
            access = Access.READ if id(item) in loads else Access.READ_WRITE
            if isinstance(item, ast.Name) and isinstance(item.ctx, ast.Load):
                match visible.get(item.id):
                    case TensorVal(ref=ref):
                        self.record_capture(ref, access)
                    case StructVal(fields=fields) if id(item) not in attributes:
                        for field in fields.values():
                            if isinstance(field, TensorVal):
                                self.record_capture(field.ref, Access.READ_WRITE)
            elif isinstance(item, ast.Attribute) and isinstance(item.value, ast.Name):
                match visible.get(item.value.id):
                    case StructVal(fields=fields) if isinstance(field := fields.get(item.attr), TensorVal):
                        self.record_capture(field.ref, access)

    def record_capture(self, ref: TensorRef, access: Access) -> None:
        """Record a global tensor that a callable reaches. A block-shared array belongs to its block, not to the launch,
        so it is no operand; a read-write use of an operand replaces a read-only one."""
        if ref.space is not Space.GLOBAL:
            return
        held = self.captures.get(ref.path)
        if held is None or access is Access.READ_WRITE:
            self.captures[ref.path] = Capture(ref.path, ref.type, access)

    def tensor_result(self, module: Module, fn: ast.FunctionDef, result: TensorType) -> None:
        """A helper that returns a tensor is checked against its annotation: the same rank and dtype, so a
        `-> Matrix[f32]` helper cannot return a vector."""
        annotation = fn.returns
        assert annotation is not None
        if module.resolve(annotation, self.types) != result:
            raise self.error(
                annotation,
                f"the result of `{fn.name}` is declared {ast.unparse(annotation)}, but returns a rank {result.rank} "
                f"tensor of {result.dtype}",
            )

    def argument(self, param: ast.arg, node: ast.expr) -> Binding | None:
        """Evaluate a call argument in the caller's scope. A view of a tensor (a row, a slice, a transposed array) is
        not a tensor yet, so where the parameter takes a whole tensor the view is refused with the call that works."""
        annotation = param.annotation
        head = annotation.value if isinstance(annotation, ast.Subscript) else annotation
        kind = None if head is None else getattr(self.module.sketch(head), "__name__", None)
        if kind not in ("Vector", "Matrix", "Tensor3", "Tensor") or not isinstance(
            node, ast.Subscript | ast.Attribute | ast.Call
        ):
            return self.binding(node)
        try:
            value = self.binding(node)
        except CaptureError as error:
            raise self.view_refusal(node) from error
        if value is not None and not isinstance(value, TensorVal):
            raise self.view_refusal(node)
        return value

    def view_refusal(self, node: ast.expr) -> CaptureError:
        if isinstance(node, ast.Subscript) and not isinstance(node.slice, ast.Slice | ast.Tuple):
            hint = f"pass {ast.unparse(node.value)} and the row index `{ast.unparse(node.slice)}` to the helper instead"
        else:
            hint = "pass the tensor itself and apply the view inside the helper instead"
        return self.error(
            node,
            f"a view of `{ast.unparse(node)}` cannot be passed as a tensor yet (views: #layout-descriptor); {hint}",
        )

    def bind_argument(
        self, fn: ast.FunctionDef, param: ast.arg, arg: Binding | None, span: Span, pure: bool
    ) -> tuple[str, Expr] | None:
        """Bind a parameter to its argument; a tile argument that became a local is returned with the value it reads."""
        if arg is None:
            raise self.error(param, f"parameter `{param.arg}` needs a value")
        if (declared := self.declared(fn, param.annotation)) is not None:
            return self.bind_tile(fn, param, self.check_tile_argument(param, arg, span, declared), span, pure)
        arg, either = self.union_argument(fn, param, arg, span)
        if isinstance(arg, Expr) and isinstance(arg.type, TileType) and not self.scalar_annotated(fn, param):
            return self.bind_tile(fn, param, arg, span, pure)
        stores = loop_stored(fn)
        carried = param.arg in stores
        if param.annotation is None:
            # a constant the body never reassigns stays a constant, so a call's literal reaches what needs one (a
            # reduction's axis), and a float literal stays one, so its use gives it a type
            constant = (
                isinstance(arg, Const) and not carried and (arg.dtype == PY_FLOAT or not self.assigned[param.arg])
            )
            if isinstance(arg, Expr) and not constant:
                self.assign_argument(param, arg, span, carried=carried)
            else:
                self.env[param.arg] = arg
            return None
        if isinstance(arg, FunctionVal | TypeVal):  # a function or a type is bound as it is: it has no value to check
            self.env[param.arg] = arg
            return None
        if generic_union(fn, param.annotation) or either:
            # a scalar argument the body reassigns is a variable, as a plain type parameter's is: a loop carries the
            # variable from pass to pass, and an expression bound in its place would be re-read on every pass
            if isinstance(arg, Expr) and ((not isinstance(arg, Const) and self.assigned[param.arg]) or carried):
                self.assign_argument(param, arg, span, carried=carried)
            else:
                self.env[param.arg] = arg
            return None
        want = self.module.resolve(param.annotation, self.types)
        if isinstance(arg, Expr) and isinstance(want, Dtype):
            if isinstance(arg.type, TileType):
                raise self.error(
                    param.annotation,
                    f"parameter `{param.arg}` is annotated as the scalar {want}, but receives "
                    f"{element_dtype(arg.type)} tile: annotate it `Tile[{want}]`, or leave it unannotated",
                )
            if self.module.is_const(param.annotation) and not isinstance(arg, Const):
                raise self.error(
                    span,
                    f"`Const` parameter `{param.arg}` must be a capture-time constant (known at capture), but it "
                    "receives a runtime value; pass a literal, a `Const` parameter or a `Const` field",
                )
            value = arg if self.generic(arg, want) else self.exact(arg, want, param, f"argument `{param.arg}`")
            if carried and self.module.is_const(param.annotation):
                raise self.error(
                    stores[param.arg],
                    f"`{param.arg}` is a `Const` parameter, but the loop stores to it at this line, so a `Const` would "
                    "keep its first value. Instead: drop `Const` from its annotation, or copy it into a local before "
                    f"the loop (`{param.arg}_local = {param.arg}`)",
                )
            if isinstance(value, Const) and (
                self.module.is_const(param.annotation) or not (carried or self.assigned[param.arg])
            ):
                self.env[param.arg] = value
            else:
                self.assign_argument(param, value, span, carried=carried)
        else:
            self.env[param.arg] = arg
        return None

    def assign_argument(self, param: ast.arg, value: Binding, span: Span, *, carried: bool) -> None:
        """Bind an argument to its parameter as a name.

        A literal the body stores to inside a loop is a variable: the call binds the name first, and `assign_name`
        keeps a literal only when the name is bound once."""
        if carried and isinstance(value, Const):
            self.assigned[param.arg] += 1
        self.assign_name(param.arg, value, param, span)

    def container_union(self, module: Module, annotation: ast.expr | None) -> Dtype | None:
        """The element type of a union such as `u32 | Tile[u32]`, or None for any other annotation.

        No one type resolves a union of a number type and its tile or tensor, so an argument of it is bound as it is, as
        an argument of a generic union is, and must bring that element type."""
        if annotation is None or len(members := union_members(annotation)) == 1:
            return None
        heads = [module.sketch(member.value) for member in members if isinstance(member, ast.Subscript)]
        return self.declared_dtype(module, annotation) if Tile in heads or Tensor in heads else None

    def number_union(self, annotation: ast.expr | None) -> frozenset[Dtype]:
        """The number types of an annotation that is a union of them, such as `f16 | bf16`; none for any other."""
        members = union_members(annotation) if annotation is not None else []
        sketches = [self.module.sketch(member) for member in members]
        if len(members) < 2 or not all(is_sketch_type(sketch) for sketch in sketches):
            return frozenset()
        return frozenset(from_sketch(sketch) for sketch in sketches if is_sketch_type(sketch))

    def admitted_argument(
        self, fn: ast.FunctionDef, param: ast.arg, arg: Expr, admitted: frozenset[Dtype], span: Span
    ) -> Expr:
        """The argument of a parameter annotated with a union of number types, which brings one of them.

        A body written with `@op.on` is typed this way: its parameter takes the type of its argument."""
        have = element_dtype(arg.type)
        if have not in admitted:
            wanted = " | ".join(sorted(map(str, admitted)))
            raise self.error(span, f"`{fn.name}` takes {param.arg}: {wanted}, and the argument is {have}")
        return arg

    def union_argument(self, fn: ast.FunctionDef, param: ast.arg, arg: Binding, span: Span) -> tuple[Binding, bool]:
        """An argument checked against `u32 | Tile[u32]`, and whether the parameter is such a union.

        A Python number takes the union's element type, and a value of another element type is refused, since no
        conversion is implicit. Any other parameter returns its argument as it is."""
        if (admitted := self.number_union(param.annotation)) and isinstance(arg, Expr):
            return self.admitted_argument(fn, param, arg, admitted, span), True
        element = self.container_union(self.module, param.annotation)
        if element is None or not isinstance(arg, Expr):
            return arg, element is not None
        have = element_dtype(arg.type)
        if have.is_py:
            return self.coerce(arg, element, param), True
        if have != element:
            assert param.annotation is not None
            raise self.error(
                span,
                f"`{fn.name}` takes {param.arg}: {ast.unparse(param.annotation)}, and the argument is {have}. Instead: "
                f"convert it with .to(T.{element})",
            )
        return arg, True

    def member_element(self, module: Module, member: ast.expr) -> Dtype | None:
        """The element type a member of a union names.

        It is the type its type parameter is bound to, or the number type it spells, as `u32` and `Tile[u32]` do."""
        if (name := element_name(member)) in self.types:
            return self.types[name]
        element = member.slice if isinstance(member, ast.Subscript) else member
        return self.declared_dtype(module, element.elts[0] if isinstance(element, ast.Tuple) else element)

    def generic_tile(self, module: Module, fn: ast.FunctionDef, result: Expr) -> bool:
        """Whether a tile result of a function with type parameters keeps its own type.

        Returned as a parameter, `-> F`, it is the tile its argument was; returned as a scalar, `-> u1`, it holds that
        scalar for each element, as a test of a tile is a tile of answers."""
        if not isinstance(result.type, TileType) or fn.returns is None or not (generic := generic_names(fn)):
            return False
        return element_name(fn.returns) in generic or module.dtype(fn.returns, self.types) == result.type.dtype

    def scalar_annotated(self, fn: ast.FunctionDef, param: ast.arg) -> bool:
        """Whether a parameter is annotated with a scalar type, which a tile argument is refused for. A type parameter
        of the function, such as `F` in `def cbrt[F: FloatingPoint](x: F)`, takes a tile as it takes a scalar, and so
        does a body of an operation, such as `def _(x: c32)`: its annotation names the element type the call chose
        it by."""
        if (
            param.annotation is None
            or fn in self.bodies
            or any(element_name(member) in generic_names(fn) for member in union_members(param.annotation))
        ):
            return False
        if self.container_union(self.module, param.annotation) is not None:
            return False
        return isinstance(self.module.resolve(param.annotation, self.types), Dtype)

    def declared(self, fn: ast.FunctionDef, annotation: ast.expr | None) -> DeclaredTile | None:
        """The tile a parameter or result annotation of `fn` declares, or None when it names no tile."""
        if annotation is None:
            return None
        generic = {p.name for p in fn.type_params if isinstance(p, ast.TypeVar)}
        return tile_annotation(self.module, annotation, self.types, generic)

    def check_tile_argument(self, param: ast.arg, arg: Binding | None, span: Span, declared: DeclaredTile) -> Expr:
        """A tile argument must fit the tile its parameter declares, and only a tile fits; the argument is returned."""
        if not (isinstance(arg, Expr) and isinstance(arg.type, TileType)):
            raise self.error(
                span, f"parameter `{param.arg}` is declared a tile, but receives a value that is not a tile"
            )
        if reason := declared.refusal(arg.type):
            raise self.error(span, f"parameter `{param.arg}` {reason}")
        return arg

    def check_tile_result(
        self, fn: ast.FunctionDef, node: ast.expr, declared: DeclaredTile, result: Binding | None
    ) -> None:
        """The result of a block declared as a tile must be a tile of the declared dtype and shape."""
        if not (isinstance(result, Expr) and isinstance(result.type, TileType)):
            raise self.error(node, f"the result of `{fn.name}` is declared a tile, but is not one")
        if reason := declared.refusal(result.type):
            raise self.error(node, f"the result of `{fn.name}` {reason}")

    def check_block(
        self,
        module: Module,
        fn: ast.FunctionDef,
        bound: Sequence[tuple[ast.arg, Binding | None, Span]],
        site: Span,
        enclosing: Mapping[str, Binding] | None,
    ) -> None:
        """Refuse a composition that breaks the contract of the block it calls: a buffer bound both to a parameter the
        block writes and to another it reads or writes. A call that joins a collective under a runtime `if` or loop is
        recorded for `check_exits`, which judges the bounds once the kernel is complete, at the outermost call."""
        buffers = {param.arg: arg.ref.path for param, arg, _ in bound if isinstance(arg, TensorVal)}
        if not self.guards and len(buffers) < 2:
            return
        effects = effects_of(FunctionVal(module, fn, enclosing))
        if self.guards and effects.synchronizes and not is_library(module) and not self.frames:
            self.joins.append(Join(site=site, name=fn.name, group=effects.group, guards=tuple(self.guards)))
        if refusal := alias_refusal(fn.name, effects, buffers):
            name, message = refusal
            raise self.error(next(span for param, _, span in bound if param.arg == name), message)

    def bind_tile(
        self, fn: ast.FunctionDef, param: ast.arg, arg: Expr, span: Span, pure: bool
    ) -> tuple[str, Expr] | None:
        """A tile argument reaches its helper as the expression itself when the helper reads it once, and as a
        per-element local when it reads it more than once in a helper that is one `return`. A helper that can write
        memory, reassigns the parameter or never reads it stages the argument as a tile variable, as a named step does:
        the read of an expression cannot move past a store the helper makes."""
        reads = sum(isinstance(n, ast.Name) and n.id == param.arg and isinstance(n.ctx, ast.Load) for n in ast.walk(fn))
        if not pure or self.assigned[param.arg] or not reads:
            self.assign_name(param.arg, arg, param, span)
        elif reads == 1:
            self.env[param.arg] = arg
        elif _single_return(fn):
            name = self.fresh(param.arg)
            self.env[param.arg] = Var(arg.type, name, span=span)
            return name, arg
        else:
            self.assign_name(param.arg, arg, param, span)
            self.note_whole(param.arg, arg)
        return None

    def note_whole(self, name: str, value: Expr) -> None:
        """Record the tile variable just bound to the parameter `name` as whole, when `value` is.

        The helper never reassigns the parameter, so the variable is assigned only `value`, at each call."""
        if isinstance(var := self.env[name], Var) and not has_invalid_lane(value, self.whole_tiles):
            self.whole_tiles |= {var.name}

    def may_write(self, module: Module, fn: ast.FunctionDef, seen: frozenset[ast.FunctionDef] = frozenset()) -> bool:
        """Whether a helper's body can write memory: a store, an atomic, a barrier, a raise that records an error, a
        method of a struct, or a call of a function-valued argument or of a function of the program that can do any of
        these. `module` resolves the names of `fn`, and `seen` holds the functions of the call path, so a recursive pair
        stops."""
        for item in ast.walk(fn):
            match item:
                case ast.Subscript(ctx=ast.Store()) | ast.AugAssign() | ast.Raise():
                    return True
                case ast.Name(id=name) if self.writes_when_called(module, name, seen):
                    return True
                case ast.Call(func=func) if (path := dotted(func)) and (
                    path.startswith("atomic.")
                    or path.endswith(".sync")
                    or isinstance(self.env.get(path.split(".")[0]), StructVal)
                ):
                    return True
        return False

    def writes_when_called(self, module: Module, name: str, seen: frozenset[ast.FunctionDef]) -> bool:
        """Whether calling the name `name` can write: a function-valued argument or local function, or a function of the
        program whose body can write."""
        if isinstance(self.env.get(name), FunctionVal):
            return True
        found = module.lookup(name)
        return (
            found is not None
            and isinstance(found[1], ast.FunctionDef)
            and found[1] not in seen
            and self.may_write(found[0], found[1], seen | {found[1]})
        )

    def local_result(self, name: str, value: Expr, result: Binding | None) -> Binding | None:
        """The result of a helper whose tile argument `name` became a local: its reads are the local where they are all
        elementwise, and the expression they stand for otherwise, as a reduction or a transpose reads other elements."""
        if not isinstance(result, Expr) or not mentions(result, name):
            return result
        if reads_elementwise(result, name):
            return Local(result.type, name, value, result, span=result.span)
        return substitute(result, name, value)

    def check_fused(self, fn: ast.FunctionDef, emitted: Sequence[Stmt], result: Binding | None) -> None:
        """Refuse the first step that ends the expression of a `@fused` helper: a binding the helper writes, a store, a
        barrier or a loop it emits, then a reduction, transpose, atomic or collective in its result. A tile argument
        that a step forces into a name is no step of its own, so it is named at the call that passes it."""
        writes = ast.Assign | ast.AugAssign | ast.AnnAssign
        bindings = {self.module.span(node) for node in ast.walk(fn) if isinstance(node, writes)}
        for step in emitted:
            match step:
                case TileAssign() | Assign() if step.span in bindings:
                    raise CaptureError(
                        step.span,
                        f"`{step.var.name} = ...` in @fused helper `{fn.name}` would end the fused expression: "
                        "remove the name or drop @fused",
                    )
                case TileAssign() | Assign():
                    continue
                case _:
                    raise CaptureError(step.span, self.fused_refusal(fn, step))
        if isinstance(result, Expr) and (boundary := first_boundary(result, lane_exchange)) is not None:
            raise CaptureError(boundary.span, self.fused_refusal(fn, boundary))
        if emitted:
            raise self.forced(fn, emitted[0])

    def forced(self, fn: ast.FunctionDef, step: Stmt) -> CaptureError:
        """The error for a tile argument that a step forced into a name: the call in `fn` that passes it, where the
        fused expression ends."""
        passed = [
            node
            for node in ast.walk(fn)
            if isinstance(node, ast.Call) and any(self.module.span(arg) == step.span for arg in node.args)
        ]
        if not passed:
            return CaptureError(step.span, self.fused_refusal(fn, step))
        call = passed[0]
        return CaptureError(
            self.module.span(call),
            f"the call `{ast.unparse(call.func)}` in @fused helper `{fn.name}` would end the fused expression: "
            "move it out of the helper or drop @fused",
        )

    def fused_refusal(self, fn: ast.FunctionDef, step: Stmt | Expr) -> str:
        return (
            f"{describe(step)} in @fused helper `{fn.name}` would end the fused expression: move it out of the helper "
            "or drop @fused"
        )

    def generic(self, arg: Expr, want: Dtype) -> bool:
        """`int`, `Idx` and `float` parameters take a number of any width: the callee is typed by the caller."""
        have = element_dtype(arg.type)
        scalar = not isinstance(arg.type, TileType)
        return scalar and (
            (want == PY_INT and (have.is_int or have == PY_INT))
            or (want == PY_FLOAT and (have.is_float or have == PY_FLOAT))
        )

    def method_where(self, base: Expr, node: ast.Call) -> Expr:
        """`x.where(c, y)` is `where(c, x, y)` with the receiver as x. A callable `c` is applied to the receiver first,
        so `x.where(lambda v: v > 0.0, y)` is `where(x > 0.0, x, y)`, and the operation takes the condition it made."""
        args = self.arguments(node, ("condition", "other"))
        found = self.binding(args["condition"])
        if isinstance(found, FunctionVal):
            found = self.apply(found, base, args["condition"], node)
        condition = self.require_expr(found, args["condition"])
        call = ast.copy_location(
            ast.Call(node.func, [self.held_operand(condition, node), self.held_operand(base, node), args["other"]], []),
            node,
        )
        return self.operation_call(operation_source.named_function("krn.math.where"), call)

    def where(self, condition: Expr, x: Expr, y: Expr, site: Span) -> Expr:
        """Select `x` where the condition holds and `y` elsewhere; `site` is where the step is written."""
        if element_dtype(condition.type) != U1:
            raise self.error(site, f"`where` needs a u1 condition, got {condition.type}; compare with <, > or ==")
        dtype = self.arith.common(element_dtype(x.type), element_dtype(y.type))
        if dtype is None:
            raise self.error(site, f"`where` branches have types {x.type} and {y.type}; convert one with .to(...)")
        condition, x, y = self.aligned((condition, x, y), site)
        shape = self.broadcast(condition.type, x.type, site)
        shape = self.broadcast(TileType(U1, shape) if shape is not None else U1, y.type, site)
        self.check_broadcast_effects((condition, x, y), shape, site)
        x, y = self.coerce(x, dtype, site), self.coerce(y, dtype, site)
        return Select(
            TileType(dtype, shape) if shape is not None else dtype,
            condition,
            x,
            y,
            span=site,
        )

    def call_arange(self, node: ast.Call) -> Expr:
        """`arange(n, axis, rank=2, start=s)`: an int32 tile of extent n along `axis`, holding s + its index there."""
        args = self.arguments(node, ("extent",), ("axis", "rank", "start"))
        extent = int(self.const_value(args["extent"], "a tile extent"))
        axis = int(self.const_value(args["axis"], "an axis")) if "axis" in args else 0
        rank = int(self.const_value(args["rank"], "a rank")) if "rank" in args else 1
        if not 0 <= axis < rank:
            raise self.error(node, f"`arange` axis {axis} is out of range for rank {rank}")
        shape = tuple(extent if a == axis else 1 for a in range(rank))
        span = self.module.span(node)
        start = self.convert(I32, self.expr(args["start"]), node) if "start" in args else Const(I32, 0, span=span)
        self.tiled = True
        return Arange(TileType(I32, shape), axis, start, span=span)

    def method_transpose(self, base: Expr, node: ast.Call) -> Expr:
        """`x.transpose()` swaps the two axes of a matrix tile; the compiler reads the swapped element directly."""
        if node.args or node.keywords:
            raise self.error(node, "`transpose()` takes no arguments; a tile has two axes")
        if not (isinstance(base.type, TileType) and len(base.type.shape) == 2):
            raise self.error(node, f"`transpose()` needs a rank-2 tile, got {base.type}")
        rows, cols = base.type.shape
        return Transpose(TileType(base.dtype, (cols, rows)), base, span=self.module.span(node))

    def method_fragment(self, base: Expr, node: ast.Call) -> Seq:
        """`x.fragment()`: the elements of tile `x` that the warp's lanes hold, one per register in register order. Each
        item reads the element at the evaluating lane's own (lane, register), so thread code works on those elements."""
        if node.args or node.keywords:
            raise self.error(node, "`fragment()` takes no arguments")
        layout, span = self.layout_of(base, node), self.module.span(node)
        reads = tuple(
            FragmentRead(base.dtype, base, register, layout, span=span) for register in range(layout.registers)
        )
        return Seq(reads, "list")

    def method_from_fragment(self, base: Expr, node: ast.Call) -> Expr:
        """`x.from_fragment(values)`: the tile of `x`'s shape and layout whose element at each lane's (lane, register)
        is that lane's `values[register]`, the inverse of `fragment()`. Each lane writes only its own elements."""
        layout = self.layout_of(base, node)
        values = self.binding(self.arguments(node, ("values",))["values"])
        if not isinstance(values, Seq) or len(values.items) != layout.registers:
            raise self.error(node, f"`from_fragment` takes one value per register, {layout.registers} for this tile")
        items = tuple(self.coerce(self.require_expr(item, node), base.dtype, node) for item in values.items)
        return FromFragment(TileType(base.dtype, base.shape, layout.kind), items, layout, span=self.module.span(node))

    def method_cumprod(self, base: Expr, node: ast.Call) -> Expr:
        """`x.cumprod(axis=1, exclusive=False)`: the running product along one axis of a rank-2 tile, as a `Scan(mul)`.
        Today's lowering has no product scan, so the node carries the refusal that names it."""
        axis, exclusive = self.scan_arguments(base, node, "cumprod")
        refusal = self.unlowered(
            "`cumprod()`", "multiply along the axis in a loop over the tile, or scan on host", node
        )
        span = self.module.span(node)
        return Scan(base.type, operand=base, axis=axis, op=ScanOp.MUL, exclusive=exclusive, span=span, refusal=refusal)

    def scan_arguments(self, base: Expr, node: ast.Call, name: str) -> tuple[int, bool]:
        """The axis, 0 or 1, and `exclusive` of `x.<name>(axis=1, exclusive=False)`: a warp collective of a rank-2 tile,
        so it is called where every lane runs it."""
        args = self.arguments(node, (), ("axis", "exclusive"))
        axis = self.tile_axis(base, node, name, int(self.const_value(args["axis"], "axis")) if "axis" in args else -1)
        exclusive = bool(self.const_value(args["exclusive"], "exclusive")) if "exclusive" in args else False
        if self.guards and not is_library(self.module):
            msg = f"`{name}()` is a warp collective: call it outside any `if`, where every lane runs it"
            raise self.error(node, msg)
        return axis, exclusive

    def tile_axis(self, base: Expr, node: ast.Call, name: str, axis: int) -> int:
        """`axis` of the rank-2 tile `base` as 0 or 1; any other tile, or an axis it has not, is refused."""
        if not (isinstance(base.type, TileType) and len(base.type.shape) == 2):
            raise self.error(node, f"`{name}()` takes a rank-2 tile, got {base.type}: pass a rank-2 tile")
        if axis not in (-2, -1, 0, 1):
            raise self.error(node, f"axis {axis} is out of range for a rank-2 tile")
        return axis % 2

    def unlowered(self, name: str, instead: str, node: ast.AST) -> str:
        """The refusal of a tile step today's lowering does not take yet, in the words that lowering uses for it."""
        error = TargetError(
            name, self.target.arch, f"{name} has no lowering here yet", instead, span=self.module.span(node)
        )
        return error.message

    def method_flip(self, base: Expr, node: ast.Call) -> Expr:
        """`x.flip(axis)`: the elements of a rank-2 tile in reverse order along one axis, as a `Reverse`. It moves
        values and combines none. Today's lowering has no reversal, so the node carries the refusal that names it."""
        axis = int(self.const_value(self.arguments(node, ("axis",), ())["axis"], "axis"))
        refusal = self.unlowered("`flip()`", "reverse the axis on the host, before the launch", node)
        axis = self.tile_axis(base, node, "flip", axis)
        return Reverse(base.type, operand=base, axis=axis, span=self.module.span(node), refusal=refusal)

    def method_cumsum(self, base: Expr, node: ast.Call) -> Expr:
        """`x.cumsum(axis=1, exclusive=False)`: the running sum along one axis of a rank-2 tile, as a `Scan(add)`.
        Today's warp form (`warp_scan`) is the node's fallback, and where that form refuses, the node carries the
        refusal. A float sum is admitted where its canonical order is (`canonical_refusal`)."""
        axis, exclusive = self.scan_arguments(base, node, "cumsum")
        span = self.module.span(node)
        element = element_dtype(base.type)
        acc = reductions.accumulation(element, None, None, "sum", span)[0]
        if self.canonical_numerics() and acc.is_float and (reason := canonical_refusal(self.target, acc, "cg.plus")):
            raise self.error(
                node,
                f"`cumsum()` of {element} is refused under reproducibility=portable on {self.target.arch}: "
                f"{reason}. Instead: request reproducibility=native or repeatable, or reduce the tile on the host",
            )
        fallback, refusal = self.apart(lambda: self.warp_scan(base, axis, exclusive, acc, node))
        return Scan(
            base.type,
            operand=base,
            axis=axis,
            op=ScanOp.ADD,
            exclusive=exclusive,
            span=span,
            fallback=fallback,
            refusal=refusal,
        )

    def warp_scan(self, base: Expr, axis: int, exclusive: bool, acc: Dtype, node: ast.Call) -> Expr:
        """Today's lowering of a `cumsum()`, built at its site. A row that fits in a register (a power of two up to 32
        that divides it) is one tile scan of its lanes; a row of 32k elements spans k registers, and each register takes
        the carry of the registers before it in its row, folded in register order. A warp of one lane and a row the
        register layout does not align are refused here, in the words the refusal has always used."""
        span = self.module.span(node)
        element = element_dtype(base.type)
        if self.target.warp_size != REDUCTION_WARP:
            raise self.error(
                node,
                f"`cumsum()` is not available on a one-lane warp target: {self.target.arch} has "
                f"{self.target.warp_size}-lane warps, and its registers hold no {REDUCTION_WARP}-lane row to scan. "
                "Instead: reduce the tile on the host, or launch on a target with 32-lane warps",
            )
        # a column scan is the row scan of the transposed tile, transposed back
        scanned = base if axis % 2 == 1 else Transpose(TileType(base.dtype, base.shape[::-1]), base, span=span)
        width = scanned.shape[1]
        if not (width % REDUCTION_WARP == 0 or (REDUCTION_WARP % width == 0 and width & (width - 1) == 0)):
            raise self.error(
                node,
                f"a row of {width} elements is not aligned to the warp layout of {REDUCTION_WARP} lanes per register: "
                f"pad the row to a multiple of {REDUCTION_WARP}, or scan a vector with the block scan",
            )
        tile = self.convert(acc, scanned, node)
        layout = self.layout_of(tile, node)
        values = [
            self.hold_value(FragmentRead(acc, tile, register, layout, span=span), node)
            for register in range(layout.registers)
        ]
        if width <= REDUCTION_WARP:
            name = f"warp_row_exclusive_{width}" if exclusive else f"warp_row_scan_{width}"
            results = [self.hold_value(self.call_warp(name, [self.name_of(v)], node), node) for v in values]
        else:
            results = self.carried_rows(values, width // REDUCTION_WARP, exclusive, acc, node)
        items = tuple(self.convert(element, result, node) for result in results)
        out = FromFragment(TileType(element, tile.shape, layout.kind), items, layout, span=span)
        if axis % 2 == 0:
            return Transpose(TileType(element, base.shape), out, span=span)
        return out

    def apart(self, form: Callable[[], Expr]) -> tuple[Fallback | None, str | None]:
        """Today's lowering of a scan, built apart from the body. Its statements and the variables they declare belong
        to the fallback, not the kernel, and a refusal it raises is the scan's refusal instead of an error."""
        out, locals_, tiles = self.out, dict(self.locals), dict(self.tiles)
        self.out = []
        try:
            result = form()
            fallback = Fallback(
                tuple(self.out),
                result,
                tuple(var for name, var in self.locals.items() if name not in locals_),
                tuple(var for name, var in self.tiles.items() if name not in tiles),
            )
            return fallback, None
        except CaptureError as error:
            return None, error.message
        finally:
            self.out = out
            self.locals.clear()
            self.locals.update(locals_)
            self.tiles.clear()
            self.tiles.update(tiles)

    def carried_rows(
        self, values: list[Var], registers: int, exclusive: bool, acc: Dtype, node: ast.Call
    ) -> list[Expr]:
        """The cumulative sums of rows that span `registers` registers each, one per register in order. A register that
        starts a row scans its lanes alone; a later one adds the carry, the sum of the row's registers before it, folded
        in register order. An exclusive sum scans each register shifted one lane, the lane before it being the
        previous register's last lane, and zero at the start of a row."""
        span = self.module.span(node)
        zero = self.hold_value(Const(acc, 0, span=span), node)
        results: list[Expr] = []
        carry: Var | None = None
        for register, value in enumerate(values):
            first = register % registers == 0
            source = value
            if exclusive:
                boundary = zero if first else self.hold_value(self.warp_total(values[register - 1], node), node)
                shift_args = [self.name_of(value), self.name_of(boundary)]
                source = self.hold_value(self.call_warp("warp_shift_in", shift_args, node), node)
            scan = self.hold_value(self.call_warp("warp_row_scan_32", [self.name_of(source)], node), node)
            total = self.hold_value(self.warp_total(scan, node), node)
            if first:
                results.append(scan)
                carry = total
            else:
                assert carry is not None
                results.append(self.hold_value(self.binary(Op.ADD, carry, scan, node), node))
                carry = self.hold_value(self.binary(Op.ADD, carry, total, node), node)
        return results

    def warp_total(self, value: Var, node: ast.Call) -> Expr:
        return self.call_warp("warp_total", [self.name_of(value)], node)

    def call_warp(self, name: str, args: Sequence[ast.expr], node: ast.Call) -> Expr:
        """Call the `cg` kernel `name` on values this capture has bound, as a composed collective is called."""
        match Module.read(COLLECTIVE_FILE).lookup(name):
            case (module, ast.FunctionDef() as function):
                call = ast.Call(func=ast.Name(id=name, ctx=ast.Load()), args=list(args), keywords=[])
                site = ast.fix_missing_locations(ast.copy_location(call, node))
                return self.require_expr(self.inline(module, function, site, None), node)
        raise self.error(node, f"`{name}` has no kernel in `cg` to inline")

    def hold_value(self, value: Expr, node: ast.AST) -> Var:
        """Hold `value` in a fresh variable, so a collective in it runs once."""
        var = self.declare(self.fresh("held"), value.dtype, node)
        self.out.append(Assign(var, value, span=self.module.span(node)))
        return var

    def name_of(self, var: Var) -> ast.Name:
        """The environment name `var` is declared under: the AST of a call reads that name, not `var.name`."""
        key = next(key for key, bound in self.env.items() if bound is var)
        return ast.Name(id=key, ctx=ast.Load())

    @staticmethod
    def literal(value: int) -> ast.Constant:
        return ast.Constant(value=value)

    def method_relayout(self, base: Expr, node: ast.Call) -> Expr:
        """`x.relayout("blocked")` or `x.relayout("cyclic")`: the same tile under another lane layout. An element that
        changes lane goes through shared memory, between barriers the relayout places itself."""
        match self.arguments(node, ("order",))["order"]:
            case ast.Constant(value=str(name)) if name in LAYOUT_ORDERS:
                kind = LAYOUT_ORDERS[name]
            case _:
                raise self.error(node, f"`relayout` takes one order: {' or '.join(map(repr, LAYOUT_ORDERS))}")
        return self.relayout(base, kind, node)

    def aligned(self, operands: Sequence[Expr], node: ast.AST | Span) -> tuple[Expr, ...]:
        """The operands of an elementwise step, each under the one lane layout the step computes in. The first operand
        fixed in a layout sets it, and each later operand fixed in another is relaid out to it, a region of its own in
        `explain()`. An operand fixed in no layout moves with any, so it stays as it is."""
        target: LayoutKind | None = None
        result: list[Expr] = []
        for operand in operands:
            if not fixed_kinds(operand):
                result.append(operand)
                continue
            kind = self.lane_kind(operand, node)
            target = kind if target is None else target
            result.append(operand if kind is target else self.relayout(operand, target, node))
        return tuple(result)

    def relayout(self, base: Expr, kind: LayoutKind, node: ast.AST | Span) -> Relayout:
        """`base` under the lane layout `kind`. An element that changes lane goes through shared memory, which the
        relayout orders with its own barriers."""
        if kind is LayoutKind.BLOCKED and self.target.warp_size == 1:
            raise TargetError(
                'relayout("blocked")',
                self.target.arch,
                "a CPU warp is one lane, so a blocked layout has no warp registers to fragment",
                'use relayout("cyclic"), or launch on a target with 32-lane warps',
                span=self.site(node),
            )
        source = self.layout_of(base, node)
        target = lane_map(kind, base.shape, source.lanes)
        self.check_exchange(base, source, target, node)
        return Relayout(TileType(base.dtype, base.shape, kind), base, source, target, span=self.site(node))

    def site(self, node: ast.AST | Span) -> Span:
        """Where a node or a span of the kernel is written."""
        return node if isinstance(node, Span) else self.module.span(node)

    def held_as(self, value: Expr, var: Var, node: ast.AST) -> Expr:
        """`value` under the lane layout that the tile variable `var` holds. A value already in that layout is kept, and
        any other is relaid out to it, so a variable keeps one layout for its life: where two paths join with different
        layouts, the mismatched path is relaid out to the variable's."""
        if not isinstance(var.type, TileType):
            raise self.error(node, f"`{var.name}` is not a tile")
        if self.lane_kind(value, node) == var.type.layout:
            return value
        return self.relayout(value, var.type.layout, node)

    def layout_of(self, tile: Expr, node: ast.AST | Span) -> Layout:
        """The lane layout of `tile`: the one a relayout or a fragment names, else the one its elements are fixed in,
        else cyclic over the warp's lanes, the kind an ordinary tile has."""
        if isinstance(tile, Relayout | FromFragment):
            return tile.layout
        elements = math.prod(tile.shape)
        if elements % self.target.warp_size or not elements:
            raise self.error(
                node,
                f"a warp layout needs the tile's {elements} elements to fill the warp's {self.target.warp_size} lanes",
            )
        return lane_map(self.lane_kind(tile, node), tile.shape, self.target.warp_size)

    def lane_kind(self, tile: Expr, node: ast.AST | Span) -> LayoutKind:
        """The one lane layout that the elements of `tile` are fixed in, cyclic when none is. A tile that combines two
        layouts is refused: no lane holds both orders, so one operand must be relayouted to the other's."""
        kinds = fixed_kinds(tile)
        if len(kinds) > 1:
            raise self.error(
                node,
                f"a tile combines elements held in {' and '.join(sorted(kinds))} lane layouts: `relayout` one operand "
                "to the other's layout first",
            )
        return next(iter(kinds), LayoutKind.CYCLIC)

    def check_exchange(self, base: Expr, source: Layout, target: Layout, node: ast.AST | Span) -> None:
        """Refuse a relayout that moves elements between lanes unless its exchange through shared memory is bank free
        (`Layout.verify_exchange`). The relayout carries its own barriers, so no `block.sync()` is needed around it."""
        if not source.moves_between_lanes(target):
            return
        try:
            target.verify_exchange(source, exchange_layout(source, target, base.dtype.storage_bytes))
        except (OwnershipError, SwizzleError) as error:
            raise self.error(node, f"`relayout` {error}") from None

    def space_arg(self, node: ast.expr) -> Space:
        """A storage space named by a literal or a `Space` member known at capture. A value that differs per lane
        cannot pick storage, so only a name the source spells out is accepted."""
        found = node.value if isinstance(node, ast.Constant) else self.module.sketch(node)
        if isinstance(found, str):
            try:
                return Space.of(found)
            except ValueError as error:
                raise self.error(node, str(error)) from None
        if isinstance(node, ast.Attribute) and self.module.sketch(node.value) is Space:
            raise self.error(node, f"unknown space `{ast.unparse(node)}`: expected one of {', '.join(Space)}")
        raise self.error(
            node,
            'space must be a name such as "shared" or a `Space` member known at capture, got '
            f"`{ast.unparse(node)}`; a value that differs per lane cannot choose storage",
        )

    def call_zeros(self, node: ast.Call) -> Expr:
        """`zeros(dtype, *extent, space=...)`: a tile of zeros, or with no dtype one its first sum types.

        With no dtype the tile holds literal zeros, and the first value accumulated into it types it as the accumulator
        of that value's type, as a reduction's."""
        if isinstance(first := self.binding(node.args[0]), TypeVal):
            return self.fill(node, first.dtype, zero_const(first.dtype, self.module.span(node)), node.args[1:])
        return self.fill(node, PY_FLOAT, Const(PY_FLOAT, 0.0, span=self.module.span(node)), node.args)

    def call_full(self, node: ast.Call) -> Expr:
        """`full(dtype, value, *extent, space=...)`: a tile of one Python literal, range-checked as dtype."""
        if node.args and is_shape(node.args[0]):
            raise self.error(node, RETURNED_ALLOCATION)
        dtype = self.dtype_arg(node.args[0])
        literal = self.expr(node.args[1])
        if not (isinstance(literal, Const) and literal.dtype.is_py):
            raise self.error(
                node.args[1], f"the value of `full` must be a Python number, got `{ast.unparse(node.args[1])}`"
            )
        return self.fill(node, dtype, self.literal_as(literal, dtype, node.args[1]), node.args[2:])

    def call_eye(self, node: ast.Call) -> Expr:
        """`eye(dtype, rows, cols, offset=0)`: one where the column is the row plus the offset, zero elsewhere, in
        registers. The diagonal is a comparison of two `arange` tiles, so no element is written twice."""
        args = self.arguments(node, ("dtype", "rows", "cols"), ("offset",))
        dtype = self.dtype_arg(args["dtype"])
        rows, cols = (self.extent(args[name], f"the eye {name}") for name in ("rows", "cols"))
        offset = int(self.const_value(args["offset"], "the eye offset")) if "offset" in args else 0
        span, shape = self.module.span(node), (rows, cols)
        along_rows = Arange(TileType(I32, (rows, 1)), 0, Const(I32, offset, span=span), span=span)
        along_cols = Arange(TileType(I32, (1, cols)), 1, Const(I32, 0, span=span), span=span)
        self.tiled = True
        one = Const(dtype, 1.0 if dtype.is_float else 1, span=span)
        return self.where(
            self.binary(Op.EQ, along_cols, along_rows, node),
            Fill(TileType(dtype, shape), value=one, span=span),
            Fill(TileType(dtype, shape), value=zero_const(dtype, span), span=span),
            span,
        )

    def extent(self, node: ast.expr, what: str) -> int:
        """A tile extent: a compile-time integer above zero, since an empty tile holds no element to write or read."""
        size = int(self.const_value(node, what))
        if size <= 0:
            raise self.error(node, f"{what} must be positive, got {size}; an empty tile holds no element")
        return size

    def fill(self, node: ast.Call, dtype: Dtype, value: Const, extent: Sequence[ast.expr]) -> Expr:
        """A tile of `value` with the given extents, in the space the call names: registers, or shared memory that the
        whole block fills before a barrier."""
        space = next((self.space_arg(k.value) for k in node.keywords if k.arg == "space"), Space.REGISTERS)
        callee, span = ast.unparse(node.func), self.module.span(node)
        if space not in (Space.REGISTERS, Space.SHARED):
            raise TargetError(
                f"{callee}(space)",
                self.target.arch,
                f"`space={space.value}` is not lowered in this slice: only registers and shared tiles are",
                'use space="shared" or omit space for the register tile',
                span=span,
            )
        if space is Space.SHARED and self.guards and not is_library(self.module):
            raise self.error(
                node,
                "a shared tile is filled by the whole block before a barrier, so declare it outside every `if` and "
                "loop: a fill under a branch would leave the barrier to some threads",
            )
        if space is Space.SHARED and dtype.bits < 8:
            raise self.error(
                node,
                f"`{callee}` in shared memory: a sub-byte element ({dtype}) has no shared store yet, because packed "
                "sub-byte stores wait for the physical store that owns them; use a byte-wide dtype",
            )
        shape = tuple(self.extent(a, "a tile extent") for a in extent)
        if space is Space.SHARED and (needed := math.prod(shape) * dtype.storage_bytes) > self.target.shared_bytes:
            raise TargetError(
                f"shared {callee}",
                self.target.arch,
                f"the tile needs {needed} bytes of shared memory, and the target has {self.target.shared_bytes}",
                'use a smaller tile or space="registers"',
                span=span,
            )
        self.tiled = True
        return Fill(TileType(dtype, shape), value=value, space=space, span=span)

    def call_acc(self, node: ast.Call) -> TypeVal:
        """`T.acc(dtype)`: the type a sum of products of `dtype` is kept in, by the rule of the package."""
        return TypeVal(self.accumulator(self.dtype_arg(node.args[0]), node))

    def accumulator(self, dtype: Dtype, node: ast.AST) -> Dtype:
        """The type a sum of `dtype` values is kept in, by the rule of the package: `acc(f16)` is f32."""
        try:
            return from_sketch(Accumulator(to_sketch(dtype)).resolve(self.target))
        except TypeError as error:
            raise self.error(node, str(error)) from None

    def call_selector(self, node: ast.Call) -> TypeVal:
        """`T.fp.emax(8)` and `T.fp.mmax(8)`: evaluated by the package, then resolved for the target."""
        if (selected := self.typed(self.module.evaluate(node), node)) is None:
            raise self.error(node, f"`{ast.unparse(node)}` is not a number type")
        return selected

    call_emax = call_mmax = call_selector

    def call_sum(self, node: ast.Call) -> Expr:
        return self.fold(node, "sum")

    def call_any(self, node: ast.Call) -> Expr:
        if self.is_lane_comparison(node):
            return self.lane_test(node, "any")
        return self.fold(node, "any")

    def call_all(self, node: ast.Call) -> Expr:
        if self.is_lane_comparison(node):
            return self.lane_test(node, "all")
        return self.fold(node, "all")

    @staticmethod
    def is_lane_comparison(node: ast.Call) -> bool:
        return len(node.args) == 1 and isinstance(node.args[0], ast.Compare)

    def lane_test(self, node: ast.Call, name: str) -> Expr:
        """`all(a OP b)` and `any(a OP b)` over the lanes of two packed words. The comparison's SIMD set row holds 1 in
        each true lane: all lanes are true when the word equals the ones of every lane, any when it is nonzero."""
        compare = node.args[0]
        assert isinstance(compare, ast.Compare)
        if len(compare.ops) != 1:
            raise self.error(node, f"`{name}` takes one comparison of two packed words, such as {name}(a == b)")
        lhs, rhs = self.expr(compare.left), self.expr(compare.comparators[0])
        if lhs.dtype.kind is not Kind.PACKED or rhs.dtype != lhs.dtype:
            raise self.error(
                node,
                f"`{name}` takes a comparison of two packed words of one type, such as `{name}(a == b)`",
            )
        self.scalar_only(f"`{name}`", (lhs, rhs), node)
        span = self.module.span(node)
        row = packed_row(COMPARES[type(compare.ops[0])], lhs.dtype)
        if row is None:
            raise self.error(node, f"`{name}` compares integer lanes; {lhs.dtype} words have no lane comparison yet")
        lanes, row = lhs.dtype.lanes, row.replace("simd.vcmp", "simd.vset", 1)
        self.available(catalog.BY_NAME[row], node)
        test = Intrinsic(U32, row, (lhs, rhs), span=span)
        if name == "any":
            return self.binary(Op.NE, test, Const(U32, 0, span=span), node)
        ones = sum(1 << (lane * (32 // lanes)) for lane in range(lanes))
        return self.binary(Op.EQ, test, Const(U32, ones, span=span), node)

    def synthetic(self, statements: Sequence[ast.stmt], node: ast.AST) -> None:
        for statement in statements:
            ast.copy_location(statement, node)
            ast.fix_missing_locations(statement)
            self.stmt(statement)

    def generator_loops(self, generator: ast.GeneratorExp, body: list[ast.stmt]) -> list[ast.stmt]:
        for clause in reversed(generator.generators):
            if clause.is_async:
                raise self.error(generator, "async generators are not supported")
            for condition in reversed(clause.ifs):
                body = [ast.copy_location(ast.If(condition, body, []), condition)]
            body = [ast.copy_location(ast.For(clause.target, clause.iter, body, []), clause.iter)]
        return body

    def fold(self, node: ast.Call, name: str) -> Expr:
        """Fold terms in their own type, or sum losslessly in `acc`, widening each term once after it is evaluated.
        `any` and `all` stop at the term that decides them when one loop over a range, `reversed` or `zip` yields the
        terms; with several clauses, a register sequence or a generator they evaluate every term, as written."""
        if name != "sum" and any(k.arg == "Acc" for k in node.keywords):
            raise self.error(node, "only sum takes Acc=")
        args = self.arguments(node, ("terms",), ("Acc",))
        accumulator = self.dtype_arg(args["Acc"]) if "Acc" in args else None
        source = args["terms"]
        if accumulator is not None and isinstance(source, ast.List | ast.Tuple):
            source = ast.copy_location(
                ast.List(
                    [
                        item if isinstance(item, ast.Starred) else self.fold_cast(item, accumulator)
                        for item in source.elts
                    ],
                    ast.Load(),
                ),
                source,
            )
        if isinstance(source, ast.GeneratorExp):
            generator = source
        elif source is not None and (
            self.sequence_candidate(source) or (isinstance(source, ast.Call) and dotted(source.func) == "range")
        ):
            item = self.fresh("_fold_item")
            generator = ast.GeneratorExp(
                ast.Name(item, ast.Load()),
                [ast.comprehension(ast.Name(item, ast.Store()), source, [], 0)],
            )
        else:
            message = (
                "min/max lower only the two-operand form"
                if name in ("min", "max")
                else f"in a kernel `{name}` takes one generator expression, a range or a register sequence"
            )
            raise self.error(node, message)
        outer = generator.generators[0]
        empty = False
        if self.sequence_candidate(outer.iter):
            sequence = self.compile_sequence(outer.iter)
            empty = not sequence.items
            held = self.fresh("_fold_sequence")
            self.env[held] = sequence
            outer = ast.comprehension(outer.target, ast.Name(held, ast.Load()), outer.ifs, outer.is_async)
        elif (
            isinstance(outer.iter, ast.Call)
            and dotted(outer.iter.func) == "range"
            and all(self.known_constant(a) for a in outer.iter.args)
        ):
            lo, hi, step = self.range_bounds(outer.iter)
            empty = isinstance(lo, Const) and isinstance(hi, Const) and not range(int(lo.value), int(hi.value), step)
            iterable = ast.copy_location(
                ast.Call(
                    ast.Name("range", ast.Load()),
                    [
                        self.hold(lo, outer.iter, "_fold_lo"),
                        self.hold(hi, outer.iter, "_fold_hi"),
                        ast.Constant(step),
                    ],
                    [],
                ),
                outer.iter,
            )
            outer = ast.comprehension(outer.target, iterable, outer.ifs, outer.is_async)
        generator = ast.GeneratorExp(generator.elt, [outer, *generator.generators[1:]])
        if empty and name in ("min", "max"):
            raise self.error(node, f"`{name}()` of an empty sequence: nothing to fold")
        result = self.fresh(f"_{name}")
        self.assigned[result] = 2
        load = ast.Name(result, ast.Load())
        target = ast.Name(result, ast.Store())
        prefix: list[ast.stmt]
        body: list[ast.stmt]
        suffix: list[ast.stmt] = []
        if name == "sum":
            term = generator.elt
            if accumulator is not None:
                zero = self.fresh("_fold_zero")
                self.env[zero] = Const(accumulator, 0, span=self.module.span(node))
                initial: ast.expr = ast.Name(zero, ast.Load())
                term = self.fold_cast(term, accumulator)
            else:
                initial = ast.Constant(0)
            prefix = [ast.Assign([target], initial)]
            body = [ast.AugAssign(target, ast.Add(), term)]
        elif name in ("any", "all"):
            ends_early = (
                len(generator.generators) == 1
                and isinstance(outer.iter, ast.Call)
                and dotted(outer.iter.func) in ("range", "reversed", "zip")
            )
            prefix = [ast.Assign([target], ast.Constant(name == "all"))]
            update: list[ast.stmt] = [ast.Assign([target], ast.Constant(name == "any"))]
            if ends_early:
                update.append(ast.Break())
            body = [ast.If(generator.elt, update if name == "any" else [], update if name == "all" else [])]
        else:
            first, term = self.fresh("_first"), self.fresh("_term")
            self.assigned[first] = self.assigned[term] = 2
            prefix = [
                ast.Assign([ast.Name(first, ast.Store())], ast.Constant(True)),
                # defined before the loop on every path, so the else branch's read of the result is well formed
                ast.Assign([target], ast.Constant(0)),
            ]
            body = [
                ast.Assign([ast.Name(term, ast.Store())], generator.elt),
                ast.If(
                    ast.Name(first, ast.Load()),
                    [
                        ast.Assign([target], ast.Name(term, ast.Load())),
                        ast.Assign([ast.Name(first, ast.Store())], ast.Constant(False)),
                    ],
                    [
                        ast.Assign(
                            [target],
                            ast.Call(ast.Name(name, ast.Load()), [load, ast.Name(term, ast.Load())], []),
                        )
                    ],
                ),
            ]
            error = ast.Call(
                ast.Name("ValueError", ast.Load()), [ast.Constant(f"{name}() iterable argument is empty")], []
            )
            suffix = [ast.If(ast.Name(first, ast.Load()), [ast.Raise(error, None)], [])]
        self.synthetic([*prefix, *self.generator_loops(generator, body), *suffix], node)
        return self.require_expr(self.env[result], node)

    def fold_cast(self, node: ast.expr, dtype: Dtype) -> ast.Call:
        """Delay widening until the synthetic fold visits a term, before sequence snapshots or scalar multiplication."""
        name = self.fresh("_fold_widen")
        self.fold_types[name] = dtype
        return ast.copy_location(ast.Call(ast.Name(name, ast.Load()), [node], []), node)

    def fold_term(self, node: ast.expr, dtype: Dtype) -> Expr:
        """Evaluate a term as written in its own type, then widen the result once: a product keeps its own rounding."""
        term = self.expr(node)
        source = element_dtype(term.type)
        if source.is_py:
            return self.coerce(term, dtype, node)
        if not widens_to(to_sketch(source), to_sketch(dtype)):
            raise self.error(
                node,
                f"term `{ast.unparse(node)}` has dtype {source}, which does not convert losslessly to "
                f"accumulator {dtype}; convert explicitly",
            )
        return self.convert(dtype, term, node)

    def call_items(self, node: ast.Call) -> None:
        raise self.error(node, "`items(...)` is the iterable of a for loop: `for i in items(n)`")

    def call_pipelined(self, node: ast.Call) -> None:
        raise self.error(
            node,
            "`pipelined(...)` is the iterable of a for loop: `for ks in pipelined(extent, tile)`",
        )

    def call_copy(self, node: ast.Call) -> None:
        raise self.error(node, "`copy` belongs to async kernels, which are not lowered in this slice")

    def call_breakpoint(self, node: ast.Call) -> None:
        if os.environ.get("PYTHONBREAKPOINT") == "0":  # Python's own no-op hook: the kernel's breakpoint is no-op too
            return
        self.out.append(Breakpoint(span=self.module.span(node)))

    def call_print(self, node: ast.Call) -> None:
        if node.keywords:
            raise self.error(node, "`print` in a kernel takes values only: no `sep`, `end` or `file`")
        parts = [
            a.value if isinstance(a, ast.Constant) and isinstance(a.value, str) else self.expr(a) for a in node.args
        ]
        if any(isinstance(p, Expr) and isinstance(p.type, TileType | SliceType) for p in parts):
            raise self.error(node, "`print` takes scalars; index a tile or reduce it first")
        self.out.append(Print(tuple(parts), span=self.module.span(node)))

    def bits(self, name: str, result: Dtype | None, x: Expr, node: ast.Call) -> Intrinsic:
        """A bit-twiddling intrinsic over one unsigned or signed integer operand."""
        if not (element_dtype(x.type).is_int and isinstance(x.type, Dtype)):
            raise self.error(node, f"`{name}` takes a fixed-width integer, got {x.type}")
        self.available(catalog.BY_NAME[name], node)
        return Intrinsic(result or x.type, name, (x,), span=self.module.span(node))

    def method_bit_count(self, base: Expr, node: ast.Call) -> Expr:
        return self.bit_method("bit_count", base, node)

    def method_bit_length(self, base: Expr, node: ast.Call) -> Expr:
        return self.bit_method("bit_length", base, node)

    def bit_method(self, name: str, base: Expr, node: ast.Call) -> Expr:
        self.arguments(node, ())
        if isinstance(base, Const) and base.dtype == PY_INT and isinstance(base.value, int):
            value = base.value.bit_count() if name == "bit_count" else base.value.bit_length()
            return Const(PY_INT, value, span=self.module.span(node))
        dtype = base.type
        if not isinstance(dtype, Dtype) or dtype.kind is not Kind.UINT:
            raise self.error(
                node,
                f"`{name}` needs an unsigned integer scalar: Python counts the magnitude where the kernel "
                "counts the bit pattern; use popc or clz for fixed-width signed bits",
            )
        if isinstance(base, Const) and isinstance(base.value, int):
            value = base.value.bit_count() if name == "bit_count" else base.value.bit_length()
            return Const(U32, value, span=self.module.span(node))
        if name == "bit_count":
            return self.bits("popcount", U32, base, node)
        wide = self.convert(U32 if dtype.bits <= 32 else U64, base, node)
        zeros = self.bits("leading_zeros", U32, wide, node)
        return self.binary(Op.SUB, Const(U32, 32 if dtype.bits <= 32 else 64, span=base.span), zeros, node)

    def cell(self, cell: ast.expr, node: ast.AST) -> Expr:
        """One index of an element access: an integer expression, where a Python int literal adopts the index type."""
        value = self.expr(cell)
        return self.coerce(value, PY_INT, node) if element_dtype(value.type).is_py else value

    def atomic(self, name: str, node: ast.Call) -> Atomic:
        """`atomic.add(tensor, index, value)` and the other ten: the old value of the element."""
        op = AtomicOp(name.removesuffix("_"))
        names = ("tensor", "index", "expected", "value") if op is AtomicOp.CAS else ("tensor", "index", "value")
        args = self.arguments(node, names)
        ref = self.tensor(args["tensor"])
        cells = args["index"].elts if isinstance(args["index"], ast.Tuple) else [args["index"]]
        if len(cells) != ref.type.rank:
            raise self.error(
                node,
                f"`{ast.unparse(args['tensor'])}` has {ref.type.rank} axes, the index has {len(cells)}",
            )
        dtype, span = ref.type.dtype, self.module.span(node)
        self.refuse_sub_byte(node, f"`atomic.{name}`", dtype)
        scope = default_scope(ref.space)
        chosen = plan(op, str(dtype), self.target)
        if chosen.strategy is Strategy.REFUSED:
            raise TargetError(
                f"atomic.{op}",
                self.target.arch,
                chosen.reason,
                "use a supported atomic operand type or another target",
                span=span,
            )
        self.refuse_unordered_float(f"atomic.{op}", op, dtype, node)
        index = tuple(self.checked_indices(ref, [self.cell(c, node) for c in cells], node))
        value = self.exact(self.expr(args["value"]), dtype, node, f"the operand of atomic.{name}")
        compare = (
            self.exact(self.expr(args["expected"]), dtype, node, "the expected value") if op is AtomicOp.CAS else None
        )
        self.written.add(ref.path)
        return Atomic(dtype, op, ref, index, value, compare, scope=scope, span=span)

    def check_scope(self, label: str, target: Expr, op: AtomicOp, scope: MemoryScope, node: ast.AST) -> None:
        """Refuse a scope the memory cannot hold, by the contract `check_atomic` states for every typed `Atomic`. The
        scoped `atomic_system.`/`atomic_block.` intrinsics come here, so a system-scope request on block-shared memory
        is refused at capture on every target."""
        assert isinstance(target, Load)
        try:
            check_atomic(op, target.tensor.space, scope)
        except ValueError as error:
            raise self.error(node, f"`{label}`: {error}") from None

    def refuse_unordered_float(self, label: str, op: AtomicOp, dtype: Dtype, node: ast.AST) -> None:
        """Refuse a floating add or sub whose updates arrive in no fixed order when the contract asks for bits. Every
        atomic spelling calls it, the `atomic.` helper and the scoped `atomic_system.`/`atomic_block.` intrinsics."""
        numerics = current_settings().numerics
        contract = NumericContract.of(numerics)
        if not (
            dtype.kind is Kind.FLOAT
            and op in ORDER_SENSITIVE
            and (contract.reproducibility is not Reproducibility.NATIVE or contract.invariance)
        ):
            return
        request = (
            f"numerics.reproducibility={numerics.reproducibility}"
            if contract.reproducibility is not Reproducibility.NATIVE
            else f"numerics.invariance={numerics.invariance}"
        )
        raise TargetError(
            f"{label} on {dtype}",
            self.target.arch,
            f"under {request}, a floating sum depends on the order its updates arrive, so its bits are not fixed",
            "accumulate in an integer type, or write a staged reduction whose partial sums combine in a fixed order",
            span=self.module.span(node),
        )

    def call_slice(self, node: ast.Call) -> Expr:
        return self.slice_expr(node)

    def call_bounded(self, node: ast.Call) -> SliceExpr:
        """`bounded(start, stop, capacity)`: the tile of `capacity` lanes from `start`, whose lanes at or past `stop`
        are invalid. The capacity is the tile width, so it must be a capture-time constant; `stop` may be runtime."""
        args = self.arguments(node, ("start", "stop", "capacity"))
        capacity = self.expr(args["capacity"])
        if not (isinstance(capacity, Const) and is_integer(capacity)):
            raise self.error(
                args["capacity"],
                f"`{ast.unparse(node)}` needs a capacity known at capture, got the runtime value "
                f"`{ast.unparse(args['capacity'])}`: the tile is that many lanes wide, so write a literal, a target "
                "fact or a `Const` field",
            )
        size = int(capacity.value)
        if size <= 0:
            raise self.error(args["capacity"], f"a bounded slice needs a positive capacity, got {size}")
        start, stop = self.expr(args["start"]), self.expr(args["stop"])
        for name, bound in (("start", start), ("stop", stop)):
            if not is_integer(bound):
                raise self.error(bound.span, f"the {name} of `bounded` must be an integer, got {bound.type}")
        return SliceExpr(SliceType(size), start, stop=stop, span=self.module.span(node))

    def call_pow(self, node: ast.Call) -> Expr:
        if len(node.args) != 2 or node.keywords:
            raise self.error(
                node,
                "pow lowers only the two-operand form; the third modular argument is unsupported",
            )
        return self.power(self.expr(node.args[0]), self.expr(node.args[1]), node)

    def call_divmod(self, node: ast.Call) -> Packed:
        args = self.arguments(node, ("a", "b"))
        lhs, rhs = self.expr(args["a"]), self.expr(args["b"])
        return Packed((self.operate(ast.FloorDiv, lhs, rhs, node), self.operate(ast.Mod, lhs, rhs, node)))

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

    def scalar_only(self, feature: str, operands: Sequence[Expr], node: ast.AST) -> None:
        """Packed words and the general functions compute one value per thread, so a tile operand is refused."""
        if any(isinstance(operand.type, TileType) for operand in operands):
            raise TargetError(
                f"{feature} on a tile",
                self.target.arch,
                "packed vector operations are scalar-per-thread for now",
                "index the tile element and call per element",
                span=self.module.span(node),
            )

    def packed_binary(self, op: Op, lhs: Expr, rhs: Expr, node: ast.AST) -> Expr:
        """Lane-wise `+`, `-` and the comparisons of two packed words of one type; a comparison is a lane mask."""
        dtype = lhs.dtype
        if (row := packed_row(op, dtype)) is None:
            raise self.error(
                node,
                f"`{op}` is not defined for {dtype}: integer packed words add, subtract and compare lane by lane; "
                "use unpack(x) for other integer arithmetic, and float lanes only load, store and copy",
            )
        if rhs.dtype != dtype:
            raise self.error(
                node, f"dtype mismatch in `{op}`: {dtype} and {rhs.dtype}; packed words combine with their own type"
            )
        self.scalar_only(f"`{op}` on {dtype}", (lhs, rhs), node)
        self.available(catalog.BY_NAME[row], node)
        return Intrinsic(dtype, row, (lhs, rhs), span=self.module.span(node))

    def raw_intrinsic(self, name: str, node: ast.Call) -> Intrinsic | Packed:
        """A `krn.lang.nv` SIMD call is exactly the NVIDIA instruction: any other target refuses it by name, and no
        other instructions are built in its place."""
        entry = catalog.FUNCTIONS[f"simd.{name}"]
        if not entry.lowers(self.target):
            raise TargetError(
                f"krn.lang.nv.{name}",
                self.target.arch,
                f"`{name}` is one NVIDIA SIMD instruction and {self.target.arch} has no such instruction",
                f"use krn.math on the packed word: it computes these lanes on {self.target.arch} where a row exists",
                span=self.module.span(node),
            )
        return self.family(entry, node)

    def unpacked(self, word: Expr, node: ast.AST) -> Packed:
        """The lanes of a packed word, low lane first, each as its lane type."""
        if word.dtype.kind is not Kind.PACKED:
            raise self.error(node, f"unpack needs a packed word such as u8x4, got {word.dtype}")
        lane = word.dtype.lane
        assert lane is not None
        if not lane.is_int:
            raise self.error(
                node,
                f"unpack of {word.dtype} is not defined: each lane would convert by value from its bits, which is not "
                "the float it holds; float words are only loaded, stored and copied",
            )
        span = self.module.span(node)
        bits = self.convert(U32, word, node)
        lanes: list[Expr] = []
        for index in range(word.dtype.lanes):
            part = bits if index == 0 else self.binary(Op.SHR, bits, Const(U32, index * lane.bits, span=span), node)
            masked = self.binary(Op.AND, part, Const(U32, (1 << lane.bits) - 1, span=span), node)
            lanes.append(self.lane_value(masked, lane, node))
        return Packed(tuple(lanes))

    def lane_bits(self, value: Expr, lane: Dtype, node: ast.AST) -> Expr:
        """A lane's bit pattern as a u32. A negative signed lane adds its width first, in i32, so no step overflows."""
        if lane.kind is not Kind.SINT:
            return self.convert(U32, value, node)
        wide = self.convert(I32, value, node)
        negative = self.binary(Op.LT, wide, Const(I32, 0, span=wide.span), node)
        width = self.binary(Op.ADD, wide, Const(I32, 1 << lane.bits, span=wide.span), node)
        return self.convert(U32, Select(I32, negative, width, wide, span=wide.span), node)

    def lane_value(self, bits: Expr, lane: Dtype, node: ast.AST) -> Expr:
        """A lane of type `lane` from its bit pattern. A signed lane reads its top bit as the sign, in i32 as above."""
        if lane.kind is not Kind.SINT:
            return self.convert(lane, bits, node)
        wide = self.convert(I32, bits, node)
        negative = self.binary(Op.GE, wide, Const(I32, 1 << (lane.bits - 1), span=wide.span), node)
        width = self.binary(Op.SUB, wide, Const(I32, 1 << lane.bits, span=wide.span), node)
        return self.convert(lane, Select(I32, negative, width, wide, span=wide.span), node)

    def call_static_assert(self, node: ast.Call) -> None:
        reason, text = ast.literal_eval(node.args[1]), ast.unparse(node.args[0])
        try:
            holds = self.const_value(node.args[0], "a static_assert condition")
        except CaptureError as error:
            raise self.error(
                node, f"{error.message}; static_assert on {self.target.arch} checks `{text}`: {reason}"
            ) from None
        if not holds:
            raise self.error(
                node,
                f"static_assert failed on {self.target.arch}: `{text}` is false: {reason}. Instead: branch with `match "
                "target:` so only the arm for this target is captured, or launch the kernel on a target the assertion "
                "holds for",
            )

    def call_invoke_one(self, node: ast.Call) -> None:
        if len(node.args) < 2 or node.keywords:
            raise self.error(node, "invoke_one(group, fn, *args) needs a group and a device function")
        group, function = self.binding(node.args[0]), self.binding(node.args[1])
        if not isinstance(group, StructVal) or not isinstance(function, FunctionVal):
            raise self.error(node, "invoke_one needs a group and a device function")
        group_name, fn_name = self.fresh("_group"), self.fresh("_function")
        self.env[group_name], self.env[fn_name] = group, function
        self.synthetic(
            [
                ast.If(
                    ast.Compare(
                        ast.Call(
                            ast.Attribute(ast.Name(group_name, ast.Load()), "thread_rank", ast.Load()),
                            [],
                            [],
                        ),
                        [ast.Eq()],
                        [ast.Constant(0)],
                    ),
                    [ast.Expr(ast.Call(ast.Name(fn_name, ast.Load()), node.args[2:], []))],
                    [],
                )
            ],
            node,
        )

    def call_static_warn(self, node: ast.Call) -> None:
        if not self.const_value(node.args[0], "a static_warn condition"):
            log.warning("%s: %s", self.module.span(node), ast.literal_eval(node.args[1]))

    def call_shared_array(self, node: ast.Call) -> TensorVal:
        size = int(self.const_value(node.args[1], "a shared array size"))
        if size <= 0:
            raise self.error(node, f"a shared array size must be positive, got {size}; zero is global memory's extent")
        if self.guards and not is_library(self.module):
            raise self.error(
                node,
                "a shared array belongs to the whole block, so declare it outside every `if` and loop: a name bound "
                "under a branch or a loop would escape the code that declares it",
            )
        dtype = self.dtype_arg(node.args[0])
        self.refuse_sub_byte(node, "a block-shared array", dtype)
        ref = TensorRef(
            (f"shared{len(self.shared)}",),
            TensorType(dtype, 1),
            size,
            span=self.module.span(node),
        )
        self.shared.append(ref)
        return TensorVal(ref)

    def call_type(self, node: ast.Call) -> TypeVal:
        args = self.arguments(node, ("value",))
        return TypeVal(self.expr(args["value"]).dtype)

    def call_int(self, node: ast.Call) -> Expr:
        args = self.arguments(node, ("value",))
        return self.convert(PY_INT, self.expr(args["value"]), node)

    def call_bitcast(self, node: ast.Call) -> Expr:
        """`bitcast(x, dtype)`: the bits of `x` read as `dtype`, which has the same width. No value is converted."""
        args = self.arguments(node, ("value", "dtype"))
        return self.bitcast_to(self.expr(args["value"]), self.dtype_arg(args["dtype"]), node)

    def method_view(self, base: Expr, node: ast.Call) -> Expr:
        """`x.view(dtype)`: the bits of every element of a tensor or tile read as `dtype`, as `bitcast` reads them."""
        args = self.arguments(node, ("dtype",))
        return self.bitcast_to(base, self.dtype_arg(args["dtype"]), node)

    def bitcast_to(self, value: Expr, dtype: Dtype, node: ast.AST) -> Expr:
        """The bits of `value` as `dtype`. Both types are floats of 16, 32 or 64 bits or integers, and of one width; a
        Python number has no width, so it is refused, and the remedy is a conversion that changes the value."""
        source = element_dtype(value.type)
        if source.is_py:
            raise self.error(
                node, "bitcast takes a typed value, got a Python number: write it as f32(x) or u32(x) first"
            )
        unsupported = next((d for d in (source, dtype) if not _bit_castable(d)), None)
        if unsupported is not None:
            raise self.error(
                node,
                f"bitcast works on float16, bfloat16, float32, float64 and integer types, got {unsupported}: convert "
                f"the value with .to(...) to one of them first",
            )
        if source.bits != dtype.bits:
            raise self.error(
                node,
                f"bitcast needs types of one width: {source} is {source.bits} bits and {dtype} is {dtype.bits} bits; "
                f"convert the value with .to({dtype}) to change it, or bitcast to a {source.bits}-bit type",
            )
        if source == dtype:
            return value
        return Bitcast(retype(value.type, dtype), value, span=self.module.span(node))

    def method_is_(self, base: Expr, node: ast.Call) -> Expr:
        """`x.is_(T.nan | T.inf)`: the class test of a scalar, or of each element of a tile, as `math.is_(x, ...)`. Its
        name ends in an underscore and it updates nothing, so it is read here, before the in-place forms are."""
        return self.delegated_call(operation_source.named_function("krn.math.is_"), base, node)

    def method_to(self, base: Expr, node: ast.Call) -> Expr:
        """`x.to(dtype)` converts every element, and `x.to(dtype, T.rd)` names the side a rounding goes to.

        A kernel takes no device or copy argument."""
        if (exact := self.exact_to(base, node)) is not None:
            return exact
        second = node.args[1] if len(node.args) == 2 else None
        local = isinstance(second, ast.Name) and second.id in self.env  # a local name is no mode of `krn.types`
        mode = Rounding.NEAREST if second is None else None if local else self.module.sketch(second)
        if node.keywords or len(node.args) not in (1, 2) or not isinstance(mode, Rounding):
            raise self.error(node, "krn's `.to` takes a dtype; devices are chosen with the launch")
        dtype = self.dtype_arg(node.args[0])
        if second is None and not self.rounds_twice(element_dtype(base.type), dtype):
            return self.user_convert(dtype, base, node)
        return self.rounded_convert(dtype, base, mode, node)

    def exact_to(self, base: Expr, node: ast.Call) -> Expr | None:
        """`x.to(dtype, exact=True)`: an integer converted to a float type that must hold it; None for any other call.

        A value the float does not hold exactly raises OverflowError in the kernel, as the conversion of an integer
        operand of a float function does (`float_operand`)."""
        if [keyword.arg for keyword in node.keywords] != ["exact"] or len(node.args) != 1:
            return None
        asked = self.const_value(node.keywords[0].value, "`exact`")
        dtype, source = self.dtype_arg(node.args[0]), element_dtype(base.type)
        if asked is not True or not (source.is_int and dtype.is_float):
            raise self.error(
                node, f"`exact=True` is for an integer that becomes a float, and this converts {source} to {dtype}"
            )
        return self.float_operand(base, dtype, node)

    @staticmethod
    def rounds_twice(source: Dtype, dtype: Dtype) -> bool:
        """Whether the plain conversion of an integer type to a float type would round twice.

        An integer reaches `bf16` through float32, so one with more bits than a float32 holds rounds there first, and a
        value left on a tie of `bf16` then rounds to even whatever the integer was. `f16` has no such integer: one
        beyond a float32's bits is beyond its range."""
        return dtype == BF16 and source.is_int and source.bits - int(source.kind is Kind.SINT) > F32.man + 1

    def rounded_convert(self, dtype: Dtype, base: Expr, mode: Rounding, node: ast.Call) -> Expr:
        """`x.to(dtype, mode)`: the conversion rounded toward the side `mode` names, where it rounds at all.

        A float becomes whole on that side before it converts to an integer, and toward zero is what that conversion
        does by itself. A value that becomes a float converts through `rounded_to_float`."""
        source = element_dtype(base.type)
        numbers = (source.is_float or source.is_int) and (dtype.is_float or dtype.is_int)
        if dtype == U1 or not numbers:
            raise self.error(
                node,
                f"a rounding mode names the side a number goes to where a conversion rounds it, and {source} to "
                f"{dtype} is no such conversion: write `.to` with the type alone",
            )
        if dtype.is_float:
            return self.rounded_to_float(dtype, base, mode, node)
        if source.is_int or mode is Rounding.ZERO:  # an integer is whole already, and toward zero is the plain side
            return self.user_convert(dtype, base, node)
        return self.user_convert(dtype, self.call_rounded(WHOLE[mode], [base], node), node)

    def rounded_to_float(self, dtype: Dtype, base: Expr, mode: Rounding, node: ast.Call) -> Expr:
        """A float or an integer converted to the float type `dtype` toward the side `mode` names.

        To nearest is what the conversion does by itself. Any other side is a kernel of `math/rounded_conversions.py`,
        which converts to nearest and steps one float where that lies on the wrong side. An integer's kernel takes the
        2 ends of the float type inside the integer's range, which say when the nearest value left it: the float below
        2**bits at the top, and -2**bits itself, or zero, at the bottom, each held to the float type's largest value."""
        source, nearest = element_dtype(base.type), mode is Rounding.NEAREST
        plain = nearest and not self.rounds_twice(source, dtype)
        if plain or (source.is_float and source == dtype):
            return self.user_convert(dtype, base, node)
        if mode is Rounding.AWAY:
            raise self.error(
                node,
                f"ties away from zero (T.ra) is defined for a conversion to an integer only, and {source} to {dtype} "
                "is a float: use T.rn, T.rd, T.ru or T.rz",
            )
        if source.is_float:
            return self.call_rounded(NARROWED[mode], [base, node.args[0]], node)
        # the nearest kernel converts through float32, and holds the value in the range of that type
        ends = self.ends_inside(source, F32 if nearest else dtype)
        return self.call_rounded("counted_nearest" if nearest else COUNTED[mode], [base, node.args[0], *ends], node)

    @staticmethod
    def ends_inside(integer: Dtype, floating: Dtype) -> list[ast.expr]:
        """The lowest and the highest value of a float type inside the range of an integer type, as 2 literals.

        The top of an integer type is one below a power of two, so the highest float inside is the float below that
        power, which is the top itself where the float type holds every integer of that many bits; the bottom is the
        power itself, or zero. Each is held to the float type's largest value."""
        signed = integer.kind is Kind.SINT
        top = integer.bits - int(signed)
        highest = min(2.0**top - 2.0 ** max(top - floating.man - 1, 0), floating.max_finite)
        lowest = max(-(2.0**top), -floating.max_finite) if signed else 0.0
        return [ast.Constant(value=lowest), ast.Constant(value=highest)]

    def call_rounded(self, name: str, args: Sequence[Expr | TypeVal | ast.expr], node: ast.Call) -> Expr:
        """Call the kernel `name` of `math/rounded_conversions.py`, as a composed collective is called.

        A value already captured, or a type the compiler holds, is bound to a fresh name for the call, and an
        argument still in source is read where the conversion was written."""
        bound = {self.fresh("rounded"): arg for arg in args if not isinstance(arg, ast.expr)}
        names = iter(bound)
        written = [arg if isinstance(arg, ast.expr) else ast.Name(id=next(names), ctx=ast.Load()) for arg in args]
        match Module.read(ROUNDED_FILE).lookup(name):
            case (module, ast.FunctionDef() as function):
                call = ast.Call(func=ast.Name(id=name, ctx=ast.Load()), args=written, keywords=[])
                site = ast.fix_missing_locations(ast.copy_location(call, node))
                self.env.update(bound)
                try:
                    return self.require_expr(self.inline(module, function, site, None), node)
                finally:
                    for key in bound:
                        self.env.pop(key, None)
        raise self.error(node, f"`{name}` has no kernel in `rounded_conversions` to inline")

    def method_dtype(self, base: Expr, node: ast.Call) -> Expr:
        """`x.dtype(value)` is `value` in the element type of `x`.

        A generic function writes a number of its operand's type this way, where no operand stands beside the literal
        to give it one. On a complex `z`, `z.dtype(real, imag)` is the complex value of those two parts."""
        if element_dtype(base.type).is_complex:
            return self.complex_from_parts(element_dtype(base.type), node)
        if element_dtype(base.type).is_rational:
            return self.rational_from_parts(element_dtype(base.type), node)
        args = self.arguments(node, ("value",))
        return self.user_convert(element_dtype(base.type), self.expr(args["value"]), node)

    def method_conj(self, base: Expr, node: ast.Call) -> Expr:
        """`z.conj()` negates the imaginary part of a complex value; a real value has no conjugate here."""
        self.arguments(node, ())
        if base.dtype.kind is not Kind.COMPLEX:
            raise self.error(node, f"`conj` is defined for complex values, got {base.dtype}")
        return self.complex_math(Fn.CONJ, base, node)

    def method_dot(self, base: Expr, node: ast.Call) -> Expr:
        """`a.dot(b, D=D, Acc=A)` is `a @ b` with both precisions named: the product is summed in `Acc` and converted
        once to `D`. An omitted keyword has no inference yet, so it is refused rather than chosen."""
        if len(node.args) > 1:
            raise self.error(node, "`dot` takes its other operand, then `D=` and `Acc=` by keyword")
        args = self.arguments(node, ("other", "D", "Acc"))
        result, accumulator = self.dtype_arg(args["D"]), self.dtype_arg(args["Acc"])
        for role, dtype in (("D", result), ("Acc", accumulator)):
            if not dtype.is_float:
                raise self.error(node, f"`dot` needs a float {role}, got {dtype}")
        if accumulator == F64 and not self.target.has(Feature.FLOAT64):
            raise float64_refusal(self.target, self.module.span(node))
        request = ArithmeticSpec(family=Family.DOT, accumulate=Format(str(accumulator)), output=Format(str(result)))
        route = ArithmeticSpec(family=Family.DOT, accumulate=Format.F32, output=Format(str(result)))
        if violated := request.violated_by(route):
            raise self.error(
                node,
                f"`dot(Acc={accumulator})` is not realized: the matrix route sums in f32 and does not confirm "
                f"{', '.join(violated)}; use Acc=T.f32 and convert the result with D=",
            )
        product = self.fresh_product(base, self.expr(args["other"]), node, "dot")
        return self.convert(result, product, node)

    def method_mma(self, base: Expr, node: ast.Call) -> Var:
        """`a.mma(b, acc)` is `acc + a @ b` in a fresh float32 tile, the same Accumulate as `+=`. `promote_every` is
        refused: the Hopper FP8 partial promotion is not lowered yet."""
        args = self.arguments(node, ("other", "acc"), ("promote_every",))
        if "promote_every" in args:
            raise self.error(
                args["promote_every"],
                "`promote_every` is not lowered yet: the Hopper FP8 partial promotion needs the opaque-instruction "
                "contract (#num-opaque); call `mma` without it",
            )
        return self.fresh_product(base, self.expr(args["other"]), node, "mma", start=self.expr(args["acc"]))

    def method_map(self, base: Expr, node: ast.Call) -> Binding | None:
        """`x.map(f)` applies the device function `f` to the whole tile, as `f(x)` does; its steps point at `map`."""
        fn = self.arguments(node, ("fn",))["fn"]
        callee = self.binding(fn)
        if not isinstance(callee, FunctionVal):
            got = callee.type if isinstance(callee, Expr) else WHAT.get(type(callee), "nothing")
            raise self.error(fn, f"map takes a device function, got {got}")
        return self.apply(callee, base, fn, node)

    def apply(self, callee: FunctionVal, base: Expr, fn: ast.expr, node: ast.Call) -> Binding | None:
        """Expand a device function, a named `def` or a `lambda`, on the receiver as `f(base)` does. Its steps point at
        the method name, and `fn` is the argument that names the function. The template runs the function once per
        element, so a callback that joins a barrier or a collective, or allocates shared memory, is refused."""
        assert isinstance(node.func, ast.Attribute)
        method, params = node.func.attr, parameters(callee.definition)
        required = [
            param for param, default in zip(params, default_values(callee.definition), strict=True) if default is None
        ]
        if not params or len(required) > 1:
            raise self.error(fn, f"{method} passes one argument, but `{callee.definition.name}` takes {len(params)}")
        try:
            sources = assign(callee.definition, callee=method, positional=1, keywords=[])
        except BindingError as error:
            raise self.error(fn, str(error)) from error
        effects = callee.signature(self.types).effects
        name = callee.definition.name
        if effects.synchronizes:
            raise self.error(
                fn,
                f"{method} applies `{name}` to every element, so it cannot join a barrier or a collective: `{name}` "
                "synchronizes; move the barrier out of the callback",
            )
        if effects.allocates:
            raise self.error(
                fn,
                f"{method} applies `{name}` to every element, so it cannot allocate shared memory: `{name}` calls "
                "`shared_array`; allocate it in the kernel and write into it",
            )
        site = Span.of_method(self.module.file, node)
        return self.expand(
            callee.module,
            callee.definition,
            [base if source == 0 else None for source in sources],
            [self.module.span(node.func.value) if source == 0 else site for source in sources],
            site,
            enclosing=callee.enclosing,
        )

    def method_tile(self, base: Expr, node: ast.Call) -> SliceExpr:
        """`id.tile(n)` is the slice [id * n, id * n + n)."""
        return self.tile_slice(base, int(self.const_value(node.args[0], "a tile size")), node)

    def tile_slice(self, index: Expr, size: int, node: ast.AST) -> SliceExpr:
        if size <= 0:
            raise self.error(node, f"a tile size must be positive, got {size}")
        span = self.module.span(node)
        start = self.binary(Op.MUL, Cast(PY_INT, index, span=span), Const(PY_INT, size, span=span), node)
        return SliceExpr(SliceType(size), start, span=span)

    def composed_collective(self, path: str, node: ast.Call) -> Binding | None:
        """Inline the `cg` kernel of a composed collective; the shuffles it spells decide which targets have it."""
        if not self.target.has(Feature.WARP_SHUFFLE):
            supported = ", ".join(t.arch for t in all_targets() if t.has(Feature.WARP_SHUFFLE))
            raise TargetError(
                path,
                self.target.arch,
                f"`{path}` is a shuffle tree and needs WARP_SHUFFLE, which target {self.target.arch} lacks",
                f"targets that have it: {supported}; on this target, reduce the values in one thread with a loop",
                span=self.module.span(node),
            )
        if path == "block.sum":
            self.refuse_portable_float(node, "block sum", "cg.plus")
        name = COMPOSED_COLLECTIVES[path]
        if path in HOST_COMPOSED and self.host_canonical():
            name = HOST_COMPOSED[path]
            self.whole_warps = WholeWarps(self.target.arch, REDUCTION_WARP)  # the staged tree reads whole groups of 32
        found = Module.read(COLLECTIVE_FILE).lookup(name)
        if found is None:
            raise self.error(node, f"`{path}` has no kernel in `cg` to inline")
        if not self.frames and self.guards and not is_library(self.module):
            self.joins.append(
                Join(
                    site=self.module.span(node),
                    name=path,
                    group=group_of(path),
                    guards=tuple(self.guards),
                )
            )
        return self.call_function(found, node)

    def block_tile(self, node: ast.Call) -> SliceExpr | Packed:
        """`block.tile(bn)` is the tile along x, `block.tile(bm, bn)` the rows along y and the columns along x."""
        sizes = [int(self.const_value(a, "a tile size")) for a in node.args]
        if node.keywords or not 1 <= len(sizes) <= 2:
            raise self.error(
                node,
                "`block.tile` takes one size (along x) or two (rows along y, columns along x)",
            )
        axes = "yx"[-len(sizes) :]
        tiles = tuple(
            self.tile_slice(self.intrinsic(f"block.index.{axis}", [], node), size, node)
            for axis, size in zip(axes, sizes, strict=True)
        )
        return tiles[0] if len(tiles) == 1 else Packed(tiles)

    def fluent(self, name: str, base: Expr, node: ast.Call) -> Expr:
        """A fluent step, `x.exp()`, or its in-place twin `x.exp_()`, which updates its receiver: a tile variable, or a
        slice of a tensor, which is stored back. The plain form returns a new value and writes nothing."""
        pure = name.removesuffix("_")
        if pure != name and (pure in NORMALIZING or self.is_reduction(base, pure)):
            raise self.error(Span.of_method(self.module.file, node), f"`{pure}` has no in-place form")
        if pure == name:
            return self.step(pure, base, node)
        target = node.func.value if isinstance(node.func, ast.Attribute) else node.func
        if isinstance(base, TileLoad) and names_a_slice(target):
            return self.store_back(name, base, target, node)
        if not (names_a_variable(target) and isinstance(base, Var) and isinstance(base.type, TileType)):
            raise self.error(
                Span.of_method(self.module.file, node),
                f"`{name}` updates a tile variable or a tensor slice in place, but `{ast.unparse(target)}` is neither; "
                f"use `{pure}`",
            )
        value = self.step(pure, base, node)
        self.check_in_place(name, base, value, target, node)
        self.out.append(TileAssign(base, value, span=self.module.span(node)))
        return base

    def step(self, name: str, base: Expr, node: ast.Call) -> Expr:
        """The value of one fluent step on `base`: the method of its own (`map`, `where`, `to`), the operation that a
        method of the receiver's class delegates to, else the name-path operation."""
        if method := getattr(self, f"method_{name}", None):
            return self.require_expr(method(base, node), node)
        if (function := self.delegated(base, name)) is not None:
            return self.delegated_call(function, base, node)
        return self.operation(name, base, node)

    def is_step(self, base: Expr, name: str) -> bool:
        """Whether `base.name(...)` is a fluent step: a name of the name path, or a method of the receiver's class that
        delegates to an operation. The receiver's captured type picks the class, so the name alone never decides."""
        return name in STEPS or self.delegated(base, name) is not None

    @staticmethod
    def whole_tensor_step(name: str) -> bool:
        """Whether `x.name()` on a whole tensor is an elementwise step: a name of the name path, or a method of `Tensor`
        that delegates to an operation."""
        return name in ELEMENTWISE_METHODS or delegation.delegate_target(Tensor, name) is not None

    def delegated(self, base: Expr, name: str) -> FunctionType | None:
        """The operation a method of `Tile` lowers as, on a tile receiver. A scalar has none of these methods: its
        operation is the function form, `math.exp(x)`, so a scalar resolves to None."""
        if not isinstance(base.type, TileType):
            return None
        target = delegation.delegate_target(Tile, name)
        return None if target is None else operation_source.named_function(target)

    def scalar_method_refusal(self, name: str, base: Expr, node: ast.Call) -> CaptureError:
        """The refusal of a method called on a scalar: a `krn.math` operation of that name is named in its function
        form, and any other name is not a method of the scalar's type."""
        try:
            function = operation_source.named_function(f"krn.math.{name}")
        except AttributeError:
            function = None
        if isinstance(function, FunctionType) and operation.registered(function):
            return self.error(
                node, f"`{name}` is not a method of {base.type}: call the function form, `math.{name}(x)`"
            )
        return self.error(node, f"`{name}` is not a method of {base.type}")

    def delegated_call(self, function: FunctionType, base: Expr, node: ast.Call) -> Expr:
        """`base.name(*args, **keywords)` as the operation the method delegates to: the receiver is the operation's
        first operand, and the call binds the rest by the operation's own parameters, so `axis=` and `Acc=` reach it as
        they reach a call of the operation."""
        call = ast.copy_location(ast.Call(node.func, [self.held_operand(base, node), *node.args], node.keywords), node)
        return self.operation_call(function, call)

    def operation_call(self, function: FunctionType, call: ast.Call) -> Expr:
        """The value of a call of a registered operation, bound by the operation's own parameters."""
        if not operation.registered(function):
            raise self.error(call, f"`{function.__qualname__}` is delegated to, but it is not an operation")
        return self.require_expr(self.call_operation(function, call), call)

    def held_operand(self, value: Expr, node: ast.AST) -> ast.Name:
        """A value read back through a fresh name of the environment, so an argument node can name it. No statement is
        emitted, so the IR is the one the value alone makes."""
        name = self.fresh("_operand")
        self.env[name] = value
        return ast.copy_location(ast.Name(name, ast.Load()), node)

    def is_reduction(self, base: Expr, name: str) -> bool:
        """Whether `base.name` is a reduction: the operation the method of the receiver's class delegates to is one of
        the reductions of `krn.frontend.reductions`."""
        function = self.delegated(base, name)
        return function is not None and reductions.is_reduction(function)

    def store_back(self, name: str, base: TileLoad, target: ast.expr, node: ast.Call) -> Expr:
        """`x[r, c].exp_()` stores the new tile into `x` and returns the tile read back from it, so a step on the result
        sees what `x[r, c]` holds after the store. A step on the result of another in-place step rewrites that store
        instead of adding one, so `x[r, c].exp_().clip_(0.0, 1.0)` loads and stores each element once. An argument that
        reads `x` keeps both stores, in order."""
        pure, tensor = name.removesuffix("_"), base.tensor
        prior = self.out[-1] if self.out and isinstance(target, ast.Call) else None
        value = self.step(pure, base, node)
        self.check_in_place(name, base, value, target, node)
        self.written.add(tensor.path)
        self.tiled = True
        span = self.module.span(node)
        if (
            isinstance(prior, TileStore)
            and self.out[-1] is prior
            and prior.slices == base.slices
            and not reads_tensor(value, tensor.path, base)
        ):
            self.out[-1] = TileStore(tensor, base.slices, replace_operand(value, base, prior.value), span=span)
        else:
            self.out.append(TileStore(tensor, base.slices, value, span=span))
        return base

    def check_in_place(self, name: str, base: Expr, value: Expr, target: ast.expr, node: ast.Call) -> None:
        """An in-place step keeps the dtype and the shape of its receiver `target`, so a result of another kind is
        refused at the step's method name, with the reason and the plain form that does it."""
        if value.type == base.type:
            return
        kept = "dtype" if value.dtype != base.dtype else "shape"
        raise self.error(
            Span.of_method(self.module.file, node),
            f"`{name}` would make tile `{ast.unparse(target)}` {value.dtype} {value.shape}, it is "
            f"{base.dtype} {base.shape}: an in-place step keeps the {kept}; use `{name.removesuffix('_')}`",
        )

    def operation(self, name: str, base: Expr, node: ast.Call) -> Expr:
        if name in ARITHMETIC:
            return self.binary(ARITHMETIC[name], base, self.expr(self.arguments(node, ("other",))["other"]), node)
        return self.normalizing(name, base, node)

    def whole_reduction(self, name: str, tensor: TensorVal, node: ast.Call) -> Expr:
        """`x.sum()`, `prod()`, `mean()`, `max()` or `min()` over every element of a whole global tensor, in a kernel.

        Each thread folds the elements at its thread rank, one grid-stride round at a time, into a register of the
        accumulator type (`reductions.accumulation`, so a 16-bit float folds in f32 as `Tile.sum` does), then the block
        combines the threads. The rounds cover the tensor only within one block, since each block would fold the same
        elements into the result, so the kernel records a single-block requirement that its launch checks. A float sum,
        product or mean sums in the thread order of the launch, which is not the canonical order, so portable
        reproducibility refuses it.
        """
        span, ref = self.module.span(node), tensor.ref
        receiver = ast.unparse(node.func).rpartition(".")[0]
        if node.args or node.keywords:
            raise self.error(node, f"`{name}()` on a whole tensor takes no arguments: it reduces all of `{receiver}`")
        if ref.space is not Space.GLOBAL:
            raise self.error(node, f"`{name}()` on a block-shared array is not built: reduce a global tensor instead")
        dtype = ref.type.dtype
        self.refuse_sub_byte(node, f"`{name}()` on a whole tensor", dtype)
        if not dtype.arithmetic:
            raise self.error(node, f"`{name}()` on a whole tensor needs a number type, got {dtype}")
        if name == "mean" and not (dtype.is_float or dtype.is_complex):
            raise self.error(node, f"`mean()` on a whole tensor takes floats, got {dtype}: convert with `.to()` first")
        acc = dtype if name in ("max", "min") else reductions.accumulation(dtype, None, None, name, span)[0]
        order = NumericContract.of(current_settings().numerics).reduction_order
        canonical = name in ("sum", "prod", "mean") and acc.is_float and order is ReductionOrder.CANONICAL
        operator = "cg.times" if name == "prod" else "cg.plus"
        if canonical and (reason := canonical_refusal(self.target, acc, operator)) is not None:
            message = (
                f"`{name}()` of {dtype} is refused under reproducibility=portable on {self.target.arch}: {reason}. "
                "Instead: request reproducibility=native or repeatable, or reduce the tensor on the host"
            )
            raise self.error(node, message)
        counts = [self.coerce(Dim(PY_INT, ref, axis, span=span), I64, node) for axis in range(ref.type.rank)]
        size = _product(counts, span)
        if canonical:
            return self.canonical_reduction(name, ref, dtype, acc, counts, size, node)
        threads = self.declare(self.fresh("threads"), I64, node)
        rank = self.declare(self.fresh("rank"), I64, node)
        rounds = self.declare(self.fresh("rounds"), I64, node)
        num_threads = self.convert(I64, self.intrinsic("grid.num_threads", [], node), node)
        thread_rank = self.convert(I64, self.intrinsic("grid.thread_rank", [], node), node)
        self.out.append(Assign(threads, num_threads, span=span))
        self.out.append(Assign(rank, thread_rank, span=span))
        total_plus = Binary(I64, Op.ADD, size, threads, span=span)
        remaining = Binary(I64, Op.SUB, total_plus, Const(I64, 1, span=span), span=span)
        self.out.append(Assign(rounds, Binary(I64, Op.DIV, remaining, threads, span=span), span=span))
        total_key = self.fresh("total")
        total = self.declare(total_key, acc, node)
        self.out.append(Assign(total, Const(acc, _identity(name, acc), span=span), span=span))
        round_key, index_key = self.fresh("round"), self.fresh("index")
        step, index = self.declare(round_key, I64, node), self.declare(index_key, I64, node)
        loaded = self.coerce(Load(dtype, ref, tuple(_parts(index, counts, span)), span=span), acc, node)
        folded = Assign(total, self.combine_element(name, total, loaded, span), span=span)
        index_of_round = Binary(I64, Op.ADD, Binary(I64, Op.MUL, step, threads, span=span), rank, span=span)
        guarded = If(Binary(U1, Op.LT, index, size, span=span), (folded,), (), span=span)
        round_body = (Assign(index, index_of_round, span=span), guarded)
        self.out.append(For(step, Const(I64, 0, span=span), rounds, 1, round_body, span=span))
        collective = {"sum": "sum", "mean": "sum", "prod": "_prod", "max": "_max", "min": "_min"}[name]
        target = ast.Attribute(ast.Name("block", ast.Load()), collective, ast.Load())
        call = ast.Call(target, [ast.Name(total_key, ast.Load())], [])
        value = self.expr(ast.fix_missing_locations(ast.copy_location(call, node)))
        if name == "mean":
            value = Binary(acc, Op.DIV, value, self.convert(acc, size, node), span=span)
        if self.single_block is None:
            self.single_block = SingleBlock(name, size, span)
        return self.convert(dtype, value, node)

    def canonical_reduction(
        self, name: str, ref: TensorRef, dtype: Dtype, acc: Dtype, counts: list[Expr], size: Expr, node: ast.Call
    ) -> Expr:
        """The canonical sum, product or mean: a fixed 32-lane tree over the logical positions of the tensor, the same
        on every target and at every launch width. Logical lane `l` owns the elements at positions l, l + 32, ... and
        folds them in that order; its first element starts the fold, so an empty lane adds nothing and never adds +0.0.
        The lanes then halve, lane `l` combining lane `l + k` for k = 16, 8, 4, 2, 1, which the butterfly of shuffles
        prints as the same pairs. Every thread computes its warp's copy of the tree from the same elements, and each
        thread takes lane 0's result, so every thread holds the same bits whatever the thread count of the launch.
        """
        if self.target.loop_blocks:  # the host's lanes are the threads of a block, staged through shared memory
            return self.staged_canonical(name, ref, dtype, acc, counts, size, node)
        span = self.module.span(node)
        lanes = Const(I64, REDUCTION_WARP, span=span)
        lane = self.declare(self.fresh("lane"), I64, node)
        rank = self.convert(I64, self.intrinsic("grid.thread_rank", [], node), node)
        self.out.append(Assign(lane, Binary(I64, Op.MOD, rank, lanes, span=span), span=span))
        rounds = self.declare(self.fresh("rounds"), I64, node)
        ceiling = Binary(I64, Op.ADD, size, Const(I64, REDUCTION_WARP - 1, span=span), span=span)
        self.out.append(Assign(rounds, Binary(I64, Op.DIV, ceiling, lanes, span=span), span=span))
        held_key, total_key = self.fresh("held"), self.fresh("lane_total")
        held, total = self.declare(held_key, I32, node), self.declare(total_key, acc, node)
        self.out.append(Assign(held, Const(I32, 0, span=span), span=span))
        self.out.append(Assign(total, Const(acc, _identity(name, acc), span=span), span=span))  # read only when held
        round_key, index_key = self.fresh("round"), self.fresh("index")
        round_var, index = self.declare(round_key, I64, node), self.declare(index_key, I64, node)
        loaded = self.coerce(Load(dtype, ref, tuple(_parts(index, counts, span)), span=span), acc, node)
        index_of_round = Binary(I64, Op.ADD, Binary(I64, Op.MUL, round_var, lanes, span=span), lane, span=span)
        none = Const(I32, 0, span=span)
        first = (Assign(total, loaded, span=span), Assign(held, Const(I32, 1, span=span), span=span))
        later = Assign(total, self.combine_element(name, total, loaded, span), span=span)
        absorb = If(Binary(U1, Op.NE, held, none, span=span), (later,), first, span=span)
        inside = If(Binary(U1, Op.LT, index, size, span=span), (absorb,), (), span=span)
        round_body = (Assign(index, index_of_round, span=span), inside)
        self.out.append(For(round_var, Const(I64, 0, span=span), rounds, 1, round_body, span=span))
        for distance in (16, 8, 4, 2, 1):
            partner = self.declare(self.fresh("partner"), acc, node)
            partner_held = self.declare(self.fresh("partner_held"), I32, node)
            self.out.append(Assign(partner, self._shuffle("shfl_xor", total_key, str(distance), node), span=span))
            self.out.append(Assign(partner_held, self._shuffle("shfl_xor", held_key, str(distance), node), span=span))
            # the partner's lane joins this one when both hold a value, and replaces an empty one when it alone holds
            # one
            joined = Assign(total, self.combine_element(name, total, partner, span), span=span)
            takes = Assign(total, partner, span=span)
            partner_holds = Binary(U1, Op.NE, partner_held, none, span=span)
            held_partner = If(partner_holds, (takes,), (), span=span)
            both = If(partner_holds, (joined,), (), span=span)
            self.out.append(If(Binary(U1, Op.NE, held, none, span=span), (both,), (held_partner,), span=span))
            self.out.append(Assign(held, Binary(I32, Op.OR, held, partner_held, span=span), span=span))
        lane_zero = self.declare(self.fresh("lane_zero"), acc, node)
        lane_zero_held = self.declare(self.fresh("lane_zero_held"), I32, node)
        self.out.append(Assign(lane_zero, self._shuffle("shfl", total_key, "0", node), span=span))
        self.out.append(Assign(lane_zero_held, self._shuffle("shfl", held_key, "0", node), span=span))
        result = self.declare(self.fresh("canonical"), acc, node)
        self.out.append(Assign(result, Const(acc, _identity(name, acc), span=span), span=span))
        taken = Assign(result, lane_zero, span=span)
        self.out.append(If(Binary(U1, Op.NE, lane_zero_held, none, span=span), (taken,), (), span=span))
        value = result
        if name == "mean":
            value = Binary(acc, Op.DIV, result, self.convert(acc, size, node), span=span)
        if self.single_block is None:
            self.single_block = SingleBlock(name, size, span, canonical=True)
        return self.convert(dtype, value, node)

    def staged_canonical(
        self, name: str, ref: TensorRef, dtype: Dtype, acc: Dtype, counts: list[Expr], size: Expr, node: ast.Call
    ) -> Expr:
        """The canonical tree on a host, whose 32 lanes are the 32 consecutive threads of the block. Each thread folds
        its lane's elements as the shuffle tree does and stages its total and whether it holds one. Then five butterfly
        turns
        run on every thread, each behind a barrier: a lane takes its partner `lane ^ k` for k = 16, 8, 4, 2, 1 in that
        order, which is the shuffle tree, so every lane ends with the same bits. Two staged buffers alternate, so a turn
        reads the buffer the last turn wrote and writes its own slot in the other one. The stage is a fresh set of
        block-shared arrays for each reduction, so two reductions of one body never share a slot."""
        if self.guards and not is_library(self.module):
            raise self.error(
                node,
                f"`{name}()` on a whole tensor is a block barrier on this host, which every thread of the block must "
                "reach: reduce outside the `if`, or select the value after the reduction",
            )
        span = self.module.span(node)
        lanes = Const(I64, REDUCTION_WARP, span=span)
        none = Const(I32, 0, span=span)
        rank = self.declare(self.fresh("rank"), I64, node)
        self.out.append(Assign(rank, self.convert(I64, self.intrinsic("grid.thread_rank", [], node), node), span=span))
        lane = self.declare(self.fresh("lane"), I64, node)
        self.out.append(Assign(lane, Binary(I64, Op.MOD, rank, lanes, span=span), span=span))
        rounds = self.declare(self.fresh("rounds"), I64, node)
        ceiling = Binary(I64, Op.ADD, size, Const(I64, REDUCTION_WARP - 1, span=span), span=span)
        self.out.append(Assign(rounds, Binary(I64, Op.DIV, ceiling, lanes, span=span), span=span))
        held, total = self.declare(self.fresh("held"), I32, node), self.declare(self.fresh("lane_total"), acc, node)
        self.out.append(Assign(held, Const(I32, 0, span=span), span=span))
        self.out.append(Assign(total, Const(acc, _identity(name, acc), span=span), span=span))
        round_var, index = self.declare(self.fresh("round"), I64, node), self.declare(self.fresh("index"), I64, node)
        loaded = self.coerce(Load(dtype, ref, tuple(_parts(index, counts, span)), span=span), acc, node)
        index_of_round = Binary(I64, Op.ADD, Binary(I64, Op.MUL, round_var, lanes, span=span), lane, span=span)
        first = (Assign(total, loaded, span=span), Assign(held, Const(I32, 1, span=span), span=span))
        later = Assign(total, self.combine_element(name, total, loaded, span), span=span)
        absorb = If(Binary(U1, Op.NE, held, none, span=span), (later,), first, span=span)
        inside = If(Binary(U1, Op.LT, index, size, span=span), (absorb,), (), span=span)
        round_body = (Assign(index, index_of_round, span=span), inside)
        self.out.append(For(round_var, Const(I64, 0, span=span), rounds, 1, round_body, span=span))
        totals = (self.stage(acc, span), self.stage(acc, span))
        marks = (self.stage(I32, span), self.stage(I32, span))
        self.out.append(Store(totals[0], (rank,), total, span=span))
        self.out.append(Store(marks[0], (rank,), held, span=span))
        for turn, distance in enumerate((16, 8, 4, 2, 1)):
            self.out.append(Sync(span=span))
            self.out.extend(self._exchange(name, totals, marks, turn, rank, distance, total, held, acc, node))
        result = self.declare(self.fresh("canonical"), acc, node)
        self.out.append(Assign(result, Const(acc, _identity(name, acc), span=span), span=span))
        taken = Assign(result, total, span=span)
        self.out.append(If(Binary(U1, Op.NE, held, none, span=span), (taken,), (), span=span))
        value = result
        if name == "mean":
            value = Binary(acc, Op.DIV, result, self.convert(acc, size, node), span=span)
        if self.single_block is None:
            self.single_block = SingleBlock(name, size, span, canonical=True, staged=STAGE_THREADS)
        return self.convert(dtype, value, node)

    def stage(self, dtype: Dtype, span: Span) -> TensorRef:
        """A block-shared array of one slot for each thread of a host block, of `dtype`."""
        ref = TensorRef((f"shared{len(self.shared)}",), TensorType(dtype, 1), STAGE_THREADS, span=span)
        self.shared.append(ref)
        self.written.add(ref.path)  # the butterfly stores every turn, as a user's store into a shared array is recorded
        return ref

    def _exchange(
        self,
        name: str,
        totals: tuple[TensorRef, TensorRef],
        marks: tuple[TensorRef, TensorRef],
        turn: int,
        rank: Var,
        distance: int,
        total: Var,
        held: Var,
        acc: Dtype,
        node: ast.Call,
    ) -> list[Stmt]:
        """One butterfly turn of every thread: it reads the total and the holding flag its partner `rank ^ distance`
        staged
        on the turn before, folds the partner in as the shuffle tree does (a lane that holds nothing takes its partner's
        total, and an empty partner changes nothing), and stages its own result for the next turn in the other buffer.
        Each thread writes only its own slot, and a barrier before each turn orders its reads after the last writes."""
        span = self.module.span(node)
        none = Const(I32, 0, span=span)
        source, target = turn % 2, 1 - turn % 2
        partner = self.declare(self.fresh("partner"), I64, node)
        partner_held = self.declare(self.fresh("partner_held"), I32, node)
        partner_total = self.declare(self.fresh("partner_total"), acc, node)
        joined = Assign(total, self.combine_element(name, total, partner_total, span), span=span)
        takes = Assign(total, partner_total, span=span)
        absorb = If(Binary(U1, Op.NE, held, none, span=span), (joined,), (takes,), span=span)
        receive = If(Binary(U1, Op.NE, partner_held, none, span=span), (absorb,), (), span=span)
        return [
            Assign(partner, Binary(I64, Op.XOR, rank, Const(I64, distance, span=span), span=span), span=span),
            Assign(partner_held, Load(I32, marks[source], (partner,), span=span), span=span),
            Assign(partner_total, Load(acc, totals[source], (partner,), span=span), span=span),
            receive,
            Assign(held, Binary(I32, Op.OR, held, partner_held, span=span), span=span),
            Store(totals[target], (rank,), total, span=span),
            Store(marks[target], (rank,), held, span=span),
        ]

    def _shuffle(self, path: str, key: str, source: str, node: ast.Call) -> Expr:
        """`warp.<path>(key, source)` on a local of this capture, expanded as the call is written."""
        call = ast.parse(f"warp.{path}({key}, {source})", mode="eval").body
        return self.expr(ast.fix_missing_locations(ast.copy_location(call, node)))

    @staticmethod
    def combine_element(name: str, total: Var, value: Expr, span: Span) -> Expr:
        """One element folded into a thread's register: a sum adds, a product multiplies, and a max or min keeps the
        larger or smaller, NaN-propagating as `math.max` and `math.min` are."""
        match name:
            case "max":
                return Math(total.type, Fn.MAXIMUM, (total, value), span=span)
            case "min":
                return Math(total.type, Fn.MINIMUM, (total, value), span=span)
            case "prod":
                return Binary(total.type, Op.MUL, total, value, span=span)
        return Binary(total.type, Op.ADD, total, value, span=span)

    def whole_tensor(self, name: str, tensor: TensorVal, receiver: ast.expr, node: ast.Call) -> None:
        """`x.sqrt_()` on a whole tensor: the thread owning each index of the first axis rewrites its elements in place.

        Aliasing: an element is read and written by the same thread and no other element is read, so the update is
        safe in place. Strided views: only a whole row-major parameter; a slice is a tile. Scalar domains: each element
        takes the operation the method delegates to, so an invalid element does what that operation does
        (#math-domain-policy). Failure: a launch that fails may leave `x` partly updated. The pure form returns a new
        array, whose allocation the output plan owns, so it is refused until that exists (#return-allocation).
        """
        base, pure = ast.unparse(receiver), name.removesuffix("_")
        if pure == name:
            raise self.error(
                node,
                f"`{base}.{name}()` returns a new array, and returned arrays are not built yet; update `{base}` in "
                f"place with `{base}.{name}_()`, or store `out[i] = math.{name}({base}[i])` over `items(n)`",
            )
        axes = [self.fresh("_axis") for _ in range(tensor.ref.type.rank)]
        element = f"{base}[{', '.join(axes)}]"
        lines = [f"for {axes[0]} in items({base}.shape[0]):"]
        inner = [
            f"{'    ' * depth}for {var} in range({base}.shape[{depth}]):" for depth, var in enumerate(axes) if depth
        ]
        operands = [*map(ast.unparse, node.args), *(f"{key.arg}={ast.unparse(key.value)}" for key in node.keywords)]
        target = delegation.delegate_target(Tensor, pure)
        if target is not None and target.startswith("krn.math."):
            step = self.fresh("_step")
            self.element_steps[step] = operation_source.named_function(target)
            call = f"{step}({', '.join([element, *operands])})"
        else:
            call = f"{element}.{pure}({', '.join(operands)})"
        lines += [*inner, f"{'    ' * len(axes)}{element} = {call}"]
        tree = ast.parse("\n".join(lines))
        for sub in ast.walk(tree):
            ast.copy_location(sub, node)
        loop = tree.body[0]
        assert isinstance(loop, ast.For) and isinstance(loop.iter, ast.Call)
        self.steps.append(Step(name, Span.of_method(self.module.file, node)))
        self.items(loop, loop.iter)

    def math(self, fn: Fn, operands: Sequence[Expr], node: ast.AST) -> Expr:
        """An elementwise function over floats: operands broadcast, and a literal adopts the type of the others."""
        typed, args = self.elementwise(str(fn), operands, node)
        return Math(typed, fn, args, span=self.module.span(node))

    def printed(
        self,
        operation_name: str,
        name: str,
        args: Sequence[Binding | None],
        node: ast.AST,
        dtypes: tuple[Dtype, ...],
        result: Dtype | None,
    ) -> Expr:
        """The value of a printed name: the intrinsic node of that name, which the printer spells for the dialect, over
        operands that take their common type as an elementwise function's do. A row whose key names different dtypes
        takes each operand at the dtype of its position in `dtypes`, and the result has the first operand's type unless
        the row declares `result`. A name an operation prints takes any arithmetic type, except a libm or fast name,
        which takes floats as a catalog row does. A name that is neither a libm function, a catalog row nor a name an
        operation prints has no printer lowering, and is refused here by name (M-8)."""
        if not (name.startswith((LIBM_PREFIX, "fast.")) or name in catalog.BY_NAME or operation.declares(name)):
            reason = f"prints as `{name}` on {self.target.arch}, which the printer has no lowering for"
            raise self.error(node, f"`{operation_name}` {reason}")
        if any(arg is None for arg in args):
            reason = f"leaves out an argument that `{name}` takes, and the operation declares no default for it"
            raise self.error(node, f"`{operation_name}` {reason}")
        if operation.declares(name) and not operation.lowers(self.target, name):
            dialect = operation.dialect_name(self.target)
            reason = f"the {dialect} printer has no spelling for `{name}`"
            instead = f"launch on a target whose printer spells `{operation_name}`, or use another form of it"
            raise self.error(node, f"`{operation_name}` cannot run on {self.target.arch}: {reason}; {instead}")
        values = [arg for arg in args if isinstance(arg, Expr)]
        if len(values) != len(args):
            raise self.error(node, f"`{name}` takes numbers")
        declared = operation.declares(name) and not name.startswith((LIBM_PREFIX, "fast."))
        if declared and len(set(dtypes)) > 1:
            typed, operands = self.keyed(name, values, dtypes, node)
        else:
            typed, operands = self.elementwise(name, values, node, floats=None if declared else PRINTED_FLOATS)
        if result is not None:
            typed = TileType(result, typed.shape) if isinstance(typed, TileType) else result
        self.helper_barrier(name)
        return Intrinsic(typed, name, operands, span=self.module.span(node))

    def built(
        self,
        key: OperationKey,
        lowering: BuiltLowering | AlignedLowering,
        args: Sequence[Binding | None],
        node: ast.Call,
    ) -> Expr | Packed:
        """The IR a built lowering makes of a call: its operands, aligned and converted to the dtypes its key names,
        with the tile shape they broadcast to. An aligned row's builder gets one operand per argument, None where the
        call leaves the argument out. A builder that returns several values gives a packed binding, and a folded
        expression warns when a GPU runs it as a software sequence of the configured length."""
        if any(arg is not None and not isinstance(arg, Expr | TypeVal) for arg in args):
            whole = any(isinstance(arg, TensorVal) for arg in args)
            numbers = self.error(node, f"`{key.table.name}` takes numbers")
            raise self.function_of_tensor(key.table.name, node) if whole else numbers
        values = [arg for arg in args if isinstance(arg, Expr)]  # a type argument binds a parameter and is no operand
        operands = tuple(
            self.coerce(v, dtype, node) for v, dtype in zip(self.aligned(values, node), key.operands, strict=True)
        )
        shape = self.shape_of(operands, node) if operands else None
        services, span = _Services(self, node, key), self.module.span(node)
        match lowering:
            case AlignedLowering(build=build):
                slots = iter(operands)
                slotted = tuple(next(slots) if isinstance(arg, Expr) else None for arg in args)
                result = build(services, slotted, shape, span)
            case BuiltLowering(build=build):
                result = build(services, operands, shape, span)
        if isinstance(result, tuple):
            return Packed(result)
        expr = fold_expr(result)
        self.software_fallback(key, expr, node)
        return expr

    def software_fallback(self, key: OperationKey, expr: Expr, node: ast.AST) -> None:
        """Warn once when a GPU runs a general function as a software sequence at least as long as the setting names. A
        printed intrinsic is one native instruction, and the CPU backend never warns. A call inside the body of an
        operation does not warn: the kernel's author wrote the operation, not what its body is made of."""
        settings = current_settings().warn
        size = operations(expr)
        warns = self.target.software_fallback_warns and settings.warn_software_fallback
        if isinstance(expr, Intrinsic) or not warns or self.operations:  # inside a body: not the user's call
            return
        if size < settings.software_fallback_min_instructions:
            return
        assert self.entry is not None
        kernel, anchor = self.entry
        message = (
            f"{key.table.name} on {key.operands[0]} has no native instruction on {self.target.arch}; it is emitted as "
            f"a sequence of {size} IR operations, a static count and not a measured time"
        )
        warn_once(
            kernel,
            self.target.arch,
            f"software-fallback:{key.table.name}",
            message,
            PerformanceWarning,
            self.module.span(node),
            anchor,
        )

    def elementwise(
        self, name: str, operands: Sequence[Expr], node: ast.AST, floats: Sequence[Dtype] | None = FLOATS
    ) -> tuple[Dtype | TileType, tuple[Expr, ...]]:
        """The result type and the operands of a function named `name`, once broadcast and converted. `floats` are the
        float types it takes; None accepts any arithmetic type that is not complex, and the result keeps that type."""
        operands = self.aligned(operands, node)
        dtype = element_dtype(operands[0].type)
        for operand in operands[1:]:
            common = self.arith.common(dtype, element_dtype(operand.type))
            if common is None:
                got = ", ".join(str(element_dtype(o.type)) for o in operands)
                raise self.error(node, f"dtype mismatch in `{name}`: {got}; convert one side with .to(...)")
            dtype = common
        self.computable(name, dtype, node)
        if floats is not None and dtype not in floats:
            needs = " or ".join(str(float_type) for float_type in floats)
            raise self.error(node, f"{name} needs {needs}, got {dtype}; convert with .to(T.f32)")
        shape = self.shape_of(operands, node)
        self.check_broadcast_effects(operands, shape, node)
        args = tuple(self.coerce(operand, dtype, node) for operand in operands)
        return (TileType(dtype, shape) if shape is not None else dtype), args

    def computable(self, name: str, dtype: Dtype, node: ast.AST) -> None:
        """Refuses a type that arithmetic does not compute in: a float stored and converted only, or a complex value."""
        if not dtype.arithmetic:
            raise self.stored_only(name, dtype, node)
        if dtype.is_complex:
            raise self.error(node, f"{name} is not defined for complex values: {COMPLEX_TAKES}")

    def keyed(
        self, name: str, operands: Sequence[Expr], dtypes: tuple[Dtype, ...], node: ast.AST
    ) -> tuple[Dtype | TileType, tuple[Expr, ...]]:
        """The result type and the operands of a printed name whose row keys its operands at different dtypes: each one
        converts to the dtype of its position in the key, broadcast as `elementwise` broadcasts. The result takes the
        first operand's dtype, since a row names no other result."""
        operands = self.aligned(operands, node)
        for dtype in dtypes:
            self.computable(name, dtype, node)
        shape = self.shape_of(operands, node)
        self.check_broadcast_effects(operands, shape, node)
        args = tuple(self.coerce(operand, dtype, node) for operand, dtype in zip(operands, dtypes, strict=True))
        return (TileType(dtypes[0], shape) if shape is not None else dtypes[0]), args

    def shape_of(self, operands: Sequence[Expr], node: ast.AST | Span) -> tuple[int, ...] | None:
        """The tile shape that elementwise operands broadcast to, None when every operand is a scalar."""
        shape, kind = None, operands[0].type
        for operand in operands[1:]:
            shape = self.broadcast(kind, operand.type, node)
            kind = TileType(element_dtype(kind), shape) if shape is not None else kind
        if isinstance(operands[0].type, TileType) and shape is None:
            shape = operands[0].type.shape
        return shape

    def normalizing(self, name: str, base: Expr, node: ast.Call) -> Expr:
        """`x.softmax(axis=1)` and `x.log_softmax(axis=1)`: the row maximum is subtracted before the exponentials, and
        the result keeps the operand's shape. The operand is converted to the accumulator, which is f32 for a float of
        at most 32 bits and the type itself otherwise, so a 64-bit row folds in its own type."""
        args = self.arguments(node, (), ("axis",))
        axis = int(self.const_value(args["axis"], "axis")) if "axis" in args else -1
        if not isinstance(base.type, TileType):
            raise self.error(node, f".{name}() reduces a tile, got {base.type}")
        rank = len(base.type.shape)
        if not -rank <= axis < rank:
            raise self.error(node, f"axis {axis} is out of range for a rank-{rank} tile")
        axis %= rank
        element = element_dtype(base.type)
        operand = self.convert(self.normalizing_accumulator(element, name, node), base, node)

        def total(x: Expr, keep: bool) -> Expr:
            return self.reduce(Reduction.SUM, x, axis, keep, node)

        def shifted(top: Expr) -> Expr:
            """e^(x - max), the stable exponent shared by softmax and log_softmax."""
            return self.math(Fn.EXP, [self.binary(Op.SUB, operand, top, node)], node)

        top = self.row_maximum(operand, axis, node, name)
        if name == "softmax":
            value = self.binary(Op.DIV, shifted(top), total(shifted(top), True), node)
        else:
            logsum = self.math(Fn.LOG, [total(shifted(top), True)], node)
            value = self.binary(Op.SUB, operand, self.binary(Op.ADD, logsum, top, node), node)
        return self.convert(element, value, node)

    def normalizing_accumulator(self, element: Dtype, name: str, node: ast.AST) -> Dtype:
        """The accumulator of a normalizing step: the default of the reduction policy, so a float of at most 32 bits
        folds its exponentials in f32 and a 64-bit float in its own type."""
        return reductions.accumulation(element, None, None, name, self.module.span(node))[0]

    def row_maximum(self, operand: Expr, axis: int, node: ast.Call, name: str) -> Expr:
        """The kept row maximum of a normalizing reduction along `axis`, held in a variable (see `held_maximum`)."""
        return self.held_maximum(self.reduce(Reduction.MAX, operand, axis, True, node), name)

    def held_maximum(self, top: Expr, name: str) -> Expr:
        """The maximum `top` of a normalizing reduction, held in a variable. Its failures are masked raises over the
        logical rows (see `Checks.normalizing`), emitted before the exponentials read the maximum."""
        held = Var(top.type, self.fresh("maximum"), span=top.span)
        self.tiles[held.name] = held
        self.out.append(TileAssign(held, top, span=top.span))
        for check in Checks(held).normalizing(name):
            self.out.append(self.failure(check, top.span))
        return held

    def reduce(
        self,
        op: Reduction,
        base: Expr,
        axis: int,
        keepdims: bool,
        node: ast.Call,
        dtype: Dtype | None = None,
        *,
        serves: Serves | None = None,
    ) -> Expr:
        """The reduction, checked: an integer sum or product fails each row whose fold leaves its type, and a maximum or
        minimum fails a logical row with no valid lane, as the count of a mean does. The fold runs in the operand's type
        and the result has `dtype`, which defaults to that type. A mean's count names the mean in `serves`."""
        shape = base.shape
        out = shape[:axis] + ((1,) if keepdims else ()) + shape[axis + 1 :]
        acc = I32 if op is Reduction.COUNT else base.dtype
        result = I32 if op is Reduction.COUNT else (acc if dtype is None else dtype)
        reduced = Reduce(
            TileType(result, out) if out else result,
            op,
            base,
            axis,
            keepdims,
            acc=acc,
            serves=serves,
            span=Span.of_method(self.module.file, node),
        )  # the step points at its method name, as every fluent step does
        return reduced if self.in_map_body else self.checked(reduced)

    def block_call(self, base: Expr, func: ast.Subscript, node: ast.Call) -> Expr:
        """`x.max[2, 2](step=, dilation=)` applies the block template `max` to each block of `x`, a block of 2 by 2
        elements. The sizes and the keywords are capture-time constants. `step` defaults to the block, so blocks do not
        overlap, and `dilation` to 1. A reduction gives one element per block; a template that keeps the shape takes
        contiguous blocks, and its in-place form stores back into its receiver."""
        attribute = func.value
        assert isinstance(attribute, ast.Attribute)
        return self.block_template(base, attribute, func.slice, node, sliding=False)

    def slide_call(self, base: Expr, func: ast.Attribute, node: ast.Call) -> Expr:
        """`x.slide[k0, k1].mean()` is `x.mean[k0, k1](step=1)`: the window moves one lane at a time, so its blocks
        overlap and the step is fixed at 1."""
        slide = func.value
        assert isinstance(slide, ast.Subscript) and isinstance(slide.value, ast.Attribute)
        if any(keyword.arg == "step" for keyword in node.keywords):
            site = Span.of_attribute(self.module.file, slide.value)
            raise self.error(site, "`slide` fixes the step at 1; drop step=")
        return self.block_template(base, func, slide.slice, node, sliding=True)

    def block_template(
        self, base: Expr, attribute: ast.Attribute, subscript: ast.expr, node: ast.Call, *, sliding: bool
    ) -> Expr:
        """The block template that `attribute` names, applied to each block of `base`, sizes read from `subscript`."""
        name, pure = attribute.attr, pure_name(attribute.attr)
        template, site = BLOCK_TEMPLATES[pure], Span.of_attribute(self.module.file, attribute)
        if template.function is not None:
            if name != pure:
                raise self.error(site, f"`{name}` shrinks the tile, so it has no in-place form")
            return self.block_map(base, attribute, subscript, node, sliding=sliding)
        if template.kind is BlockKind.MAP:
            return self.block_map(base, attribute, subscript, node, sliding=sliding)
        elements = subscript.elts if isinstance(subscript, ast.Tuple) else [subscript]
        if name != pure and template.kind is not BlockKind.KEEP:
            sizes = ", ".join(ast.unparse(element) for element in elements)
            raise self.error(site, f"{pure}[{sizes}] shrinks the tile, so it has no in-place form")
        if name != pure and sliding:
            raise self.error(site, f"`{name}` after slide has no in-place form: its blocks overlap")
        if template.kind is BlockKind.WEIGHTED:
            if sliding:
                raise self.error(site, "`conv` takes its own window, so drop slide")
            return self.conv(base, pure, site, elements, node)
        if node.args or {keyword.arg for keyword in node.keywords} - {"step", "dilation"}:
            raise self.error(site, f"`{pure}` takes only the keywords step and dilation")
        block = self.block_sizes(base, elements, pure, site, "block")
        keywords = {keyword.arg: keyword.value for keyword in node.keywords}
        step = (1,) * len(block) if sliding else self.block_keyword(keywords.get("step"), block, "step")
        dilation = self.block_keyword(keywords.get("dilation"), (1,) * len(block), "dilation")
        if template.kind is BlockKind.KEEP and (step != block or dilation != (1,) * len(block)):
            raise self.error(
                site, f"`{pure}` keeps the tile's shape, so its blocks are contiguous: drop step and dilation"
            )
        counts = tuple(
            self.block_count(element, extent, size, stride, spread, axis)
            for axis, (element, extent, size, stride, spread) in enumerate(
                zip(elements, base.shape, block, step, dilation, strict=True)
            )
        )
        shape = counts if template.kind is BlockKind.REDUCE else base.shape
        accumulator = self.normalizing_accumulator(base.dtype, pure, node) if pure in NORMALIZING else base.dtype
        operand = self.convert(accumulator, base, node)
        value = Blocked(
            type=TileType(self.block_dtype(template, accumulator, site), shape),
            template=pure,
            operand=operand,
            block=block,
            step=step,
            dilation=dilation,
            span=self.module.span(node),
        )
        if pure in NORMALIZING:
            top = Blocked(
                type=TileType(operand.dtype, counts),
                template="max",
                operand=operand,
                block=block,
                step=step,
                dilation=dilation,
                span=self.module.span(node),
            )
            self.held_maximum(top, pure)  # the failures of each block's maximum, before its exponentials read it
            value = self.convert(base.dtype, value, node)
        if name == pure:
            return value
        return self.stored_block(base, value, attribute, node, site)

    def stored_block(self, base: Expr, value: Expr, attribute: ast.Attribute, node: ast.Call, site: Span) -> Expr:
        """The in-place form of a block template: `value` is stored over the tile variable or the tensor slice that
        `base` reads, and that receiver is the result."""
        name, pure, target = attribute.attr, attribute.attr.removesuffix("_"), attribute.value
        if names_a_variable(target) and isinstance(base, Var):
            self.out.append(TileAssign(base, value, span=self.module.span(node)))
            return base
        if isinstance(base, TileLoad) and names_a_slice(target):
            self.written.add(base.tensor.path)
            self.tiled = True
            self.out.append(TileStore(base.tensor, base.slices, value, span=self.module.span(node)))
            return base
        raise self.error(
            site,
            f"`{name}` updates a tile variable or a tensor slice in place, but `{ast.unparse(target)}` is neither; "
            f"use `{pure}`",
        )

    def block_map(
        self, base: Expr, attribute: ast.Attribute, subscript: ast.expr, node: ast.Call, *, sliding: bool
    ) -> Expr:
        """`x[rows, cols].map_[2, 2](f)` applies the device function `f` to each block of `x` as a tile of the block's
        shape, and `f` returns a tile of that shape. Its scope is elementwise ops and reductions over the block's own
        axes: any other call in `f` is refused. The blocks are contiguous and must tile the axes exactly. The in-place
        form stores each block back over the block it read."""
        name, pure = attribute.attr, pure_name(attribute.attr)
        site = Span.of_attribute(self.module.file, attribute)
        if sliding:
            raise self.error(site, "`map` after slide has no form: a block map's blocks are contiguous")
        elements = subscript.elts if isinstance(subscript, ast.Tuple) else [subscript]
        block = self.block_sizes(base, elements, pure, site, "block")
        for axis, (element, extent, size) in enumerate(zip(elements, base.shape, block, strict=True)):
            self.block_count(element, extent, size, size, 1, axis)
        user = BLOCK_TEMPLATES[pure].function is not None
        if user and (node.args or node.keywords):
            raise self.error(
                site, f"`{pure}` is a user block template: its device function is its name, so it takes no arguments"
            )
        if not user and (len(node.args) != 1 or node.keywords):
            raise self.error(site, f"`{pure}` takes one device function and no keywords: its blocks are contiguous")
        fn = ast.copy_location(ast.Name(id=pure, ctx=ast.Load()), attribute) if user else node.args[0]
        callee = self.user_block_function(pure, site) if user else self.binding(fn)
        if not isinstance(callee, FunctionVal):
            got = callee.type if isinstance(callee, Expr) else WHAT.get(type(callee), "nothing")
            raise self.error(fn, f"{pure} takes a device function, got {got}")
        effects = callee.signature(self.types).effects
        if effects.synchronizes or effects.allocates:
            raise self.error(
                fn,
                f"`{pure}` applies `{callee.definition.name}` to every block, so it cannot join a barrier, a "
                "collective or a shared allocation",
            )
        try:
            sources = assign(callee.definition, callee=pure, positional=1, keywords=[])
        except BindingError as error:
            raise self.error(fn, str(error)) from error
        placeholder = Var(type=TileType(base.dtype, block), name=self.fresh("block"), span=self.module.span(node))
        mark, outer = len(self.out), self.in_map_body
        # A reduction's empty check cannot fire on a logical lane: that lane is valid, so its row has a valid lane.
        self.in_map_body = True
        try:
            result = self.expand(
                callee.module,
                callee.definition,
                [placeholder if source == 0 else None for source in sources],
                [self.module.span(fn) if source == 0 else site for source in sources],
                site,
                enclosing=callee.enclosing,
            )
        finally:
            self.in_map_body = outer
        if emitted := self.out[mark:]:
            raise self.error(
                emitted[0].span,
                f"`{pure}` applies `{callee.definition.name}` to every block, so its body is one expression: it cannot "
                "declare a local or a statement",
            )
        one = (1,) * len(block)
        if not isinstance(result, Expr) or result.shape != (one if user else block):
            got = result.type if isinstance(result, Expr) else "nothing"
            expected = f"one element per block, shape {one}" if user else f"a block of shape {block}"
            raise self.error(fn, f"`{pure}` returns {expected}, got {got}")
        for found in nested(result):
            if (what := outside_block_scope(found, placeholder.name)) is not None:
                raise self.error(
                    found.span,
                    f"{what} is outside a block map's scope, which is elementwise ops and reductions over the block's "
                    f"own axes: move it out of `{callee.definition.name}`",
                )
        if name != pure and result.dtype != base.dtype:
            raise self.error(
                fn,
                f"`{pure}_` stores each block over the block it read, so `{callee.definition.name}` must return "
                f"{base.dtype}, got {result.dtype}",
            )
        if user:
            return self.user_block_reduce(base, placeholder, result, block, node)
        value = Blocked(
            type=TileType(result.dtype, base.shape),
            template=pure,
            operand=base,
            block=block,
            step=block,
            dilation=(1,) * len(block),
            body=BlockBody(placeholder=placeholder.name, expr=result),
            span=self.module.span(node),
        )
        return value if name == pure else self.stored_block(base, value, attribute, node, site)

    def user_block_function(self, name: str, site: Span) -> FunctionVal:
        """The device function that a user block template registered under `name` applies, as a callee of this kernel,
        read from its own module, so an imported template resolves as a local one does."""
        if (function := BLOCK_TEMPLATES[name].function) is None:
            raise self.error(site, f"`{name}` is a built-in block template, which has no device function to call")
        module = Module.read(Path(inspect.getsourcefile(function) or ""))
        definition = module.defs.get(function.__name__)
        if not isinstance(definition, ast.FunctionDef):
            raise self.error(site, f"`{name}` is a user block template whose device function has no readable source")
        return FunctionVal(module, definition)

    def user_block_reduce(
        self, base: Expr, placeholder: Var, result: Expr, block: tuple[int, ...], node: ast.Call
    ) -> Expr:
        """One element per block of a user reduce template, from its result of shape (1, ..., 1): the result is spread
        over the block by a select on a condition that always holds, so no value is multiplied (an infinity stays one),
        then a block maximum of that map takes each block back to one element. Every element of a block holds the value,
        so the maximum is the value exactly."""
        span, dimensions = self.module.span(node), (1,) * len(block)
        position = Arange(TileType(I32, block), 0, Const(I32, 0, span=span), span=span)
        always = Binary(TileType(U1, block), Op.EQ, position, position, span=span)
        spread = Select(TileType(result.dtype, block), always, result, result, span=span)
        mapped = Blocked(
            type=TileType(result.dtype, base.shape),
            template="map",
            operand=base,
            block=block,
            step=block,
            dilation=dimensions,
            body=BlockBody(placeholder=placeholder.name, expr=spread),
            span=span,
        )
        counts = tuple(extent // size for extent, size in zip(base.shape, block, strict=True))
        return Blocked(
            type=TileType(result.dtype, counts),
            template="max",
            operand=mapped,
            block=block,
            step=block,
            dilation=dimensions,
            span=span,
        )

    def block_sizes(self, base: Expr, elements: list[ast.expr], pure: str, site: Span, what: str) -> tuple[int, ...]:
        """The size of a `what` along each axis of the tile `base`, from the sizes a template names, one per axis."""
        if not isinstance(base.type, TileType):
            raise self.error(site, f"`{pure}` blocks a tile, got {base.type}")
        if len(elements) != len(base.shape):
            raise self.error(site, f"`{pure}` names {len(elements)} {what} sizes for a rank-{len(base.shape)} tile")
        return tuple(
            self.block_size(element, extent, axis)
            for axis, (element, extent) in enumerate(zip(elements, base.shape, strict=True))
        )

    def block_size(self, element: ast.expr, extent: int, axis: int) -> int:
        """One block size on an axis of `extent`: an integer, or a float share of the extent that names a whole block,
        so 0.5 of 8 is 4. A float must be exactly a fraction with a denominator up to the block share limit: 1.0 / 3.0
        is 1/3, and 0.4999 is refused rather than read as 1/2."""
        value = self.expr(element)
        if not isinstance(value, Const):
            raise self.error(element, f"block shape must be constant, got the runtime value `{ast.unparse(element)}`")
        if isinstance(value.value, float):
            share = Fraction(value.value).limit_denominator(BLOCK_SHARE_DENOMINATOR)
            if float(share) != value.value:
                raise self.error(
                    element,
                    f"{value.value!r} is not a share with a denominator up to {BLOCK_SHARE_DENOMINATOR}; "
                    "spell it as a fraction, such as 1.0 / 3.0",
                )
            if (whole := share * extent).denominator != 1:
                raise self.error(element, f"{share} of {extent} is not a whole block on axis {axis}")
            size = whole.numerator
        elif type(value.value) is int:
            size = value.value
        else:
            raise self.error(
                element, f"a block size is an integer or a fraction of the extent, got `{ast.unparse(element)}`"
            )
        if not 1 <= size <= extent:
            raise self.error(element, f"a block of {size} does not fit the extent {extent} on axis {axis}")
        return size

    def block_keyword(self, value: ast.expr | None, default: tuple[int, ...], what: str) -> tuple[int, ...]:
        """`step=` or `dilation=`: one positive integer for every axis, or `default` when the keyword is absent."""
        if value is None:
            return default
        number = self.const_value(value, f"the block {what}")
        if type(number) is not int or number < 1:
            raise self.error(value, f"the block {what} is a positive integer, got `{ast.unparse(value)}`")
        return (number,) * len(default)

    def block_count(self, element: ast.expr, extent: int, size: int, stride: int, spread: int, axis: int) -> int:
        """How many blocks of `size` at `stride` with `spread` fit an axis of `extent`. The windows must tile the axis
        exactly, so nothing is floored, padded or dropped: the user pads, slices, reshapes or unfolds first."""
        reach = spread * (size - 1) + 1
        if extent < reach or (extent - reach) % stride:
            if stride == size and spread == 1:
                why = f"{size} does not divide {extent} on axis {axis}"
            else:
                why = (
                    f"a window of {size} with step {stride} and dilation {spread} does not tile {extent} on axis {axis}"
                )
            raise self.error(element, f"{why}: pad, slice, reshape or unfold first")
        return (extent - reach) // stride + 1

    def block_dtype(self, template: BlockTemplate, element: Dtype, site: Span) -> Dtype:
        """The dtype a template returns: the element's type, for an arithmetic reduction too, as the tile reduction
        returns it (`krn.frontend.reductions`); the lowering folds a float block in f32 and converts the fold once."""
        if not (element.is_float or element.is_int):
            raise self.error(site, f"`{template.name}` needs a number tile, got {element}")
        if template.floats and not element.is_float:
            raise self.error(
                site, f"`{template.name}` needs a float tile, got {element}: convert the operand with .to(T.f32) first"
            )
        return element

    def conv(self, base: Expr, pure: str, site: Span, elements: list[ast.expr], node: ast.Call) -> Expr:
        """`x.conv[k0, k1](w)` sums each window of `x` against the tile `w`: a weighted sum over valid windows only, so
        the result is `k - 1` lanes shorter on each axis. Its weight has the window's shape and dtype."""
        if len(node.args) != 1 or node.keywords:
            raise self.error(site, f"`{pure}` takes one argument, the weight tile, and no keywords")
        block = self.block_sizes(base, elements, pure, site, "window")
        weight = self.expr(node.args[0])
        if not isinstance(weight.type, TileType) or weight.shape != block:
            raise self.error(node.args[0], f"`{pure}` needs a weight of shape {block}, got {weight.type}")
        if weight.dtype != base.dtype:
            raise self.error(
                node.args[0], f"`{pure}` weights a {base.dtype} tile with {weight.dtype}: convert it first"
            )
        shape = tuple(extent - size + 1 for extent, size in zip(base.shape, block, strict=True))
        return Conv(
            type=TileType(self.block_dtype(BLOCK_TEMPLATES[pure], base.dtype, site), shape),
            operand=base,
            weight=weight,
            block=block,
            span=self.module.span(node),
        )

    def shape_call(self, base: Expr, func: ast.Subscript, node: ast.Call) -> Expr:
        """A step that changes a tile's shape: `pad[before, after](fill)`, `reshape[...]()`, `unfold[size](step=)` or
        `repeat[...]()`. Its sizes are capture-time integers, and each step checks its own fit and result shape."""
        attribute = func.value
        assert isinstance(attribute, ast.Attribute)
        name, site = attribute.attr, Span.of_attribute(self.module.file, attribute)
        if not isinstance(base.type, TileType):
            raise self.error(site, f"`{name}` reshapes a tile, got {base.type}")
        elements = func.slice.elts if isinstance(func.slice, ast.Tuple) else [func.slice]
        match name:
            case "pad":
                return self.pad_step(base, elements, site, node)
            case "reshape":
                return self.reshape_step(base, elements, site, node)
            case "unfold":
                return self.unfold_step(base, elements, site, node)
            case _:
                return self.repeat_step(base, elements, site, node)

    def pad_step(self, base: Expr, elements: list[ast.expr], site: Span, node: ast.Call) -> Expr:
        """`pad[before, after](fill)` grows every axis by `before` lanes ahead and `after` behind, all set to `fill`."""
        if len(elements) != 2:
            raise self.error(site, "`pad` takes two amounts, before and after, applied to every axis")
        before, after = self.shape_ints(elements, "pad", 0)
        fill_node = self.arguments(node, ("fill",))["fill"]
        fill = self.const_value(fill_node, "the pad value")
        if base.dtype.is_int and type(fill) is not int:
            raise self.error(fill_node, f"`pad` fills a {base.dtype} tile with {fill!r}, which is not an integer")
        if not base.dtype.fits(fill):
            why = f"`pad` fills a {base.dtype} tile with {fill!r}, which does not fit {base.dtype}"
            raise self.error(fill_node, why, ConstantOverflowError)
        shape = tuple(extent + before + after for extent in base.shape)
        return Pad(
            type=TileType(base.dtype, shape),
            operand=base,
            before=before,
            after=after,
            fill=fill if base.dtype.is_int else float(fill),
            span=self.module.span(node),
        )

    def reshape_step(self, base: Expr, elements: list[ast.expr], site: Span, node: ast.Call) -> Expr:
        """`reshape[...]` reads the same elements in row-major order under a new shape of the same size."""
        self.arguments(node, ())
        shape = self.shape_ints(elements, "reshape", 1)
        if math.prod(shape) != math.prod(base.shape):
            held, wanted = math.prod(base.shape), math.prod(shape)
            raise self.error(site, f"`reshape` of {held} elements into {shape}, which holds {wanted}")
        return Reshape(type=TileType(base.dtype, shape), operand=base, span=self.module.span(node))

    def unfold_step(self, base: Expr, elements: list[ast.expr], site: Span, node: ast.Call) -> Expr:
        """`unfold[size](step=)` cuts the last axis into windows of `size` lanes, `step` apart, as a new trailing axis.
        The step defaults to the size, so the windows do not overlap, and the windows must tile the axis exactly."""
        if len(elements) != 1:
            raise self.error(site, "`unfold` takes one window size, applied to the last axis")
        (size,) = self.shape_ints(elements, "unfold", 1)
        keywords = {keyword.arg: keyword.value for keyword in node.keywords}
        if node.args or set(keywords) - {"step"}:
            raise self.error(site, "`unfold` takes only the keyword step")
        step = self.block_keyword(keywords.get("step"), (size,), "step")[0]
        last = base.shape[-1]
        if last < size or (last - size) % step:
            why = f"a window of {size} at step {step} does not tile {last} on the last axis"
            raise self.error(site, f"{why}: pad or slice first")
        shape = (*base.shape[:-1], (last - size) // step + 1, size)
        return Unfold(type=TileType(base.dtype, shape), operand=base, size=size, step=step, span=self.module.span(node))

    def repeat_step(self, base: Expr, elements: list[ast.expr], site: Span, node: ast.Call) -> Expr:
        """`repeat[...]` upsamples each axis by its factor, every element copied to its factor of lanes."""
        self.arguments(node, ())
        factors = self.shape_ints(elements, "repeat", 1)
        if len(factors) != len(base.shape):
            raise self.error(site, f"`repeat` names {len(factors)} factors for a rank-{len(base.shape)} tile")
        shape = tuple(extent * factor for extent, factor in zip(base.shape, factors, strict=True))
        return Repeat(type=TileType(base.dtype, shape), operand=base, factors=factors, span=self.module.span(node))

    def shape_ints(self, elements: list[ast.expr], name: str, minimum: int) -> tuple[int, ...]:
        """The integers of a shape step's subscript, each a capture-time constant of at least `minimum`."""
        values = []
        for element in elements:
            value = self.const_value(element, f"a `{name}` size")
            if type(value) is not int or value < minimum:
                why = f"`{name}` takes integers of at least {minimum}, got `{ast.unparse(element)}`"
                raise self.error(element, why)
            values.append(value)
        return tuple(values)

    def stmt_Expr(self, node: ast.Expr) -> None:
        if isinstance(node.value, ast.Constant):
            return
        if isinstance(node.value, ast.Yield):
            self.emit_yield(node.value)
            return
        if isinstance(node.value, ast.Call) and dotted(node.value.func) == "block.sync":
            self.arguments(node.value, ())
            self.helper_barrier("block.sync")
            self.out.append(Sync(span=self.module.span(node)))
            return
        value = self.binding(node.value)
        if isinstance(value, Intrinsic | Atomic):
            self.out.append(Effect(value, span=self.module.span(node)))

    def stmt_Assert(self, node: ast.Assert) -> None:
        """`assert test, msg` raises AssertionError on every target; without a message the test's text stands in, as a
        device has no source line to show (CPython's empty args is the one difference)."""
        span = self.module.span(node)
        message = self.payload(node.msg) if node.msg is not None else ast.unparse(node.test)
        self.out.append(
            self.guard(Unary(U1, Op.NOT, self.condition(node.test), span=span), AssertionError, span, message)
        )

    def stmt_Pass(self, node: ast.Pass) -> None:
        pass

    def stmt_FunctionDef(self, node: ast.FunctionDef) -> None:
        """A `def` in a kernel body is a local helper, expanded where it is called and reading the scope it is in."""
        self.env[node.name] = self.local_function(node)

    def local_function(self, node: ast.FunctionDef) -> FunctionVal:
        """The value of a local `def` or `lambda`; its defaults are read at each call, so they are known at capture."""
        if node.decorator_list:
            raise self.error(node, "a decorator on a local `def` is not supported: call the helper directly")
        for default in (value for value in default_values(node) if value is not None):
            if not isinstance(self.binding(default), Const):
                raise self.error(
                    default,
                    f"the default `{ast.unparse(default)}` of a local `def` reads a runtime value; "
                    "defaults are read when the helper is called, so use a literal or a `Const`",
                )
        return FunctionVal(self.module, node, self.env)

    def stmt_Global(self, node: ast.Global | ast.Nonlocal) -> None:
        keyword = "nonlocal" if isinstance(node, ast.Nonlocal) else "global"
        raise self.error(node, f"`{keyword}` is not supported: return the new value and assign it")

    stmt_Nonlocal = stmt_Global

    def visit_Lambda(self, node: ast.Lambda) -> Binding:
        """A `lambda` is a local helper whose body is one `return`."""
        return self.local_function(lambda_definition(node))

    def stmt_Return(self, node: ast.Return) -> None:
        if node.value is None or (isinstance(node.value, ast.Constant) and node.value.value is None):
            return
        value = self.binding(node.value)
        if not self.call_sites:
            self.entry_result(node.value, value)
        if isinstance(value, FunctionVal | OperationVal):
            raise self.error(node, "a local function cannot be returned: call it where it is defined")
        self.returned = value

    def entry_result(self, node: ast.expr, value: Binding | None) -> None:
        """Refuse the value an entry kernel returns. Returned arrays are planned (#return-contract), so until then the
        result is written to an output parameter; #return-grammar replaces this refusal."""
        text = ast.unparse(node)
        detail = ""
        if isinstance(value, Expr) and isinstance(value.type, TileType):
            detail = (
                f": the tile `{text}` lives on chip, in one of {Space.on_chip()}, and does not outlive the launch; "
                "store it into an output array, e.g. `out[rows, cols] = tile`"
            )
        elif isinstance(value, TensorVal) and value.ref.space is Space.SHARED:
            detail = (
                f": the shared array `{text}` lives in block shared memory and does not outlive the launch; "
                "copy its values into an output array, e.g. `out[i] = scratch[i]`"
            )
        raise self.error(
            node,
            "a kernel cannot return a value yet: write the result to an output parameter "
            f"(returned arrays are planned: #return-contract){detail}",
        )

    def union_result(self, module: Module, fn: ast.FunctionDef, returns: ast.expr, result: Expr | TensorVal) -> None:
        """A function that returns a union returns the member its arguments matched: a scalar of the type parameter it
        binds, or a tile or a tensor of that type. A Python number is welcome as any member, so it is not checked."""
        if isinstance(result, Expr) and result.dtype.is_py:
            return
        tile = isinstance(result, Expr) and isinstance(result.type, TileType)
        dtype = result.ref.type.dtype if isinstance(result, TensorVal) else result.dtype
        expected = Tile if tile else Tensor if isinstance(result, TensorVal) else None
        for member in union_members(returns):
            head = module.sketch(member.value) if isinstance(member, ast.Subscript) else None
            if head is expected and (named := self.member_element(module, member)) is not None:
                break
        else:
            raise self.error(
                returns, f"the result of `{fn.name}` is {dtype}, which its return annotation does not name"
            )
        if dtype != named:
            name = element_name(member)
            bound = f"`{name}` is bound to {named}" if name in self.types else f"its return annotation names {named}"
            raise self.error(returns, f"the result of `{fn.name}` is {dtype}, but {bound}")

    def check_returns(self, fn: ast.FunctionDef) -> None:
        """A function returns once, as its last statement: a `return` in a loop or a branch would leave the statements
        after it running for every iteration and thread, so it is refused rather than compiled."""
        for item in own_returns(fn):
            if item is not fn.body[-1]:
                raise self.error(
                    item,
                    "`return` must be the last statement; "
                    "assign the result in each branch and return it once at the end",
                )

    def check_none_returns(self, fn: ast.FunctionDef) -> None:
        """A kernel annotated `-> None` returns nothing: it writes its outputs. A `return <value>` in it is refused at
        its line, by the kernel's name, since returning the array would contradict the annotation."""
        if not (isinstance(fn.returns, ast.Constant) and fn.returns.value is None):
            return
        for item in own_returns(fn):
            if item.value is not None and not (isinstance(item.value, ast.Constant) and item.value.value is None):
                raise self.error(
                    item,
                    f"`{fn.name}` is annotated `-> None`, so it returns nothing, but this `return` returns a value: "
                    "drop the annotation to return the array, or write the result into an argument and end with a bare "
                    "`return`",
                )

    def stmt_Assign(self, node: ast.Assign) -> None:
        self.assign(node.targets[0], node.value, node)

    def stmt_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is None:
            raise self.error(node, "an annotated variable needs a value")
        try:
            declared = self.module.resolve(node.annotation, self.types)
        except CaptureError:
            declared = None  # an annotation that is not a number type says nothing here
        if isinstance(node.target, ast.Name) and isinstance(declared, Dtype) and declared not in (PY_INT, PY_FLOAT):
            value = self.expr(node.value)
            lifted = isinstance(value.type, TileType) and value.type.dtype == declared  # the type of each element
            typed = value if lifted else self.exact(value, declared, node, f"variable `{node.target.id}`")
            self.assign_name(node.target.id, typed, node, self.module.span(node))
            return
        self.assign(node.target, node.value, node)

    def assign(self, target: ast.expr, value: ast.expr, node: ast.stmt) -> None:
        span = self.module.span(node)
        match target:
            case ast.Name(id=name):
                self.assign_name(name, self.named_allocation(self.binding(value), name), node, span)
            case ast.Tuple(elts=names) | ast.List(elts=names):
                packed = self.binding(value)
                if isinstance(packed, Seq):
                    self.unpack(target, packed, node)
                    return
                if not (isinstance(packed, Packed) and len(packed.items) == len(names)):
                    raise self.error(target, f"cannot unpack `{ast.unparse(value)}` into {len(names)} names")
                for one, item in zip(names, packed.items, strict=True):
                    if not isinstance(one, ast.Name):
                        raise self.error(one, f"cannot assign to `{ast.unparse(one)}`")
                    self.assign_name(one.id, item, node, span)
            case ast.Subscript():
                if self.sequence_candidate(target.value):
                    raise self.error(target, FIXED_SEQUENCE)
                self.store(target, self.expr(value), node)
            case _:
                raise self.error(target, f"cannot assign to `{ast.unparse(target)}`")

    def named_allocation(self, value: Binding | None, name: str) -> Binding | None:
        """Name a block-shared array by the first variable bound to it, so a refusal names `tile`; an alias keeps it."""
        if isinstance(value, TensorVal) and value.ref.space is Space.SHARED:
            self.shared_first.setdefault(value.ref.path, name)
        return value

    def unpack(self, target: ast.expr, value: Binding, node: ast.AST, *, unrolled: bool = False) -> None:
        if isinstance(target, ast.Name):
            if target.id == "_":
                return
            if unrolled and isinstance(value, Const):
                self.env[target.id] = value
                self.maybe_unbound.pop(target.id, None)
                self.weak.pop(target.id, None)
            else:
                self.assign_name(target.id, self.named_allocation(value, target.id), node, self.module.span(node))
            return
        if not isinstance(target, ast.Tuple | ast.List) or not isinstance(value, Seq):
            raise self.error(
                target,
                f"cannot unpack {WHAT.get(type(value), 'a value')} into `{ast.unparse(target)}`",
            )
        stars = [i for i, element in enumerate(target.elts) if isinstance(element, ast.Starred)]
        size, wanted = len(value.items), len(target.elts)
        if len(stars) > 1 or (not stars and size != wanted) or (stars and size < wanted - 1):
            raise self.error(target, f"cannot unpack sequence of length {size} into target of length {wanted}")
        values = list(value.items)
        if stars:
            index = stars[0]
            stop = size - (wanted - index - 1)
            values[index:stop] = [Seq(tuple(values[index:stop]), "list")]
        for element, item in zip(target.elts, values, strict=True):
            self.unpack(
                element.value if isinstance(element, ast.Starred) else element,
                item,
                node,
                unrolled=unrolled,
            )

    def stmt_Delete(self, node: ast.Delete) -> None:
        for target in node.targets:
            if self.sequence_candidate(target):
                raise self.error(target, FIXED_SEQUENCE)
        raise self.error(node, "deletion is not supported in a kernel")

    def refuse_owned(self, name: str, node: ast.AST) -> None:
        """Refuse to rebind the item of an `items(n)` loop around the statement, which the loop owns."""
        if isinstance(found := self.env.get(name), Var) and found.name in self.owned:
            raise self.error(
                node,
                f"`{name}` is the item of `for {name} in items(...)` and cannot be assigned: the loop owns it; "
                "bind the value to a new name",
            )

    def assign_name(self, name: str, value: Binding | None, node: ast.AST, span: Span) -> None:
        self.refuse_owned(name, node)
        self.refuse_rebound_sequence(name, value, node)
        self.maybe_unbound.pop(name, None)
        existing = self.env.get(name)
        if not isinstance(existing, Var) and isinstance(value, Expr):
            value = self.seeded(value, node)
        if isinstance(value, TensorVal) and value.ref.space is Space.SHARED:
            self.shared_names[value.ref.path[0]] = name
        match value:
            case None:
                raise self.error(node, f"`{name}` is assigned a call that returns nothing")
            case (
                TensorVal()
                | StructVal()
                | FunctionVal()
                | OperationVal()
                | TypeVal()
                | Auto()
                | Seq()
                | TargetVal()
                | Expr(type=SliceType())
            ):
                self.env[name] = value
            case Packed():
                raise self.error(node, f"`{name}` cannot hold several values; unpack them: `a, b = ...`")
            case Const() | Math(type=Dtype(kind=Kind.COMPLEX, bits=0)) if self.assigned[name] == 1 and not isinstance(
                existing, Var
            ):  # a literal assigned once stays a literal, so its use gives it a type
                self.env[name] = value
            case Expr(type=TileType() as tile):
                self.tiled = True
                if isinstance(existing, Var) and name in self.weak:
                    existing = self.retype(name, existing, tile.dtype, node) or existing
                if isinstance(existing, Var) and existing.type != tile:
                    raise self.error(
                        node,
                        f"tile `{name}` is {existing.dtype} {existing.shape}, cannot become {tile.dtype} {tile.shape}",
                    )
                if isinstance(existing, Var):
                    var, value = existing, self.held_as(value, existing, node)
                else:
                    var = self.declare(name, TileType(tile.dtype, tile.shape, self.lane_kind(value, node)), node)
                self.out.append(TileAssign(var, value, span=span))
                if tile.dtype.is_py and isinstance(value, Fill):  # `zeros(r, c)`: its first accumulation types it
                    self.weak[name] = Weak([(self.out, len(self.out) - 1)])
                if self.assigned[name] == 1 and not has_invalid_lane(value, self.whole_tiles):
                    self.whole_tiles |= {var.name}  # its one value has no invalid lane, so no reduction of it is empty
            case Expr():
                if isinstance(existing, Var) and isinstance(existing.type, Dtype):
                    existing = self.retype(name, existing, element_dtype(value.type), node) or existing
                    var, value = (
                        existing,
                        self.exact(value, existing.type, node, f"variable `{name}`"),
                    )
                else:
                    var = self.declare(name, value.type, node)
                    if isinstance(value, Const) and element_dtype(value.type).is_py:
                        self.weak[name] = Weak([])
                    if element_dtype(value.type).is_py and (
                        isinstance(value, Const) or (isinstance(value, Var) and value.name in self.literal_vars)
                    ):
                        self.literal_vars.add(var.name)
                self.out.append(Assign(var, value, span=span))
                if self.is_count(value):
                    self.launch_counts.add(var.name)
                else:
                    self.launch_counts.discard(var.name)
                if name in self.weak:
                    if isinstance(value, Const):
                        self.weak[name].sites.append((self.out, len(self.out) - 1))
                    else:
                        del self.weak[name]  # a computed value: this local keeps the type it has

    def seeded(self, value: Expr, node: ast.AST) -> Expr:
        """`value` converted to the type an earlier capture found for the literal local set first at `node`."""
        dtype = self.local_types.get(self.module.span(node))
        if dtype is None or not element_dtype(value.type).is_py:
            return value
        if isinstance(value, Fill):
            return dataclasses.replace(
                value, type=retype(value.type, dtype), value=self.literal_as(value.value, dtype, node)
            )
        return self.coerce(value, dtype, node)

    def refuse_rebound_sequence(self, name: str, value: Binding | None, node: ast.AST) -> None:
        """Refuse to rebind a register sequence bound before the innermost runtime branch or loop, or to replace one
        with a value there: that code runs once, on one path or in one pass, and the other path or pass reads the
        sequence that was bound before."""
        if not self.scopes or name not in (entry := self.scopes[-1][1]):
            return
        if not (isinstance(value, Seq) or isinstance(entry[name], Seq)):
            return
        if self.scopes[-1][0] == "branch":
            raise self.error(
                node,
                f"`{name}` is a register sequence bound before this branch, and a runtime branch cannot rebind it: "
                "only one path runs, and the other path reads the sequence it would replace; select each element "
                "instead, as `a = x[5] if c else x[0]`",
            )
        raise self.error(
            node,
            f"`{name}` is a register sequence bound before this loop, and a runtime loop cannot rebind it: its "
            "body is captured once, so the passes would not add up; loop over a tuple literal, "
            "`for m in (1, 2, 3):`, which unrolls the body",
        )

    def retype(self, name: str, current: Var, dtype: Dtype, node: ast.AST) -> Var | None:
        """The literal local `name` meeting its first typed value, of `dtype`, retyped where it was set.

        `total = 0.0` and then `total += x[i] * y[i]` is a float32 accumulator without saying so, and so is
        `total = zeros(64, 64)` and then `total += a @ b`."""
        weak = self.weak.get(name)
        if weak is None or dtype.is_py or self.arith.common(element_dtype(current.type), dtype) != dtype:
            return None
        if weak.read or any(out is done for out, _ in weak.sites for done in self.closed):
            if current.span in self.local_types:
                used = f"`{name}` was used as a plain {current.type} before it met {dtype}"
                raise self.error(node, f"{used}; give it a type: `{name}: {dtype} = ...`")
            raise LocalType(current.span, dtype)
        held = dataclasses.replace(current.type, dtype=dtype) if isinstance(current.type, TileType) else dtype
        typed = Var(held, current.name, span=current.span)
        for out, index in weak.sites:
            out[index] = self.retyped(out[index], typed, dtype, node)
        self.locals[current.name] = typed
        self.env[name] = typed
        del self.weak[name]
        return typed

    def retyped(self, site: Stmt, typed: Var, dtype: Dtype, node: ast.AST) -> Stmt:
        """The statement that set a literal local, setting `typed` instead, its value as `dtype`."""
        match site:
            case TileAssign(value=Fill() as fill):
                filled = dataclasses.replace(fill, type=retype(fill.type, dtype), value=zero_const(dtype, site.span))
                return TileAssign(typed, filled, span=site.span)
            case Assign():
                return Assign(typed, self.coerce(site.value, dtype, node), span=site.span)
        return site

    def store(self, target: ast.Subscript, value: Expr, node: ast.AST) -> None:
        ref = self.tensor(target.value)
        items = self.indices(target.slice, ref, target)
        self.refuse_sub_byte(node, f"a store into `{ast.unparse(target.value)}`", ref.type.dtype)
        self.written.add(ref.path)
        self.settle_pending(ref, value, node)
        if any(isinstance(i, SliceExpr) for i in items):
            self.store_tile(ref, self.squeezed(items, ref), value, node)
        else:
            self.store_element(ref, items, value, node)

    def settle_pending(self, ref: TensorRef, value: Expr, node: ast.AST) -> None:
        """Raise `ReturnedDtype` where `ref` is an output typed by its first typed store."""
        if len(ref.path) != 1 or ref.path[0] not in self.pending:
            return
        if (found := element_dtype(value.type)).is_py:
            raise self.error(
                node,
                f"`{ref.path[0]}` takes its element type from its first typed store, and this store is a Python "
                "number; store a typed value, or name the type with dtype=",
            )
        raise ReturnedDtype(ref.path[0], found)

    def store_element(self, ref: TensorRef, items: list[Expr], value: Expr, node: ast.AST) -> None:
        """A store of one element of `ref`: a float rounded once to its float type, a literal taking its type."""
        name, dtype = ".".join(ref.path), ref.type.dtype
        if isinstance(value.type, TileType | SliceType):
            raise self.error(node, f"cannot store a tile into a single element of `{name}`")
        value = self.rounded(value, dtype, node)
        found = element_dtype(value.type)
        adopts = found.is_py and self.arith.common(found, dtype) == dtype  # a literal takes the element's type
        if found != dtype and not adopts and not (found == PY_COMPLEX and dtype.is_complex):
            raise self.error(node, f"cannot store {value.type} into {dtype} tensor `{name}`")
        checked = tuple(self.checked_indices(ref, items, node))
        self.out.append(Store(ref, checked, self.coerce(value, dtype, node), span=self.module.span(node)))

    def store_tile(self, ref: TensorRef, slices: tuple[SliceExpr, ...], value: Expr, node: ast.AST) -> None:
        """A store of a tile into a slice of `ref`, its floats rounded once to the tensor's float type."""
        name, dtype = ".".join(ref.path), ref.type.dtype
        if not isinstance(value.type, TileType):
            raise self.error(node, f"cannot store a scalar {value.type} into a tile slice of `{name}`")
        value, want = self.rounded(value, dtype, node), TileType(dtype, tile_shape(slices))
        if value.type != want:
            raise self.error(
                node, f"cannot store {value.dtype} tile {value.shape} into {dtype} slice {want.shape} of `{name}`"
            )
        self.tiled = True
        self.out.append(TileStore(ref, slices, value, span=self.module.span(node)))

    def updated(self, node: ast.AugAssign) -> Expr:
        """The value `node` updates, read without that read counting as a use of a literal local's type."""
        self.augmenting = node.target.id if isinstance(node.target, ast.Name) else None
        try:
            return self.expr(node.target)
        finally:
            self.augmenting = None

    def rounded(self, value: Expr, dtype: Dtype, node: ast.AST) -> Expr:
        """`value` in the type of the tensor it is stored in, converted as a C assignment does.

        A float or an integer stored as a float rounds once, and an integer stored as an integer that holds every value
        it can take (a bool as any integer) converts exactly. A float stored as an integer, and an integer that would
        narrow or change sign, still need their conversion written."""
        found = element_dtype(value.type)
        floats = dtype.is_float and (found.is_float or (found.is_int and found != U1))
        integers = dtype.is_int and found.is_int and widens_to(to_sketch(found), to_sketch(dtype))
        return self.convert(dtype, value, node) if found != dtype and (floats or integers) else value

    def stmt_AugAssign(self, node: ast.AugAssign) -> None:
        self.refuse_augmented(node)
        if (
            isinstance(node.op, ast.Add)
            and isinstance(product := node.value, ast.BinOp)
            and isinstance(product.op, ast.MatMult)
        ):
            self.accumulate_product(node, product)
            return
        current, operand = self.update_operands(node)
        new = self.operate(type(node.op), current, operand, node)
        if isinstance(node.target, ast.Subscript):
            self.store(node.target, new, node)
        elif isinstance(node.target, ast.Name):
            self.assign_name(node.target.id, new, node, self.module.span(node))

    def refuse_augmented(self, node: ast.AugAssign) -> None:
        """Refuse an augmented assignment to a register sequence's element, and `@=`."""
        if isinstance(node.target, ast.Subscript) and self.sequence_candidate(node.target.value):
            raise self.error(node.target, FIXED_SEQUENCE)
        if isinstance(node.op, ast.MatMult):
            raise self.error(node, "`@=` is not supported; write `acc += a @ b`")

    def accumulate_product(self, node: ast.AugAssign, product: ast.BinOp) -> None:
        """`acc += a @ b`, where a `zeros(r, c)` accumulator first takes the product's accumulator type."""
        acc, lhs, rhs = self.updated(node), self.expr(product.left), self.expr(product.right)
        if isinstance(node.target, ast.Name) and isinstance(acc, Var):
            acc = self.retype(node.target.id, acc, self.accumulator(element_dtype(lhs.type), node), node) or acc
        self.accumulate(node, acc, lhs, rhs, product)

    def update_operands(self, node: ast.AugAssign) -> tuple[Expr, Expr]:
        """The value an augmented assignment updates, and the value it updates it by.

        In an accumulation (`+=` or `-=` on a float or a literal local) the update's floats widen before they combine,
        and a literal local takes the update's type here, before the update reads it."""
        current = self.updated(node)
        held = element_dtype(current.type)
        if isinstance(node.op, ast.Add | ast.Sub) and (held.is_float or held.is_py):
            self.widening = held if held.is_float else AUTO_VALUE
        try:
            operand = self.expr(node.value)
            operand = self.accumulated(operand, node) if self.widening is not None else operand
        finally:
            self.widening = None
        if isinstance(node.target, ast.Name) and isinstance(current, Var) and node.target.id in self.weak:
            current = self.retype(node.target.id, current, element_dtype(operand.type), node) or current
        return current, operand

    def tile_reduction_ein(self, base: Expr, node: ast.Call) -> Expr:
        """`a.ein("a [b] -> a", op="sum")` in a kernel: one bracketed axis of a tile, reduced by sum, mean, max or min
        with the tile reductions' policy (a sum or mean of a float of at most 32 bits accumulates in f32). The index
        string and the op are literals; the output keeps the unbracketed axes in their order."""
        match node.args, node.keywords:
            case [ast.Constant(value=str() as text)], [ast.keyword(arg="op", value=ast.Constant(value=str() as op))]:
                pass
            case _:
                raise self.error(
                    node,
                    'Tile.ein with an op takes its index string and op as literals: `a.ein("a [b] -> a", op="sum")`',
                )
        if not is_reduction(op):
            raise self.error(node, f"op={op!r} is not in slice 1: the ops are {', '.join(REDUCTIONS)}")
        try:
            expression = parse(text)
            solve(expression, [base.shape], op)
        except EinError as error:
            raise self.error(node, str(error)) from None
        (operand,) = expression.operands
        if len(operand.reduced) != 1:
            raise self.error(
                node,
                f"`{text}` reduces {len(operand.reduced)} axes: a tile reduction takes one bracketed axis here",
            )
        loop = [name for name in operand.names if name not in operand.reduced]
        if [name for group in expression.output for name in group] != loop:
            raise self.error(
                node,
                f"`{text}` keeps its axes in another order, but a tile reduction keeps the order of the input axes",
            )
        element = element_dtype(base.type)
        acc = element
        if op not in ("max", "min"):
            acc, _ = reductions.accumulation(element, None, None, op, self.module.span(node))
        axis = operand.names.index(operand.reduced[0])
        kind = {"max": Reduction.MAX, "min": Reduction.MIN}.get(op, Reduction.SUM)
        total = self.reduce(kind, self.convert(acc, base, node), axis, False, node)
        if op == "mean":
            count = self.convert(acc, self.reduce(Reduction.COUNT, base, axis, False, node), node)
            total = self.binary(Op.DIV, total, count, node)
        return self.convert(element, total, node)

    def tile_ein(self, base: Expr, node: ast.Call) -> Expr:
        """`a.ein("m k, k n -> m n", b)` in a kernel: the matrix product of two rank-2 tiles. The index string is a
        literal, read by the notation of the host route (`frontend.ein`), so its names and lengths are checked at
        capture. An operand whose axes are in the other order is transposed with `Tile.transpose` (a view of the tile's
        staging), and an output `n m` transposes the product."""
        op = next((keyword.value for keyword in node.keywords if keyword.arg == "op"), None)
        if isinstance(op, ast.Constant) and isinstance(op.value, str) and combines(op.value):
            return self.tile_elementwise_ein(base, node, op.value)
        if op is not None:
            return self.tile_reduction_ein(base, node)
        match node.args:
            case [ast.Constant(value=str() as text), other]:
                rhs = self.expr(other)
            case _:
                raise self.error(
                    node, 'Tile.ein takes its index string as a literal and one tile: `a.ein("m k, k n -> m n", b)`'
                )
        try:
            expression = parse(text)
            solve(expression, [base.shape, rhs.shape], None)
        except EinError as error:
            raise self.error(node, str(error)) from None
        left, right = expression.operands
        (shared,) = set(left.names) & set(right.names)
        lhs = base if left.names[1] == shared else self.swapped(base, node)
        rhs = rhs if right.names[0] == shared else self.swapped(rhs, node)
        rows = next(name for name in left.names if name != shared)
        product = self.fresh_product(lhs, rhs, node, "ein")
        return product if expression.output[0] == (rows,) else self.swapped(product, node)

    def tile_elementwise_ein(self, base: Expr, node: ast.Call, op: Elementwise) -> Expr:
        """The tile operator of two rank-2 tiles in a kernel: `a.ein("m n, n m -> m n", b, op="subtract")`.

        Their axes are named alike. A second tile in the other axis order is transposed as a view, and an output in the
        other order transposes the result; the host notation refuses a broadcast or a dropped axis by name."""
        match node.args:
            case [ast.Constant(value=str() as text), other]:
                rhs = self.expr(other)
            case _:
                raise self.error(
                    node,
                    "a tile elementwise `ein` takes its index string as a literal and one tile: "
                    '`a.ein("m n, m n -> m n", b, op="subtract")`',
                )
        if len(base.shape) != 2 or len(rhs.shape) != 2:
            raise self.error(
                node, "a tile elementwise `ein` takes rank-2 tiles: the rank-1 and rank-3 forms are not built"
            )
        try:
            expression = parse(text)
            solve(expression, [base.shape, rhs.shape], op)
        except EinError as error:
            raise self.error(node, str(error)) from None
        left, right = expression.operands
        aligned = rhs if right.names == left.names else self.swapped(rhs, node)
        result = self.binary(ELEMENTWISE_OPERATORS[op], base, aligned, node)
        return result if expression.output == tuple((name,) for name in left.names) else self.swapped(result, node)

    def swapped(self, tile: Expr, node: ast.AST) -> Expr:
        """The transpose of a rank-2 tile, the operand an orientation of `Tile.ein` needs."""
        rows, cols = tile.shape
        return Transpose(TileType(tile.dtype, (cols, rows)), tile, span=self.module.span(node))

    def product(self, node: ast.BinOp) -> Var:
        """`a @ b` outside `acc += a @ b`: the product in a fresh float32 tile, so `s = q @ kt` reads as algebra."""
        return self.fresh_product(self.expr(node.left), self.expr(node.right), node, "@")

    def fresh_product(self, lhs: Expr, rhs: Expr, node: ast.AST, spelling: str, start: Expr | None = None) -> Var:
        """The product of two rank-2 tiles in a new float32 tile, added to `start` when given. `spelling` is the
        operator named in its messages."""
        if not all(isinstance(o.type, TileType) and len(o.type.shape) == 2 for o in (lhs, rhs)):
            raise self.error(node, f"`{spelling}` needs two rank-2 tiles, got {lhs.type} and {rhs.type}")
        span = self.module.span(node)
        shape = (lhs.shape[0], rhs.shape[1])
        if start is not None and start.type != TileType(F32, shape):
            got = f"{start.type.dtype} {start.type.shape}" if isinstance(start.type, TileType) else f"{start.type}"
            raise self.error(node, f"`{spelling}` sums in f32: the accumulator is {got}, the product is f32 {shape}")
        acc = Var(TileType(F32, shape), self.fresh("product"), span=span)
        self.tiles[acc.name], self.tiled = acc, True
        init = Fill(TileType(F32, shape), value=zero_const(F32, span), span=span) if start is None else start
        self.out.append(TileAssign(acc, init, span=span))
        self.accumulate(node, acc, lhs, rhs, node)
        return acc

    def accumulate(self, node: ast.AST, acc: Expr, lhs: Expr, rhs: Expr, product: ast.AST) -> None:
        """Keep fp8 loads raw; widen mixed f16/bf16/f32 operands losslessly before instruction selection."""
        if not (isinstance(acc, Var) and isinstance(acc.type, TileType)):
            raise self.error(node, "the target of `+= a @ b` must be a tile variable")
        if not (
            isinstance(lhs.type, TileType)
            and isinstance(rhs.type, TileType)
            and len(lhs.type.shape) == len(rhs.type.shape) == 2
        ):
            raise self.error(product, f"`@` needs two rank-2 tiles, got {lhs.type} and {rhs.type}")
        (m, k), (k2, n) = lhs.type.shape, rhs.type.shape
        operands = (lhs.type.dtype, rhs.type.dtype)
        fp8 = all(d in FP8 for d in operands)
        if refused := next((d for d in operands if d in PRODUCT_REFUSED), None):
            refuse_product(refused, self.target, self.module.span(product))
        if fp8 and not (isinstance(lhs, TileLoad) and isinstance(rhs, TileLoad)):
            raise TargetError(
                "fp8 matrix product",
                self.target.arch,
                "fp8 matrix operands must be direct TileLoad operands; no fp8 expression decode exists",
                "load fp8 tiles directly or use f16 or bf16 operands",
                span=self.module.span(product),
            )
        wide = F64 in operands
        if wide and Feature.FLOAT64 not in self.target.features:
            raise TargetError(
                "`@` on float64 operands",
                self.target.arch,
                "the target has no float64 arithmetic, and a float64 product needs a float64 accumulator",
                "multiply in float32 (`.to(T.f32)` on both operands), or call lib.matmul, which takes float64 where "
                "its library has it",
                span=self.module.span(product),
            )
        if wide and operands != (F64, F64):
            raise TargetError(
                "`@` mixing float64 with another dtype",
                self.target.arch,
                f"a product takes two operands of one float dtype, and got {operands[0]} and {operands[1]}",
                "convert both operands to float64, or both to float32, with .to(...) before the product",
                span=self.module.span(product),
            )
        integer = all(d.is_int for d in operands)
        if not integer and any(d.is_int for d in operands):
            raise self.error(product, f"`@` mixes an integer with a float operand, got {operands[0]} and {operands[1]}")
        if not wide and not integer and any(d.kind is not Kind.FLOAT or d.bits > 32 for d in operands):
            raise self.error(product, f"`@` needs float operands of at most 32 bits, got {operands[0]}, {operands[1]}")
        if k != k2:
            raise self.error(product, f"inner dimensions of `@` differ: {lhs.type.shape} @ {rhs.type.shape}")
        product_dtype = F64 if wide else I32 if integer else F32
        if acc.type != TileType(product_dtype, (m, n)):
            raise self.error(
                node,
                f"the accumulator is {acc.type.dtype} {acc.type.shape}, the product is {product_dtype} ({m}, {n}); "
                "integer products accumulate in int32, and float products in float32",
            )
        if not fp8 and operands[0] != operands[1]:
            lhs, rhs = self.convert(product_dtype, lhs, product), self.convert(product_dtype, rhs, product)
        self.out.append(Accumulate(acc, lhs, rhs, span=self.module.span(node)))

    def stmt_If(self, node: ast.If) -> None:
        cond = self.mask(node.test)
        if isinstance(cond.type, TileType):
            self.select_arms(node, cond)
        elif isinstance(cond, Const):
            for statement in node.body if cond.value else node.orelse:
                self.stmt(statement)
        else:
            self.branch_arms(node, cond)

    def branch_arms(self, node: ast.If, cond: Expr) -> None:
        """An `if` on one runtime value: a branch, with the names each path leaves unbound after it.

        Both arms stay open until the branch is built, so a literal the first arm sets takes the type a value of the
        other arm gives it."""
        known, entry = set(self.env), dict(self.maybe_unbound)
        with self.under(cond):
            body = self.open_block(node.body)
        arms = [] if terminates(node.body) else [(dict(self.maybe_unbound), set(self.env))]
        # the else arm starts from the names before the `if`, and the names the then arm bound are unbound on its path
        self.maybe_unbound = {**entry, **{name: "branch" for name in set(self.env) - known}}
        with self.under(cond):
            orelse = self.open_block(node.orelse)
        if not terminates(node.orelse):
            arms.append((dict(self.maybe_unbound), set(self.env)))
        self.join_arms(known, arms, "branch")
        self.closed.extend((body, orelse))
        self.out.append(If(cond, tuple(body), tuple(orelse), span=self.module.span(node)))

    def select_arms(self, node: ast.If, cond: Expr) -> None:
        """An `if` on a tile: each name its arms assign takes the value of the arm its element picks.

        The pick is element by element, as `where` gives it.

        Both arms run for every element, the first and then the other from the values the names had before the
        `if`, so an arm only assigns names (`arm_names`). A name with a value on one path only, as one that a
        single arm binds, is unbound after the `if`, as after a scalar one. A function that returns in an arm is
        this case too, since its returns are assignments to one result name by the time it is captured
        (`branch_returns`)."""
        first, other = self.arm_names(node.body), self.arm_names(node.orelse)
        test = self.hold(cond, node.test, "_test")
        before = {name: self.held_name(name, node, "_before") for name in (*first, *other) if name in self.env}
        joined = [
            name for name in dict.fromkeys((*first, *other)) if name in before or (name in first and name in other)
        ]
        for statement in node.body:
            self.stmt(statement)
        chosen = {name: self.held_name(name, node, "_chosen") for name in joined}
        for statement in (*(self.named(name, held, node) for name, held in before.items()), *node.orelse):
            self.stmt(statement)
        for name in joined:
            picked = ast.IfExp(test, chosen[name], ast.Name(name, ast.Load()))
            self.stmt(self.named(name, picked, node))
        for name in {*first, *other}.difference(joined):  # bound on one path only, so unbound after the `if`
            self.maybe_unbound[name] = "branch"

    def held_name(self, name: str, node: ast.AST, prefix: str) -> ast.Name:
        """The value the variable `name` holds now, kept under a fresh name while it is assigned again."""
        current = ast.copy_location(ast.Name(name, ast.Load()), node)
        return self.hold(self.expr(current), node, prefix)

    @staticmethod
    def named(name: str, value: ast.expr, node: ast.AST) -> ast.Assign:
        """The statement `name = value`, written at `node`."""
        assign = ast.Assign([ast.Name(name, ast.Store())], value)
        return ast.fix_missing_locations(ast.copy_location(assign, node))

    def arm_names(self, arm: Sequence[ast.stmt]) -> list[str]:
        """The names an arm of an `if` on a tile assigns, in the order written, an inner `if` included."""
        found: list[str] = []
        for statement in arm:
            if isinstance(statement, ast.If):
                found.extend((*self.arm_names(statement.body), *self.arm_names(statement.orelse)))
            elif not isinstance(statement, ast.Pass):
                found.extend(self.arm_targets(statement))
        return found

    def arm_targets(self, statement: ast.stmt) -> list[str]:
        """The names one statement in an arm of a tile `if` assigns; any other statement is refused by name.

        A store, a raise or a loop would run for the elements of the other arm too, since both arms run for every
        element."""
        match statement:
            case ast.Assign(targets=[target]) | ast.AnnAssign(target=target) | ast.AugAssign(target=target):
                parts = target.elts if isinstance(target, ast.Tuple) else [target]
                if all(isinstance(part, ast.Name) for part in parts):
                    return [part.id for part in parts if isinstance(part, ast.Name)]
        raise self.error(
            statement,
            "an `if` on a tile selects values, so its arms only assign names: this statement would run for the "
            "elements of the other arm too; take one scalar test, or write the effect with a masked form outside "
            "the `if`",
        )

    @contextmanager
    def under(self, *conditions: Expr) -> Generator[None]:
        """Capture code that runs only where `conditions` hold, a branch condition or a loop bound: every collective
        called in it keeps them on its path, so a call that some threads skip is refused whatever form it takes."""
        self.guards.extend(conditions)
        try:
            with self.scope("branch"):
                yield
        finally:
            del self.guards[len(self.guards) - len(conditions) :]

    @contextmanager
    def loop_body(self, *, target: str | None = None, runs: bool = False) -> Generator[None]:
        """Capture the body of a runtime loop, which is captured once and runs once per pass. The names a pass binds are
        unbound after the loop unless `runs` says the loop always runs a pass (see `runs_a_pass`), and so is its
        `target`, the variable only a pass sets."""
        known, entry = set(self.env), dict(self.maybe_unbound)
        with self.scope("loop"):
            yield
        if not runs:
            self.join_arms(known, [(dict(self.maybe_unbound), set(self.env)), (entry, known)], "loop")
        if target is not None:
            self.maybe_unbound[target] = "target"

    @contextmanager
    def scope(self, kind: str) -> Generator[None]:
        """Capture code of a runtime `kind`, a branch or a loop body, which runs on one path or in one pass. A register
        sequence that it binds is an expression over that path's values, so it ends with the code, and no later
        statement may read it (`visit_Name`); see `refuse_rebound_sequence` for the sequences bound before it."""
        entry = dict(self.env)
        self.scopes.append((kind, entry))
        try:
            yield
        finally:
            self.scopes.pop()
            for name in [n for n, value in self.env.items() if n not in entry and isinstance(value, Seq)]:
                del self.env[name]
                self.ended_sequences[name] = kind

    def join_arms(self, known: set[str], arms: Sequence[tuple[dict[str, str], set[str]]], kind: str) -> None:
        """Set the names unbound after a runtime branch, loop or `try`. Each of `arms` is a path that falls through to
        the next statement, with the names unbound on it and the names bound at its end: a name the code binds stays
        bound only when every path binds it, and `kind` names the code that leaves it unbound on the others."""
        bound = set(self.env) - known
        unbound: dict[str, str] = {}
        for maybe, names in arms:
            for name, reason in maybe.items():
                unbound.setdefault(name, reason)
            for name in bound - names:
                unbound.setdefault(name, kind)
        self.maybe_unbound = unbound

    def stmt_Try(self, node: ast.Try) -> None:
        self.tries += 1
        if self.tries > MAX_TRY_DEPTH:
            raise self.error(node, f"try statements nest at most {MAX_TRY_DEPTH} deep; this one is depth {self.tries}")
        known, entry = set(self.env), dict(self.maybe_unbound)
        self.caught += bool(node.handlers)
        self.finalized += bool(node.finalbody) and not node.handlers
        body = self.block(node.body)  # captured in source order, so a local's first assignment types it, as in Python
        self.caught -= bool(node.handlers)
        self.finalized -= bool(node.finalbody) and not node.handlers
        after_body = dict(self.maybe_unbound)
        # a handler may start after any statement of the body, so the names the body binds are unbound in it
        raised = {**entry, **{name: "try" for name in set(self.env) - known}}
        arms: list[tuple[dict[str, str], set[str]]] = []
        handlers = []
        for handler in node.handlers:
            self.maybe_unbound = dict(raised)
            handlers.append(self.handler(handler))
            if not terminates(handler.body):
                arms.append((dict(self.maybe_unbound), set(self.env)))
        self.maybe_unbound = after_body
        orelse = self.block(node.orelse)
        if not terminates(node.body) and not terminates(node.orelse):
            arms.append((dict(self.maybe_unbound), set(self.env)))
        self.join_arms(known, arms, "try")
        self.finalizing.append(len(self.handling))
        final = self.block(node.finalbody)
        self.finalizing.pop()
        self.tries -= 1
        self.out.append(Try(body, tuple(handlers), orelse, final, span=self.module.span(node)))

    def stmt_TryStar(self, node: ast.TryStar) -> None:
        raise self.error(node, "group handling inside a kernel is a separate capability: `except*` is not admitted")

    def handler(self, node: ast.ExceptHandler) -> Handler:
        if node.type is None:
            raise self.error(node, "a bare `except:` is not admitted; name the exception classes it handles")
        self.handlers_captured = True
        names = node.type.elts if isinstance(node.type, ast.Tuple) else [node.type]
        classes = tuple(self.exception_class(name) for name in names)
        self.handling.append((node.name, len(self.frames)))
        body = self.block(node.body)
        self.handling.pop()
        return Handler(classes, node.name, body, span=self.module.span(node))

    def stmt_Raise(self, node: ast.Raise) -> None:
        match node.exc:
            case None:
                self.out.append(self.bare_raise(node))
            case ast.Name("NotImplementedError") | ast.Call(ast.Name("NotImplementedError")) if self.operations:
                raise self.native_only(node)
            case ast.Name(id=name) if (depth := self.handled(name)) is not None:
                self.out.append(self.reraise(node, depth))
            case ast.expr() as exc:
                self.out.append(self.new_error(node, exc))

    def call_native_only(self, node: ast.Call) -> NoReturn:
        """The call form of a body's raise: a target with no row refuses `native_only(name)` as the raise does."""
        raise self.body_without_row(node, "native_only")

    def call_intercepted_by_capture(self, node: ast.Call) -> NoReturn:
        """A body that capture lowers at its call: a target with no row refuses the call as a missing row does."""
        raise self.body_without_row(node, "intercepted_by_capture")

    def body_without_row(self, node: ast.Call, declaration: str) -> CaptureError:
        """A declared body that a call reaches on a target with no row: the refusal names the operation the user called.
        A declaration outside any operation body is a kernel's own call, so it is refused as that."""
        if not self.operations:
            return self.error(node, f"`{declaration}(...)` is the body of an operation: a kernel cannot call it")
        return self.native_only(node)

    def native_only(self, node: ast.AST) -> CaptureError:
        """The refusal of a declared body reached on a target with no row.

        It is the error a missing row raises, named after the outermost operation the user called; an inner operation
        that lacks the row is named as the reason. A call with Python numbers only has no row on any target, since a
        number has no type until a typed operand stands beside it, so that call is refused by that reason."""
        key = self.operations[-1][1]
        called, missing = self.operations[0][1].table, key.table
        numbers = [dtype for index, dtype in enumerate(key.operands) if index not in key.selectors]
        if numbers and all(dtype.is_py for dtype in numbers):
            reached = "is called" if missing is called else f"reaches {missing.name}"
            message = (
                f"`{called.name}` {reached} with Python numbers only, and a Python number has no type until a typed "
                "operand stands beside it. Instead: give one a type, as in T.f32(2.5)"
            )
            return self.error(node, message)
        refusal = missing.refuse_without_row(self.target)
        reason = refusal.reason if missing is called else f"{refusal.reason}, which {called.name} needs"
        return TargetError(called.name, self.target.arch, reason, refusal.instead, span=self.module.span(node))

    def bare_raise(self, node: ast.Raise) -> Reraise:
        """A bare `raise` re-raises the error of the innermost handler. Directly in a finally block it re-raises the
        error pending there first, as Python does, and with no handler around that block it raises RuntimeError when
        nothing is pending."""
        if node.cause is not None:
            raise self.error(node, "a re-raise takes no `from`: `raise e from x` raises a new error")
        span = self.module.span(node)
        if self.in_finally():
            empty = self.raise_site(RuntimeError, span, [(NO_ACTIVE_ERROR, ())])
            return Reraise(len(self.handling) or None, span=span, empty=empty)
        if not self.handling:
            raise self.error(node, "no active exception to re-raise: a bare `raise` must be inside an `except` handler")
        return Reraise(len(self.handling), span=span)

    def reraise(self, node: ast.Raise, depth: int) -> Reraise:
        """`raise e` re-raises the error that the handler at `depth` binds. Directly in a finally block Python links it
        to the error still pending there, which krn does not track, so it is refused: a bare `raise` keeps the error."""
        if self.in_finally():
            raise self.error(
                node,
                "`raise e` in a finally block is not admitted: Python links it to the error still pending there, "
                "which krn does not track; use a bare `raise` or raise a new error",
            )
        if node.cause is not None:
            raise self.error(node, "a re-raise takes no `from`: `raise e from x` raises a new error")
        return Reraise(depth, span=self.module.span(node))

    def in_finally(self) -> bool:
        """Whether the statement being captured sits in a finally block with no handler between it and that block."""
        return bool(self.finalizing) and self.finalizing[-1] == len(self.handling)

    def new_error(self, node: ast.Raise, exc: ast.expr) -> Raise:
        """`raise C` or `raise C(args)`, linked to the handled error by `from e`, by `from None`, or by context."""
        if isinstance(exc, ast.Call):
            if exc.keywords or any(isinstance(argument, ast.Starred) for argument in exc.args):
                raise self.error(exc, f"`{ast.unparse(exc)}`: {PAYLOAD_RULE}")
            callee, arguments = exc.func, exc.args
        else:
            callee, arguments = exc, []
        cls = self.exception_class(callee)
        chain, cause = self.chain(node.cause)
        payloads = [self.payload(argument) for argument in arguments]
        return self.raise_site(cls, self.module.span(node), payloads, chain, cause)

    def handled(self, name: str) -> int | None:
        """The nesting depth of the innermost enclosing handler of this function that binds name, the outermost being
        1. A helper expanded inside a handler has its own locals, so the handler's name does not reach it."""
        for depth in range(len(self.handling), 0, -1):
            bound, frame = self.handling[depth - 1]
            if bound == name and frame == len(self.frames):
                return depth
        return None

    def chain(self, node: ast.expr | None) -> tuple[Chain, int | None]:
        """How a raise links to the error it handles: as its context, as its cause (`from e`), or not at all."""
        if node is None:
            return Chain.CONTEXT, None
        if isinstance(node, ast.Constant) and node.value is None:
            return Chain.NONE, None
        if isinstance(node, ast.Name) and (depth := self.handled(node.id)) is not None:
            return Chain.CAUSE, depth
        raise self.error(node, "`from` takes the name bound by an enclosing `except` handler, or None")

    def payload(self, node: ast.expr) -> Payload:
        """One argument of a raise: a constant str is text, an f-string is a message over its scalars, else a scalar."""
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
        self,
        cls: type[BaseException],
        span: Span,
        payloads: Sequence[Payload],
        chain: Chain = Chain.CONTEXT,
        cause: int | None = None,
        generated: bool = False,
    ) -> Raise:
        """The raise of cls at span: its site registered once, one tag per argument and one value per scalar word."""
        values = tuple(value for _, found in payloads for value in found)
        if (slots := current_settings().errors.slots) < len(values):
            raise CaptureError(
                span,
                f"this raise passes {len(values)} scalar words, more than errors.slots={slots} allows; "
                "raise the setting or pass fewer values",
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
        return Raise(site=site, values=values, chain=chain, cause=cause, span=span, generated=generated)

    def guard(
        self, cond: Expr, cls: type[BaseException], span: Span, *args: Expr | str | Payload, generated: bool = False
    ) -> If:
        """`if cond: raise cls(*args)`, how a check fails; an argument is a scalar, constant text, or a payload of
        `payload()` (an f-string message with its values). `generated` marks a check the compiler wrote for an
        operation, which may be deferred under a barrier (Rule 5 of #error-barriers); an `assert` is not generated."""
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
        """The failure transport of the kernel, or None when no raise was captured, so nothing in it can fail."""
        if not len(self.errors):
            return None
        slots = slots_for(self.handlers_captured, current_settings().errors.slots)
        return ProgramErrors(kernel=name, classes=self.error_classes, sites=self.errors, slots=slots, tiled=self.tiled)

    def exception_class(self, node: ast.expr) -> type[BaseException]:
        """The exception class a handler names: one the kernel's module defines or imports, else a builtin."""
        if not isinstance(node, ast.Name):
            raise self.error(node, f"`{ast.unparse(node)}` is not a class name; import the class by name")
        found = self.classes.get(node.id) or getattr(builtins, node.id, None)
        if not (isinstance(found, type) and issubclass(found, BaseException)):
            raise self.error(
                node, f"cannot resolve exception class {node.id}; import it at module level of the kernel's file"
            )
        if found is BaseException:
            raise self.error(node, "`except BaseException` is not admitted; name the exception classes it handles")
        if (reason := self.error_classes.device_reason(found)) is not None:
            raise self.error(node, f"exception class {node.id} cannot be raised on a device: {reason.text}")
        return found

    def stmt_Match(self, node: ast.Match) -> None:
        subject = (
            TargetVal(self.target)
            if isinstance(node.subject, ast.Name) and node.subject.id == "target"
            else self.binding(node.subject)
        )
        if isinstance(subject, Seq):
            raise self.error(
                node.subject,
                f"`{ast.unparse(node.subject)}` is a register sequence: unpack it with `a, b = ...` and match "
                "the parts",
            )
        if isinstance(subject, Expr) and not isinstance(subject, Const):
            self.runtime_match(node, subject)
            return
        if not isinstance(subject, Const | TypeVal | Auto | TargetVal | EnumVal):
            raise self.error(
                node.subject,
                "match needs a capture-time subject "
                "(known at capture: a target fact, a dtype, a `Const` field or a literal), "
                f"got the runtime value `{ast.unparse(node.subject)}`; use `if` for a runtime value",
            )
        for case in node.cases:
            captures: dict[str, Binding] = {}
            if not self.match_pattern(case.pattern, subject, captures):
                continue
            with self.bindings(captures):
                if case.guard is not None:
                    guard = self.condition(case.guard)
                    if not isinstance(guard, Const):
                        raise self.needs_constant(case.guard, guard, "a match guard")
                    if not guard.value:
                        continue
                for statement in case.body:
                    self.stmt(statement)
            return

    def runtime_match(self, node: ast.Match, subject: Expr) -> None:
        """A `match` on a runtime integer or bool: the subject is evaluated once, and the arms are an `if` chain whose
        first matching arm runs."""
        kind = element_dtype(subject.type)
        if not (kind.is_int or kind == PY_INT):
            raise self.error(
                node.subject,
                f"match on a runtime value needs an integer or u1 subject, got {subject.type}",
            )
        held = self.expr(self.hold(subject, node.subject, "_subject"))
        self.out.extend(self.match_arms(held, node.cases, node))

    def match_arms(self, subject: Expr, cases: Sequence[ast.match_case], node: ast.Match) -> tuple[Stmt, ...]:
        """The arms from the first on, as nested `if`s: the else of each holds the arms after it. A guard is evaluated
        only once its pattern matched, and the names a pattern captures are bound while its guard and body are read."""
        if not cases:
            return ()
        case, rest = cases[0], cases[1:]
        captures: dict[str, Binding] = {}
        pattern = self.runtime_pattern(case.pattern, subject, captures)
        known, entry = set(self.env), dict(self.maybe_unbound)
        with self.bindings(captures):
            test = pattern
            if case.guard is not None:
                if pattern is None:
                    test = self.condition(case.guard)
                else:
                    key = self.fresh("_matched")
                    self.env[key] = pattern
                    both = ast.BoolOp(ast.And(), [ast.Name(key, ast.Load()), case.guard])
                    guarded = ast.fix_missing_locations(ast.copy_location(both, case.guard))
                    test = self.condition(guarded, case.guard)
            if test is None:
                if rest:
                    raise self.error(rest[0].pattern, "a `case` after an irrefutable pattern is unreachable")
                return self.block(case.body)
            with self.under(test):
                body = self.block(case.body)
            arms = [] if terminates(case.body) else [(dict(self.maybe_unbound), set(self.env))]
        # the arms after this one, and the no-match path, start with the names this arm bound unbound
        self.maybe_unbound = {**entry, **{name: "branch" for name in set(self.env) - known}}
        orelse = self.match_arms(subject, rest, node)
        arms.append((dict(self.maybe_unbound), set(self.env)))
        self.join_arms(known, arms, "branch")
        return (If(test, body, orelse, span=self.module.span(node)),)

    def match_pattern(self, pattern: ast.pattern, subject: Binding, captures: dict[str, Binding]) -> bool:
        match pattern:
            case ast.MatchValue(value=ast.Constant(value=str())):
                raise self.error(
                    pattern,
                    f"a string pattern is not supported in a capture-time match; supported: {MATCH_FORMS}",
                )
            case ast.MatchValue(value=value):
                expected = self.binding(value)
                if isinstance(subject, EnumVal):
                    if not isinstance(expected, EnumVal):
                        enum = type(subject.member).__name__
                        raise self.error(
                            pattern,
                            f"`case {ast.unparse(value)}` is not a member of {enum}: the match subject is a {enum} "
                            f"member, so each case names one. Instead: write `case {enum}.<NAME>:` or `case _:`",
                        )
                    return subject.member is expected.member
                if isinstance(subject, Const) and isinstance(expected, Const):
                    return subject.value == expected.value
                if isinstance(subject, TypeVal) and isinstance(expected, TypeVal):
                    return subject.dtype == expected.dtype
                return isinstance(subject, Auto) and isinstance(expected, Auto)
            case ast.MatchSingleton(value=value):
                return isinstance(subject, Const) and subject.value is value
            case ast.MatchAs(pattern=inner, name=name):
                if inner is not None and not self.match_pattern(inner, subject, captures):
                    return False
                if name is not None:
                    captures[name] = subject
                return True
            case ast.MatchOr(patterns=patterns):
                for alternative in patterns:
                    candidate: dict[str, Binding] = {}
                    if self.match_pattern(alternative, subject, candidate):
                        captures.update(candidate)
                        return True
                return False
            case ast.MatchClass(cls=cls, patterns=[], kwd_attrs=[], kwd_patterns=[]):
                family = self.module.evaluate(cls)
                if isinstance(subject, TargetVal) and isinstance(family, type) and issubclass(family, Target):
                    return isinstance(subject.target, family)
        raise self.error(
            pattern,
            f"unsupported pattern `{ast.unparse(pattern)}` in a capture-time match; supported: {MATCH_FORMS}",
        )

    def runtime_pattern(self, pattern: ast.pattern, subject: Expr, captures: dict[str, Binding]) -> Expr | None:
        """The test of a pattern on a runtime subject, or None for a pattern that always matches. A name the pattern
        binds is the subject itself, recorded in `captures`."""
        span = self.module.span(pattern)
        match pattern:
            case ast.MatchValue(value=value):
                expected = self.binding(value)
                if not isinstance(expected, Const) or not isinstance(expected.value, int | bool):
                    raise self.error(
                        pattern,
                        f"a runtime `match` arm takes an integer or bool literal, got `{ast.unparse(value)}`",
                    )
                return self.binary(Op.EQ, subject, expected, pattern)
            case ast.MatchSingleton(value=bool(value)):
                return self.binary(Op.EQ, subject, Const(U1, value, span=span), pattern)
            case ast.MatchAs(pattern=None, name=None):
                return None
            case ast.MatchAs(pattern=inner, name=name):
                test = None if inner is None else self.runtime_pattern(inner, subject, captures)
                if name is not None:
                    captures[name] = subject
                return test
            case ast.MatchOr(patterns=patterns):
                tests = [self.runtime_pattern(alternative, subject, captures) for alternative in patterns]
                alternatives = [test for test in tests if test is not None]
                if len(alternatives) < len(tests):
                    return None
                combined = alternatives[0]
                for test in alternatives[1:]:
                    combined = self.binary(Op.LOR, combined, test, pattern)
                return combined
        raise self.error(
            pattern,
            f"unsupported pattern `{ast.unparse(pattern)}` in a runtime match; supported: integer and bool literals, "
            "`|`, `as` and `_`",
        )

    @contextmanager
    def bindings(self, names: dict[str, Binding]) -> Generator[None]:
        """Bind the names a pattern captures while the block runs, and restore the names they shadow after it."""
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

    def prove_bounded(self, node: ast.While) -> None:
        """Refuse a `while` loop whose source does not prove a bound, naming the reason and the loop forms admitted."""
        integers = frozenset(
            name
            for name, value in self.env.items()
            if isinstance(value, Var) and isinstance(value.type, Dtype) and (value.type.is_int or value.type == PY_INT)
        )
        if (reason := unbounded_reason(node.test, node.body, integers)) is not None:
            raise self.error(
                node,
                f"`while` loop has no proven bound: {reason}; step an integer counter by one toward a bound the body "
                "keeps, or use `for i in range(...)` for a fixed count",
            )

    def stmt_While(self, node: ast.While) -> None:
        if node.orelse:
            self.loop_else(node)
        else:
            self.while_loop(node, None)

    def while_loop(self, node: ast.While, leave: str | None) -> None:
        """The test runs on every pass. A call in it expands into statements, which would run once before the loop, so
        they run again at the end of each pass and leave their result in a flag that the loop tests. The loop must
        prove a bound from its source first, since an unbounded loop would never reach the target. `leave` is the flag
        of a `while ... else` whose `break` ends the loop."""
        self.prove_bounded(node)
        leaving = self.leaving(node, leave)
        source = node.body if leaving is None else leaving.body(node.body, node)
        test_source = node.test if leaving is None else leaving.test(node.test)
        span, before = self.module.span(node), len(self.out)
        test = self.condition(test_source)
        if len(self.out) == before:
            with self.under(test), self.loop_body():
                body = self.block(source)
            self.out.append(While(test, body, span=span))
            return
        flag = self.declare(self.fresh("while_test"), U1, node)
        self.out.append(Assign(flag, test, span=span))
        saved, self.out = self.out, []
        with self.under(flag), self.loop_body():
            for statement in source:
                self.stmt(statement)
        self.out.append(Assign(flag, self.condition(test_source), span=span))
        body, self.out = self.out, saved
        self.closed.append(body)
        self.out.append(While(flag, tuple(body), span=span))

    def leaving(self, node: ast.For | ast.While, leave: str | None) -> loop_exits.Leaving | None:
        """The flags of a loop whose body leaves a pass or the loop early, or None when it has no such exit. `leave`
        is the `stop` flag of a `for ... else` that holds the loop's `break`, declared before the loop."""
        found = list(loop_exits.exits(node.body))
        if leave is not None:
            return loop_exits.Leaving(skip=self.fresh("_skip"), stop=leave, breaks=True)
        if not found:
            return None
        breaks = any(isinstance(exit_, ast.Break) for exit_ in found)
        stop = self.fresh("_leave")
        if breaks:
            self.synthetic([ast.Assign([ast.Name(stop, ast.Store())], ast.Constant(False))], node)
        return loop_exits.Leaving(skip=self.fresh("_skip"), stop=stop, breaks=breaks)

    def refuse_exits(self, node: ast.For, loop: str, *, continues: bool) -> None:
        """Refuse a `break` (and a `continue` when `continues`) in a loop kind that cannot end early, at its statement.
        `loop` names the kind and says why it cannot."""
        for exit_ in loop_exits.exits(node.body):
            if continues or isinstance(exit_, ast.Break):
                word = "break" if isinstance(exit_, ast.Break) else "continue"
                raise self.error(exit_, f"`{word}` is not supported in {loop}")

    def stmt_Break(self, node: ast.Break) -> None:
        raise self.exit_outside(node, "break")

    def stmt_Continue(self, node: ast.Continue) -> None:
        raise self.exit_outside(node, "continue")

    def exit_outside(self, node: ast.stmt, word: str) -> CaptureError:
        """A `break` or `continue` that no loop rewrote: it is outside every loop, or inside a `try` the loop holds."""
        if self.tries:
            return self.error(
                node,
                f"`{word}` inside a `try` statement is not supported; set a flag and leave the loop after the `try`",
            )
        return self.error(node, f"`{word}` outside a loop")

    def pass_loop(self, test: ast.expr, body: Sequence[ast.stmt], node: ast.For) -> None:
        """A `while` over a counter the loop holds, so its bound comes from the loop and no proof is read."""
        condition = self.condition(test)
        with self.under(condition), self.loop_body():
            statements = self.block(body)
        self.out.append(While(condition, statements, span=self.module.span(node)))

    def emit_yield(self, node: ast.Yield) -> None:
        """At a `yield` of an inlined generator: bind the loop's names to the values and run the loop's body here."""
        consumer = self.consumer
        if consumer is None or node.value is None:
            raise self.error(
                node,
                "`yield` needs a value, and a `for` loop or `sum(...)` that iterates the generator",
            )
        parts = node.value.elts if isinstance(node.value, ast.Tuple) else None
        value = Seq(tuple(self.element(part) for part in parts), "tuple") if parts else self.binding(node.value)
        if value is None:
            raise self.error(node, "a generator must yield a value")
        saved = (self.env, self.module, self.consumer, self.types, self.frames, self.maybe_unbound)
        self.env, self.module, self.consumer, self.types = (
            consumer.env,
            consumer.module,
            consumer.outer,
            consumer.types,
        )
        self.frames = list(consumer.frames)
        self.maybe_unbound = dict(consumer.unbound)
        try:
            self.unpack(consumer.target, value, consumer.target)
            for statement in consumer.body:
                self.stmt(statement)
        finally:
            self.env, self.module, self.consumer, self.types, self.frames, self.maybe_unbound = saved

    def generator_of(self, call: ast.expr) -> tuple[Module, ast.FunctionDef, StructVal | None] | None:
        """The generator function (or struct method) that `call` calls, if it is one."""
        if not isinstance(call, ast.Call):
            return None
        func = call.func
        if isinstance(func, ast.Name) and func.id not in self.env and (found := self.module.lookup(func.id)):
            module, fn = found
            if isinstance(fn, ast.FunctionDef) and any(isinstance(n, ast.Yield) for n in ast.walk(fn)):
                return module, fn, None
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id in self.env:
            owner = self.env[func.value.id]
            if isinstance(owner, StructVal) and func.attr in owner.definition.methods:
                method = owner.definition.methods[func.attr]
                if any(isinstance(n, ast.Yield) for n in ast.walk(method)):
                    return owner.definition.module, method, owner
        return None

    def items_over_tensor(self, call: ast.Call) -> ast.Call:
        """`items(x)` over a parameter or field `x` of rank 1 to 3 counts each axis of it: `items(x)` is
        `items(x.shape[0])` and `for i, j in items(x)` is `items(x.shape[0], x.shape[1])`. Any other argument is
        returned as it is."""
        if len(call.args) != 1 or call.keywords or not isinstance(call.args[0], ast.Name | ast.Attribute):
            return call
        if not isinstance(value := self.binding(call.args[0]), TensorVal):
            return call
        rank = value.ref.type.rank
        if not 1 <= rank <= 3:
            raise self.error(
                call, f"items(x) takes a tensor of rank 1 to 3, and `{ast.unparse(call.args[0])}` has rank {rank}"
            )
        counts: list[ast.expr] = [
            ast.Subscript(
                value=ast.Attribute(value=copy.deepcopy(call.args[0]), attr="shape", ctx=ast.Load()),
                slice=ast.Constant(axis),
                ctx=ast.Load(),
            )
            for axis in range(rank)
        ]
        return ast.fix_missing_locations(ast.copy_location(ast.Call(call.func, counts, []), call))

    def items(self, node: ast.For, call: ast.Call) -> None:
        """`for i in items(n)`: the items of this thread, a grid-stride loop whose index is typed like `n`. The tuple
        form, `for b, c in items(n, m)`, is the same loop over the row-major flat index of the pairs, with each name
        read from it by `//` and `%`, so every pair is one item and the launch counts `n * m` items. `items(x)` over a
        tensor counts its axes, as `items_over_tensor` states."""
        call = self.items_over_tensor(call)
        targets = node.target.elts if isinstance(node.target, ast.Tuple) else [node.target]
        names = [target.id for target in targets if isinstance(target, ast.Name)]
        if not call.args or call.keywords or len(names) != len(targets) or len(names) != len(call.args):
            raise self.error(
                node,
                "a loop over the items of a thread is `for i in items(n):`, or `for i, j in items(n, m):` with one "
                "name for each count",
            )
        if self.owned:
            raise self.error(
                node,
                "a nested `items(n)` loop gives each pair of items to one thread only when their indices share an "
                "owner, so most pairs are never written; loop the inner axis with `range`, or flatten the pairs into "
                "one `items(n * m)` loop with `//` and `%`",
            )
        span = self.module.span(node)
        counts = [self.expr(argument) for argument in call.args]
        for argument, count in zip(call.args, counts, strict=True):
            if not (element_dtype(count.type).is_int or element_dtype(count.type) == PY_INT):
                raise self.error(argument, f"`items(n)` needs an integer count, got {count.type}")
        dtype = I64  # a launch keeps every extent below 2**62, so the index and its advance never leave 64 bits
        bindings: list[tuple[Var, Expr]] = []
        sized = [self.coerce(count, dtype, node) for count in counts]
        if len(counts) == 1:
            total, index = counts[0], self.declare(names[0], dtype, node)
        else:
            total, index = _product(sized, span), self.declare(FLAT_INDEX, dtype, node)
            for name, part in zip(names, _parts(index, sized, span), strict=True):
                bindings.append((self.declare(name, dtype, node), part))

        def geometry(path: str) -> Expr:
            return self.convert(dtype, self.intrinsic(path, [], call), call)

        stride = geometry("grid.num_threads")
        gridded = len(counts) == 2 and self.target.grid_items
        self.item_loops.append((total, index))
        self.item_grids.append((tuple(sized), self.item_run) if gridded else ((), 1))
        if names == [WHOLE_ARRAY_INDEX]:
            self.exact_items.add(index.name)
        self.out.append(Assign(index, geometry("grid.thread_rank"), span=span))
        # the index stays below the count, so index plus stride stays in i64 and the advance needs no check
        advance: Stmt = Assign(index, Binary(dtype, Op.WADD, index, stride, span=span), span=span)
        # a thread of the gridded form walks its run one index at a time
        step: Stmt = Assign(index, Binary(dtype, Op.WADD, index, Const(dtype, 1, span=span), span=span), span=span)
        bind = tuple(Assign(var, part, span=span) for var, part in bindings)
        grid = self.grid_pair(index, total, sized, bindings, call) if gridded else None
        # the gridded form ends a thread's loop at the end of its run, which is the count for any other launch
        runs = grid is None and self.target.contiguous_items
        count = self.coerce(total, dtype, node)
        stop = self.item_stop(index, count, stride, node) if runs else count if grid is None else grid[2]
        condition = Binary(U1, Op.LT, index, stop, span=span)
        leaving, source = self.leaving(node, None), node.body
        if leaving is not None:
            source = leaving.body(node.body, node)
            if leaving.breaks:
                keep = Unary(U1, Op.NOT, self.expr(ast.Name(leaving.stop, ast.Load())), span=span)
                condition = Binary(U1, Op.LAND, keep, condition, span=span)
                advance, step = If(keep, (advance,), (), span=span), If(keep, (step,), (), span=span)
        outer, self.owned = self.owned, self.owned | {index.name, *(var.name for var, _ in bindings)}
        with self.under(condition), self.loop_body():
            body = self.block(source)
        self.owned = outer
        cut = self.cut_run(index, stop, body, node) if runs and isinstance(stop, Var) and leaving is None else None
        body = body if cut is None else cut[0]
        divided = While(condition, (*bind, *body, step if runs else advance), span=span, items=index)
        if grid is None:
            self.out.extend((divided, *(() if cut is None else cut[1])))
            return
        # two loops, not one loop that chooses its names: a compiler flattens such a choice and divides in both
        on_grid, pair, _ = grid
        read = While(condition, (*pair, *body, step), span=span, items=index)
        self.out.append(If(on_grid, (read,), (divided,), span=span))

    def cut_run(
        self, index: Var, limit: Var, body: Sequence[Stmt], node: ast.For
    ) -> tuple[tuple[Stmt, ...], tuple[Stmt, ...]] | None:
        """Take the bound checks of the item out of the body of its loop: None where the body has none to take.

        A check of the loop's own item against the extent of a tensor, at the top of the body, fails for every item
        from that extent on. So the run stops at the extent (`limit` is lowered before the loop, where this appends
        the statements), no pass tests the bound, and the failure follows the loop where the run was cut: it names
        the first item past the extent, as the check in the loop did, after the items before it have run. A check
        under a branch stays in the loop, since its branch may never run for those items. Returns the body without
        the checks and the statements that follow the loop."""
        found = [check for statement in body if (check := self.item_check(statement, index)) is not None]
        if not found:
            return None
        span = self.module.span(node)
        full = self.declare(f"{index.name}.full", I64, node)
        self.out.append(Assign(full, limit, span=span))
        tails: list[Stmt] = []
        for failing, beyond in found:
            extent = self.coerce(beyond.rhs, I64, node)
            nearer = Select(I64, Binary(U1, Op.LT, limit, extent, span=span), limit, extent, span=span)
            self.out.append(Assign(limit, nearer, span=span))
            missed = Binary(U1, Op.LAND, Binary(U1, Op.LT, index, full, span=span), beyond, span=span)
            tails.append(If(missed, failing.then, (), span=failing.span))
        taken = [failing for failing, _ in found]
        return tuple(statement for statement in body if statement not in taken), tuple(tails)

    @staticmethod
    def item_check(statement: Stmt, index: Var) -> tuple[If, Binary] | None:
        """A generated bound check of the item `index` against a tensor's extent, with its test `index >= extent`,
        where `statement` is that check and the extent does not change in the loop; None for any other statement."""
        match statement:
            case If(
                cond=Binary(op=Op.LOR, rhs=Binary(op=Op.GE, lhs=lhs, rhs=Dim() | Const()) as beyond),
                then=(Raise(generated=True),),
                orelse=(),
            ) if lhs == index:
                return statement, beyond
        return None

    def item_stop(self, index: Var, count: Expr, threads: Expr, node: ast.For) -> Var:
        """Move `index` to the first item of its thread's run and return the local its loop stops at, on a target
        whose threads walk consecutive items (`Target.contiguous_items`).

        The count is cut into one run a thread, ceil(count / threads) long, the last ones short or empty: a thread
        walks from its rank times that length to the end of its run or of the count. Any launch covers each index
        once, as the grid-stride walk does, and the loop is one a compiler runs in SIMD lanes."""
        span = self.module.span(node)
        run, limit = (self.declare(f"{index.name}.{name}", I64, node) for name in ("run", "limit"))
        spread = Binary(
            I64, Op.WADD, count, Binary(I64, Op.WSUB, threads, Const(I64, 1, span=span), span=span), span=span
        )
        self.out.append(Assign(run, Binary(I64, Op.DIV, spread, threads, span=span), span=span))
        self.out.append(Assign(index, Binary(I64, Op.WMUL, index, run, span=span), span=span))
        end = Binary(I64, Op.WADD, index, run, span=span)
        within = Binary(U1, Op.LT, end, count, span=span)
        self.out.append(Assign(limit, Select(I64, within, end, count, span=span), span=span))
        return limit

    @property
    def item_run(self) -> int:
        """The second indices one thread of a gridded `items(n, m)` loop walks: the setting or the target's."""
        return current_settings().schedule.item_run or self.target.item_run

    def grid_pair(
        self, index: Var, total: Expr, counts: Sequence[Expr], bindings: Sequence[tuple[Var, Expr]], call: ast.Call
    ) -> tuple[Var, tuple[Stmt, ...], Var]:
        """The names of an `items(n, m)` loop read from the grid, where integer division runs in software.

        Returns the flag that says the launch is that grid, the statements that bind the names in a pass, and the
        local a thread's loop stops at. When the launch is the grid `space.geometry` gives the loop, one row of blocks
        for each first index and blocks along x whose threads each cover `item_run` second indices, a thread reads its
        row and its first column from its coordinates: its flat index starts at that pair and stops `item_run` later
        or at the end of the row, and both are the count when its column is past `m`. Any other launch keeps the flat
        index, its `//` and `%`, and the count as its stop."""
        span = self.module.span(call)

        def coordinate(path: str) -> Expr:
            return self.convert(I64, self.intrinsic(path, [], call), call)

        def binary(dtype: Dtype, op: Op, lhs: Expr, rhs: Expr) -> Expr:
            return Binary(dtype, op, lhs, rhs, span=span)

        rows, cols = counts
        names = ("", ".row", ".col", ".base", ".limit")
        on_grid, row, col, base, limit = (
            self.declare(f"{ITEM_GRID}{name}", I64 if name else U1, call) for name in names
        )
        run = Const(I64, self.item_run, span=span)
        block = coordinate("block.num_threads")
        one_row_each = binary(U1, Op.EQ, coordinate("grid.dim.y"), rows)
        one_layer = binary(U1, Op.EQ, coordinate("grid.dim.z"), Const(I64, 1, span=span))
        reach = binary(I64, Op.WMUL, binary(I64, Op.WMUL, coordinate("grid.dim.x"), block), run)
        thread = binary(
            I64, Op.WADD, binary(I64, Op.WMUL, coordinate("block.index.x"), block), coordinate("block.thread_rank")
        )
        pair, row_end = binary(I64, Op.WADD, base, col), binary(I64, Op.WADD, base, cols)
        run_end = binary(I64, Op.WADD, pair, run)
        inside = binary(U1, Op.LAND, on_grid, binary(U1, Op.LT, col, cols))
        stop = Select(I64, binary(U1, Op.LT, run_end, row_end), run_end, row_end, span=span)
        gridded = binary(U1, Op.LAND, binary(U1, Op.LAND, one_row_each, one_layer), binary(U1, Op.GE, reach, cols))
        self.out += [
            Assign(on_grid, gridded, span=span),
            Assign(row, coordinate("block.index.y"), span=span),
            Assign(col, binary(I64, Op.WMUL, thread, run), span=span),
            Assign(base, binary(I64, Op.WMUL, row, cols), span=span),
            Assign(
                index, Select(I64, on_grid, Select(I64, inside, pair, total, span=span), index, span=span), span=span
            ),
            Assign(limit, Select(I64, inside, stop, total, span=span), span=span),
        ]
        (first, _), (second, _) = bindings
        column = binary(I64, Op.WSUB, index, base)
        return on_grid, (Assign(first, row, span=span), Assign(second, column, span=span)), limit

    def loop_else(self, node: ast.For | ast.While) -> None:
        """The `else` clause runs when the loop ends without a `break`, and a loop that runs no pass runs it too. The
        loop is captured without the clause, and the clause follows it, guarded by the loop's `stop` flag when the
        body has a `break`."""
        if isinstance(node, ast.For) and isinstance(node.iter, ast.Call):
            name = getattr(self.module.sketch(node.iter.func), "__name__", None)
            if name == "items":
                raise self.error(node, "`else` on `items(n)` would run once per thread; put the code after the loop")
            if name in ("pipelined", "chunks"):
                raise self.error(node, f"`else` on `{name}(...)` is not supported; put the code after the loop")
        leaving = self.leaving(node, None)
        breaks = leaving is not None and leaving.breaks
        leave = leaving.stop if leaving is not None and breaks else None
        if isinstance(node, ast.For):
            self.for_loop(ast.copy_location(ast.For(node.target, node.iter, node.body, []), node), leave)
        else:
            self.while_loop(ast.copy_location(ast.While(node.test, node.body, []), node), leave)
        if leaving is not None and breaks:
            self.synthetic(leaving.unless_stopped(node.orelse, node), node)
        else:
            for statement in node.orelse:
                self.stmt(statement)

    def stmt_For(self, node: ast.For) -> None:
        if node.orelse:
            self.loop_else(node)
        else:
            self.for_loop(node, None)

    def for_loop(self, node: ast.For, leave: str | None) -> None:
        """Capture a `for` loop of a form a kernel admits. `leave` is the `stop` flag of a `for ... else` whose `break`
        ends the loop, and each form that cannot end early refuses its `break` at the statement."""
        loop = node.iter
        if isinstance(loop, ast.Call) and getattr(self.module.sketch(loop.func), "__name__", None) == "pipelined":
            self.refuse_exits(
                node, "a `pipelined` loop (each tile is one pass of the target's pipeline)", continues=True
            )
            self.pipelined(node, loop)
            return
        if isinstance(loop, ast.Call) and getattr(self.module.sketch(loop.func), "__name__", None) == "chunks":
            self.refuse_exits(node, "a `chunks` loop (each tile is one pass of the loop)", continues=True)
            self.chunks(node, loop)
            return
        if isinstance(loop, ast.Call) and getattr(self.module.sketch(loop.func), "__name__", None) == "items":
            self.items(node, loop)
            return
        if self.sequence_candidate(loop):
            self.refuse_exits(
                node,
                "a loop over a register sequence (its body is copied for each item); loop with `range` and index the "
                "sequence",
                continues=False,
            )
            leaving = self.leaving(node, leave)
            source = node.body if leaving is None else leaving.body(node.body, node)
            for item in self.compile_sequence(loop).items:
                self.unpack(node.target, item, node.target, unrolled=True)
                for statement in source:
                    self.stmt(statement)
            return
        if (generator := self.generator_of(loop)) is not None:
            self.refuse_exits(
                node,
                "a loop over a generator (its body is expanded at each `yield`); loop with `range` and index the data",
                continues=False,
            )
            module, fn, owner = generator
            assert isinstance(loop, ast.Call)
            leaving = self.leaving(node, leave)
            source = node.body if leaving is None else leaving.body(node.body, node)
            known, entry = set(self.env), dict(self.maybe_unbound)
            consumer = Consumer(
                self.env,
                self.module,
                self.types,
                node.target,
                source,
                self.consumer,
                tuple(self.frames),
                dict(self.maybe_unbound),
            )
            self.inline(module, fn, loop, owner, consumer)
            self.join_arms(known, [(entry, known)], "loop")  # a generator may yield nothing, so its body may not run
            return
        if isinstance(loop, ast.Call):
            name = dotted(loop.func)
            if name == "enumerate":
                args = self.arguments(loop, ("iterable",), ("start",))
                if not isinstance(node.target, ast.Tuple) or len(node.target.elts) != 2:
                    raise self.error(
                        node.target,
                        "a runtime enumerate loop needs a two-tuple target `(index, value)`",
                    )
                index, inner = node.target.elts
                counter = self.fresh("_enumerate")
                self.assigned[counter] = 2
                iterable = self.held_iterable(args["iterable"])
                start = self.expr(args["start"]) if "start" in args else Const(PY_INT, 0, span=self.module.span(node))
                self.assign_name(counter, self.coerce(start, I64, node), node, self.module.span(node))
                body = [
                    ast.Assign([index], ast.Name(counter, ast.Load())),
                    ast.AugAssign(ast.Name(counter, ast.Store()), ast.Add(), ast.Constant(1)),
                    *node.body,
                ]
                inner_loop = ast.copy_location(ast.For(inner, iterable, body, []), node)
                self.for_loop(ast.fix_missing_locations(inner_loop), leave)
                return
            if name in ("reversed", "zip"):
                if name == "reversed":
                    args = self.arguments(loop, ("sequence",))
                    strides = [self.reverse_stride(self.iteration_stride(args["sequence"]), node)]
                    self.stride_loop(node, strides, leave=leave)
                else:
                    self.zip_keywords(loop)
                    if any(self.generator_of(a) is not None for a in loop.args):
                        raise self.error(
                            loop,
                            "`zip` cannot step a generator method in lockstep "
                            "(its body is inlined where it yields): use `enumerate(generator)`, "
                            "or zip ranges and register sequences",
                        )
                    if any(self.sequence_candidate(a) for a in loop.args):
                        raise self.error(
                            loop,
                            "`zip` mixing a runtime range with a register sequence cannot "
                            "index the sequence: use `enumerate` over the sequence",
                        )
                    strides = [self.iteration_stride(a) for a in loop.args]
                    self.stride_loop(node, strides, zipped=True, leave=leave)
                return
        if not (isinstance(loop, ast.Call) and dotted(loop.func) == "range" and isinstance(node.target, ast.Name)):
            raise self.error(
                node,
                "a `for` loop in a kernel iterates `range`, `reversed`, `zip`, `enumerate`, `items`, `pipelined`, "
                "`chunks`, a register sequence, or a generator from `krn.itertools`, not "
                f"`{ast.unparse(loop)}`",
            )
        lo, hi, step = self.range_bounds(loop)
        if step < 0:
            self.stride_loop(node, [self.range_stride(loop, (lo, hi, step))], leave=leave)
            return
        span = self.module.span(node)
        dtype = lo.dtype
        counts = self.is_count(lo) and self.is_count(hi)  # so the variable runs between two counts
        if not isinstance(hi, Const):
            hi = self.expr(self.hold(hi, node, "_stop"))
        leaving = self.leaving(node, leave)
        if leaving is not None and leaving.breaks:
            self.leaving_range(node, node.target.id, lo, hi, step, leaving)
            return
        var = self.declare(node.target.id, dtype, node, hoist=False)
        (self.launch_counts.add if counts else self.launch_counts.discard)(var.name)
        source = node.body if leaving is None else leaving.body(node.body, node)
        with self.under(lo, hi), self.loop_body(target=node.target.id, runs=runs_a_pass(lo, hi, step)):
            body = self.block(source)
        self.out.append(For(var, self.coerce(lo, dtype, node), self.coerce(hi, dtype, node), step, body, span=span))

    def leaving_range(
        self, node: ast.For, target: str, lo: Expr, hi: Expr, step: int, leaving: loop_exits.Leaving
    ) -> None:
        """A `range` loop that a `break` can end: a `while` over a counter the loop holds. The loop variable keeps the
        value the `break` left, and the counter is not stepped after it."""
        span, dtype = self.module.span(node), lo.dtype
        counter, end = self.fresh("_index"), self.fresh("_end")
        if not (isinstance(bound := self.env.get(target), Var) and bound.name in self.locals):
            self.declare(target, dtype, node)  # an earlier loop's variable is out of scope here: the loop gets its own
        self.out.append(Assign(self.declare(counter, dtype, node), self.coerce(lo, dtype, node), span=span))
        self.env[end] = hi
        test = ast.Compare(ast.Name(counter, ast.Load()), [ast.Lt()], [ast.Name(end, ast.Load())])
        step_counter = ast.AugAssign(ast.Name(counter, ast.Store()), ast.Add(), ast.Constant(step))
        body = [
            ast.Assign([ast.Name(target, ast.Store())], ast.Name(counter, ast.Load())),
            *leaving.body(node.body, node),
            *leaving.unless_stopped([step_counter], node),
        ]
        self.pass_loop(leaving.test(test), body, node)

    def range_bounds(self, node: ast.Call) -> tuple[Expr, Expr, int]:
        if not 1 <= len(node.args) <= 3 or node.keywords:
            raise self.error(node, "`range` takes one to three positional integer arguments")
        values = [self.expr(a) for a in node.args]
        span = self.module.span(node)
        lo, hi = (Const(PY_INT, 0, span=span), values[0]) if len(values) == 1 else (values[0], values[1])
        step = values[2] if len(values) == 3 else Const(PY_INT, 1, span=span)
        if not isinstance(step, Const):
            raise self.needs_constant(node.args[2], step, "the step of a loop")
        if not isinstance(step.value, int):
            raise self.error(node, "the step of a loop must be an integer constant")
        if step.value == 0:
            raise self.error(node, "the step of a loop must not be zero")
        dtype = self.arith.common(lo.dtype, hi.dtype)
        if dtype is None or not (dtype.is_int or dtype == PY_INT):
            raise self.error(node, f"loop bounds have types {lo.type} and {hi.type}; convert one side")
        return self.coerce(lo, dtype, node), self.coerce(hi, dtype, node), step.value

    def hold(self, value: Expr, node: ast.AST, name: str) -> ast.Name:
        key = self.fresh(name)
        if isinstance(value, Const):
            self.env[key] = value
        else:
            self.assign_name(key, value, node, self.module.span(node))
        return ast.copy_location(ast.Name(key, ast.Load()), node)

    def held_iterable(self, node: ast.expr) -> ast.expr:
        """The iterable with the values its calls, displays and arguments take evaluated now, each held in a name, so
        that they run before the code that follows. Python evaluates the iterable of `enumerate(iterable, start)` first.
        A generator call is not run here: only its arguments are held, and its body runs where it yields."""
        match node:
            case ast.Call(func=func, args=args, keywords=keywords) if dotted(func) in ("reversed", "zip"):
                return ast.copy_location(ast.Call(func, [self.held_iterable(a) for a in args], keywords), node)
            case ast.Call(func=func, args=args, keywords=keywords) if dotted(func) == "range" or (
                self.generator_of(node) is not None
            ):
                return ast.copy_location(ast.Call(func, [self.held_value(a) for a in args], keywords), node)
            case ast.List(elts=elts):
                return ast.copy_location(ast.List([self.held_value(e) for e in elts], ast.Load()), node)
            case ast.Tuple(elts=elts):
                return ast.copy_location(ast.Tuple([self.held_value(e) for e in elts], ast.Load()), node)
        if self.sequence_candidate(node):
            return self.held_value(node)
        return node

    def held_value(self, node: ast.expr) -> ast.expr:
        """A name that holds the value of an argument, evaluated now; a name or a constant already is one."""
        match node:
            case ast.Name() | ast.Constant():
                return node
            case ast.Starred(value=value):
                return ast.copy_location(ast.Starred(self.held_value(value), ast.Load()), node)
        value = self.binding(node)
        if isinstance(value, Expr):
            return self.hold(value, node, "_argument")
        if value is None:
            raise self.error(node, f"expected a value, got nothing: `{ast.unparse(node)}`")
        key = self.fresh("_argument")
        self.env[key] = value
        return ast.copy_location(ast.Name(key, ast.Load()), node)

    def range_stride(self, node: ast.Call, bounds: tuple[Expr, Expr, int] | None = None) -> Stride:
        lo, hi, step = bounds if bounds is not None else self.range_bounds(node)
        span, dtype = self.module.span(node), lo.dtype
        if isinstance(lo, Const) and isinstance(hi, Const):
            return Stride(lo, step, Const(dtype, len(range(int(lo.value), int(hi.value), step)), span=span))
        lo = self.expr(self.hold(lo, node, "_lo"))
        hi = self.expr(self.hold(hi, node, "_hi"))
        lower, upper = (lo, hi) if step > 0 else (hi, lo)
        condition = self.binary(Op.LT, lower, upper, node)
        count = self.binary(Op.SUB, upper, lower, node)
        if abs(step) != 1:
            count = self.binary(Op.ADD, count, Const(PY_INT, abs(step) - 1, span=span), node)
            count = self.binary(Op.DIV, count, Const(PY_INT, abs(step), span=span), node)
        count = Select(dtype, condition, count, Const(dtype, 0, span=span), span=span)
        return Stride(lo, step, self.expr(self.hold(count, node, "_range_count")))

    def iteration_stride(self, node: ast.expr) -> Stride:
        if isinstance(node, ast.Call) and dotted(node.func) == "range":
            return self.range_stride(node)
        if isinstance(node, ast.Call) and dotted(node.func) == "reversed":
            args = self.arguments(node, ("sequence",))
            return self.reverse_stride(self.iteration_stride(args["sequence"]), node)
        if self.generator_of(node) is not None:
            raise self.error(
                node,
                "`reversed` needs a range or a register sequence: a generator method yields in its own order",
            )
        raise self.error(node, "this runtime iterator needs a range or a register sequence")

    def reverse_stride(self, stride: Stride, node: ast.AST) -> Stride:
        count = self.expr(self.hold(stride.count, node, "_reverse_count"))
        return Stride(
            self.stride_offset(stride.first, count, stride.step, node, previous=True),
            -stride.step,
            count,
        )

    def stride_offset(self, first: Expr, index: Expr, step: int, node: ast.AST, *, previous: bool = False) -> Expr:
        if previous:  # `count - 1` is not computed for an empty range, where it would underflow a register type
            span, dtype = self.module.span(node), element_dtype(index.type)
            last = self.binary(Op.SUB, index, Const(PY_INT, 1, span=span), node)
            index = Select(
                dtype,
                self.binary(Op.GT, index, Const(PY_INT, 0, span=span), node),
                last,
                Const(dtype, 0, span=span),
                span=span,
            )
        if abs(step) != 1:
            index = self.binary(Op.MUL, index, Const(PY_INT, abs(step), span=self.module.span(node)), node)
        return self.binary(Op.ADD if step > 0 else Op.SUB, first, index, node)

    def stride_loop(
        self, node: ast.For, strides: list[Stride], *, zipped: bool = False, leave: str | None = None
    ) -> None:
        if zipped and (not isinstance(node.target, ast.Tuple) or len(node.target.elts) != len(strides)):
            raise self.error(node.target, "a runtime zip loop needs a tuple target naming each range")
        if not strides:
            return
        dtype, count = strides[0].first.dtype, strides[0].count
        for stride in strides[1:]:
            common = self.arith.common(dtype, stride.first.dtype)
            if common is None or common != dtype or common != stride.first.dtype:
                raise self.error(
                    node,
                    f"loop bounds have types {dtype} and {stride.first.dtype}; convert one side",
                )
            comparison = self.binary(Op.LT, count, stride.count, node)
            count = Select(dtype, comparison, count, stride.count, span=self.module.span(node))
        stop = self.hold(count, node, "_count")
        starts = [self.hold(stride.first, node, "_first") for stride in strides]
        counter = self.fresh("_iteration")
        targets = node.target.elts if zipped and isinstance(node.target, ast.Tuple) else [node.target]
        body: list[ast.stmt] = []
        for target, start, stride in zip(targets, starts, strides, strict=True):
            for binding in ast.walk(target):
                if isinstance(binding, ast.Name):
                    existing = self.env.get(binding.id)
                    if isinstance(existing, Var) and existing.name not in self.locals:
                        del self.env[binding.id]
            offset: ast.expr = ast.Name(counter, ast.Load())
            if abs(stride.step) != 1:
                offset = ast.BinOp(offset, ast.Mult(), ast.Constant(abs(stride.step)))
            value = ast.BinOp(start, ast.Add() if stride.step > 0 else ast.Sub(), offset)
            body.append(ast.Assign([target], value))
        loop = ast.For(
            ast.Name(counter, ast.Store()),
            ast.Call(ast.Name("range", ast.Load()), [ast.Constant(0), stop], []),
            [*body, *node.body],
            [],
        )
        self.for_loop(ast.fix_missing_locations(ast.copy_location(loop, node)), leave)

    def chunks(self, node: ast.For, call: ast.Call) -> None:
        """`for cs in chunks(extent, tile)`: the tiles of an axis as slices, the loop of `pipelined` without its ring.
        A loop that asks for stages or a schedule is `pipelined`, so those arguments are refused here by name."""
        if len(call.args) > 2 or any(keyword.arg not in ("extent", "tile") for keyword in call.keywords):
            raise self.error(call, "chunks takes extent and tile; pipelined takes stages and schedule")
        self.pipelined(node, call, chunked=True)

    def pipelined(self, node: ast.For, call: ast.Call, *, chunked: bool = False) -> None:
        """`for ks in pipelined(extent, tile)`: a loop over the tiles of an axis, `ks` being the slice of each.

        The loop steps by `tile` and `ks` is `start : start + tile`. The last tile may run past `extent`, and the slice
        reads and writes of a ragged tile follow the usual validity rules. With `stages`, the loads of the body become
        copies into a ring, as `staged` states; without it, overlapping the loads with the multiply is the job of a GPU
        target. `chunked` marks the loop `chunks` builds, which no ring ever has.
        """
        args = self.arguments(call, ("extent",), ("tile", "stages", "schedule"))
        if not isinstance(node.target, ast.Name) or node.orelse:
            raise self.error(node, "a `pipelined` loop binds one name and has no else branch")
        if isinstance(args["extent"], ast.Call) and dotted(args["extent"].func) == "range":
            raise self.error(
                args["extent"],
                "`pipelined(extent, tile)` takes the extent of the axis, not a `range`",
            )
        if "tile" not in args:
            raise self.error(call, "`pipelined(extent, tile)` is missing the tile size")
        extent, size, span = (
            self.expr(args["extent"]),
            int(self.const_value(args["tile"], "a tile size")),
            self.module.span(node),
        )
        dtype = self.arith.common(PY_INT, element_dtype(extent.type))
        if dtype is None or not (dtype.is_int or dtype == PY_INT) or size <= 0:
            raise self.error(
                call,
                f"`pipelined` needs an integer extent and a positive tile, got {extent.type} and {size}",
            )
        self.check_pipeline(args.get("stages"), args.get("schedule"))
        depth = self.binding(args["stages"]) if "stages" in args else None
        start = Var(dtype, self.fresh(f"{node.target.id}_start"), span=span)
        self.env[node.target.id] = SliceExpr(SliceType(size), start, span=span)
        self.maybe_unbound.pop(node.target.id, None)
        with self.under(extent), self.loop_body():
            body = self.block(node.body)
        del self.env[node.target.id]
        body, stages = self.staged(body, start, depth if isinstance(depth, Const | Auto) else None, size, span)
        self.out.append(
            For(
                start,
                self.coerce(Const(PY_INT, 0, span=span), dtype, node),
                self.coerce(extent, dtype, node),
                size,
                body,
                pipelined=not chunked,
                stages=stages,
                span=span,
            )
        )

    def staged(
        self, body: tuple[Stmt, ...], start: Var, depth: Const | Auto | None, size: int, span: Span
    ) -> tuple[tuple[Stmt, ...], int]:
        """The body of a `pipelined(stages=n)` loop with its copy ring, and the ring's stage count, 0 without a ring.
        `depth` is the count the loop asks for, or AUTO for the most that fit. Each global tile load of the body whose
        offset depends on the loop index is one copy, numbered in program order. The copies share one ring of `stages`
        stages, and each stage holds one tile per copy at the offsets of `ring_layout`. Every copy of an iteration is
        issued, completed and consumed before the body's statements, which read each copy from its stage, and released
        after
        them, so each iteration leaves the ring as it found it.
        """
        loads: list[TileLoad] = []
        for s in walk(body):
            for e in expressions(s):
                for found in nested(e):
                    if (
                        isinstance(found, TileLoad)
                        and found.tensor.space is Space.GLOBAL
                        and found not in loads
                        and any(mentions(sl.start, start.name) for sl in found.slices)
                    ):
                        loads.append(found)
        if depth is None or not loads:
            return body, 0
        dtype = loads[0].dtype
        if any(load.dtype != dtype for load in loads):
            raise CaptureError(span, "the tile loads of a staged loop share one ring: give them one element type")
        _, stage = ring_layout([load.shape for load in loads], dtype.storage_bytes)
        stages = self._stage_count(depth, stage * dtype.storage_bytes, body, tuple(loads), span)
        if not stages:
            return body, 0
        ring = TensorRef((f"{RING_NAME}{len(self.shared)}",), TensorType(dtype, 1), extent=stages * stage)
        self.shared.append(ring)
        issues = [
            CopyIssue(buffer=ring, source=load, stage=k, generation=start, participants=Scope.BLOCK, span=span)
            for k, load in enumerate(loads)
        ]
        complete = [
            CopyComplete(buffer=ring, stage=k, generation=start, participants=Scope.BLOCK, span=span)
            for k in range(len(loads))
        ]
        consume = [
            Consume(buffer=ring, stage=k, generation=start, participants=Scope.BLOCK, span=span)
            for k in range(len(loads))
        ]
        release = [
            Release(buffer=ring, stage=k, generation=start, participants=Scope.BLOCK, span=span)
            for k in range(len(loads))
        ]
        return (*issues, *complete, *consume, *ring_reads(body, issues), *release), stages

    def _stage_count(
        self,
        depth: Const | Auto,
        stage_bytes: int,
        body: tuple[Stmt, ...],
        ringed: tuple[Expr, ...],
        span: Span | None,
    ) -> int:
        """The stages of a copy ring whose stage is `stage_bytes`: the count the loop asks for, or for AUTO the most
        that fit the block-shared memory the kernel has left beside the products of `body`. Both the explicit count and
        AUTO take the ASYNC_COPY feature from this target, so a count above one is refused by name where it is missing,
        and AUTO takes no ring there."""
        if isinstance(depth, Const):
            stages = int(depth.value)
            if stages > 1 and not self.target.has(Feature.ASYNC_COPY):
                raise TargetError(
                    f"pipelined(..., stages={stages})",
                    self.target.arch,
                    f"{stages} stages need the ASYNC_COPY feature (asynchronous copies), "
                    f"which {self.target.arch} lacks",
                    "use stages=1, the synchronous copy every target runs, or stages=AUTO, which takes no ring there",
                    span=span,
                )
            return stages
        if not self.target.has(Feature.ASYNC_COPY):
            return 0
        return pipeline_stages(stage_bytes, self.target.shared_bytes - shared_array_bytes(self.shared), body, ringed)

    def schedule_name(self, node: ast.expr) -> str | None:
        """The schedule a `schedule=` argument names: a call such as `Uniform()`, or a config field holding one."""
        if isinstance(node, ast.Call):
            return getattr(self.module.sketch(node.func), "__name__", None)
        match self.binding(node):
            case Auto():
                return "AUTO"
            case ScheduleVal(schedule=schedule):
                return type(schedule).__name__
        return None

    def check_pipeline(self, stages: ast.expr | None, schedule: ast.expr | None) -> None:
        """`stages` is AUTO or a positive constant. `schedule` is AUTO or a schedule, spelled or held by a config field.
        A schedule the target cannot run is an error, not a hint."""
        if stages is not None:
            depth = self.binding(stages)
            positive = isinstance(depth, Const) and isinstance(depth.value, int) and depth.value > 0
            if not (isinstance(depth, Auto) or positive):
                refusal = self.error(stages, f"stages must be AUTO or a positive constant, got `{ast.unparse(stages)}`")
                entries = entry_params(depth) if isinstance(depth, Expr) else ()
                raise NeedsConstant(refusal, entries) if entries else refusal
        if schedule is None:
            return
        name = self.schedule_name(schedule)
        if name not in ("AUTO", "Uniform", "WarpSpecialized", "PingPong"):
            raise self.error(
                schedule,
                f"schedule must be AUTO or a schedule such as Uniform(), got `{ast.unparse(schedule)}`",
            )
        if name == "WarpSpecialized" and not self.target.has(Feature.BULK_COPY):
            raise TargetError(
                "WarpSpecialized",
                self.target.arch,
                f"WarpSpecialized needs BULK_COPY, which target {self.target.name} lacks",
                "use schedule=AUTO or Uniform()",
                span=self.module.span(schedule),
            )
        if name in ("WarpSpecialized", "PingPong"):
            raise TargetError(
                name,
                self.target.arch,
                f"krn has no implemented {name} schedule lowering for this target",
                "use schedule=AUTO or Uniform()",
                span=self.module.span(schedule),
            )
