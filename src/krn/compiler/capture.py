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
from collections.abc import Callable, Collection, Generator, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from dataclasses import field as dataclass_field
from enum import Enum
from fractions import Fraction
from functools import Placeholder, lru_cache, partial, reduce
from itertools import chain
from pathlib import Path
from types import FunctionType, MappingProxyType, ModuleType, UnionType
from typing import NoReturn, TypeAliasType, TypedDict, TypeIs, Unpack, get_args, get_origin

from .._internals import delegation, half, operation, operation_source
from .._internals.dataclass import node
from .._internals.math_constant import MathConstant
from .._internals.operation import Aligned as AlignedLowering
from .._internals.operation import Built as BuiltLowering
from .._internals.operation import Key as OperationKey
from .._internals.records import Message, MessageFormatError, Tag
from ..constants import AS_WRITTEN, SYNTAX
from ..errors import (
    ArgumentError,
    CaptureError,
    ConstantOverflowError,
    ConstantShiftError,
    ConstantValueError,
    ConstantZeroDivisionError,
    EinError,
    FormNotImplemented,
    MethodNotImplemented,
    PerformanceWarning,
    SignatureWarning,
    Span,
    TargetError,
    UnknownName,
)
from ..exceptions.device_safe import PAYLOAD_RULE
from ..exceptions.program import ProgramErrors
from ..exceptions.sites import ArgTag, ErrorSiteTable
from ..exceptions.table import ErrorClassTable
from ..exceptions.transport import slots_for
from ..facts import catalog
from ..facts.targets import REDUCTION_WARP, Feature, Target, all_targets, kernel_facts
from ..frontend import reductions
from ..frontend.atomic import ORDER_SENSITIVE, AtomicOp, MemoryScope, Strategy, check_atomic, default_scope, plan
from ..frontend.blocks import BLOCK_TEMPLATES, BlockKind, BlockTemplate
from ..frontend.ein import REDUCTIONS, Elementwise, Expression, is_reduction, parse, solve
from ..frontend.ein import Op as EinOp
from ..frontend.ein import is_elementwise as combines
from ..frontend.memory import Schedule, Space, Uniform, WarpSpecialized
from ..frontend.records import AUTO, storage_axes, storage_tag
from ..frontend.tensor import Tensor
from ..frontend.tile import Tile
from ..runtime.settings import current_settings, retained
from ..types.info import info
from ..types.method import VERSIONS
from ..types.numbers.floating import Accumulator, FloatingPoint, Selector, cfp, widens_to
from ..types.numbers.integer import sint, uint
from ..types.numbers.rational import frac
from ..types.rounding import Rounding
from . import branch_returns, loop_exits, tabled
from . import narrow as narrow_floats
from .arithmetic_spec import ArithmeticSpec
from .around import Around
from .binding import (
    BindingError,
    Source,
    assign,
    default_values,
    forward,
    own_nodes,
    parameters,
    unsupported_call,
    walked,
)
from .blocks import DeclaredTile, alias_refusal, is_library, tile_annotation
from .bounds import unbounded_reason
from .callback import Callback
from .checks import Check, Checks, has_invalid_lane
from .comprehension import lower_returned_comprehension, renamed
from .constants import COMPOSED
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
    U8,
    U32,
    U64,
    Arithmetic,
    Dtype,
    Kind,
    Sketch,
    as_dtype,
    canonical,
    complex_of,
    denominator_of,
    folded,
    from_sketch,
    is_sketch_type,
    part_of,
    to_sketch,
)
from .elementwise import fold_locals
from .entry_checks import leading_checks
from .enums import Family, Format
from .exceptions import LocalType, NeedsConstant, ReturnedDtype
from .exits import Join, check_exits
from .flow import ItemLoop
from .fold import fold as fold_expr
from .fold import operations
from .guarded import Guarded
from .ir import (
    LIBM_PREFIX,
    Access,
    Accumulate,
    Arange,
    Assign,
    Atomic,
    Binary,
    Bitcast,
    Blocked,
    Breakpoint,
    Capture,
    Cast,
    Chain,
    Const,
    Conv,
    Dim,
    Effect,
    Expr,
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
    Part,
    Print,
    Raise,
    Reduce,
    Reduction,
    Relayout,
    Reraise,
    Reshape,
    Reverse,
    Route,
    ScaledTile,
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
    ValueType,
    Var,
    While,
    WholeWarps,
    ascii_name,
    describe,
    first_boundary,
    is_elementwise,
    mapped,
    mentions,
    reads_elementwise,
    substitute,
    substitute_statements,
    tile_shape,
)
from .item_loops import ItemsLoop
from .lanes import Layout, LayoutKind, OwnershipError, exchange_layout, lane_map
from .layout import SwizzleError
from .lifetime import check_shared_lifetime
from .matrix import FP8
from .narrow import INSTRUCTED, PRODUCT_REFUSED, SCALES, is_narrow, refuse_product
from .numerics import float64_refusal, float128_refusal, refuse_float64, refuse_float128
from .outside import is_repeatable
from .performance import warn_once
from .program.constants import WRITTEN
from .read_ahead import ReadAhead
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
from .rows.loops import RowLoops
from .signature import Signature, effects_of, group_of, signature_of
from .slices import AxisPart
from .source import (
    ANONYMOUS,
    KERNEL_DECORATORS,
    PY_NAMES,
    TENSOR_RANKS,
    FieldDef,
    FuncOrClass,
    Location,
    Module,
    Resolved,
    Role,
    StructDef,
    capture_sources,
    decorators,
    foldable,
    location_of,
    slice_args,
)
from .space import BINARY, iteration_space, joins, joins_value, nested, synchronizes, tile_uses
from .steps import waits
from .syntax import all_of, assign_to, call_to, located, name_read, name_set, shape_of, spelled
from .tensor_folds import TensorFold, canonical_refusal
from .touched import note as note_touched
from .validity import children, lane_exchange, opens_at_zero, walk
from .views import root, uses
from .wellformed import runs_a_pass
from .whole.arrays import lower_whole_arrays
from .whole.spreads import spread
from .whole.updates import changed

log = logging.getLogger(__name__)

type Number = int | float
type ConstValue = Sketch | Schedule
type ConstValues = Mapping[str, Mapping[str, ConstValue]]
type Payload = tuple[ArgTag, tuple[Expr, ...]]
type Specialized = tuple[Span, tuple[Dtype, ...], type | None, tuple[tuple[str, ParamType], ...]]
HOST_MODULE = "krn.runtime.host"
BLOCK_SHARE_DENOMINATOR = 1000
SHAPE_STEPS = frozenset({"pad", "reshape"})
WHOLE_REDUCTIONS = frozenset({"sum", "prod", "mean", "max", "min"})
INTEGERS = frozenset({Kind.UINT, Kind.SINT, Kind.PY_INT})
LAYOUT_ORDERS = {"blocked": LayoutKind.BLOCKED, "cyclic": LayoutKind.CYCLIC}
BOUND_WORDS = {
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
ORDERED_ROWS = {op: op.name.lower() for op in (Op.LT, Op.LE, Op.GT, Op.GE)}
TABLED_OPERATORS = {op: op.name.lower() for op in (Op.ADD, Op.SUB, Op.MUL, Op.DIV, *ORDERED_ROWS, Op.EQ, Op.NE)}
TABLED_COMPLEX = frozenset({Op.ADD, Op.SUB, Op.MUL, Op.DIV, Op.EQ, Op.NE})
ELEMENTWISE_OPERATORS = {"add": Op.ADD, "subtract": Op.SUB, "multiply": Op.MUL}
MAX_TRY_DEPTH = 4
UNBOUND_READS = {
    "branch": ("only one path of a runtime branch assigns it", "assign it before the branch"),
    "loop": ("the loop may run no pass", "assign it before the loop"),
    "try": ("a `try` body may raise before it assigns the name", "assign it before the try"),
    "target": ("a runtime loop sets its variable only when a pass runs", "read the variable inside the loop"),
}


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


def packed_row(op: Op, dtype: Dtype) -> str | None:
    """The SIMD row of a lane-wise operation on a packed word, or None, as for every word of floats."""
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
    """A tensor, or a view of one that holds each axis in `fixed` at one place, as the row `x[i]` does."""

    ref: TensorRef
    fixed: Mapping[int, Expr] = dataclass_field(default_factory=dict)

    @property
    def free(self) -> tuple[int, ...]:
        """The axes of the tensor that the view leaves."""
        return tuple(axis for axis in range(self.ref.type.rank) if axis not in self.fixed)


@dataclass(eq=False, slots=True)
class StructVal:
    definition: StructDef
    fields: dict[str, Binding]
    types: dict[str, Dtype]


def fixed_kinds(e: Expr) -> frozenset[LayoutKind]:
    """The lane layouts that the elements of a tile expression are fixed in."""
    match e:
        case Relayout(layout=layout) | FromFragment(layout=layout):
            return frozenset({layout.kind})
        case Var(type=TileType(layout=kind)):
            return frozenset({kind})
        case Local(value=value, body=body):
            return fixed_kinds(value) | fixed_kinds(body)
        case _ if is_elementwise(e):
            return frozenset().union(*(fixed_kinds(child) for child in children(e) if isinstance(child.type, TileType)))
    return frozenset()


def lambda_definition(node: ast.Lambda) -> ast.FunctionDef:
    """A `lambda` as a local `def` whose body is one `return`."""
    body = located(ast.Return(value=node.body), node.body)
    return located(
        ast.FunctionDef(name="lambda", args=node.args, body=[body], decorator_list=[], returns=None, type_params=[]),
        node,
    )


@dataclass(frozen=True, kw_only=True)
class BoundScalar:
    """A number that a partial binds to a kernel argument, a constant of the body as a call would pass.

    Its dtype is that of a typed scalar, or a Python kind (PY_BOOL, PY_INT or PY_FLOAT)."""

    value: Number
    dtype: Dtype


@dataclass(frozen=True, kw_only=True)
class BoundTensor:
    """A tensor a partial binds to a kernel argument: an operand of the launch, `name` in the entry."""

    name: str


type BoundArgument = BoundScalar | BoundTensor | Callee


@dataclass(frozen=True, kw_only=True)
class Callee:
    """A kernel passed as the argument `param`: the `@kernel` definition at `path` under `name`.

    `args` and `keywords` hold what a partial binds to it, None for a placeholder. Its identity is this value."""

    param: str
    path: Path
    name: str
    args: tuple[BoundArgument | None, ...] = ()
    keywords: tuple[tuple[str, BoundArgument], ...] = ()
    source: Callback | None = None

    def operands(self) -> tuple[str, ...]:
        """The names of the tensor operands the partial binds, in parameter order."""
        bound = (*self.args, *(value for _, value in self.keywords))
        names = []
        for argument in bound:
            if isinstance(argument, BoundTensor):
                names.append(argument.name)
            elif isinstance(argument, Callee):
                names.extend(argument.operands())
        return tuple(names)


@node
class FunctionVal:
    """A function as a value; a local one keeps its scope, whose names are late-bound as in Python."""

    module: Module
    definition: ast.FunctionDef
    enclosing: Mapping[str, Binding] | None = dataclass_field(default=None, compare=False)
    args: tuple[Binding | None, ...] = ()
    keywords: tuple[tuple[str, Binding], ...] = ()
    binding_path: str = ""

    def callee(self, name: str) -> FunctionVal | None:
        """The device function that `name` calls here, a `def` or `lambda` of this body or a scope around it."""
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

    def signature(self, types: Mapping[str, Dtype]) -> Signature:
        """The declared types and effects of this function, where `types` binds the type parameters."""
        return signature_of(self, types)


class OperationVal:
    """A `krn.math` function held by a name or a parameter, which specializes a helper that takes it."""

    def __init__(self, operation: FunctionType) -> None:
        self.operation = operation


@node
class CallSpan(Span):
    """The original source position plus the inline expansion that reached it."""

    callers: tuple[Span, ...]


@node
class TypeVal:
    """A number type known at capture: `T.f16`, a resolved selector, `a.dtype`, a `type[F]` field."""

    dtype: Dtype


@node
class Packed:
    """Several values from one call, for unpacking: `rows, cols = block.tile(bm, bn)`."""

    items: tuple[Expr, ...]


@node
class Seq:
    """A list or tuple of a fixed length, each item a constant or a register that holds a snapshot."""

    items: tuple[Binding, ...]
    name: str


@node
class Stride:
    """The elements of a `range`: `count` values from `first` in signed constant steps, 0 when empty."""

    first: Expr
    step: int
    count: Expr


@node
class TargetVal:
    """`target` as a `match` subject: the hardware of the capture, tested by family with class patterns."""

    target: Target


@node
class EnumVal:
    """A member of a krn enum known at capture, such as `target.matrix_unit`, for `match` and `==`."""

    member: Enum


@node
class Auto:
    """`AUTO`: the compiler chooses, which on a target without the mechanism means nothing."""


AUTO_VALUE = Auto()


@node
class Absent:
    """`None` where an optional operand is, which only `is None` and `is not None` read, and both fold."""


ABSENT = Absent()


@node
class VersionVal:
    """The version of a `krn.math` function that a string or a `T.Method` argument of the kernel names."""

    name: str


@node
class ScheduleVal:
    """A schedule held by a configuration field: `pipelined` checks it as it checks a spelled schedule."""

    schedule: Schedule


@dataclass(slots=True)
class Weak:
    """A local whose every value so far is a bare literal, which takes the first typed value's type."""

    sites: list[tuple[list[Stmt], int]]
    read: bool = False


@dataclass(slots=True)
class SequenceScope:
    """Track register names in one Python frame, including suspended generator consumers."""

    active: list[tuple[str, dict[str, Binding]]] = dataclass_field(default_factory=list)
    ended: dict[str, tuple[str, tuple[str, ...]]] = dataclass_field(default_factory=dict)


@node
class Consumer:
    """The `for` loop over an inlined generator: the scope its body runs in, and what it binds and does."""

    env: dict[str, Binding]
    module: Module
    types: dict[str, Dtype]
    target: ast.expr
    body: list[ast.stmt]
    outer: Consumer | None
    frames: tuple[ast.FunctionDef, ...]
    unbound: dict[str, str]
    sequences: SequenceScope


type Held = (
    TensorVal
    | StructVal
    | FunctionVal
    | OperationVal
    | TypeVal
    | Packed
    | Auto
    | Absent
    | ScheduleVal
    | Seq
    | TargetVal
    | EnumVal
    | VersionVal
)
type Binding = Expr | Held
WHAT: dict[type, str] = {
    TensorVal: "a tensor",
    StructVal: "a struct",
    TypeVal: "a type",
    Packed: "several values",
    Auto: "AUTO",
    Absent: "None",
    ScheduleVal: "a schedule",
    Seq: "a sequence",
    TargetVal: "a target",
    EnumVal: "an enum member",
    VersionVal: "the name of a version",
    FunctionVal: "a device function",
    OperationVal: "a krn.math function",
}


HELD_HEADS = frozenset({"tuple", "list", "Kernel", "Callable", "Method", "type"})
RANK_NAMES = {1: "Vector", 2: "Matrix"}
PY_SPELLED = {PY_INT: "int", PY_FLOAT: "float", PY_BOOL: "bool"}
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
NO_ACTIVE_ERROR = Message.constant("No active exception to reraise")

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
    dtype: Dtype | None
    required: tuple[str, ...] = ()
    optional: tuple[str, ...] = ()
    types: tuple[Dtype, ...] = ()
    default_width: int = 0

    @property
    def mask(self) -> int | None:
        return self.parameters.index("mask") if "mask" in self.parameters else None

    @property
    def parameters(self) -> tuple[str, ...]:
        return (*self.required, *self.optional)


VENDORS = {"krn.lang.apple": "apple", "krn.lang.apple.cooperative": "apple", "krn.lang.nv.instructions": "nv"}


COMPOSED_COLLECTIVES = {
    "block.sum": "block_sum",
    "block._max": "block_max",
    "block._min": "block_min",
    "block._prod": "block_prod",
}
HOST_COMPOSED = {"block.sum": "host_block_sum"}
COLLECTIVE_FILE = Path(__file__).resolve().parents[1] / "frontend" / "groups" / "cg.py"
ROUNDED_FILE = Path(__file__).resolve().parents[1] / "math" / "rounded_conversions.py"
WHOLE = {
    Rounding.DOWN: "whole_down",
    Rounding.UP: "whole_up",
    Rounding.NEAREST: "whole_even",
    Rounding.AWAY: "whole_away",
}
NARROWED = {Rounding.DOWN: "float_down", Rounding.UP: "float_up", Rounding.ZERO: "float_inward"}
SIDES = {"rd": Rounding.DOWN, "ru": Rounding.UP, "rz": Rounding.ZERO}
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
    "warp.lane": IntrinsicSpec(U32),
    "warp.index": IntrinsicSpec(U32),
    **{
        f"warp.{name}": IntrinsicSpec(None, ("x", second), ("width", "mask"))
        for name, second in (("shfl", "src"), ("shfl_up", "delta"), ("shfl_down", "delta"), ("shfl_xor", "lane_mask"))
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
    ast.Add: Op.ADD,
    ast.Sub: Op.SUB,
    ast.Mult: Op.MUL,
    ast.Div: Op.DIV,
    ast.FloorDiv: Op.DIV,
    ast.Mod: Op.MOD,
    ast.BitAnd: Op.AND,
    ast.BitOr: Op.OR,
    ast.BitXor: Op.XOR,
    ast.LShift: Op.SHL,
    ast.RShift: Op.SHR,
}
MATCH_FORMS = "literal, dtype, `None`/`True`/`False`, `|`, `as`, `_`, and target classes without arguments"
LITERALS: dict[type, Dtype] = {bool: U1, int: PY_INT, float: PY_FLOAT}
UPDATES: Mapping[type[ast.operator], AtomicOp] = {
    ast.Add: AtomicOp.ADD,
    ast.Sub: AtomicOp.SUB,
    ast.BitAnd: AtomicOp.AND,
    ast.BitOr: AtomicOp.OR,
    ast.BitXor: AtomicOp.XOR,
}
MEASURED = (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv)
COMPARES: dict[type[ast.cmpop], Op] = {
    ast.Lt: Op.LT,
    ast.LtE: Op.LE,
    ast.Gt: Op.GT,
    ast.GtE: Op.GE,
    ast.Eq: Op.EQ,
    ast.NotEq: Op.NE,
}
FOLDS: Mapping[Op, Callable[..., float | bool]] = {
    **BINARY,
    Op.DIV: lambda a, b: a // b if isinstance(a, int) and isinstance(b, int) else a / b,
    Op.LAND: lambda a, b: bool(a and b),
    Op.LOR: lambda a, b: bool(a or b),
}
INTEGER_ONLY = {Op.AND, Op.OR, Op.XOR, Op.SHL, Op.SHR, Op.MOD}
COMPARISONS = {Op.LT, Op.LE, Op.GT, Op.GE, Op.EQ, Op.NE}
LOGICAL = {Op.AND, Op.OR, Op.XOR, Op.LAND, Op.LOR}
FLAGS = {U1, PY_BOOL}
MIRRORED = {Op.LT: Op.GT, Op.GT: Op.LT, Op.LE: Op.GE, Op.GE: Op.LE, Op.EQ: Op.EQ, Op.NE: Op.NE}
WIDENING = Arithmetic.LOSSLESS
COMPLEX_FOLDS: dict[Op, Callable[[complex, complex], complex]] = {
    Op.ADD: operator.add,
    Op.SUB: operator.sub,
    Op.MUL: operator.mul,
    Op.DIV: operator.truediv,
}
COMPLEX_PARTS = {"real": Fn.REAL, "imag": Fn.IMAG}
RATIONAL_PARTS = {"num": Fn.REAL, "den": Fn.IMAG}
RATIONAL_FILE = Path(__file__).resolve().parents[1] / "math" / "rational_rows.py"
DYADIC_FILE = Path(__file__).resolve().parents[1] / "math" / "core" / "_dyadic.py"
REDUCED_FILES = frozenset({RATIONAL_FILE, DYADIC_FILE})
STORED_FILE = Path(__file__).resolve().parents[1] / "math" / "stored_rows.py"
STORED_ROWS = {Op.ADD: "total", Op.SUB: "difference", Op.MUL: "product", Op.DIV: "quotient"}
STORED_FUNCTIONS = {"abs": "modulus", "absolute": "modulus", "conj": "conjugate", "conjugate": "conjugate"}
RATIONAL_ROWS = {Op.ADD: "total", Op.SUB: "difference", Op.MUL: "product", Op.DIV: "quotient"}
RATIONAL_ORDER = {
    Op.LT: ("less", False, False),
    Op.GT: ("less", True, False),
    Op.LE: ("less", True, True),
    Op.GE: ("less", False, True),
    Op.EQ: ("equal", False, False),
    Op.NE: ("equal", False, True),
}
RATIONAL_TAKES = "they take + - * /, unary - and the comparisons"
COMPLEX_TAKES = "they take + - * /, unary -, == and !=, and have no order"
TARGETS = tuple(Target.of(arch) for arch in ("sm_90a", "gfx942", "apple_m5", "avx512"))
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
    | {"_block_id", "_thread_id", "_fail", "_reraise", "_block_done", "_barriers", "_cluster", "_visits"}
)
COMPTIME_BUILTINS = {"range": range, "len": len, "min": min, "max": max, "abs": abs, "int": int}
STDLIB_REPLACEMENTS = {
    "itertools": "use `krn.itertools` (explicit ranges: `pairwise(x, start, stop)`)",
    "functools": "write the loop, or bind a `@kernel` with `functools.partial` outside the kernel",
    "hashlib": "use `krn.hashlib`",
    "operator": "write the operator, or pass a `@kernel` function",
}
ARITHMETIC = {"add": Op.ADD, "sub": Op.SUB, "mul": Op.MUL, "div": Op.DIV}
NORMALIZING = ("softmax", "log_softmax")
FLOATS = (F32, F64)
PRINTED_FLOATS = (F16, BF16, F32, F64)
ELEMENTWISE_METHODS = frozenset({"where"})
STEPS = frozenset({*ARITHMETIC, "map", "to", *ELEMENTWISE_METHODS})


def element_dtype(type: ValueType) -> Dtype:
    return type.dtype if isinstance(type, TileType) else type if isinstance(type, Dtype) else PY_INT


def retype(type: ValueType, dtype: Dtype) -> ValueType:
    return TileType(dtype, type.shape) if isinstance(type, TileType) else dtype


def shaped(dtype: Dtype, shape: tuple[int, ...] | None) -> Dtype | TileType:
    """A tile of `shape`, or a scalar where there is none."""
    return dtype if shape is None else TileType(dtype, shape)


def _stores_as(found: Dtype, dtype: Dtype) -> bool:
    """Whether a store of a `found` value into a `dtype` tensor converts it by itself.
    A store converts as a C assignment does: any number into a float, and an integer into a wider one."""
    floats = dtype.is_float and (found.is_float or found.is_int)
    integers = dtype.is_int and found.is_int and widens_to(to_sketch(found), to_sketch(dtype))
    return found != dtype and (floats or integers)


def is_integer(value: Expr) -> bool:
    return isinstance(value.type, Dtype) and (value.type.is_int or value.type == PY_INT)


def type_limit(dtype: Dtype, name: str) -> float | None:
    """The fact `name` of an integer or a float type, as a kernel reads it: `x.dtype.eps`, `D.bits`."""
    return getattr(info(dtype), name, None) if dtype.is_int or dtype.is_float else None


def type_parameter(annotation: ast.expr) -> str | None:
    """The type parameter X of a parameter annotated `type[X]`, whose number type the call passes."""
    match annotation:
        case ast.Subscript(value=ast.Name(id="type"), slice=ast.Name(id=name)):
            return name
    return None


def union_members(annotation: ast.expr) -> list[ast.expr]:
    """The members of an annotation written as a union, or as constraints `(c64, c128)`, else itself."""
    if isinstance(annotation, ast.BinOp) and isinstance(annotation.op, ast.BitOr):
        return [*union_members(annotation.left), *union_members(annotation.right)]
    return list(annotation.elts) if isinstance(annotation, ast.Tuple) else [annotation]


def _names_none(node: ast.expr | None) -> bool:
    return isinstance(node, ast.Constant) and node.value is None


def _called_from(error: CaptureError, context: str) -> CaptureError:
    """An error in an expanded function, with the call that expanded it."""
    match error:
        case TargetError():
            return TargetError(error.feature, error.target, error.reason + context, error.instead, span=error.span)
        case NeedsConstant():
            return NeedsConstant(CaptureError(error.span, error.message + context), error.entries)
    return CaptureError(error.span, error.message + context)


def _required(arg: ast.arg) -> ast.arg:
    """Drop the `None` member of a parameter's union, leaving the annotation of a passed value.

    `arg` itself where its annotation names no None beside another type."""
    if not isinstance(arg.annotation, ast.BinOp):
        return arg
    written = union_members(arg.annotation)
    members = [member for member in written if not _names_none(member)]
    if not members or len(members) == len(written):
        return arg
    annotation = members[0]
    for member in members[1:]:
        annotation = located(ast.BinOp(annotation, ast.BitOr(), member), arg)
    return located(ast.arg(arg=arg.arg, annotation=annotation), arg)


def bound_classes(module: Module, members: Sequence[ast.expr]) -> list[Sketch | None]:
    """The classes that the members of a type parameter's bound name, a union flattened into its members."""
    resolved = [module.sketch(member) for member in members]
    return [cls for bound in resolved for cls in (get_args(bound) if isinstance(bound, UnionType) else (bound,))]


def returns_integer(module: Module, fn: ast.FunctionDef) -> bool:
    """Whether the return annotation of a function names an integer type, as `ilogb(x) -> i32` does."""
    return fn.returns is not None and any(
        is_sketch_type(found := module.sketch(part)) and from_sketch(found).is_int
        for part in ast.walk(fn.returns)
        if isinstance(part, ast.Name)
    )


def is_generic_union(fn: ast.FunctionDef, annotation: ast.expr | None) -> bool:
    """Whether an annotation is a union with a type parameter of `fn`, whose argument is bound as it is."""
    if annotation is None or len(members := union_members(annotation)) == 1:
        return False
    return any(element_name(member) in generic_names(fn) for member in members)


def python_callable_refusal[C](callee: C, written: str) -> str | None:
    """Why krn does not expand a Python callable that is no @kernel, with its way out, or None."""
    if isinstance(callee, FunctionType) and callee.__name__ == "<lambda>":
        return f"`{written}` is a lambda, which krn does not expand: write it as a def decorated with @kernel"
    if isinstance(callee, partial):
        return (
            f"`{written}` is a functools.partial, which krn does not expand: "
            "write a @kernel function that makes the call"
        )
    if isinstance(callee, FunctionType) and callee.__module__.partition(".")[0] == "krn":
        return f"`{written}` is a host function: call it before the launch and pass its result as an argument"
    return None


def adopted_dtype(dtype: Dtype, typed: Dtype | None) -> Dtype:
    """The dtype a Python number takes from the typed operand of its call; a float takes no integer type."""
    if dtype == PY_COMPLEX and typed is not None and typed.is_complex:
        return typed
    if not dtype.is_py or typed is None or (dtype == PY_FLOAT and not (typed.is_float or typed.is_complex)):
        return dtype
    return typed


def _wrap(dtype: Dtype, value: Number) -> Number:
    """The low bits of `value` in `dtype`: a packed word's lanes wrap, and floats stay floats."""
    if dtype.is_float:
        return float(value)
    bits = int(value) & ((1 << dtype.bits) - 1)
    return bits - (1 << dtype.bits) if dtype.kind is Kind.SINT and bits >> (dtype.bits - 1) else bits


def zero_const(dtype: Dtype, span: Span) -> Const:
    """The zero of an element type: 0.0 for a float, 0 otherwise."""
    return Const(dtype, 0.0 if dtype.is_float else 0, span=span)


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


def convert_constant(dtype: Dtype, value: Number, span: Span) -> Number:
    """An explicit conversion of a constant, which must fit; a float is cut toward zero as at run time."""
    if dtype.kind is not Kind.PY_INT and not dtype.is_int:
        return _wrap(dtype, value)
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


def _yields(fn: ast.FunctionDef) -> bool:
    """Whether a function is a generator: it holds a `yield` or a `yield from`."""
    return any(isinstance(n, ast.Yield | ast.YieldFrom) for n in walked(fn))


@lru_cache(maxsize=SYNTAX)
def _union_only(fn: ast.FunctionDef) -> set[str]:
    """The names `fn` writes only inside unions of its parameters, which may bind nothing in a call."""
    alone: set[str] = set()
    mixed: set[str] = set()
    for param in (*parameters(fn), fn.args.vararg):
        if param is not None and (annotation := _required(param).annotation) is not None:
            names = {node.id for node in ast.walk(annotation) if isinstance(node, ast.Name)}
            (mixed if len(union_members(annotation)) > 1 else alone).update(names)
    return mixed - alone


def _head(annotation: ast.expr | None) -> ast.expr | None:
    """`tuple` in the annotation `tuple[F, F]`, `krn.Kernel` in `krn.Kernel[[F], F]`, and `F` in `F`."""
    return annotation.value if isinstance(annotation, ast.Subscript) else annotation


def _annotation_head(annotation: ast.expr | None) -> str | None:
    """The last name of an annotation's head, as `Kernel` in `krn.Kernel[[F], F]`."""
    match _head(annotation):
        case ast.Name(id=name) | ast.Attribute(attr=name):
            return name
    return None


def _derives(definition: StructDef | None, base: StructDef) -> bool:
    """Whether a struct is `base` or inherits from it."""
    while definition is not None:
        if (definition.name, definition.span) == (base.name, base.span):
            return True
        definition = definition.base
    return False


def generic_names(fn: ast.FunctionDef) -> set[str]:
    """The names of the type variables that a function declares, such as `F` in `cbrt[F: FloatingPoint]`."""
    return {p.name for p in fn.type_params if isinstance(p, ast.TypeVar)}


def own_returns(fn: ast.FunctionDef) -> Iterator[ast.Return]:
    """The `return` statements of `fn`, leaving out those of the functions and classes it defines."""
    return (node for node in own_nodes(fn) if isinstance(node, ast.Return))


def terminates(statements: Sequence[ast.stmt]) -> bool:
    """Whether a `raise`, `return`, `break` or `continue` ends the block."""
    return any(isinstance(statement, ast.Raise | ast.Return | ast.Break | ast.Continue) for statement in statements)


COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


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


def _stores(nodes: Collection[ast.AST]) -> list[ast.Name]:
    """The names that `nodes` store, except those of a comprehension, which has a scope of its own."""
    comprehended = {id(n) for c in nodes if isinstance(c, COMPREHENSIONS) for n in ast.walk(c)}
    return [n for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) and id(n) not in comprehended]


@lru_cache(maxsize=SYNTAX)
def loop_stored(fn: ast.FunctionDef) -> dict[str, ast.Name]:
    """The names that `fn` stores inside a loop, which carries them, each with its first such store."""
    first: dict[str, ast.Name] = {}
    for loop in own_nodes(fn):
        if isinstance(loop, ast.For | ast.While):
            head = loop.target if isinstance(loop, ast.For) else loop.test
            for name in _stores([*own_nodes(loop), *ast.walk(head)]):
                first[name.id] = min(first.get(name.id, name), name, key=lambda n: (n.lineno, n.col_offset))
    return first


def assigned_names(fn: ast.FunctionDef) -> Counter[str]:
    """How often `fn` assigns each name in its own scope, not in a comprehension or a local function."""
    return Counter(_assigned(fn))


@lru_cache(maxsize=SYNTAX)
def _assigned(fn: ast.FunctionDef) -> tuple[str, ...]:
    return tuple(name.id for name in _stores([*own_nodes(fn)]))


@node
class Reach:
    """A use of a name a function does not bind: a `field`, a load, its shape, or the object `whole`."""

    name: str
    field: str | None
    access: Access
    whole: bool


@lru_cache(maxsize=SYNTAX)
def _reaches(fn: ast.FunctionDef) -> tuple[Reach, ...]:
    """Each different use of a name in `fn`, in the order of the first."""
    nodes = walked(fn)
    loads = {id(n.value) for n in nodes if isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Load)}
    loads |= {id(n.value) for n in nodes if isinstance(n, ast.Attribute) and n.attr == "shape"}
    owners = {id(n.value) for n in nodes if isinstance(n, ast.Attribute)}
    found: dict[Reach, None] = {}
    for item in nodes:
        access = Access.READ if id(item) in loads else Access.READ_WRITE
        match item:
            case ast.Name(id=name, ctx=ast.Load()):
                found[Reach(name, None, access, id(item) not in owners)] = None
            case ast.Attribute(value=ast.Name(id=name), attr=field):
                found[Reach(name, field, access, False)] = None
    return tuple(found)


def is_step_name(name: str) -> bool:
    """Whether a method name is a fluent step: one of the name path, or a method that `Tile` delegates."""
    return name in STEPS or delegation.delegate_target(Tile, name) is not None


def stands_for(node: ast.expr, kind: type[ast.Name | ast.Subscript]) -> bool:
    """Whether an expression is a variable or a slice, or an in-place step on one, which stores back."""
    match node:
        case ast.Call(func=ast.Attribute(value=inner, attr=attr)):
            return attr.endswith("_") and is_step_name(attr.removesuffix("_")) and stands_for(inner, kind)
    return isinstance(node, kind)


def _whole_axes(index: ast.expr, rank: int) -> list[ast.expr]:
    """The indices of a subscript, one an axis: an axis it does not name is taken whole, as in NumPy."""
    named = list(index.elts) if isinstance(index, ast.Tuple) else [index]
    return [*named, *(located(ast.Slice(), index) for _ in range(rank - len(named)))]


def replace_operand(e: Expr, old: Expr, new: Expr) -> Expr:
    """`e` with its operand `old` replaced by `new`, so a chain of in-place steps folds into one store."""
    return new if e is old else mapped(e, lambda each: replace_operand(each, old, new))


def reads_tensor(e: Expr, path: tuple[str, ...], skip: Expr) -> bool:
    """Whether `e` reads the tensor at `path` outside its operand `skip`, which the fold itself reads."""
    if e is skip:
        return False
    match e:
        case Load(tensor=tensor) | TileLoad(tensor=tensor) | Atomic(tensor=tensor) if tensor.path == path:
            return True
    return any(reads_tensor(child, path, skip) for child in children(e))


def _typed_by_language(e: Expr) -> bool:
    """Whether the language alone gives `e` its type, whatever the kernel is called with.

    A thread, block or grid index, a count, an extent, and arithmetic over those alone are. A value read from an
    argument or a local is not, since another call may give it another type, and neither is a constant: one folded
    from an integer argument reads as a literal does, and that argument may be a wider variable in another call."""
    match e:
        case Intrinsic(args=()) | Dim():
            return True
        case Unary() | Binary() | Select() | Cast():
            return all(_typed_by_language(child) for child in children(e))
    return False


def dotted(node: ast.expr) -> str | None:
    match node:
        case ast.Name(id=name):
            return name
        case ast.Attribute(value=base, attr=attr) if head := dotted(base):
            return f"{head}.{attr}"
    return None


def _is_single_return(fn: ast.FunctionDef) -> bool:
    """Whether a helper's body is one `return` of an expression, after its docstring."""
    body = fn.body[1:] if ast.get_docstring(fn) is not None else fn.body
    return len(body) == 1 and isinstance(body[0], ast.Return) and body[0].value is not None


class Inputs(TypedDict, total=False):
    """What a capture takes besides the kernel, by the name of each parameter that it is for.

    absent: the parameters the call passed None for, which take no slot of the compiled kernel. filled: the entries the
    call keyed at 1 or more (`Guarded`), whose divisions need no check of their divisor. methods: the version of
    `krn.math`'s functions that each `T.Method` parameter was given. site: the file and the line a specialization body
    starts at, since the bodies of one kernel are all named `_`."""

    absent: frozenset[str]
    arithmetic: Arithmetic
    callees: Mapping[str, Callee] | None
    classes: Mapping[str, type[BaseException]] | None
    consts: ConstValues | None
    dtypes: Mapping[str, Dtype | Sketch] | None
    filled: frozenset[str]
    methods: Mapping[str, str] | None
    numbers: Mapping[str, Dtype] | None
    operations: Mapping[str, FunctionType] | None
    ranks: Mapping[str, int] | None
    site: Location | None
    structs: Mapping[str, str] | None
    target: Target | None
    type_arguments: Mapping[str, Dtype | Sketch] | None
    values: Mapping[str, Number] | None


@retained
def capture(path: Path | str, name: str, **inputs: Unpack[Inputs]) -> Kernel:
    """The IR of the `@kernel` function `name` in the file at `path`, for the target of `inputs`."""
    builder, kernel = _captured(Module.read(Path(path)), name, inputs)
    refuse_float64(kernel, builder.target)
    refuse_float128(kernel, builder.target)
    note_touched(kernel)
    return fold_locals(kernel)


@capture_sources()
def _captured(module: Module, name: str, inputs: Inputs) -> tuple[Builder, Kernel]:
    """The builder of `name` after its capture, once the types of its locals settle, and the kernel."""
    found: dict[str, Dtype] = {}
    locals_found: dict[Span, Dtype] = {}
    definition = definition_of(module, name, inputs.get("site"))
    while True:
        builder = Builder(module, inputs)
        builder.returned_dtypes, builder.local_types = dict(found), dict(locals_found)
        try:
            return builder, builder.kernel(definition)
        except ReturnedDtype as typed:
            assert typed.name not in found, f"`{typed.name}` was typed twice, so its store did not settle its type"
            found[typed.name] = typed.dtype
        except LocalType as typed:
            assert typed.site not in locals_found, f"the local at {typed.site} was typed twice"
            locals_found[typed.site] = typed.dtype


def definition_of(module: Module, name: str, site: Location | None) -> ast.FunctionDef:
    """The kernel `name` of `module`: a step that the compiler wrote, the body at `site`, or by name."""
    if name in WRITTEN:
        return WRITTEN[name]
    if site is None or "." in name:
        return module.kernel(name)
    return module.kernel_definition(operation_source.definition_at(site, name)[1], name, specialized=True)


def roles(path: Path | str, name: str, **inputs: Unpack[Inputs]) -> dict[str, frozenset[Role]]:
    """The roles each function played in the capture of `name`."""
    builder, _ = _captured(Module.read(Path(path)), name, inputs)
    return {function: frozenset(found) for function, found in builder.roles.items()}


BULK_COPIES = ("bulk.copy", "bulk.store")
BULK_ALIGNMENT = 16


type Lowered = tuple[Module, ast.FunctionDef, list[Binding | None]] | Binding


class _Services(operation.Services):
    """The services of one call, bound to its node, for a builder that asks for an operation.

    The call makes it with the same temporaries, guards and conversions that it makes its own."""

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

    def coerce(self, value: Expr, dtype: Dtype) -> Expr:
        return self.owner.coerce(value, dtype, self.node)

    def convert(self, dtype: Dtype, value: Expr) -> Expr:
        return self.owner.convert(dtype, value, self.node)

    def lane_bits(self, value: Expr, lane: Dtype) -> Expr:
        return self.owner.lane_bits(value, lane, self.node)

    def lane_value(self, bits: Expr, lane: Dtype) -> Expr:
        return self.owner.lane_value(bits, lane, self.node)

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

    def temporary(self, value: Expr) -> Expr:
        return self.owner.temporary(value)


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
DELEGATED_ITEM = "yielded item"


class Builder:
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
        self.handling: list[tuple[str | None, int]] = []
        self.finalizing: list[int] = []
        self.errors = ErrorSiteTable()
        self.tries = 0
        self.caught = 0
        self.finalized = 0
        self.handlers_captured = False
        self.guards: list[Expr] = []
        self.item_bounds: list[Expr] = []
        self.passed: list[Expr] = []
        self.updates: set[Span] = set()
        self.indexing = False
        self.joins: list[Join] = []
        self.whole_warps: WholeWarps | None = None
        self.single_block: SingleBlock | None = None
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
        self.element_steps: dict[str, FunctionType] = {}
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
        self.meanings: dict[str, Expr] = {}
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

    def kernel(self, definition: ast.FunctionDef) -> Kernel:
        definition = self.module.set_typed(lower_returned_comprehension(definition, self.module))
        self.entry, self.entry_definition = (definition.name, self.module.span(definition)), definition
        self.assigned, self.function = assigned_names(definition), definition
        entry = [self.narrowed(definition, arg) for arg in parameters(definition)]
        self.types = self.bind_types(definition, entry)
        self.require(definition)
        params = tuple((arg.arg, kind) for arg in entry if (kind := self.bind(definition, arg)) is not None)
        params += tuple(self.operands)
        called = [self.env.get(arg.arg) for arg in parameters(definition)]
        self.entry_names = frozenset(name for name, _ in params)
        tensors = {n: t for n, t in params if isinstance(t, TensorType)}
        if (lowered := lower_whole_arrays(definition, self.module, tensors)) is not definition:
            definition = lowered
            self.assigned, self.function = assigned_names(definition), definition
        self.classify(definition, Role.ENTRY, next((self.env.get(arg.arg) for arg in parameters(definition)), None))
        self.check_returns(definition)
        self.check_none_returns(definition)
        grammar = ReturnGrammar(self.module, definition, tensors, self.dtype_arg)
        returned, handed = grammar.check(), grammar.handed()
        self.pending = frozenset(a.name for a in returned if a.dtype is None and a.name not in self.returned_dtypes)
        outputs = tuple(self.returned_array(definition, array, tensors) for array in returned)
        body = self.block(
            self.unreturned(definition, {array.name for array in returned}) if returned or handed else definition.body
        )
        if unsettled := [a.name for a in returned if a.name in self.pending]:
            raise self.error(
                definition,
                f"`{unsettled[0]}` never stores a typed value, so its element type is unknown; name it with dtype=",
            )
        self.untyped(
            definition,
            parameters(definition),
            default_values(definition),
            called,
            self.check_result(definition, handed, outputs),
        )
        errors = self.program_errors(definition.name)
        checks, body = leading_checks(body, errors)
        if not (self.item_loops or self.is_placed(body)):
            written = body
            body = self.whole_rows(written, ())
            if next(tile_uses(body), None) and not next(tile_uses(written), None) and not is_repeatable(body):
                raise FormNotImplemented(
                    self.module.span(definition), "a fold by many threads beside a change in place by one"
                )
        body = waits(body, self.shared_loops(), self.repeats_items, self.locals, self.updates)
        fails = not checks or any(isinstance(statement, Raise) for statement in walk(body))
        kernel = Kernel(
            ascii_name(definition.name),
            params,
            tuple(self.locals.values()),
            tuple(self.tiles.values()),
            tuple(self.shared),
            body,
            frozenset(self.written),
            self.tiled,
            self.module.span(definition),
            iteration_space(
                body,
                [(*loop, *grid) for loop, grid in zip(self.item_loops, self.item_grids, strict=True)],
                {name for name, _ in params},
                {h.name: h.shape for h in outputs},
            ),
            synchronizes(body),
            contract=NumericContract.of(current_settings().numerics),
            outputs=outputs,
            returns=handed,
            errors=errors if fails else None,
            checks=checks,
            captures=tuple(self.captures.values()),
            steps=tuple(self.steps),
            routes=tuple(self.routes),
            whole_warps=self.whole_warps,
            single_block=self.single_block,
            arch=self.target.arch,
            adopted=tuple(sorted(self.adopted, key=lambda pair: (pair[0], str(pair[1])))),
        )
        check_exits(kernel, tuple(self.joins))
        check_shared_lifetime(kernel, self.shared_first)
        return kernel

    def extent_expr(self, node: ast.expr, tensors: Mapping[str, TensorType], span: Span) -> Expr:
        """A size of a returned array: arithmetic, min or max on constants and on tensor dimensions."""
        match node:
            case ast.Constant(value=int(value)):
                return Const(PY_INT, value, span=span)
            case ast.Subscript(
                value=ast.Attribute(attr="shape", value=ast.Name(id=param)), slice=ast.Constant(value=int(axis))
            ) if param in tensors and 0 <= axis < tensors[param].rank:
                return Dim(PY_INT, TensorRef((param,), tensors[param]), axis, span=span)
            case ast.BinOp(left=left, op=op, right=right) if isinstance(op, MEASURED):
                lhs, rhs = (self.extent_expr(each, tensors, span) for each in (left, right))
                return Binary(type=PY_INT, op=BINOPS[type(op)], lhs=lhs, rhs=rhs, span=span)
            case ast.Call(func=ast.Name(id=name), args=[left, right]) if name in ("min", "max"):
                first, second = (self.extent_expr(each, tensors, span) for each in (left, right))
                cond = Binary(type=U1, op=Op.LT if name == "min" else Op.GT, lhs=first, rhs=second, span=span)
                return Select(type=PY_INT, cond=cond, then=first, orelse=second, span=span)
        raise self.error(node, f"`{ast.unparse(node)}` is no size of a returned array: write `x.shape[k]` arithmetic")

    def returned_array(self, fn: ast.FunctionDef, returned: ReturnedArray, tensors: Mapping[str, TensorType]) -> Handle:
        """Bind an array the grammar admits as a global tensor of the body, its shape read from the inputs."""
        span = self.module.span(fn)
        self.names.add(returned.name)
        dtype = returned.dtype if returned.dtype is not None else self.returned_dtypes.get(returned.name, F32)
        shape = tuple(
            Const(PY_INT, extent, span=span)
            if isinstance(extent, int)
            else self.extent_expr(ast.parse(extent, mode="eval").body, tensors, span)
            if isinstance(extent, str)
            else Dim(PY_INT, TensorRef((extent[0],), tensors[extent[0]]), extent[1], span=span)
            for extent in returned.shape
        )
        self.env[returned.name] = TensorVal(TensorRef((returned.name,), TensorType(dtype, len(shape))))
        self.returned_shapes[returned.name] = shape
        return Handle(
            name=returned.name, dtype=dtype, shape=shape, space=Space.GLOBAL, simt=returned.simt, fill=returned.fill
        )

    def check_result(self, fn: ast.FunctionDef, handed: Sequence[str], outputs: Sequence[Handle]) -> Binding | None:
        """The result of a kernel, which its signature admits; a parameter it returns is one that it writes."""
        allocated = {
            h.name: TensorVal(TensorRef((h.name,), TensorType(self.returned_dtypes.get(h.name, h.dtype), len(h.shape))))
            for h in outputs
        }
        if not (names := handed or tuple(allocated)):
            return None
        for name in names:
            if name not in allocated and (name,) not in self.written:
                raise self.error(
                    fn.body[-1], f"`{name}` is returned but never written: a kernel returns the arrays it fills"
                )
        values = [allocated.get(name) or self.env[name] for name in names]
        result = values[0] if len(values) == 1 else Seq(tuple(values), "")
        if fn.returns is not None and (given := self.misfit(fn.returns, result)) is not None:
            declared = ast.unparse(fn.returns)
            raise self.error(fn.returns, f"`{fn.name}` returns `{declared}`, and its result is `{given}`")
        return result

    def unreturned(self, fn: ast.FunctionDef, names: Collection[str]) -> list[ast.stmt]:
        """The body without the allocations of the returned arrays and the final return."""
        return [
            s
            for s in fn.body[:-1]
            if not (isinstance(s, ast.Assign) and isinstance(s.targets[0], ast.Name) and s.targets[0].id in names)
        ]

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

        That is a float of fewer than 16 bits with no table of the operation, a block scale, or a complex value of two
        narrow parts."""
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
        """The refusal of an operation on an mbarrier arrival token, whose bits are not a value."""
        return self.error(
            node,
            f"{what} on a token: an mbarrier arrival token is opaque, with no arithmetic and no comparison; it can "
            "only be passed to an mbarrier row that takes a token",
        )

    def classify(self, fn: ast.FunctionDef, role: Role, first: Binding | None, owner: StructVal | None = None) -> None:
        """Record how `fn` is used, and whether its first parameter, a struct of settings, configures it."""
        found = self.roles[f"{owner.definition.name}.{fn.name}" if owner else fn.name]
        found.add(role)
        if isinstance(first, StructVal) and any(first.definition.folds(field) for field in first.definition.fields):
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
                        decorator, f"target {self.target.name} lacks {names}; targets that have all: {capable}"
                    )

    def storage_tag(self, arg: ast.arg, definition: StructDef) -> type | None:
        if not (field := storage_tag(definition.name)):
            return None
        tag = self.consts.get(arg.arg, {}).get(field)
        if not isinstance(tag, type):
            raise self.error(arg, f"{definition.name}.{field} requires a storage type tag")
        return tag

    def struct_arguments(
        self, arg: ast.arg, definition: StructDef, types: dict[str, Dtype]
    ) -> list[tuple[ast.expr, Dtype]]:
        """Match generic arguments and the logical element independently of physical field order."""
        element, arguments = self.module.storage_arguments(arg, definition, self.storage_tag(arg, definition))
        if arguments and len(arguments) != len(definition.type_params):
            raise self.error(arg, f"{definition.name} needs {len(definition.type_params)} type arguments")
        pairs = [(a, types[p]) for a, p in zip(arguments, definition.type_params, strict=False)]
        if element is not None:
            field = next(field for field in definition.fields if field.name == "values")
            buffer = definition.module.resolve(field.annotation, types)
            if not isinstance(buffer, TensorType):
                raise self.error(arg, "storage requires a values tensor")
            pairs.append((element, buffer.dtype))
        return pairs

    def narrowed(self, fn: ast.FunctionDef, arg: ast.arg) -> ast.arg:
        """An entry parameter, its union annotation narrowed to the first member that its argument has."""
        if arg.arg in self.absent or (annotation := (arg := _required(arg)).annotation) is None:
            return arg
        members = union_members(annotation)
        if len(members) < 2:
            return arg
        for member in members:
            if self.takes(fn, member, arg.arg):
                return located(ast.arg(arg=arg.arg, annotation=member), arg)
        raise self.error(
            arg,
            f"parameter `{arg.arg}` of `{fn.name}` is `{ast.unparse(annotation)}`, and its argument is "
            f"`{self.given(arg.arg)}`",
        )

    def bind_absent(self, fn: ast.FunctionDef, param: ast.arg, at: ast.AST | Span) -> None:
        """Bind a parameter whose argument is None, which an annotation with a `None` member alone admits."""
        if param.annotation is not None and _required(param) is param:
            declared = ast.unparse(param.annotation)
            raise self.error(
                at,
                f"parameter `{param.arg}` of `{fn.name}` is `{declared}`, and its argument is None. Instead: pass a "
                f"value, or make the operand optional as `{param.arg}: {declared} | None` and read it under "
                f"`if {param.arg} is not None:`",
            )
        self.env[param.arg] = ABSENT

    def takes(self, fn: ast.FunctionDef, member: ast.expr, name: str) -> bool:
        """Whether one member of a parameter's union names the kind of value that the call passes as `name`."""
        if name in self.callees:
            return _annotation_head(member) in ("Kernel", "Callable")
        if name in self.structs:
            try:
                wanted = self.module.resolve(member)
                held = self.module.resolve(located(name_read(self.structs[name]), member))
            except CaptureError:
                return False
            return isinstance(wanted, StructDef) and isinstance(held, StructDef) and _derives(held, wanted)
        if (number := self.number(name)) is not None:
            if isinstance(member, ast.Name) and member.id in PY_NAMES:
                kinds = {PY_INT: number.is_int, PY_FLOAT: number.is_float or number.is_int, PY_BOOL: number == U1}
                return number == PY_NAMES[member.id] or (kinds[PY_NAMES[member.id]] and not number.is_py)
            sketch = self.module.sketch(member)
            return is_sketch_type(sketch) and (number.is_py or from_sketch(sketch) == number)
        dtype = self.dtypes.get(name)
        return dtype is not None and self.names_tensor(self.module, fn, member, dtype, self.ranks.get(name))

    def names_tensor(
        self, module: Module, fn: ast.FunctionDef, member: ast.expr, dtype: Dtype, rank: int | None
    ) -> bool:
        """Whether an annotation names a tensor of `rank` axes, any for None, that holds `dtype`."""
        if not isinstance(member, ast.Subscript):
            return False
        kind = getattr(module.sketch(member.value), "__name__", None)
        if kind not in ("Tensor", *TENSOR_RANKS):
            return False
        args = slice_args(member.slice)
        if rank not in (None, TENSOR_RANKS[kind] if kind in TENSOR_RANKS else module.rank(args, member)):
            return False
        element = args[0]
        for param in fn.type_params:
            if isinstance(param, ast.TypeVar) and isinstance(element, ast.Name) and param.name == element.id:
                return self.admits(module, param, dtype)
        return is_sketch_type(sketch := module.sketch(element)) and from_sketch(sketch) == dtype

    def number(self, name: str) -> Dtype | None:
        """The type of the number the call passes as `name`, typed or Python; None for anything else."""
        if (typed := self.numbers.get(name)) is not None:
            return typed
        kind = self.dtypes.get(name)
        return kind if kind is not None and kind.is_py else None

    def given(self, name: str) -> str:
        """The type of the argument the call passes as `name`, as an annotation, before anything is bound."""
        if name in self.callees:
            return "Kernel"
        if name in self.structs:
            return self.structs[name]
        if (number := self.number(name)) is not None:
            return PY_SPELLED.get(number, str(number))
        if (dtype := self.dtypes.get(name)) is None:
            return "None"
        rank = self.ranks.get(name)
        return f"{RANK_NAMES[rank]}[{dtype}]" if rank in RANK_NAMES else f"Tensor[{dtype}, T.L[{rank}]]"

    def bind_types(self, fn: ast.FunctionDef, entry: Sequence[ast.arg]) -> dict[str, Dtype]:
        """Bind the type parameters of `fn` from the arguments, each read through its annotation in `entry`."""
        wanted = generic_names(fn)
        for name in sorted(self.type_arguments.keys() - wanted):
            named = ", ".join(sorted(wanted)) or "none"
            raise self.error(
                fn,
                f"`{name}` is not a type parameter of `{fn.name}`, so the call cannot bind it by keyword; its type "
                f"parameters are {named}",
            )
        bound: dict[str, Dtype] = dict(self.type_arguments)
        for arg in entry:
            annotation = arg.annotation
            if annotation is None or arg.arg in self.absent:
                continue
            head = name_read(self.structs[arg.arg]) if arg.arg in self.structs else _head(annotation)
            found = self.module.lookup(head.id) if isinstance(head, ast.Name) else None
            pairs: list[tuple[str | None, Dtype | None]]
            if found and isinstance(found[1], ast.ClassDef) and "struct" in decorators(found[1]):
                definition = found[0].struct(found[1])
                types = self.struct_types(arg, definition)
                pairs = [
                    (a.id if isinstance(a, ast.Name) else None, dtype)
                    for a, dtype in self.struct_arguments(arg, definition, types)
                ]
            else:
                pairs = [(element_name(annotation), self.element_arg(arg.arg))]
            for name, dtype in pairs:
                if name is None or name not in wanted or dtype is None:
                    continue
                if bound.setdefault(name, dtype) != dtype:
                    raise self.error(arg, f"type parameter `{name}` is {bound[name]} and `{arg.arg}` is {dtype}")
                self.check_bound(self.module, fn, arg, name, dtype, self.module.span(arg))
        for param in fn.type_params:
            if isinstance(param, ast.TypeVar) and param.name not in bound and param.default_value is not None:
                if not is_sketch_type(default := self.module.sketch(param.default_value)):
                    raise self.error(param, f"the default of type parameter `{param.name}` is not a number type")
                bound[param.name] = from_sketch(default)
        if unbound := wanted - bound.keys() - _union_only(fn):
            raise self.error(
                fn, f"type parameter `{min(unbound)}` is unbound; pass dtypes={{...}} for the tensors it types"
            )
        return bound

    def struct_types(self, arg: ast.arg, definition: StructDef) -> dict[str, Dtype]:
        """The dtype of each parameter of a struct: that of its typed fields, which agree."""
        bound: dict[str, Dtype] = {}
        fields: dict[str, str] = {}
        for field in definition.fields:
            if (
                not definition.folds(field)
                and isinstance(field.annotation, ast.Subscript)
                and getattr(definition.module.sketch(field.annotation.value), "__name__", None)
                not in ("Vector", "Matrix", "Tensor3", "Tensor")
            ):
                continue
            name = element_name(field.annotation)
            if name not in definition.type_params:
                continue
            assert name is not None
            fields.setdefault(name, field.name)
            if definition.folds(field):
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
                raise self.error(arg, f"struct parameter `{name}` is unbound; pass dtypes={{'{arg.arg}.{field}': ...}}")
        return bound

    def bind(self, fn: ast.FunctionDef, arg: ast.arg) -> ParamType | None:
        span = self.module.span(arg)
        self.names.add(arg.arg)
        if arg.arg in self.absent:
            self.bind_absent(fn, arg, arg)
            return None
        if isinstance(self.env.get(arg.arg), OperationVal):
            return None
        if (callee := self.callees.get(arg.arg)) is not None:
            self.bind_callee(arg, callee)
            return None
        if _annotation_head(arg.annotation) == "Method":
            self.bind_version(arg)
            return None
        if arg.arg in self.structs:
            annotation: ast.expr = located(name_read(self.structs[arg.arg]), arg)
        elif arg.annotation is None:
            return self.infer(arg, span)
        elif (bound := type_parameter(arg.annotation)) is not None:
            self.env[arg.arg] = TypeVal(self.types[bound])
            return None
        else:
            annotation = arg.annotation
        match self.module.resolve(annotation, self.types):
            case Dtype() as dtype:
                if dtype == PY_FLOAT and F64 not in self.target.storage:
                    dtype = F32
                return self.scalar_entry(arg, dtype, span)
            case TensorType() as tensor:
                if (rank := self.ranks.get(arg.arg, tensor.rank)) != tensor.rank:
                    raise self.error(
                        arg,
                        f"parameter `{arg.arg}` of `{fn.name}` is `{ast.unparse(annotation)}`, and its argument has "
                        f"{rank} axes",
                        ArgumentError,
                    )
                self.env[arg.arg] = TensorVal(TensorRef((arg.arg,), tensor))
                return tensor
            case StructDef() as definition:
                return self.bind_struct(arg, definition)

    def bind_version(self, arg: ast.arg) -> None:
        """Bind a `T.Method` argument, which the capture reads: each version is a kernel of its own."""
        if (named := self.methods.get(arg.arg, "")) not in VERSIONS:
            known = ", ".join(f'"{name}"' for name in VERSIONS)
            reason = f'`{arg.arg}` takes a version of `krn.math`\'s functions, {known}, and "{named}" is none of them'
            raise self.error(arg, reason, ArgumentError)
        self.env[arg.arg] = VersionVal(named)

    def bind_callee(self, arg: ast.arg, callee: Callee) -> None:
        """Bind a kernel argument to its function, which a call of the parameter expands as a helper.

        Its partial's numbers are literals of the body, and its tensors are operands that the launch passes after the
        parameters."""
        head = _head(arg.annotation)
        if head is not None and getattr(self.module.sketch(head), "__name__", None) != "Kernel":
            raise self.error(
                arg,
                f"parameter `{arg.arg}` receives a kernel, so its annotation names one, as "
                f"`{arg.arg}: Kernel[[T.f32], T.f32]`, or is left out",
            )
        self.env[arg.arg] = self.bound_function(callee, self.module.span(arg))

    def bound_function(self, callee: Callee, span: Span) -> FunctionVal:
        """Inline a callback with its recursively bound arguments."""
        module = Module.read(callee.path)
        args = tuple(None if bound is None else self.bound(bound, span) for bound in callee.args)
        keywords = tuple((key, self.bound(bound, span)) for key, bound in callee.keywords)
        if callee.source is None:
            definition = module.kernel(callee.name)
        else:
            source = callee.source
            node = source.find(module)
            definition = lambda_definition(node) if isinstance(node, ast.Lambda) else node
            if source.captures or source.positional or source.keywords or node.args.defaults or node.args.kw_defaults:
                definition = copy.copy(definition)
                definition.args = source.arguments(node)
        return FunctionVal(module, definition, args=args, keywords=keywords, binding_path=callee.param)

    def bound(self, bound: BoundArgument, span: Span) -> Binding:
        """Lower a callback, a constant or a runtime tensor operand."""
        match bound:
            case Callee():
                return self.bound_function(bound, span)
            case BoundScalar(value=number, dtype=dtype):
                return Const(dtype, number, span=span)
            case BoundTensor(name=name):
                tensor = TensorType(self.dtypes[name], self.ranks[name])
                self.operands.append((name, tensor))
                return TensorVal(TensorRef((name,), tensor))

    def call_callable(self, callee: FunctionVal, node: ast.Call) -> Binding | None:
        """A call of a kernel argument, with the values its partial bound joined by Python's rules.

        A placeholder takes the next positional argument, the rest follow, and a keyword of the call overrides the
        partial's."""
        if not callee.args and not callee.keywords:
            return self.inline_callback(callee, node)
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
        call = located(ast.Call(node.func, args, [ast.keyword(arg=k, value=v) for k, v in keywords.items()]), node)
        with self.bindings(names):
            return self.inline_callback(callee, call)

    def inline_callback(self, callee: FunctionVal, call: ast.Call) -> Binding | None:
        """Resolve forwarding after partials have filled their positional slots."""
        definition = callee.definition
        if definition.args.vararg is not None:
            try:
                definition = forward(definition, len(call.args))
            except BindingError as error:
                raise self.error(call, str(error)) from error
        return self.inline(callee.module, definition, call, None, enclosing=callee.enclosing)

    def bound_name(self, name: str, bound: Binding, names: dict[str, Binding], node: ast.Call) -> ast.Name:
        """A name for a value a partial bound, which the call reads from the scope `names` binds it in."""
        names[name] = bound
        return located(name_read(name), node)

    def element_arg(self, name: str) -> Dtype | None:
        """The element type of an array argument; a Python number or bool has none, so it binds nothing."""
        kind = self.dtypes.get(name)
        return None if kind is None or kind.is_py else kind

    def untyped(
        self,
        fn: ast.FunctionDef,
        params: Sequence[ast.arg],
        defaults: Sequence[ast.expr | None],
        called: Sequence[Binding | None],
        result: Binding | None,
    ) -> None:
        """Warn once of a kernel with untyped parameters or result, and show the signature this call gives.

        A parameter with a default takes the default's type, a variant its parent's types and a method's receiver its
        class, so none of those is asked for one."""
        marks = set(decorators(fn))
        unnamed = [
            param.annotation is None and default is None and param.arg != "self"
            for param, default in zip(params, defaults, strict=True)
        ]
        returned = fn.returns is None and result is not None
        if "on" in marks or not KERNEL_DECORATORS & marks or not (any(unnamed) or returned):
            return
        items = [
            f"{param.arg}: {self.spelled(value)}" if missing else ast.unparse(param)
            for param, missing, value in zip(params, unnamed, called, strict=True)
        ]
        returns = self.spelled(result) if fn.returns is None else ast.unparse(fn.returns)
        what = f"{fn.name}({', '.join(items)}) -> {returns}"
        span = self.module.span(fn)
        warn_once(fn.name, self.target.arch, f"untyped:{what}", f"untyped signature `{what}`", SignatureWarning, span)

    def spelled(self, value: Binding | None) -> str:
        """The annotation that names the type of a value."""
        match value:
            case TensorVal(ref=TensorRef(type=TensorType(dtype=dtype, rank=rank))):
                return f"{RANK_NAMES[rank]}[{dtype}]" if rank in RANK_NAMES else f"Tensor[{dtype}, T.L[{rank}]]"
            case StructVal(definition=definition, types=types):
                bound = ", ".join(str(types[name]) for name in definition.type_params if name in types)
                return f"{definition.name}[{bound}]" if bound else definition.name
            case Seq(items=items, name="list"):
                return f"list[{' | '.join(dict.fromkeys(self.spelled(item) for item in items))}]"
            case Seq(items=items) | Packed(items=items):
                members = [self.spelled(item) for item in items]
                uniform = len(members) > 2 and len(set(members)) == 1
                return f"tuple[{members[0]}, ...]" if uniform else f"tuple[{', '.join(members)}]"
            case FunctionVal() | OperationVal():
                return "Kernel"
            case VersionVal():
                return "T.Method"
            case TypeVal(dtype=dtype):
                return f"type[{dtype}]"
            case Absent():
                return "None"
            case Const(dtype=dtype) if dtype in PY_SPELLED:
                return PY_SPELLED[dtype]
            case Expr(type=TileType()):
                return f"Tile[{value.dtype}]"
            case Expr():
                return "bool" if value.type == U1 else str(value.type)
        return "None" if value is None else WHAT.get(type(value), type(value).__name__)

    def infer(self, arg: ast.arg, span: Span) -> ParamType | None:
        """The type an unannotated entry parameter takes from its argument, or None for a folded bool.

        A tensor gives its element type and rank, a Python number a runtime scalar of its kind, and a typed number
        (`np.uint32(7)`, `T.u32(7)`) a scalar of its type."""
        if (number := self.numbers.get(arg.arg)) is not None:
            return self.scalar_entry(arg, number, span)
        if (kind := self.dtypes.get(arg.arg)) is None:
            raise self.error(
                arg,
                f"parameter `{arg.arg}` needs a type annotation: its argument is not a NumPy array, a device tensor, a "
                "struct or a Python number, so it has no type to infer. Give krn.debug.capture a sample argument of "
                "its type, or dtypes= and ranks= for it",
            )
        if kind.is_py:
            return self.scalar_entry(arg, F32 if kind == PY_FLOAT and F64 not in self.target.storage else kind, span)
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

    def scalar_entry(self, arg: ast.arg, dtype: Dtype, span: Span) -> Dtype | None:
        """Bind a scalar entry parameter and give the type it is passed as, None for a folded bool."""
        self.env[arg.arg] = binding = self.scalar_param(arg, dtype, span)
        if dtype != PY_BOOL:
            return dtype
        return None if isinstance(binding, Const) else U1

    def scalar_param(self, arg: ast.arg, dtype: Dtype, span: Span) -> Binding:
        """A runtime operand, or a constant where the call keys its value.

        That is a bool always, and an int that a constant place of the kernel read (a tile extent, a range step)."""
        keyed = self.values.get(arg.arg)
        if dtype == PY_INT and type(keyed) is int and not self.assigned[arg.arg]:
            return Const(PY_INT, keyed, span=span, argument=arg.arg)
        if dtype == PY_BOOL and type(keyed) is bool and not self.assigned[arg.arg]:
            return Const(U1, keyed, span=span)
        return Param(U1 if dtype == PY_BOOL else dtype, (arg.arg,), span=span)

    def bind_struct(self, arg: ast.arg, definition: StructDef) -> StructType:
        self.env[arg.arg], kind = self.struct_value(arg, definition, self.module, self.types)
        return kind

    def struct_value(
        self, arg: ast.arg, definition: StructDef, module: Module, outer: Mapping[str, Dtype]
    ) -> tuple[StructVal, StructType]:
        """A struct the launch passes and its runtime fields.

        `arg` is named by its path from the parameter, such as `rewrite.tables`, and `module` and `outer` read its
        annotation."""
        types = self.struct_types(arg, definition)
        for annotation, actual in self.struct_arguments(arg, definition, types):
            declared = module.dtype(annotation, outer)
            if declared != actual:
                raise self.error(
                    arg,
                    f"parameter {arg.arg} is {definition.name}[{actual}], "
                    f"the kernel declares {definition.name}[{declared}]",
                )
        values: dict[str, Binding] = {}
        runtime: list[tuple[str, ParamType]] = []
        for field in definition.fields:
            path = (*arg.arg.split("."), field.name)
            if definition.folds(field):
                values[field.name] = self.const_field(arg, definition, field)
                continue
            resolved = definition.module.resolve(field.annotation, types)
            if resolved == PY_FLOAT and F64 not in self.target.storage:
                resolved = F32
            if isinstance(resolved, Dtype):
                key = ".".join(path)
                if resolved == PY_INT and type(self.values.get(key)) is int:
                    values[field.name] = Const(PY_INT, self.values[key], span=field.span, argument=key)
                else:
                    values[field.name] = Param(resolved, path, span=field.span)
                runtime.append((field.name, resolved))
            elif isinstance(resolved, TensorType):
                values[field.name] = TensorVal(TensorRef(path, resolved))
                runtime.append((field.name, resolved))
            else:
                inner = located(ast.arg(arg=".".join(path), annotation=field.annotation), arg)
                held = located(ast.Name(id=self.structs.get(inner.arg, resolved.name), ctx=ast.Load()), arg)
                actual = definition.module.resolve(held)
                assert isinstance(actual, StructDef)
                values[field.name], nested = self.struct_value(inner, actual, definition.module, types)
                runtime.append((field.name, nested))
        tag = self.storage_tag(arg, definition)
        key = (definition.span, tuple(types[p] for p in definition.type_params), tag, tuple(runtime))
        if key not in self.specializations:
            name = "_".join((definition.name, *(str(types[p]) for p in definition.type_params)))
            logical = None
            if axes := storage_axes(definition.name):
                buffer = values["values"]
                if not isinstance(buffer, TensorVal) or not all(isinstance(values[axis], Expr) for axis in axes):
                    raise self.error(arg, "storage needs a values tensor and scalar extents")
                storage = definition.name if tag is None else f"{definition.name}[{tag.__name__}]"
                logical = TensorType(buffer.ref.type.dtype, len(axes), storage)
            self.specializations[key] = StructType(self.fresh(name), tuple(runtime), logical)
        return StructVal(definition, values, types), self.specializations[key]

    def const_field(self, arg: ast.arg, definition: StructDef, field: FieldDef) -> Binding:
        """A folded field, from the caller or its default: a `Const`, a `TypeVal`, a `ScheduleVal` or `AUTO`."""
        supplied = self.consts.get(arg.arg, {})
        if field.name in supplied:
            value = supplied[field.name]
        elif field.default is not None:
            value = definition.module.evaluate(field.default)
        else:
            hint = f"consts={{{arg.arg!r}: {{{field.name!r}: ...}}}}"
            raise self.error(
                arg,
                f"missing field `{definition.name}.{field.name}` (declared at {field.span}, no default); pass {hint}",
            )
        if value is AUTO or value is None:
            return AUTO_VALUE
        if isinstance(value, Uniform | WarpSpecialized):
            return ScheduleVal(value)
        if typed := self.typed(value, arg):
            return typed
        return self.number_field(arg, f"{definition.name}.{field.name}", field, value)

    def number_field(self, arg: ast.arg, name: str, field: FieldDef, value: ConstValue) -> Const:
        """A bool or number field's value as a constant."""
        if field.is_bool != isinstance(value, bool):
            raise self.error(arg, f"field `{name}` is {ast.unparse(field.annotation)}, but its value is {value!r}")
        if isinstance(value, bool):
            return Const(U1, value, span=field.span)
        if isinstance(value, int | float) and field.is_float:
            return self.float_field(arg, name, field, value)
        if type(value) is int:
            return Const(PY_INT, value, span=field.span)
        refused = "its value is" if isinstance(value, float) else "a kernel cannot use"
        raise self.error(arg, f"field `{name}` is {ast.unparse(field.annotation)}, and {refused} {value!r}")

    def float_field(self, arg: ast.arg, name: str, field: FieldDef, value: int | float) -> Const:
        """A float field's value as a constant: a float, or an int that a float holds exactly."""
        try:
            exact = float(value) == value
        except OverflowError:
            exact = False
        if not exact:
            raise self.error(arg, f"field `{name}` is float, and {value} is not exact as one; pass a float")
        return Const(PY_FLOAT, float(value), span=field.span)

    def block(self, nodes: Sequence[ast.stmt]) -> tuple[Stmt, ...]:
        done = self.open_block(nodes)
        self.closed.append(done)
        return tuple(done)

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
        if isinstance(value, EnumVal):
            enum = type(value.member).__name__
            raise self.error(
                node,
                f"`{ast.unparse(node)}` is a {enum} member on {self.target.arch}, which a kernel cannot store or "
                f"compute with. Instead: branch on it with `match {ast.unparse(node)}:`, or compare it with a member, "
                "such as "
                f"`{enum}.{value.member.name}`",
            )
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

    def truth(self, node: ast.expr) -> Expr:
        """The test of an `if`, a conditional expression or a `while`: a u1 value or a nonzero number.

        `and` and `or` stay with `mask`, since Python's give an operand, not a bool."""
        if isinstance(node, ast.BoolOp):
            return self.mask(node)
        value = self.expr(node)
        dtype = value.dtype
        if dtype == U1:
            return value
        if not (dtype.is_int or dtype.is_float or dtype in (PY_INT, PY_FLOAT)):
            raise self.error(node, f"condition must be u1 or a number, got {value.type}: `{ast.unparse(node)}`")
        return self.binary(Op.NE, value, Const(dtype, 0, span=self.module.span(node)), node)

    def condition(self, node: ast.expr, written: ast.expr | None = None) -> Expr:
        """The test of a statement, one scalar u1 for the whole block; a refusal shows `written` if given."""
        value = self.truth(node)
        if isinstance(value.type, TileType):
            raise self.error(
                node,
                f"a statement's condition takes one scalar u1, got a tile of u1: `{ast.unparse(written or node)}`; "
                "a branch runs "
                "once for the whole block, so select per element with where(mask, a, b)",
            )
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

    def visit_Constant(self, node: ast.Constant) -> Expr | Absent | VersionVal:
        value = node.value
        if value is None:
            return ABSENT
        if isinstance(value, str) and value in VERSIONS:
            return VersionVal(value)
        if isinstance(value, float | complex):
            self._refuse_infinite(node, value)
        if isinstance(value, complex):
            return self.complex_literal(value, self.module.span(node))
        if isinstance(value, bool | int | float):
            return Const(LITERALS[type(value)], value, span=self.module.span(node))
        raise self.error(node, f"unsupported literal {value!r}")

    def _refuse_infinite(self, node: ast.Constant, value: float | complex) -> None:
        """Refuse a literal beyond every float type, which Python reads as infinity."""
        if isinstance(value, float) and not math.isfinite(value):
            raise self.error(
                node,
                "float literal is beyond every float type and reads as infinity; write `krn.math.inf` for infinity",
                ConstantOverflowError,
            )
        if isinstance(value, complex) and not (math.isfinite(value.real) and math.isfinite(value.imag)):
            raise self.error(
                node,
                "complex literal has a part beyond every float type, which reads as infinity; build the value from "
                "`krn.math.inf`, as `T.c64(0.0, math.inf)`",
                ConstantOverflowError,
            )

    def visit_Name(self, node: ast.Name) -> Binding:
        name = node.id
        if self.handled(name) is not None:
            raise self.error(
                node,
                f"the exception `{name}` of a handler is not a value: only `raise` and `raise ... from {name}` take it",
            )
        if name in self.weak and name != self.augmenting:
            self.weak[name].read = True
        if name in self.env and name not in self.maybe_unbound:
            held = self.env[name]
            if isinstance(held, Var) and held.name in self.owned and not self.indexing:
                return Cast(PY_INT, held, span=self.module.span(node))
            return self.part(node, held) if isinstance(held, TensorVal) and held.fixed else held
        self.refuse_unbound(node)
        if name in self.types:
            return TypeVal(self.types[name])
        if (found := self.module.lookup(name)) and isinstance(found[1], ast.FunctionDef):
            return FunctionVal(found[0], found[1])
        return self.package_value(node)

    def refuse_unbound(self, node: ast.Name) -> None:
        """Refuse a name that only some paths bind before it is read, as a sequence of a branch is."""
        if ended := self.sequences.ended.get(node.id):
            kind, entries = ended
            error = self.error(
                node,
                f"`{node.id}` is a register sequence bound inside a runtime {kind}, and it ends with that {kind}: its "
                "elements exist only where that code ran; bind each element before the statement and select between "
                "them, as `a = x[5] if c else x[0]`",
            )
            raise NeedsConstant(error, entries) if entries else error
        if kind := self.maybe_unbound.get(node.id):
            reason, fix = UNBOUND_READS[kind]
            raise self.error(node, f"`{node.id}` may be unbound here: {reason}; {fix}")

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
        if node.attr == "T" and (path is None or root in self.env):
            return self.transposed(node)
        if root not in self.env:
            cells = {f"{s}.{f}" for s, f in CELLS}
            if path and (path in INTRINSICS or path in cells):
                base, _, axis = path.rpartition(".")
                call = f"{base}().{axis}" if base in cells else f"{path}()"
                raise self.error(node, f"`{path}` is a function; write `{call}`")
            if root == "target" and isinstance(node.value, ast.Name):
                return self.target_fact(node)
            return self.package_value(node)
        base = self.based(node.value) if node.attr == "shape" else self.binding(node.value)
        match base:
            case StructVal() if node.attr in base.fields:
                return base.fields[node.attr]
            case StructVal() if node.attr == "representation" and storage_axes(base.definition.name):
                return base
            case StructVal() if node.attr == "dtype" and storage_axes(base.definition.name):
                buffer = base.fields["values"]
                assert isinstance(buffer, TensorVal)
                return TypeVal(buffer.ref.type.dtype)
            case TensorVal(ref=ref) if node.attr == "dtype":
                return TypeVal(ref.type.dtype)
            case _ if node.attr == "shape" and (extents := self.extents(base, self.module.span(node))) is not None:
                return Seq(extents, "")
            case Expr() if node.attr == "dtype":
                return TypeVal(base.dtype)
            case TypeVal(dtype=dtype) if node.attr == "fp" and (wide := self.held_float(dtype)) is not None:
                return TypeVal(wide)
            case TypeVal(dtype=dtype) if (limit := type_limit(dtype, node.attr)) is not None:
                return Const(PY_FLOAT if isinstance(limit, float) else PY_INT, limit, span=self.module.span(node))
            case Expr() if node.attr == "lanes" and base.dtype.kind is Kind.PACKED:
                return self.unpacked(base, node)
        raise self.error(node, f"`{ast.unparse(node.value)}` has no attribute `{node.attr}`")

    def transposed(self, node: ast.Attribute) -> Binding:
        """`x.T`: a struct's field of that name, else a matrix or a tile with its two axes swapped."""
        base = self.binding(node.value)
        if isinstance(base, StructVal) and "T" in base.fields:
            return base.fields["T"]
        tile = self.whole(base, node.value)
        if not isinstance(tile.type, TileType) or len(tile.shape) != 2:
            raise self.error(
                node, f"`.T` swaps the axes of a matrix or a tile of two, not of `{ast.unparse(node.value)}`"
            )
        return self.swapped(tile, node)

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
        """A fact of `kernel_facts()`: `target.warp_size`, a constant, or `target.matrix_unit`, a member."""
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
        """The enum member that an expression names at capture, or None for any other expression."""
        match node:
            case ast.Attribute(value=ast.Name(id="target"), attr=attr) if "target" not in self.env:
                if attr not in kernel_facts():
                    raise self.error(node, self.refused_fact(attr))
                return found if isinstance(found := getattr(self.target, attr, None), Enum) else None
            case ast.Name(id=name) if isinstance(bound := self.env.get(name), EnumVal):
                return bound.member
            case ast.Name() | ast.Attribute() if isinstance(found := self.module.sketch(node), Enum):
                return found
        return None

    def enum_compare(self, node: ast.Compare) -> Const | None:
        """Fold `==` and `!=` between enum members into a constant; None when neither side names one."""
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

    def identity(self, node: ast.Compare) -> Const:
        """Fold `x is None` or `x is not None`: capture knows whether the call passed the operand."""
        tested = [side for side in (node.left, node.comparators[0]) if not _names_none(side)]
        if len(tested) == 2:
            raise self.error(
                node,
                f"`{ast.unparse(node)}` tests identity, which a kernel has for None alone, as `x is None`. Instead: "
                "compare values with `==` or `!=`",
            )
        absent = not tested or isinstance(self.binding(tested[0]), Absent)
        return Const(U1, absent == isinstance(node.ops[0], ast.Is), span=self.module.span(node))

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
                raise self.lacking(
                    ast.unparse(node),
                    "the target stores no float of that width",
                    "use a float of another width, or select a target that stores a float of that width",
                    node,
                ) from None
        return TypeVal(from_sketch(found)) if is_sketch_type(found) else None

    def _imported_module(self, node: ast.expr) -> Sketch | None:
        """What `node` names outside the kernel, None for a value of the kernel's own."""
        path = dotted(node)
        return None if path is None or path.partition(".")[0] in self.env else self.module.sketch(node)

    def package_value(self, node: ast.Name | ast.Attribute) -> Binding:
        """A name from `krn` used as a value: a number type, a selector or `AUTO`, but never `host`."""
        self.reject_host(node)
        path, found = dotted(node) or ast.unparse(node), self.module.sketch(node)
        if found is AUTO:
            return AUTO_VALUE
        if isinstance(found, Enum):
            return EnumVal(found)
        if typed := self.typed(found, node):
            return typed
        if (function := self.registered_operation(node)) is not None:
            return OperationVal(function)
        if (written := self.source_function(found)) is not None and isinstance(written[1], ast.FunctionDef):
            return FunctionVal(written[0], written[1])
        if isinstance(found, float) and (math.isfinite(found) or path.rpartition(".")[2] in ("inf", "nan")):
            return Const(PY_FLOAT, found, span=self.module.span(node))
        if isinstance(found, int) and not isinstance(found, bool):
            return Const(PY_INT, found, span=self.module.span(node))
        if found is None and path in self.module.variables:
            return self.module_constant(path, node)
        if found is None and (constant := self.module.imported_constant(path)) is not None:
            return self.written_constant(path, constant, node)
        if found is None:
            raise self.error(node, f"undefined name `{path}`{self.stdlib_hint(path)}")
        if self.is_complex_type(node):
            raise self.complex_refusal(node, f"the complex type `{path}` as a value, as in a conversion")
        raise self.error(node, f"`{path}` cannot be used as a value in a kernel")

    def module_constant(self, path: str, node: ast.AST) -> Binding:
        """The number or tuple of numbers a module constant writes; another module variable is refused."""
        if (written := self.module.constants.get(path)) is None:
            raise self.error(
                node,
                f"module variable `{path}` is not visible in a kernel (kernels read their arguments, other kernels, "
                "`krn` names and module constants written as number literals or tuples of them); pass it as an "
                "argument",
            )
        return self.written_constant(path, written, node)

    def written_constant(self, path: str, written: ast.expr, node: ast.AST) -> Binding:
        """A module constant from its text: a number, or a tuple of numbers as a sequence of constants."""
        if isinstance(written, ast.Tuple):
            return Seq(tuple(self.expr(located(copy.deepcopy(part), node)) for part in written.elts), path)
        return self.expr(located(copy.deepcopy(written), node))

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
        """Refuse `what` on elements of a sub-byte integer type, which a device array holds packed."""
        if dtype.sub_byte:
            raise self.error(
                node,
                f"{what} is not built for {dtype} elements, which are packed two or four to a byte: load one element "
                "at a time with `x[i]`, or copy the values into an i8 or wider tensor",
            )

    def absent_read(self, node: ast.AST) -> CaptureError:
        """The refusal of a read of an optional operand that this call left as None."""
        text = ast.unparse(node)
        return self.error(
            node,
            f"`{text}` is None in this call, and a kernel computes with no None. Instead: read it under "
            f"`if {text} is not None:`, which is decided once for each call",
        )

    def tensor(self, node: ast.expr) -> TensorRef:
        return self.held_tensor(self.binding(node), node)

    def based(self, node: ast.expr) -> Binding | None:
        """What an index, a length or a shape is taken of.

        A row `x[i]`, or a name for one, is a view of its tensor there, as in NumPy: it shows what is written later and
        takes what is stored in it."""
        match node:
            case ast.Name(id=name) if name not in self.maybe_unbound:
                held = self.env.get(name)
                if isinstance(held, TensorVal):
                    return held
                if isinstance(held, Var) and held.name in self.parts:
                    return self.parts[held.name]
            case ast.Subscript(value=value) if not self.sequence_candidate(value):
                held = self.based(value)
                if isinstance(held, TensorVal) and (part := self.taken(held, node)) is not None:
                    return part
        return self.binding(node)

    def taken(self, held: TensorVal, node: ast.Subscript) -> TensorVal | None:
        """The view that a subscript of `held` leaves whole axes of; None for an element or a window."""
        places = dict(zip(held.free, _whole_axes(node.slice, len(held.free)), strict=False))
        named = {axis: place for axis, place in places.items() if ast.unparse(place) != ":"}
        if len(named) == len(places) or any(isinstance(place, ast.Slice) for place in named.values()):
            return None
        indexes = {axis: self.expr(place) for axis, place in named.items()}
        if not all(map(is_integer, indexes.values())):
            return None
        counted = {axis: AxisPart(self, held.ref, axis, node).place(held.ref, place) for axis, place in indexes.items()}
        return TensorVal(held.ref, {**held.fixed, **counted})

    def part(self, node: ast.Name, held: TensorVal) -> Binding:
        """The values that a name for a part of a tensor shows where it is read."""
        return self.read(held, all_of(node))

    def kept(self, place: Expr, node: ast.AST) -> Expr:
        """An index as it is now, held in a local where a later statement may change what it reads."""
        if not any(isinstance(e, Load) or (isinstance(e, Var) and e.name in self.owners) for e in nested(place)):
            return place
        var = self.own("_place", place.type, node)
        self.out.append(Assign(var, place, span=self.module.span(node)))
        return var

    def names_once(self, name: str) -> bool:
        """Whether the function binds `name` at one place alone; `name += 1` changes what it stands for."""
        return self.function is not None and self.assigned[name] - uses(self.function).added.get(name, 0) == 1

    def name_part(self, name: str, value: ast.expr, node: ast.stmt) -> bool:
        """Bind `name` to a part of a tensor as a view of it, and say whether it was one.

        Where the function also reads the whole part and nothing writes the tensor, a tile holds its values."""
        if not isinstance(value, ast.Subscript) or not self.names_once(name):
            return False
        held = self.based(value)
        if not isinstance(held, TensorVal) or held.ref.type.dtype.sub_byte or self.function is None:
            return False
        view = TensorVal(held.ref, {axis: self.kept(place, node) for axis, place in held.fixed.items()})
        found = uses(self.function)
        if name in found.indexed or (root(value) in found.changed and name not in found.stepped):
            self.assign_name(name, view, node, self.module.span(node))
            return True
        self.assign_name(name, self.binding(value), node, self.module.span(node))
        if isinstance(tile := self.env[name], Var) and name not in found.stepped:
            self.parts[tile.name] = view
        return True

    def names_parts(self, names: Sequence[ast.expr], value: ast.expr, node: ast.stmt) -> bool:
        """Bind each of `names` to a part of a tensor, as `a, b = x[i], y[i]` does, if all of them are."""
        if not isinstance(value, ast.Tuple) or len(value.elts) != len(names):
            return False
        pairs = [(each.id, part) for each, part in zip(names, value.elts, strict=True) if isinstance(each, ast.Name)]
        if len(pairs) != len(names) or not all(self.names_once(name) for name, _ in pairs):
            return False
        if not all(isinstance(part, ast.Subscript) and isinstance(self.based(part), TensorVal) for _, part in pairs):
            return False
        return all(self.name_part(name, part, node) for name, part in pairs)

    def held_tensor(self, value: Binding | None, node: ast.expr) -> TensorRef:
        """The tensor that `node` is bound to, as `value`."""
        if isinstance(value, Absent):
            raise self.absent_read(node)
        if not isinstance(value, TensorVal):
            instead = ""
            if isinstance(node, ast.Attribute) and node.attr == "T":
                instead = f": index `{ast.unparse(node.value)}` with its axes swapped"
            raise self.error(node, f"`{ast.unparse(node)}` is not a tensor{instead}")
        return value.ref

    def visit_Subscript(self, node: ast.Subscript) -> Binding:
        span = self.module.span(node)
        if isinstance(constant := self.module.sketch(node.value), MathConstant):
            return self.math_constant(constant, node)
        if (
            isinstance(node.value, ast.Attribute)
            and node.value.attr == "shape"
            and not isinstance(node.slice, ast.Slice)
        ):
            held = self.based(node.value.value)
            if (extents := self.extents(held, span)) is None:
                raise self.error(node.value.value, f"`{ast.unparse(node.value.value)}` is not a tensor")
            axis = self.const_value(node.slice, "a shape index")
            if not isinstance(axis, int) or not -len(extents) <= axis < len(extents):
                name = held.definition.name if isinstance(held, StructVal) else f"`{ast.unparse(node.value.value)}`"
                raise self.error(node, f"{name} has {len(extents)} axes, no axis {axis}")
            return extents[axis]
        base = self.based(node.value)
        if isinstance(base, Seq):
            return self.sequence_index(base, node)
        return self.read(base if isinstance(base, TensorVal) else TensorVal(self.held_tensor(base, node.value)), node)

    def read(self, held: TensorVal, node: ast.Subscript) -> Expr:
        """The element or the tile that a subscript of a tensor or of a view of one reads."""
        ref, span = held.ref, self.module.span(node)
        items = self.indices(node.slice, ref, node, held.fixed)
        if any(isinstance(i, SliceExpr) for i in items):
            self.refuse_sub_byte(node, f"a tile of `{ast.unparse(node.value)}`", ref.type.dtype)
            slices = self.squeezed(items, ref)
            self.tiled = True
            return TileLoad(TileType(ref.type.dtype, tile_shape(slices)), ref, slices, span=span)
        return Load(ref.type.dtype.widened, ref, tuple(self.checked_indices(ref, items, node)), span=span)

    def indices(
        self, node: ast.expr, ref: TensorRef, whole: ast.expr, fixed: Mapping[int, Expr] = MappingProxyType({})
    ) -> list[Expr]:
        """The index list of a subscript: all scalars (one element) or all slices (a tile).

        fixed: the places at which a view of the tensor, whose subscript this is, holds some axes."""
        rank, elements = ref.type.rank, _whole_axes(node, ref.type.rank - len(fixed))
        if (given := len(elements) + len(fixed)) != rank:
            raise self.error(whole, f"tensor `{'.'.join(ref.path)}` has {rank} axes but {given} indices were given")
        axes = [axis for axis in range(rank) if axis not in fixed]
        parts = [AxisPart(self, ref, axis, element) for axis, element in zip(axes, elements, strict=True)]
        saved, self.indexing = self.indexing, True
        try:
            values = [part.lanes() if isinstance(part.node, ast.Slice) else self.expr(part.node) for part in parts]
        finally:
            self.indexing = saved
        places = {part.axis: part.place(ref, value) for part, value in zip(parts, values, strict=True)}
        return [fixed[axis] if axis in fixed else places[axis] for axis in range(rank)]

    def standing(self) -> Around:
        """The loops and the tests around what is captured now."""
        items: tuple[tuple[Var, Expr], ...] = ()
        if self.owned:
            total, index, components = self.item_loops[-1]
            items = components or ((index, total),)
        guards = (*self.guards, *self.passed, *(() if self.lane_guard is None else (self.lane_guard,)))
        tests = tuple(each for each in guards if each.type == U1 and each not in self.item_bounds)
        return Around(
            above=self.filled,
            fixed=self.entry_names,
            items=items,
            meanings=self.meanings,
            ranges=self.passing,
            tests=tests,
        )

    def squeezed(self, items: list[Expr], ref: TensorRef) -> tuple[SliceExpr, ...]:
        """Every axis of a subscript as a slice: a scalar index becomes a squeezed one of extent 1."""

        def squeezed(axis: int, index: Expr) -> SliceExpr:
            inside = self.owned_in_range(index, self.axis_extent(ref, axis, index.span))
            return SliceExpr(SliceType(1), index, span=index.span, squeeze=True, inside=inside)

        return tuple(i if isinstance(i, SliceExpr) else squeezed(axis, i) for axis, i in enumerate(items))

    def axis_extent(self, ref: TensorRef, axis: int, span: Span) -> Expr:
        """The extent of an axis: a shared or a returned array's own, or a `Dim` that the launch reads."""
        if ref.space is Space.SHARED:
            return Const(PY_INT, ref.extent, span=span)
        allocated = self.returned_shapes.get(ref.path[0]) if len(ref.path) == 1 else None
        return allocated[axis] if allocated else Dim(PY_INT, ref, axis, span=span)

    def extents(self, value: Binding | None, span: Span) -> tuple[Binding, ...] | None:
        """The extent of every axis of a tensor, a matrix or a tile, None for a value that has no shape."""
        match value:
            case TensorVal(ref=ref):
                return tuple(self.axis_extent(ref, axis, span) for axis in value.free)
            case StructVal() if axes := storage_axes(value.definition.name):
                return tuple(value.fields[axis] for axis in axes)
            case Expr(type=TileType()):
                return tuple(Const(PY_INT, extent, span=span) for extent in value.shape)
        return None

    def worked(self, text: str, named: dict[str, Binding], node: ast.AST) -> Expr:
        """The value of the expression that `text` spells over the values `named`."""
        with self.bindings(named):
            return self.expr(spelled(text, node))

    def whole_extent(self, ref: TensorRef, axis: int, node: ast.AST | Span) -> int:
        """The length of an axis, which the launch supplies once `NeedsConstant` asks it to (W3)."""
        if ref.space is Space.SHARED:
            return ref.extent
        if (allocated := self.returned_shapes.get(ref.path[0])) is not None and len(ref.path) == 1:
            if (length := self.whole_count(allocated[axis], node)) is None:
                raise self.error(node, "a slice of a returned array needs a length that the launch supplies")
            return length
        name = ".".join(ref.path)
        if type(found := self.values.get(key := f"{name}.shape.{axis}")) is not int:
            message = (
                f"a slice with no upper bound reaches the end of axis {axis} of `{name}`, whose extent is a "
                "capture-time constant only where the launch supplies it from the array, and none did. Instead: write "
                "the upper bound, as `:n` with an int argument n"
            )
            raise NeedsConstant(self.error(node, message), (key,))
        return found

    def element(self, node: ast.expr) -> Binding:
        value = self.binding(node)
        if value is None:
            raise self.error(node, "a sequence element must have a value")
        return value

    def snapshot(self, node: ast.expr) -> Binding:
        """An element of a sequence, evaluated once: a variable or an expression goes into a fresh local."""
        value = self.element(node)
        if isinstance(value, FunctionVal | OperationVal):
            raise self.error(node, "a local function cannot be stored in a sequence: call it where it is defined")
        if isinstance(value, Expr) and not isinstance(value, Const):
            name = self.fresh("_element")
            self.assign_name(name, value, node, self.module.span(node))
            return self.env[name]
        return self.settled(value, self.module.span(node))

    def settled(self, value: Binding, span: Span, names: Collection[str] | None = None) -> Binding:
        """`value` with a copy of each local that its name, or one of `names`, binds again later."""
        if isinstance(value, Seq):
            return self.settled_sequence(value, span, names)
        if not isinstance(value, Var) or (owner := self.owners.get(value.name)) is None:
            return value
        if names is not None and owner not in names:
            return value
        kept, tiled = Var(value.type, self.fresh(f"{owner}_kept"), span=span), isinstance(value.type, TileType)
        (self.tiles if tiled else self.locals)[kept.name] = kept
        self.out.append((TileAssign if tiled else Assign)(kept, value, span=span))
        return kept

    def settled_sequence(self, value: Seq, span: Span, names: Collection[str] | None = None) -> Seq:
        items = tuple(self.settled(item, span, names) for item in value.items)
        return value if all(map(operator.is_, items, value.items, strict=True)) else Seq(items, value.name)

    def holds(self, binding: Binding | None, name: str) -> TypeIs[Seq]:
        """Whether `name` holds a register sequence in locals of its own, which binding it again assigns."""
        return (
            isinstance(binding, Seq)
            and bool(binding.items)
            and all(isinstance(item, Var) and self.owners.get(item.name) == name for item in binding.items)
        )

    def sequence_elements(self, elements: Sequence[ast.expr]) -> tuple[Binding, ...]:
        values: list[Binding] = []
        for element in elements:
            if isinstance(element, ast.Starred):
                value = self.binding(element.value)
                if not isinstance(value, Seq):
                    raise self.error(element, "a starred register sequence element must be a register sequence")
                values.extend(self.settled(item, self.module.span(element)) for item in value.items)
            else:
                values.append(self.snapshot(element))
        return tuple(values)

    def visit_List(self, node: ast.List) -> Seq:
        return Seq(self.sequence_elements(node.elts), "list")

    def visit_Tuple(self, node: ast.Tuple) -> Seq:
        return Seq(self.sequence_elements(node.elts), "tuple")

    def sequence_length(self, node: ast.AST, name: str = "list", *bounds: Expr) -> CaptureError:
        """The refusal for a sequence of runtime length, with the arguments in `bounds` a launch can key."""
        error = self.error(
            node,
            f"a {name} needs a length known at capture, got the runtime length from `{ast.unparse(node)}`: "
            "use a Vector, a generator (`sum(... for ...)`) or an int argument as the length; "
            "for a result as long as an argument, return an array, as `out = empty(x.shape[0], dtype=T.f32)`",
        )
        entries = tuple(dict.fromkeys(entry for bound in bounds for entry in self.entry_params(bound)))
        return NeedsConstant(error, entries) if entries else error

    def fixed_layout(self, node: ast.AST, name: str) -> None:
        raise self.error(
            node,
            f"a {name} has no fixed layout in registers: "
            "use a Vector, a generator (`sum(... for ...)`) or an int argument as the length",
        )

    def visit_Set(self, node: ast.Set | ast.SetComp | ast.Call) -> None:
        self.fixed_layout(node, "set")

    def visit_Dict(self, node: ast.Dict | ast.DictComp | ast.Call) -> None:
        self.fixed_layout(node, "dict")

    visit_SetComp = call_set = call_frozenset = visit_Set
    visit_DictComp = call_dict = visit_Dict

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        raise self.error(node, "a generator expression must be consumed by sum, min, max, any, all, tuple or list")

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
                index, f"register sequence index {value.value} is out of range for length {len(sequence.items)}"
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
            case ast.Name(id=name) if name not in self.env:
                written = self.module.constants.get(name) or self.module.imported_constant(name)
                return isinstance(written, ast.Tuple)
            case ast.Name(id=name):
                return isinstance(self.env.get(name), Seq)
            case ast.List() | ast.Tuple() | ast.ListComp():
                return True
            case ast.Attribute(attr="shape", value=ast.Name(id=name)):
                return name in self.env
            case ast.Subscript(value=ast.Attribute(attr="shape"), slice=index):
                return isinstance(index, ast.Slice)
            case ast.Subscript(value=value):
                return self.sequence_candidate(value, ranges=ranges)
            case ast.BinOp(left=left, right=right):
                return self.sequence_candidate(left, ranges=ranges) or self.sequence_candidate(right, ranges=ranges)
            case ast.Call(func=ast.Name(id="range"), args=args, keywords=[]):
                return ranges and all(self.known_constant(a) for a in args)
            case ast.Call(func=ast.Name(id=name), args=args) if name in ("list", "tuple"):
                return True
            case ast.Call(func=ast.Name(id=name), args=args) if name in ("zip", "enumerate", "reversed"):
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
        if isinstance(node, ast.Call) and dotted(node.func) == "range":
            first, last, step = self.range_bounds(node)
            if not isinstance(first, Const) or not isinstance(last, Const):
                raise self.sequence_length(node, name, first, last)
            values = range(int(first.value), int(last.value), step)
            if len(values) > UNROLL_LIMIT:
                raise self.error(
                    node,
                    f"unrolling `{ast.unparse(node)}` would emit {len(values)} copies; "
                    f"use a loop or a generator (the cap is {UNROLL_LIMIT})",
                )
            return Seq(tuple(Const(first.type, each, span=self.module.span(node)) for each in values), name)
        called = isinstance(node, ast.Call) and self.generator_of(node) is None
        if not (called or self.sequence_candidate(node, ranges=True)):
            raise self.sequence_length(node, name)
        value = self.binding(node)
        if not isinstance(value, Seq):
            raise self.sequence_length(node, name)
        return value

    def call_len(self, node: ast.Call) -> Expr:
        """A tensor's length is its first extent, `x.shape[0]`, and a register sequence's is its item count."""
        args = self.arguments(node, ("sequence",))
        value = self.based(args["sequence"])
        if isinstance(value, TensorVal):
            return self.expr(spelled(f"{ast.unparse(args['sequence'])}.shape[0]", node))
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
                raise self.error(node, "kernel `zip` stops at the shortest iterable; only `strict=False` is supported")

    def visit_BinOp(self, node: ast.BinOp) -> Binding:
        if isinstance(node.op, ast.MatMult):
            return self.product(node)
        lhs = self.binding(node.left)
        saved = self.expected
        if isinstance(lhs, Expr):
            self.expected = self.wider_expected(lhs.dtype)
        try:
            rhs = self.binding(node.right)
        finally:
            self.expected = saved
        lhs = self.widened_left(node, lhs, rhs)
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
        return self.operate(type(node.op), self.require_expr(lhs, node.left), self.require_expr(rhs, node.right), node)

    def widened_left(self, node: ast.BinOp, lhs: Binding | None, rhs: Binding | None) -> Binding | None:
        """The left operand captured again in the right operand's integer type where that type is wider.

        So `a * b + c` computes `a * b` as wide as `c`, just as `c + a * b` does. A left operand that calls a function
        is kept, since capturing it twice would emit its statements twice."""
        if not (isinstance(lhs, Expr) and isinstance(rhs, Expr)) or self.indexing:
            return lhs
        left, right = lhs.dtype, rhs.dtype
        if not (left.is_int and left.standard and right.is_int and right.standard) or left.kind is not right.kind:
            return lhs
        if right.bits <= left.bits or any(isinstance(n, ast.Call) for n in ast.walk(node.left)):
            return lhs
        saved, self.expected = self.expected, self.wider_expected(right)
        try:
            return self.binding(node.left)
        finally:
            self.expected = saved

    def wider_expected(self, dtype: Dtype) -> Dtype | None:
        """The integer type the right operand of an operation on a `dtype` value computes in.

        It is the wider of `dtype` and the type an enclosing operation expects, when both are standard integers of one
        signedness."""
        if not (dtype.is_int and dtype.standard) or self.indexing:
            return self.expected
        if self.expected is None or self.expected.kind is not dtype.kind:
            return dtype
        return dtype if dtype.bits > self.expected.bits else self.expected

    def expected_width(self, value: Expr) -> Expr:
        """`value` widened to the integer type its enclosing operation expects, when that type holds it.

        In `state + data[at] * PRIME`, the byte multiplies as wide as `state`."""
        dtype = value.dtype
        wide = self.expected
        if wide is None or self.indexing or not (dtype.is_int and dtype.standard) or dtype.kind is not wide.kind:
            return value
        return Cast(retype(value.type, wide), value, span=value.span) if wide.bits > dtype.bits else value

    def operate(self, op: type[ast.operator], lhs: Expr, rhs: Expr, node: ast.AST) -> Expr:
        lhs, rhs = self.expected_width(lhs), self.expected_width(rhs)
        if self.widening is not None:
            lhs, rhs = self.accumulated(lhs, node), self.accumulated(rhs, node)
        if op is ast.Pow:
            return self.power(lhs, rhs, node)
        if op is ast.Div and all(each.dtype.kind in INTEGERS for each in (lhs, rhs)):
            lhs = self.binary(Op.MUL, lhs, Const(PY_FLOAT, 1.0, span=self.module.span(node)), node)
        result = self.binary(BINOPS[op], lhs, rhs, node)
        dtype = result.dtype
        if op is ast.FloorDiv and not dtype.is_int and dtype != PY_INT:
            raise self.error(node, "`//` is for integers; use `/` for floats")
        return self.checked(result)

    def accumulated(self, value: Expr, node: ast.AST) -> Expr:
        """`value` inside a `+=` update, a float narrower than the accumulator widened to it exactly."""
        dtype = value.dtype
        if not dtype.is_float:
            return value
        wide = self.accumulator(dtype, node) if isinstance(self.widening, Auto) else self.widening
        return self.convert(wide, value, node) if isinstance(wide, Dtype) and wide.bits > dtype.bits else value

    def checked(self, result: Expr, explicit: bool = False) -> Expr:
        """The operation `result` after its failure checks, each a guard on the operands that it reads.

        So a failing lane raises before it computes or stores anything. A scalar check that the kernel's own statements
        rule out (`Guarded`) is not emitted."""
        held = result
        checks = Checks(result, explicit=explicit, whole=self.whole_tiles, opening=self.opening).conditions()
        if checks:
            held = self.held(result)
            guarded = Guarded(self.dominating(), self.filled)
            for check in Checks(held, explicit=explicit, whole=self.whole_tiles, opening=self.opening).conditions():
                if check.cond.shape or not guarded.impossible(check.cond):
                    self.out.append(self.failure(check, held.span))
        if isinstance(held, Cast) and held.dtype.is_int and (held.operand.dtype.is_int or held.operand.dtype == PY_INT):
            return Truncate(held.type, held.operand, span=held.span)
        return held

    def failure(self, check: Check, span: Span) -> Stmt:
        """An `if` that fails where `check` holds, or for a tile one masked raise by the lanes that fail."""
        if self.lane_guard is not None:
            check = replace(check, cond=self.conjunction(check.cond, self.lane_guard, span))
        if not check.cond.shape:
            return self.guard(check.cond, check.cls, span, check.message, generated=True)
        if self.caught:
            raise CaptureError(span, CAUGHT_TILE_FAILURE)
        if self.finalized:
            raise CaptureError(span, FINALLY_TILE_FAILURE)
        raised = self.raise_site(check.cls, span, [self.as_payload(check.message, span)], generated=True)
        return replace(raised, cond=check.cond)

    def checked_indices(self, ref: TensorRef, items: list[Expr], node: ast.AST) -> list[Expr]:
        """The indices of a scalar element access, each checked against its extent on the CPU before it."""
        if not self.target.loop_blocks or any(isinstance(index, SliceExpr) for index in items):
            return items
        span = self.module.span(node)
        name = self.shared_names.get(ref.path[0], ref.path[0]) if ref.space is Space.SHARED else ".".join(ref.path)
        checked = []
        for axis, index in enumerate(items):
            extent = self.axis_extent(ref, axis, span)
            if (
                (isinstance(index, Const) and ref.space is Space.SHARED)
                or self.owned_in_range(index, extent)
                or self.host_checked(ref, index)
            ):
                checked.append(index)
                continue
            held = self.temporary(index) if self.has_effect(index) else index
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

    def host_checked(self, ref: TensorRef, index: Expr) -> bool:
        """Whether the host proves `index` in range for an element of `ref` before every launch.

        It does for the item of an open `items` loop: the launch reads each such axis of a parameter
        (`space.item_indexes`) and refuses one shorter than the loop's count (`space.item_extent`)."""
        return (
            isinstance(index, Var)
            and index.name in self.owned
            and ref.space is Space.GLOBAL
            and ref.path[0] in self.entry_names
        )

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

    def power(self, base: Expr, exponent: Expr, node: ast.AST) -> Expr:
        """Integer powers are repeated multiplication, checked like `*`; other float powers use libm."""
        dtype, span = base.dtype, self.module.span(node)
        if isinstance(base, Const) and isinstance(exponent, Const) and dtype.is_py and exponent.dtype.is_py:
            value = base.value**exponent.value
            if isinstance(value, complex):
                raise self.error(node, "a constant power must be real; convert the base to T.f32 for IEEE NaN")
            folded = PY_INT if dtype == PY_INT and isinstance(exponent.value, int) and exponent.value >= 0 else PY_FLOAT
            return Const(folded, value, span=span)
        if isinstance(exponent, Const) and isinstance(exponent.value, int):
            n = exponent.value
            if n < 0 and (dtype.is_int or dtype == PY_INT):
                raise self.error(node, "negative integer powers return a Python float; convert the base to T.f32")
            if n >= 0 and (not dtype.is_float or n <= 8):
                if n == 0:
                    one = Const(dtype, 1.0 if dtype.is_float else 1, span=span)
                    return (
                        self.binary(Op.ADD, Fill(base.type, value=zero_const(base.dtype, span), span=span), one, node)
                        if isinstance(base.type, TileType)
                        else one
                    )
                if not isinstance(base.type, TileType):
                    base = self.temporary(base)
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
            power = exponent.dtype
            if power.is_float or power == PY_FLOAT:
                return self.power(self.convert(power if power.is_float else F32, base, node), exponent, node)
            match node:
                case ast.BinOp(right=source) | ast.AugAssign(value=source) | ast.Call(args=[_, source]):
                    pass
                case _:
                    source = node
            raise self.needs_constant(source, exponent, "an integer exponent")
        if not isinstance(base.type, TileType) and not (base.dtype.is_float or base.dtype.kind is Kind.PY_FLOAT):
            raise self.error(node, f"`pow` is not defined for {base.type}")
        if base.dtype.is_py and exponent.dtype.is_py:
            base, exponent = self.convert(F32, base, node), self.convert(F32, exponent, node)
        call = call_to("pow", self.held_operand(base, node), self.held_operand(exponent, node))
        return self.operation_call(operation_source.named_function("krn.math.pow"), located(call, node))

    def visit_Compare(self, node: ast.Compare) -> Expr:
        """`a < b < c` is `a < b and b < c`, each operand evaluated once and only where those before it hold."""
        if any(isinstance(op, ast.Is | ast.IsNot) for op in node.ops[1:]):
            raise self.error(node, f"`{ast.unparse(node)}` chains `is`: test one operand, as `x is None`")
        if len(node.ops) == 1:
            return self._compare_once(node)
        first = self.hold(self.expr(node.left), node.left, "_operand")
        return self._chain(self.expr(first), tuple(zip(node.ops, node.comparators, strict=True)), node)

    def _compare_once(self, node: ast.Compare) -> Expr:
        """One comparison: of enum members, of identity, of membership, or of two values."""
        if (folded := self.enum_compare(node)) is not None:
            return folded
        if isinstance(node.ops[0], ast.Is | ast.IsNot):
            return self.identity(node)
        if isinstance(node.ops[0], ast.In | ast.NotIn):
            return self.membership(node)
        return self.binary(COMPARES[type(node.ops[0])], self.expr(node.left), self.expr(node.comparators[0]), node)

    def membership(self, node: ast.Compare) -> Expr:
        """`x in items` over a register sequence: `x` equals one of them, and `not in` none of them."""
        if not self.sequence_candidate(node.comparators[0]):
            raise self.error(
                node,
                f"`{ast.unparse(node)}` tests membership in a value that is not a register sequence: write the "
                "items as a tuple or a module tuple of constants",
            )
        inside = isinstance(node.ops[0], ast.In)
        left = self.expr(node.left)
        held = left if isinstance(left, Const | Param) else self.expr(self.hold(left, node.left, "_member"))
        compare, join = (Op.EQ, Op.LOR) if inside else (Op.NE, Op.LAND)
        result: Expr = Const(U1, not inside, span=self.module.span(node))
        for item in self.compile_sequence(node.comparators[0]).items:
            test = self.binary(compare, held, self.require_expr(item, node), node)
            result = self.binary(join, result, test, node)
        return result

    def _chain(self, left: Expr, pairs: tuple[tuple[ast.cmpop, ast.expr], ...], node: ast.Compare) -> Expr:
        """The comparisons of `left` with each operator and comparator, each in the arm of those before."""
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
        """`value op operand`, where `operand` is captured only when `value` does not decide the result."""
        if isinstance(value, Const) and bool(value.value) == (op is Op.LOR):
            return value
        with self.collecting() as body:
            self.passed.append(value if op is Op.LAND else Unary(value.type, Op.NOT, value, span=value.span))
            right = operand()
            self.passed.pop()
        if not body or isinstance(value.type, TileType) or isinstance(right.type, TileType):
            self.out.extend(body)
            return self.binary(op, value, right, node)
        flag = self.declare(self.fresh("short_circuit"), U1, node)
        self.out.append(Assign(flag, value, span=self.module.span(node)))
        body.append(Assign(flag, right, span=self.module.span(node)))
        self.meanings[flag.name] = Binary(U1, op, value, right, span=self.module.span(node))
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
        if isinstance(node.op, ast.USub):
            operand = self.numbered(Op.NEG, operand, operand, node)
        dtype = operand.dtype
        if dtype.kind is Kind.TOKEN:
            raise self.opaque_token("a unary operator", node)
        match node.op:
            case ast.Not() if dtype == U1:
                return (
                    Const(U1, not operand.value, span=span)
                    if isinstance(operand, Const)
                    else Unary(operand.type, Op.NOT, operand, span=span)
                )
            case ast.USub() if dtype in tabled.PAIRS:
                return self.call_row(STORED_FILE, "negative", [operand], node)
            case ast.USub() if dtype in tabled.TABLED or dtype in tabled.COMPLEX:
                return self.table_read("negative", dtype, [operand], node)
            case ast.USub() if self.untabled(dtype):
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

    def value_arm(self, node: ast.expr, side: Expr) -> Expr:
        """A branch of a runtime conditional, which must be a value, never a device function.

        A condition that reads entry ints is a `NeedsConstant`, so the launch keys them and the choice folds."""
        value = self.binding(node)
        if isinstance(value, FunctionVal | OperationVal):
            refusal = self.error(
                node,
                f"a runtime condition cannot select `{ast.unparse(node)}`, a device function: choose it with a "
                "capture-time constant, or branch with if/else and assign the function in each arm",
            )
            raise NeedsConstant(refusal, entries) if (entries := self.entry_params(side)) else refusal
        return self.require_expr(value, node)

    def visit_IfExp(self, node: ast.IfExp) -> Binding | None:
        cond = self.truth(node.test)
        if isinstance(cond, Const):
            return self.binding(node.body if cond.value else node.orelse)
        span = self.module.span(node)
        try:
            (then, then_body), (orelse, else_body) = self.arms(cond, node, span)
        except CaptureError as error:
            raise self.keyed_refusal(error, cond) from None
        self.refuse_joined_arms(then, orelse, then_body, else_body, node)
        if any(isinstance(e.type, TileType) for e in (cond, then, orelse)):
            self.out.extend((*then_body, *else_body))
            return self.where(cond, then, orelse, span)
        return self.branch_value(cond, then, then_body, orelse, else_body, node)

    def arms(self, cond: Expr, node: ast.IfExp, span: Span) -> tuple[tuple[Expr, list[Stmt]], tuple[Expr, list[Stmt]]]:
        """Each arm of a runtime conditional expression with its statements, the second under `not cond`."""
        return self.arm(cond, node.body, node), self.arm(Unary(cond.type, Op.NOT, cond, span=span), node.orelse, node)

    def keyed_refusal(self, error: CaptureError, cond: Expr) -> CaptureError:
        """A refusal under a condition that reads entry ints, as a request to key them so that it folds."""
        entries = () if isinstance(error, NeedsConstant) else self.entry_params(cond)
        return NeedsConstant(error, entries) if entries else error

    def refuse_joined_arms(
        self, then: Expr, orelse: Expr, then_body: list[Stmt], else_body: list[Stmt], node: ast.AST
    ) -> None:
        """Refuse an arm with a barrier, a collective or an arrival, which only its own threads reach."""
        if any(joins_value(e) for e in (then, orelse)) or joins((*then_body, *else_body)):
            raise self.error(
                node,
                "a barrier or a collective sits in one arm of a conditional expression, so only the threads of that "
                "arm reach it: compute it before the conditional and select its result",
            )
        if any(e.dtype.kind is Kind.TOKEN for e in (then, orelse)):
            raise self.error(
                node,
                "an mbarrier arrival sits in one arm of a conditional expression, and its token joins with nothing: "
                "bind each arrival to a name before the conditional",
            )

    def branch_value(
        self, cond: Expr, then: Expr, then_body: list[Stmt], orelse: Expr, else_body: list[Stmt], node: ast.AST
    ) -> Expr:
        """A scalar conditional from its captured arms: a select, or an `if` around the statements they need."""
        then, orelse = self.counted(then, orelse), self.counted(orelse, then)
        then, orelse = self.floated(then, orelse, node), self.floated(orelse, then, node)
        dtype = self.arith.common(then.dtype, orelse.dtype)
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
        """`where(c, x, y)` with each arm captured under its side of `c`, as the arms of a conditional are."""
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

    def poly_call(self, node: ast.Call) -> Expr:
        """`poly(x, (c0, c1, ..., cn))` is c0 + c1 x + ... + cn x**n by Horner's rule."""
        x, coefficients = self.series_operands("poly", node)
        fused = self.expr(x).dtype in (F32, F64)
        total = coefficients[-1]
        for coefficient in reversed(coefficients[:-1]):
            step = ast.BinOp(ast.BinOp(total, ast.Mult(), x), ast.Add(), coefficient)
            total = self.fused_step(x, total, coefficient, node) if fused else step
        return self.expr(located(total, node))

    def fused_step(self, x: ast.Name, total: ast.expr, coefficient: ast.expr, node: ast.Call) -> ast.Name:
        """One step of Horner's rule, `fma(x, total, coefficient)`, computed and read back through a name."""
        fma = operation_source.named_function("krn.math.fma")
        call = located(ast.Call(node.func, [x, total, coefficient], []), node)
        return self.held_operand(self.require_expr(self.call_operation(fma, call), node), node)

    def cheb_call(self, node: ast.Call) -> Expr:
        """`cheb(x, (c0, c1, ..., cn))`, the series c0 T0(x) + ... + cn Tn(x), by Clenshaw's recurrence.

        b(k) = c(k) + 2 x b(k+1) - b(k+2) runs from b(n+1) = b(n+2) = 0 down to c0 + x b(1) - b(2)."""
        x, coefficients = self.series_operands("cheb", node)
        first = second = self.series_term(ast.BinOp(x, ast.Mult(), ast.Constant(0.0)), node)
        for coefficient in reversed(coefficients[1:]):
            twice = ast.BinOp(ast.BinOp(ast.Constant(2.0), ast.Mult(), x), ast.Mult(), first)
            step = ast.BinOp(ast.BinOp(coefficient, ast.Add(), twice), ast.Sub(), second)
            first, second = self.series_term(step, node), first
        last = ast.BinOp(ast.BinOp(coefficients[0], ast.Add(), ast.BinOp(x, ast.Mult(), first)), ast.Sub(), second)
        return self.expr(located(last, node))

    def series_operands(self, name: str, node: ast.Call) -> tuple[ast.Name, list[ast.expr]]:
        """The value of a `poly` or `cheb` call, held under a name, and its coefficients, the constant first."""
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
        """The tuple a name stands for where coefficients are named, else the expression as written."""
        if isinstance(written, ast.Name) and written.id in self.module.constants:
            return copy.deepcopy(self.module.constants[written.id])
        found = self.module.sketch(written) if isinstance(written, ast.Name | ast.Attribute) else None
        if isinstance(found, Sequence) and found and all(isinstance(part, int | float) for part in found):
            parts: list[ast.expr] = [ast.Constant(part) for part in found]
            return located(ast.Tuple(parts, ast.Load()), written)
        return written

    def series_term(self, written: ast.expr, node: ast.Call) -> ast.Name:
        """The value of an expression of a series, computed once and read back through a name."""
        return self.held_operand(self.temporary(self.expr(located(written, node))), node)

    def arm(self, side: Expr, node: ast.expr, site: ast.AST) -> tuple[Expr, list[Stmt]]:
        """The value and the statements of an arm, captured with the lanes that all sides around it admit."""
        with self.collecting() as body:
            outer, span = self.lane_guard, self.module.span(site)
            self.lane_guard = side if outer is None else self.conjunction(outer, side, span)
            value = self.value_arm(node, side)
            self.lane_guard = outer
        return value, body

    def conjunction(self, a: Expr, b: Expr, span: Span) -> Expr:
        """`a and b` lane by lane: a u1 tile where either side is one, aligned as a tile step's operands."""
        shape = self.broadcast(a.type, b.type, span)
        lhs, rhs = self.aligned((a, b), span)
        return Binary(U1 if shape is None else TileType(U1, shape), Op.LAND, lhs, rhs, span=span)

    def held_call(self, node: ast.Call, *values: Expr) -> ast.Call:
        """The call `node` on values already captured, each held under a name so the call reads it once."""
        return located(ast.Call(node.func, [self.held_operand(value, node) for value in values], []), node)

    def check_broadcast_effects(
        self, operands: Sequence[Expr], shape: tuple[int, ...] | None, node: ast.AST | Span
    ) -> None:
        def atomic(expression: Expr) -> bool:
            return isinstance(expression, Atomic) or any(atomic(child) for child in children(expression))

        if shape is not None and any(not operand.shape and atomic(operand) for operand in operands):
            raise self.error(
                node,
                "bind scalar atomic results to local variables before broadcasting over a tile; "
                "the scalar emitter would otherwise repeat the atomic for each lane",
            )

    def complex_operands(self, op: Op, lhs: Expr, rhs: Expr, node: ast.AST) -> tuple[Expr, Expr]:
        """The operands of `+ - * /` as two values of one complex type."""
        if op not in COMPLEX_FOLDS:
            raise self.error(node, f"`{op}` is not defined for complex values: {COMPLEX_TAKES}")
        first, second = self.complex_pair(lhs, rhs, node)
        if not first.dtype.arithmetic:
            raise self.stored_only(str(op), first.dtype, node)
        return first, second

    def complex_equality(self, op: Op, lhs: Expr, rhs: Expr, node: ast.AST) -> Expr:
        """`lhs == rhs` or `lhs != rhs` of complex values, from their parts, as NumPy compares them."""
        a, b = self.literal_value(lhs), self.literal_value(rhs)
        if a is not None and b is not None:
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
        left, right = lhs.dtype, rhs.dtype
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
        """The complex type 2 operands compute in."""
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
        """`value` as the complex type `dtype`, or None where that type does not take it."""
        own = value.dtype
        if own == dtype:
            return value
        if own == PY_COMPLEX and isinstance(value, Math):
            return self.complex_of_parts(dtype, value.args[0], value.args[1], node)
        if own == part_of(dtype) or (isinstance(value, Const) and own.is_py):
            return self.complex_of_parts(dtype, value, Const(PY_FLOAT, 0.0, span=self.site(node)), node)
        return None

    def folded_complex(self, op: Op, lhs: Expr, rhs: Expr, node: ast.AST) -> Expr | None:
        """`lhs op rhs` of 2 untyped literals, folded as Python does, or None where an operand is typed."""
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
        """A Python complex literal: its 2 parts as Python floats, until an operand gives it a type."""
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
                return complex(math.inf if value > 0 else -math.inf)
        return None

    def complex_refusal(self, node: ast.AST, what: str) -> CaptureError:
        """The refusal of a complex form that is not built, with what a complex value takes today."""
        return self.error(
            node,
            f"{what} is not built yet (#complex-arithmetic): build a complex value from two parts, as "
            "`c64(real, imag)`, or convert a real one with `.to(T.c64)`",
        )

    def complex_from_parts(self, dtype: Dtype, node: ast.Call) -> Expr:
        """`c64(real, imag)`: a complex value of two parts of its component type, which literals adopt."""
        args = self.arguments(node, ("real", "imag"))
        part = part_of(dtype)
        parts = [self.expr(args[name]) for name in ("real", "imag")]
        for value in parts:
            if not (isinstance(value, Const) and value.dtype.is_py) and value.dtype != part:
                raise self.error(
                    node,
                    f"`{ast.unparse(node.func)}` takes two {part} parts, got {value.dtype}: convert "
                    f"the part with .to({part})",
                )
        return self.complex_of_parts(dtype, parts[0], parts[1], node)

    def complex_conversion(self, dtype: Dtype, e: Expr, node: ast.AST) -> Expr:
        """An explicit conversion to a complex type."""
        source = e.dtype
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
        """The complex value of `dtype` whose parts are `real` and `imag`."""
        part = part_of(dtype)
        real, imag = self.aligned([self.coerce(value, part, node) for value in (real, imag)], node)
        shape = self.broadcast(real.type, imag.type, node)
        self.check_broadcast_effects((real, imag), shape, node)
        return Math(shaped(dtype, shape), Fn.COMPLEX, (real, imag), span=self.site(node))

    def complex_math(self, fn: Fn, value: Expr, node: ast.AST) -> Expr:
        """A part or the modulus of a complex value, as floats of the component type, or its conjugate."""
        dtype = value.dtype if fn is Fn.CONJ else part_of(value.dtype)
        return Math(retype(value.type, dtype), fn, (value,), span=self.module.span(node))

    def complex_value(self, node: ast.expr, kind: Kind = Kind.COMPLEX) -> Expr | None:
        """The complex value an expression of the kernel is, or the fraction for `Kind.RATIONAL`, else None.

        A name that is not a local of the kernel is left to its own refusal, so that `np` keeps its message."""
        local = isinstance(node, ast.Name) and node.id in self.env
        if not (local or isinstance(node, (ast.Subscript, ast.BinOp, ast.UnaryOp))):
            return None
        value = self.binding(node)
        return value if isinstance(value, Expr) and value.dtype.kind is kind else None

    def floated(self, value: Expr, other: Expr, node: ast.AST) -> Expr:
        """`value` converted to a float where it is a fixed-width integer meeting one, as in C.

        The index of a loop is a plain number, and one that meets a plain float gives an f32."""
        mine, theirs = value.dtype, other.dtype
        if mine == PY_INT and theirs == PY_FLOAT and self.counts_passes(value):
            return self.convert(F32, value, node)
        if not mine.is_int or mine == U1 or not (theirs.is_float or theirs == PY_FLOAT):
            return value
        return self.convert(theirs if theirs.is_float else F32, value, node)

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

    def is_complex_type(self, node: ast.expr) -> bool:
        """Whether the name or dotted name is a complex number type, `c64` or `c128`, of `krn`."""
        return get_origin(self.module.sketch(node)) is cfp

    def binary(self, op: Op, lhs: Expr, rhs: Expr, node: ast.AST) -> Expr:
        """Type check `lhs op rhs` with the design's arithmetic and build the node, folding literals."""
        if Kind.TOKEN in (lhs.dtype.kind, rhs.dtype.kind):
            raise self.opaque_token(f"`{op}`", node)
        lhs, rhs = self.aligned((lhs, rhs), node)
        lhs, rhs = self.numbered(op, lhs, rhs, node), self.numbered(op, rhs, lhs, node)
        lhs, rhs = self.counted(lhs, rhs), self.counted(rhs, lhs)
        if op not in INTEGER_ONLY:
            lhs, rhs = self.floated(lhs, rhs, node), self.floated(rhs, lhs, node)
        if Kind.PACKED in (lhs.dtype.kind, rhs.dtype.kind):
            return self.packed_binary(op, lhs, rhs, node)
        if op in COMPARISONS and self.mixed_integers(lhs, rhs):
            return self.compare_integers(op, lhs, rhs, node)
        left, right = lhs.dtype, rhs.dtype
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
            left, right = lhs.dtype, rhs.dtype
        shift = op in (Op.SHL, Op.SHR)
        keeps = shift and not left.is_py and (right.is_int or right == PY_INT)
        dtype = left if keeps else self.arith.common(left, right)
        if dtype is None:
            hint = "int to float is never implicit; " if left.is_float != right.is_float else ""
            raise self.error(
                node, f"dtype mismatch in `{op}`: {left} and {right}; {hint}convert one side: {left}(x) or x.to({left})"
            )
        if op in INTEGER_ONLY and not (dtype.is_int or dtype == PY_INT):
            raise self.error(node, f"`{op}` is only defined for integers, got {dtype}")
        shape = self.broadcast(lhs.type, rhs.type, node)
        self.check_broadcast_effects((lhs, rhs), shape, node)
        compare = op in COMPARISONS or op in (Op.LAND, Op.LOR)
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
        if isinstance(lhs, Const) and isinstance(rhs, Const) and op in FOLDS and self.foldable(op, dtype, lhs, rhs):
            if op in (Op.DIV, Op.MOD) and rhs.value == 0:
                raise self.error(node, "division by a constant zero", ConstantZeroDivisionError)
            value = FOLDS[op](lhs.value, rhs.value)
            return Const(result, value if dtype.is_py or compare else _wrap(dtype, value), span=span)
        return Binary(shaped(result, shape), op, lhs, rhs, span=span)

    @staticmethod
    def foldable(op: Op, dtype: Dtype, lhs: Const, rhs: Const) -> bool:
        """Whether two constants fold at capture: Python numbers, comparisons, and integers of one type.

        The result wraps as the device wraps it. A shift by the type's width or more does not fold, as devices disagree
        on it."""
        if dtype.is_py or op in (*COMPARISONS, Op.LAND, Op.LOR):
            return True
        scalar = not isinstance(lhs.type, TileType) and not isinstance(rhs.type, TileType)
        wide = op in (Op.SHL, Op.SHR) and isinstance(rhs.value, int) and rhs.value >= dtype.bits
        return scalar and dtype.is_int and dtype.standard and not wide

    def held_binary(self, op: Op, dtype: Dtype, lhs: Expr, rhs: Expr, node: ast.AST) -> Expr:
        """`lhs op rhs` of a narrow float with no table, in the float that holds it, rounded once back."""
        wide = narrow_floats.holder(dtype)
        first, second = (self.convert(wide, self.coerce(value, dtype, node), node) for value in (lhs, rhs))
        result = self.binary(op, first, second, node)
        return result if result.dtype == U1 else self.convert(dtype, result, node)

    @staticmethod
    def mixed_integers(lhs: Expr, rhs: Expr) -> bool:
        """Whether two scalar integers, neither a literal, differ in width or signedness."""
        if not (isinstance(lhs.type, Dtype) and isinstance(rhs.type, Dtype)):
            return False
        left, right = lhs.type, rhs.type
        literal = (isinstance(lhs, Const) and left.is_py) or (isinstance(rhs, Const) and right.is_py)
        integers = all(d.standard and (d.is_int or d == PY_INT) for d in (left, right))
        return integers and not literal and left != right

    def compare_integers(self, op: Op, lhs: Expr, rhs: Expr, node: ast.AST) -> Expr:
        """An exact comparison of integers of two types, both widened to one; a Python int is an i64."""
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
        """A comparison of an unsigned 64-bit value with a signed one, whose sign decides first."""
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
        """An explicit conversion, `u64(x)` or `x.to(T)`; literals must fit, and a float goes toward zero."""
        if dtype == F64 and not self.target.has(Feature.FLOAT64):
            raise float64_refusal(self.target, self.module.span(node))
        if e.dtype == dtype:
            return e
        source = e.dtype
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
        narrow = is_narrow(dtype) or is_narrow(source)
        if isinstance(e, Const) and not narrow:
            return Const(dtype, convert_constant(dtype, e.value, self.module.span(node)), span=e.span)
        return Cast(retype(e.type, dtype), e, span=self.module.span(node))

    def call_row(self, file: Path, name: str, args: Sequence[Expr | TypeVal | ast.expr], node: ast.AST) -> Expr:
        """Call the kernel `name` of a file of rows that the compiler itself calls."""
        module = Module.read(file)
        function = module.defs.get(name)
        if not isinstance(function, ast.FunctionDef):
            raise self.error(node, f"`{name}` has no kernel in `{file.stem}` to inline")
        bound: dict[str, Binding] = {self.fresh("row"): arg for arg in args if not isinstance(arg, ast.expr)}
        names = iter(bound)
        written = [arg if isinstance(arg, ast.expr) else name_read(next(names)) for arg in args]
        with self.bindings(bound):
            call = located(call_to(name, *written), node)
            return self.require_expr(self.inline(module, function, call, None), node)

    def rational_from_parts(self, dtype: Dtype, node: ast.Call) -> Expr:
        """`q64(num, den)`: the fraction of two integers, in lowest terms with its sign on the numerator."""
        args = self.arguments(node, ("num", "den"))
        num, den = (self.expr(args[name]) for name in ("num", "den"))
        unsigned = den.dtype == denominator_of(dtype)
        written = self.complex_of_parts(dtype, num, self.convert(part_of(dtype), den, node) if unsigned else den, node)
        if self.module.path.resolve() in REDUCED_FILES:
            return written
        return self.call_row(RATIONAL_FILE, "reduced" if unsigned else "lowest", [written], node)

    def lifted_rational(self, value: Expr, dtype: Dtype, node: ast.AST) -> Expr:
        """`value` as the rational type `dtype`; an integer of its parts, or a Python one, is itself over 1."""
        own, part = value.dtype, part_of(dtype)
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
        """`lhs op rhs` where an operand is a fraction, by the row of `rational_rows` for the operator."""
        dtype = next(found for found in (lhs.dtype, rhs.dtype) if found.is_rational)
        first, second = (self.lifted_rational(value, dtype, node) for value in (lhs, rhs))
        if op in RATIONAL_ROWS:
            return self.call_row(RATIONAL_FILE, RATIONAL_ROWS[op], [first, second], node)
        if op not in RATIONAL_ORDER:
            raise self.error(node, f"`{op}` is not defined for fractions: {RATIONAL_TAKES}")
        row, swapped, negated = RATIONAL_ORDER[op]
        answer = self.call_row(RATIONAL_FILE, row, [second, first] if swapped else [first, second], node)
        return Unary(answer.type, Op.NOT, answer, span=self.module.span(node)) if negated else answer

    def rational_conversion(self, dtype: Dtype, e: Expr, node: ast.AST) -> Expr:
        """An explicit conversion to or from a fraction."""
        source = e.dtype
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
        if dtype.is_rational:
            den = self.convert(wanted, self.convert(denominator_of(dtype), under, node), node)
            return self.complex_of_parts(dtype, num, den, node)
        return self.binary(Op.DIV, num, self.convert(dtype, under, node), node)

    def user_convert(self, dtype: Dtype, e: Expr, node: ast.AST) -> Expr:
        """A conversion the program wrote, checked as an operation is; the compiler's own use `convert`."""
        if (
            isinstance(e, Truncate)
            and e.operand.type == dtype
            and e.dtype.kind is dtype.kind
            and e.dtype.bits > dtype.bits
        ):
            return e.operand
        return self.checked(self.convert(dtype, e, node))

    def written_convert(self, dtype: Dtype, e: Expr, node: ast.Call, operand: ast.expr, target: ast.expr) -> Expr:
        """A conversion of `operand` to the type `target` names, spelled in the kernel.

        It is refused where it can never change the value, for the signature gives the operand that type in every
        call."""
        if (found := e.dtype) != dtype:
            made = self.user_convert(dtype, e, node)
            if isinstance(made, Cast) and made.operand is e:
                self.conversions[node] = (made, found, target)
            return made
        self.conversions[node] = (e, found, target)
        if _typed_by_language(e):
            raise self.error(
                node,
                f"this conversion changes nothing: the value is {dtype} on every device and for every argument; "
                "write the value alone",
            )
        if (param := self.typed_by_signature(operand, target, dtype)) is not None:
            raise self.error(
                node,
                f"this conversion changes nothing: the signature names `{ast.unparse(param)}`, so the value is "
                f"`{ast.unparse(target)}` in every call; write the value alone",
            )
        return self.user_convert(dtype, e, node)

    def typed_by_signature(self, operand: ast.expr, target: ast.expr, dtype: Dtype) -> ast.arg | None:
        """The parameter whose annotation gives `operand` the type `target` names in every call, or None.

        The operand is a parameter this function never reassigns, or elements of one, and the annotation and the target
        spell the type the same way. A Python `int` or `float` names no width and a union several types, so neither
        fixes one."""
        if (param := self.typed_parameter(operand)) is None or (annotation := param.annotation) is None:
            return None
        element = slice_args(annotation.slice)[0] if isinstance(annotation, ast.Subscript) else annotation
        generic = {n.id for n in ast.walk(annotation) if isinstance(n, ast.Name) and n.id in self.types}
        if generic:
            named = (target.id, element.id) if isinstance(target, ast.Name) and isinstance(element, ast.Name) else ()
            return param if named and named[0] == named[1] and named[0] in generic else None
        fixed = all(
            n.id not in self.env and n.id not in self.types and self.module.known(n.id) is not None
            for n in ast.walk(target)
            if isinstance(n, ast.Name)
        )
        try:
            named = self.module.resolve(annotation, self.types)
        except CaptureError:
            return None
        typed = (named.dtype if isinstance(named, TensorType) else named) == dtype and not dtype.is_py
        return param if fixed and typed else None

    def typed_parameter(self, node: ast.expr) -> ast.arg | None:
        """The parameter that `node` names or indexes, if never reassigned and annotated with one type."""
        match node:
            case ast.Name(id=name) | ast.Subscript(value=ast.Name(id=name)) if not self.assigned[name]:
                definition = self.frames[-1] if self.frames else self.entry_definition
            case _:
                return None
        param = next((p for p in parameters(definition) if p.arg == name), None) if definition else None
        if param is None or (annotation := param.annotation) is None or isinstance(annotation, ast.Constant):
            return None
        plain = len(union_members(annotation)) == 1 and _annotation_head(annotation) not in ("tuple", "list")
        return param if plain else None

    def holds_floats(self, tensor: ast.expr) -> bool:
        """Whether the signature makes `tensor`, a parameter, a tensor of floats in every call."""
        annotation = param.annotation if (param := self.typed_parameter(tensor)) else None
        if not isinstance(annotation, ast.Subscript):
            return False
        element = slice_args(annotation.slice)[0]
        definition = self.frames[-1] if self.frames else self.entry_definition
        own = [p for p in definition.type_params if isinstance(p, ast.TypeVar)] if definition else []
        if isinstance(element, ast.Name) and element.id in self.types:
            bound = next((p for p in own if p.name == element.id and p.bound is not None), None)
            return bound is not None and not any(self.admits(self.module, bound, d) for d in (I32, U32, U1, C64))
        try:
            named = self.module.resolve(annotation, self.types)
        except CaptureError:
            return False
        return isinstance(named, TensorType) and named.dtype.is_float

    def dtype_arg(self, node: ast.expr) -> Dtype:
        """A number type argument: `T.f32`, `T.fp.mmax(16)`, `T.acc(a.dtype)`, or a `type[F]` field."""
        value = self.binding(node)
        if not isinstance(value, TypeVal):
            raise self.error(node, f"expected a number type like T.f32, got `{ast.unparse(node)}`")
        return value.dtype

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
            if parameter in spec.optional and (value is None or _names_none(value)):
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

    def helper_barrier(self, name: str) -> None:
        """Note a block, cluster or grid barrier that a helper of the user's makes under a branch of its own.

        The call that starts the helper is refused for it, as for a join at the call."""
        barrier = name.partition(".")[0] in ("block", "grid", "cluster") and operation.is_collective(name)
        if barrier and self.frames and self.is_guarded():
            self.join(self.frames[0].name, group_of(name), self.call_sites[0])

    def family(self, entry: catalog.Entry, node: ast.Call) -> Intrinsic | Atomic | Packed | Seq:
        """Bind a catalog contract without widening typed kernel operands."""
        signature = entry.signature
        assert signature is not None
        given = self.arguments(node, tuple(p.name for p in signature.params))
        types = {str(t): t for t in (U32, I32, U64, I64, F32, F64, U1, TOKEN)}
        operands: list[Expr] = []
        for parameter in signature.params:
            argument, kind = given[parameter.name], parameter.kind.split()[-1]
            if kind == "const":
                operands.append(self.family_constant(entry, parameter.name, argument, node))
                continue
            value = self.family_argument(parameter, argument, node)
            if kind == "T" and "T" not in types:
                types["T"] = types[signature.types[0]] if value.dtype.is_py and signature.types else value.dtype
                if str(types["T"]) not in signature.types:
                    raise self.error(node, f"`{entry.name}` accepts {', '.join(signature.types)}, got {value.dtype}")
            operands.append(self.exact(value, types[kind], node, f"argument `{parameter.name}`"))
        if entry.name in BULK_COPIES:
            self.bulk_guards(entry.name, operands, node)
        if entry.atomic is not None:
            return self.scoped_atomic(entry, operands, node)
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

    def family_constant(self, entry: catalog.Entry, name: str, argument: ast.expr, node: ast.Call) -> Const:
        """An argument of a catalog function that is part of the instruction."""
        constant = self.const_value(argument, f"argument `{name}`")
        if not isinstance(constant, int):
            raise self.error(node, f"argument `{name}` must be a capture-time integer")
        if entry.name == "acopy.copy" and constant not in (1, 2, 4):
            raise self.error(node, "argument `count` must be 1, 2, or 4 elements")
        if entry.name == "acopy.wait" and not 0 <= constant <= 7:
            raise self.error(node, "argument `pending` must be between 0 and 7")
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
            reason = (
                f"needs {entry.feature.name}, which target {self.target.arch} lacks"
                if entry.feature is not None and not self.target.has(entry.feature)
                else f"has no lowering for target {self.target.arch}: {entry.note or 'no instruction'}"
            )
            if path.startswith("warp.reduce_") and entry.feature is not None and not self.target.has(entry.feature):
                reason += f"; {entry.note}"
            if path == "grid.sync" and self.target.loop_blocks:
                reason += f"; {GRID_BARRIER_INSTEAD}"
            raise self.lacking(
                path,
                f"`{path}` {reason}; targets that have it: {supported or 'none'}",
                "use a portable expression, or a target that has it" if supported else "use a portable expression",
                node,
            )

    def math_constant(self, constant: MathConstant, node: ast.Subscript) -> Const:
        """`cte.ln2[x.dtype]`: a constant of `krn.math.cte` rounded once to the float type that indexes it."""
        index = self.binding(node.slice)
        if not isinstance(index, TypeVal) or not index.dtype.is_float:
            raise self.error(node.slice, f"`{ast.unparse(node.value)}` is indexed by a float type, such as `x.dtype`")
        return Const(index.dtype, constant.rounded(index.dtype), span=self.module.span(node))

    def scaled_constant(self, node: ast.Call) -> Const | None:
        """`cte.ln2.scaled(62)`: a constant of `krn.math.cte` times a power of two, as an integer."""
        if not (isinstance(node.func, ast.Attribute) and node.func.attr == "scaled"):
            return None
        if not isinstance(constant := self.module.sketch(node.func.value), MathConstant):
            return None
        places = self.const_value(node.args[0], "the binary places of a scaled constant")
        return Const(PY_INT, constant.scaled(int(places)), span=self.module.span(node))

    def visit_Call(self, node: ast.Call) -> Binding | None:
        if (scaled := self.scaled_constant(node)) is not None:
            return scaled
        match func := node.func:
            case ast.Name(id=name) if name in self.element_steps:
                return self.operation_call(self.element_steps[name], node)
            case ast.Subscript(value=ast.Attribute(value=value, attr=attr)) if attr.removesuffix(
                "_"
            ) in BLOCK_TEMPLATES and isinstance(base := self.binding(value), Expr):
                return self.block_call(base, func, node)
            case ast.Attribute(value=value, attr="ein") if isinstance(base := self.binding(value), Expr) and isinstance(
                base.type, TileType
            ):
                return self.tile_ein(base, node)
        if operation.any_registered() and (function := self.registered_operation(func)) is not None:
            return self.call_operation(function, node)
        match func:
            case ast.Name(id=name) if name in self.fold_types:
                return self.fold_term(node.args[0], self.fold_types[name])
            case ast.Subscript(value=ast.Name(id=name)) if (
                (found := self.module.lookup(name))
                and isinstance(found[1], ast.ClassDef)
                and found[0].struct(found[1]).type_params
            ):
                raise self.error(node, f"construct generic struct {found[1].name} on the host")
            case ast.Name(id=name) if isinstance(value := self.env.get(name), FunctionVal):
                return self.call_callable(value, node)
        if (dtype := self.called_type(func)) is not None:
            given = self.arguments(node, ("value",))["value"]
            return self.written_convert(dtype, self.expr(given), node, given, func)
        match func:
            case ast.Subscript(value=ast.Attribute(value=value, attr=attr)) if attr in SHAPE_STEPS and isinstance(
                base := self.binding(value), Expr
            ):
                return self.shape_call(base, func, node)
            case ast.Attribute(value=ast.Subscript(value=ast.Attribute(value=value, attr="slide")), attr=attr) if (
                attr.removesuffix("_") in BLOCK_TEMPLATES and isinstance(base := self.binding(value), Expr)
            ):
                return self.slide_call(base, func, node)
        if self.user_function(node):
            return self.user_call(node)
        path = dotted(func)
        return self.call_method(node) if (path or "").split(".")[0] in self.env else self.call_path(path, node)

    def call_path(self, path: str | None, node: ast.Call) -> Binding | None:
        """A call of a function of the program or of krn by its dotted `path`, else of a method of a value."""
        func = node.func
        if path in {f"{s}.{f}" for s, f in CELLS}:
            raise self.error(node, f"`{path}()` needs an axis; write `{path}().x`, `.y` or `.z`")
        if path == "warp.size":
            self.arguments(node, ())
            return Const(PY_INT, self.target.warp_size, span=self.module.span(node))
        if path in COMPOSED_COLLECTIVES:
            return self.composed_collective(path, node)
        if path in INTRINSICS:
            value = self.intrinsic(path, node.args, node, node.keywords)
            if path != "warp.match_all":
                return value
            mask = self.declare(self.fresh("match_mask"), U64, node)
            self.out.append(Assign(mask, value, span=self.module.span(node)))
            return Packed((mask, self.binary(Op.NE, mask, Const(U64, 0, span=mask.span), node)))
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
                node, f"`{path}` has no lowering for target {self.target.arch}; targets that have it: none"
            )
        if isinstance(func, ast.Name) or callee is not None or self.undefined_receiver(func):
            return self.call_package(callee, node)
        return self.call_method(node)

    def call_method(self, node: ast.Call) -> Binding | None:
        """A call of a method of a value of the kernel."""
        if not isinstance(func := node.func, ast.Attribute):
            raise self.no_call(node)
        name, plain = func.attr, func.attr.removesuffix("_")
        if isinstance(func.value, ast.Call) and ast.unparse(func.value.func) == "super":
            return self.super_call(name, func.value, node)
        if isinstance(owner := self._imported_module(func.value), ModuleType):
            raise self.error(node, f"`{owner.__name__}` has no `{name}`")
        match base := self.binding(func.value):
            case Seq() if name in ("append", "extend", "insert", "pop", "clear", "remove"):
                raise self.error(node, FIXED_SEQUENCE)
            case StructVal(definition=definition) if name in definition.methods:
                if name in ("inclusive_scan", "inclusive_scan_pair"):
                    self.refuse_portable_scan(node, name)
                return self.inline(definition.module, definition.methods[self.host_method(base, name)], node, base)
            case Expr():
                return self.call_step(base, func, node)
            case TensorVal(ref=ref) if name in WHOLE_REDUCTIONS:
                if self.owned and ref.type.rank == 1 and self.is_given(ref):
                    row = ast.Attribute(all_of(func.value), name, ast.Load())
                    return self.binding(located(ast.Call(row, node.args, node.keywords), node))
                return TensorFold(self, name, ref, node).emit()
            case TensorVal() if self.whole_tensor_step(plain):
                return self.whole_tensor(name, base, func.value, node)
        raise self.no_call(node)

    def call_step(self, base: Expr, func: ast.Attribute, node: ast.Call) -> Binding | None:
        """A call of a method of a scalar or a tile."""
        name, plain = func.attr, func.attr.removesuffix("_")
        if name in COMPOSED and isinstance(base.type, TileType):
            return self.binding(spread(node, func.value, name))
        if base.dtype.kind is Kind.COMPLEX and name in COMPLEX_PARTS:
            raise self.error(node, f"`{name}` is an attribute of a complex value: write `z.{name}`")
        if is_step := self.is_step(base, plain):
            self.steps.append(Step(name, Span.of_method(self.module.file, node)))
        if method := getattr(self, f"method_{name}", None):
            return method(base, node)
        if is_step:
            return self.fluent(name, base, node)
        if isinstance(base.type, Dtype):
            raise self.scalar_method_refusal(plain, base, node)
        raise self.no_call(node)

    def no_call(self, node: ast.Call) -> CaptureError:
        return self.error(node, f"unsupported call `{ast.unparse(node.func)}(...)`")

    def called_type(self, func: ast.expr) -> Dtype | None:
        """The number type that a callee computes, as a parameter or a local holds one, else None."""
        if isinstance(func, ast.Call):
            value = self.binding(func)
        elif isinstance(func, ast.Name):
            value = TypeVal(self.types[func.id]) if func.id in self.types else self.env.get(func.id)
        else:
            return None
        return value.dtype if isinstance(value, TypeVal) else None

    def super_call(self, name: str, sup: ast.Call, node: ast.Call) -> Binding | None:
        """`super().name(...)`: the method of the base of the class whose body defines the running method."""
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
        """Whether nothing defines the `np` of `np.exp`, a call as unsupported as `foo(x)`."""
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
            return self.written_convert(dtype.dtype, self.expr(node.args[0]), node, node.args[0], node.func)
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

    def vendor_call(self, vendor: str, callee: FunctionType, node: ast.Call) -> Intrinsic | Seq:
        """A call of a `krn.lang.<vendor>` function as that instruction, or a tuple of its registers."""
        name, signature = f"{vendor}.{callee.__name__}", inspect.signature(callee)
        parameters = signature.parameters.values()
        given = self.arguments(
            node,
            tuple(p.name for p in parameters if p.default is p.empty),
            tuple(p.name for p in parameters if p.default is not p.empty),
        )
        if name == "nv.cp_async" and _names_none(given.get("src_bytes", ast.Constant(None))):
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

    def tile_share(self, columns: ast.expr) -> int:
        """The registers each of 32 lanes holds of a tile of 16 rows by `columns` columns."""
        count = int(self.const_value(columns, "argument `n`"))
        if count < 16 or count % 16:
            raise self.error(columns, "a tile in registers has a multiple of 16 columns")
        return count // 2

    def register_results(self, call: Intrinsic, count: int, node: ast.Call) -> Seq:
        """Bind every output of a single instruction before any register is used."""
        held = [self.fresh("_element") for _ in range(count)]
        span = self.module.span(node)
        for index, local in enumerate(held):
            self.assign_name(local, Part(call.type, call, index, count, span=span), node, span)
        return Seq(tuple(self.env[local] for local in held), "tuple")

    def matrix_operands(self, name: str, values: tuple[Expr, ...], node: ast.Call) -> None:
        """Check address spaces and immediate operands before lowering vector copies and matrix loads."""
        if name == "nv.cp_async":
            dst, src, size, valid = values
            if not isinstance(dst, Load) or dst.tensor.space is not Space.SHARED:
                raise self.error(node, "cp_async destination must be a shared tensor element")
            if not isinstance(src, Load) or src.tensor.space is not Space.GLOBAL:
                raise self.error(node, "cp_async source must be a global tensor element")
            if src.dtype != dst.dtype or src.dtype not in (F16, BF16, F32):
                raise self.error(node, "cp_async needs matching f16, bf16 or f32 elements")
            if not isinstance(size, Const) or type(size.value) is not int or size.value not in (4, 8, 16):
                raise self.error(node, "cp_async copies 4, 8 or 16 bytes")
            if not isinstance(valid, Const) or type(valid.value) is not int or not 0 <= valid.value <= int(size.value):
                raise self.error(node, "src_bytes must be a constant between zero and nbytes")
            self.written.add(dst.tensor.path)
        if name in ("nv.ldmatrix_x2", "nv.ldmatrix_x4"):
            src = values[0]
            if not isinstance(src, Load) or src.tensor.space is not Space.SHARED or src.dtype not in (F16, BF16):
                raise self.error(node, "ldmatrix needs a shared f16 or bf16 tensor element")
        if name == "nv.cp_async_wait_group":
            pending = values[0]
            if not isinstance(pending, Const) or type(pending.value) is not int or pending.value not in range(8):
                raise self.error(node, "cp_async_wait_group needs a constant count between 0 and 7")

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
            return None
        if file is None:
            return None
        module = Module.read(Path(file))
        found = module.lookup(callee.__name__)
        if found and (KERNEL_DECORATORS | {"struct"}) & set(decorators(found[1])):
            return found
        return None

    def registered_operation(self, node: ast.expr) -> FunctionType | None:
        """The operation that `node` names, found by the function object, whatever name the program gives it."""
        if isinstance(node, ast.Name) and isinstance(held := self.env.get(node.id), OperationVal):
            return held.operation
        if self.bound_here(node):
            return None
        function = operation_source.function_named(self.module, node)
        if function is None:
            function = self.module.sketch(node)
        return function if isinstance(function, FunctionType) and operation.registered(function) else None

    def bound_here(self, func: ast.expr) -> bool:
        """Whether the root name of a callee is a local or a parameter, which shadows any module name."""
        root = func
        while isinstance(root, ast.Attribute):
            root = root.value
        return isinstance(root, ast.Name) and (root.id in self.env or self.assigned[root.id] > 0)

    def user_function(self, node: ast.Call) -> bool:
        """Whether a call names a plain Python function outside krn, which no dispatch by name may take (N2)."""
        if self.bound_here(node.func):
            return False
        function = operation_source.function_named(self.module, node.func)
        return function is not None and function.__module__.partition(".")[0] != "krn"

    def user_call(self, node: ast.Call) -> Binding | None:
        """A call of a plain Python function of the program, expanded where it is defined."""
        written = ast.unparse(node.func)
        function = operation_source.function_named(self.module, node.func)
        if function is not None and not hasattr(function, "__wrapped__") and function.__qualname__ == function.__name__:
            try:
                definition = operation_source.definition_of(function)
            except OSError:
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
        """The arguments of a helper, each Python number in the type of a typed number beside it.

        Its parameter must admit the type, and the rule is the one that chooses an operation's row (M-4), so the body
        computes in the type its call was keyed by."""
        numbers = [
            arg.dtype if isinstance(arg, Expr) and not arg.dtype.is_py and arg.dtype not in (U1, PY_COMPLEX) else None
            for arg in args
        ]
        if (first := next(filter(None, numbers), None)) is None:
            return args
        generic, annotations = generic_names(fn), [parameter.annotation for parameter in parameters(fn)[skip:]]
        annotations += [None] * (len(args) - len(annotations))
        names = [
            next((name for member in union_members(each) if (name := element_name(member)) in generic), None)
            if each
            else None
            for each in annotations
        ]
        bound = {name: dtype for name, dtype in zip(names, numbers, strict=False) if name and dtype}
        adopted = list(args)
        for place, (arg, annotation, name) in enumerate(zip(args, annotations, names, strict=False)):
            source = bound.get(name) if name else first
            if source is None or not isinstance(arg, Expr) or not (arg.dtype.is_py or arg.dtype == PY_COMPLEX):
                continue
            if annotation is not None and self.declared_dtype(module, annotation) is not None:
                continue
            target = adopted_dtype(arg.dtype, source)
            fits = not isinstance(arg, Const) or (target.part or target).literal_error(arg.value) is None
            if fits and target != arg.dtype and not self.stays_python(module, None if name else annotation, target):
                adopted[place] = self.coerce(arg, target, node)
        return adopted

    def stays_python(self, module: Module, annotation: ast.expr | None, target: Dtype) -> bool:
        """Whether a Python number passed to a parameter keeps its Python type instead of adopting `target`.

        A union such as `int | float` adopts no type, an `int` parameter no float or complex one, and `T.Integer` none
        that it does not admit."""
        if annotation is None:
            return False
        members = union_members(annotation)
        names = [member.id for member in members if isinstance(member, ast.Name) and member.id in PY_NAMES]
        if not names:
            return not self.admits(module, ast.TypeVar("", bound=annotation), target)
        if len(names) != len(members):
            return False
        return len(names) > 1 or (names[0] == "int" and (target.is_float or target.is_complex))

    def undecorated(self, found: tuple[Module, FuncOrClass], node: ast.Call) -> tuple[Module, FuncOrClass]:
        """The definition that a name binds; one that another decorator replaces is refused by name."""
        wrapping = [d for d in decorators(found[1]) if d not in KERNEL_DECORATORS | {"struct", "on"}]
        if wrapping:
            names = ", ".join(wrapping)
            message = (
                f"`{found[1].name}` is decorated with {names}, which krn does not expand: decorate it with @kernel"
            )
            raise self.error(node, message)
        return found

    def refuse_portable_float(self, node: ast.Call, what: str, operator: str) -> None:
        """Refuse a float operand that portable numerics cannot fold by the canonical tree of `operator`."""
        if not self.canonical_numerics():
            return
        operand = self.expr(node.args[0]).dtype
        if operand.is_float and (reason := canonical_refusal(self.target, operand, operator)) is not None:
            raise self.error(
                node,
                f"a floating {what} of {operand} with `{operator}` under reproducibility=portable on "
                f"{self.target.arch}: {reason}. Instead: request reproducibility=native or repeatable, or use integers",
            )

    def refuse_portable_scan(self, node: ast.Call, method: str) -> None:
        """`refuse_portable_float` for a scan, whose operator is its second argument, or a pair scan's third."""
        if not self.canonical_numerics():
            return
        pair = method == "inclusive_scan_pair"
        operator = self.operator_name(node.args[2 if pair else 1])
        self.refuse_portable_float(node, "pair scan" if pair else "scan", operator)

    def operator_name(self, node: ast.expr) -> str:
        """The name of an operator argument, `cg.<name>` for `cg`'s own and its name for a user's function."""
        binding = self.binding(node)
        if isinstance(binding, FunctionVal) and isinstance(binding.definition, ast.FunctionDef):
            if binding.module.path.resolve() == COLLECTIVE_FILE:
                return f"cg.{binding.definition.name}"
            return binding.definition.name
        return ast.unparse(node)

    def canonical_numerics(self) -> bool:
        return NumericContract.of(current_settings().numerics).reduction_order is ReductionOrder.CANONICAL

    def host_canonical(self) -> bool:
        """Whether a block collective runs the staged tree of a host, whose one-lane warp has no shuffles."""
        return self.target.loop_blocks and self.canonical_numerics()

    def host_method(self, base: StructVal, name: str) -> str:
        """The method a call on a struct runs, `host_inclusive_scan` for a block's scan on a canonical host."""
        if name == "inclusive_scan" and base.definition.name == "ThreadBlock" and self.host_canonical():
            return "host_inclusive_scan"
        return name

    def call_operation(self, function: FunctionType, node: ast.Call) -> Binding | None:
        """Expand a registered body, or capture a `where` whose arms are checked apart from it."""
        joined = operation.collective_of(function)
        if joined is not None and not self.frames and self.is_guarded():
            self.join(joined.name, joined.group, self.module.span(node))
        if len(node.args) > 4 and function is operation_source.named_function("krn.math.fma"):
            return self.expr(self.fused_chain(node))
        if (named := next((keyword for keyword in node.keywords if keyword.arg == "method"), None)) is not None:
            return self.method_call(function, node, named)
        return self.expand_call(*self.selected(function, node))

    def expand_call(self, function: FunctionType, node: ast.Call) -> Binding | None:
        """Expand a call whose keywords are its operands, by the capture's own rule or else by its rows."""
        if function is operation_source.named_function("krn.math.where"):
            return self.where_call(function, node)
        captured = {
            "krn.math._native_row": self.native_row_call,
            "krn.math.poly": self.poly_call,
            "krn.math.cheb": self.cheb_call,
        }
        for name, call in captured.items():
            if function is operation_source.named_function(name):
                return call(node)
        return self.expand_operation(function, node)

    def fused_chain(self, node: ast.Call) -> ast.Call:
        """`fma(a, b, c, d, e, ...)` as fused steps in the order written: `fma(fma(a, b, c), d, e)`."""
        if len(node.args) % 2 == 0:
            reason = "takes 3 operands and then pairs, a multiplier and a term; name a mode with `rounding=`"
            raise self.error(node, f"`fma` {reason}")
        folded = ast.Call(node.func, node.args[:3], node.keywords)
        for multiplier, term in zip(node.args[3::2], node.args[4::2], strict=True):
            folded = ast.Call(node.func, [located(folded, node), multiplier, term], node.keywords)
        return located(folded, node)

    def method_call(self, function: FunctionType, node: ast.Call, method: ast.keyword) -> Binding | None:
        """The call `node` in the version `method` names, or in the function's own where it names None."""
        rest = [keyword for keyword in node.keywords if keyword.arg != "method"]
        plain = located(ast.Call(node.func, node.args, rest), node)
        if (named := self.version_named(method.value)) is None:
            return self.call_operation(function, plain)
        if named not in (known := operation.methods(function)):
            names = " and ".join(f"`{name}`" for name in known)
            reason = f"has {names}, not `{named}`" if known else "has one version and takes no `method`"
            raise self.error(method.value, f"`{function.__name__}` {reason}")
        chosen, call = self.selected(function, plain)
        self.asked[call] = named
        result = self.expand_call(chosen, call)
        self.one_version(function, call, self.asked.pop(call))
        return result

    def version_named(self, written: ast.expr) -> str | None:
        """The version that a `method=` names: a string, a `T.Method` argument of the kernel, or None."""
        match written.value if isinstance(written, ast.Constant) else self.binding(written):
            case str() as name:
                return name
            case VersionVal(name=name):
                return name
            case None | Absent():
                return None
        reason = '`method` names a version with a string, such as `method="precise"`, or with a `T.Method` argument'
        raise self.error(written, reason)

    def one_version(self, function: FunctionType, node: ast.Call, named: str) -> None:
        """Refuse the device's own version of a call that no row answered, which has krn's alone."""
        if node not in self.answered and named == operation.NATIVE:
            reason = (
                f"`{function.__name__}` has no `{named}` version of this operand: it has `precise`, one table or path"
            )
            raise self.error(node, reason, MethodNotImplemented)
        self.answered.discard(node)

    def selected(self, function: FunctionType, node: ast.Call) -> tuple[FunctionType, ast.Call]:
        """The operation that the mode of a call selects, and the call without its mode."""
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
        return chosen or function, located(call, node)

    def mode_argument(self, function: FunctionType, parameter: str, operands: int, node: ast.Call) -> ast.expr | None:
        """The argument a call gives the mode `parameter`, by position after the operands or by keyword."""
        after = node.args[operands:]
        named = [keyword.value for keyword in node.keywords if keyword.arg == parameter]
        if len(after) + len(named) > 1:
            raise self.error(
                (after + named)[1],
                f"`{function.__name__}` takes {operands} operands and `{parameter}`, and this call gives more",
            )
        return next(iter(after + named), None)

    def constant_mode(self, written: ast.expr) -> Sketch | None:
        """The value of a mode written with constants of `krn.types`, or None for anything else."""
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
        """`_native_row(x)`: the printed row of the operation whose body is expanded, on these operands."""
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
        """Expand a registered body at the call site, with the caller's span and its arguments bound."""
        module, definition = self.definition_of_function(function)
        if definition.args.vararg is not None and len(node.args) != len(definition.args.args):
            if len(node.args) == 1:
                return self.fold(node, function.__name__)
            return self.expr(self.left_fold(node))
        pushed: list[tuple[FunctionType, OperationKey]] = []
        narrowed: list[Dtype] = []
        if definition.args.vararg is not None:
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
        """The result of a call that computed in a float for a fraction operand, placed back as a fraction."""
        like = self.fractions.pop(node, None)
        if like is None or not isinstance(result, Expr) or not result.dtype.is_float:
            return result
        return self.call_row(DYADIC_FILE, "_dyadic", [result, like], node)

    @staticmethod
    def wider(dtype: Dtype) -> Dtype:
        """The type a call computes in where its function has no form for `dtype`: `c64` for a complex type."""
        if dtype.is_complex:
            return C64
        return narrow_floats.holder(dtype) if Builder.untabled(dtype) else F32

    @staticmethod
    def untabled(dtype: Dtype) -> bool:
        """Whether `dtype` is a float below 8 bits with no table, which computes in the float that holds it."""
        return dtype in narrow_floats.FORMATS and dtype not in tabled.TABLED

    def back_type(self, narrowed: list[Dtype], result: Binding | None) -> Dtype | None:
        """The type that a call computed in a wider type is rounded back to, or None where it is kept."""
        if not narrowed or not isinstance(result, Expr):
            return None
        held, got = narrowed[0], result.dtype
        if got == self.wider(held) or (got == F32 and self.untabled(held)):
            return held
        return part_of(held) if held.is_complex and got == F32 else None

    def narrowed_back(self, function: FunctionType, dtype: Dtype, result: Expr, node: ast.Call) -> Expr:
        """The f32 result of an emulated call rounded once to its type."""
        side = SIDES.get(function.__qualname__.rsplit("_", 1)[-1])
        if side is None:
            return self.user_convert(dtype, result, node)
        return self.call_row(ROUNDED_FILE, NARROWED[side], [result, TypeVal(dtype)], node)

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
        """The lowering of a call, in a wider type where the target has no form of the function for its own."""
        if not self.target.has(Feature.FLOAT128) and any(isinstance(arg, Expr) and arg.dtype == F128 for arg in args):
            raise float128_refusal(self.target, self.module.span(node))
        args = self.float_arguments(function, args, node)
        held = [arg.dtype for arg in args if isinstance(arg, Expr) and not isinstance(arg.type, SliceType)]
        narrow = next((dtype for dtype in held if self.is_emulated(dtype)), None)
        if narrow is not None and self.has_table(function.__name__, narrow, len(held)):
            narrow = None
        narrow = narrow or self.half_without_row(function, args, held, node)
        narrow = narrow or self.stored_without_table(function, held)
        if narrow is None or function.__name__ in tabled.SELECTING:
            return self.table_call(function, args, node) or self.lower_floats(function, args, node, pushed)
        floats = (narrow, PY_FLOAT)
        target = self.wider(narrow)
        if target in tabled.TABLED and not self.has_table(function.__name__, target, len(held)):
            target = F32
        if narrow not in HALF and narrow != C32:
            self.warn_emulated(narrow, node)
        wide = [
            self.user_convert(target, self.coerce(arg, narrow, node), node)
            if isinstance(arg, Expr) and arg.dtype in floats
            else arg
            for arg in args
        ]
        narrowed.append(narrow)
        return self.table_call(function, wide, node) or self.lower_floats(function, wide, node, pushed)

    @staticmethod
    def has_table(name: str, dtype: Dtype, operands: int) -> bool:
        """Whether the function `name` of `operands` values of a narrow float has a table of every code."""
        data = tabled.table(tabled.TABLED[dtype], name) if dtype in tabled.TABLED else None
        return data is not None and len(data) == (1 << dtype.bits) ** operands

    @staticmethod
    def is_emulated(dtype: Dtype) -> bool:
        """Whether `dtype` is a float of 8 bits or fewer, which every device converts to f32 and back."""
        return dtype in narrow_floats.FORMATS

    def half_without_row(
        self, function: FunctionType, args: list[Binding | None], held: Sequence[Dtype], node: ast.Call
    ) -> Dtype | None:
        """The half precision type or `c32` of an operand that only a wider type has a row for on the target."""
        found = next((dtype for dtype in held if dtype in HALF or dtype == C32), None)
        if found is None:
            return None
        key = self.operation_key(function, self.defaulted(function, args, node), node)
        return found if half.wider_of(key, found) == self.wider(found) else None

    def stored_without_table(self, function: FunctionType, held: Sequence[Dtype]) -> Dtype | None:
        """The `c8` or `c16` type among the operands that computes in `c64`, for want of a table."""
        found = next((dtype for dtype in held if dtype in STORED_COMPLEX), None)
        if found is None or self.stored_table(function.__name__, found, len(held)):
            return None
        return found if operation.names_type(function, C64, type(self.target)) else None

    @staticmethod
    def stored_table(name: str, dtype: Dtype, operands: int) -> bool:
        """Whether a function of `operands` values of a `c8` or a `c16` has a table, or a row on its parts."""
        if dtype in tabled.PAIRS:
            tables = tabled.part_tables(tabled.PAIRS[dtype], name)
            return operands == 1 and (name in STORED_FUNCTIONS or tables is not None)
        data = tabled.complex_table(tabled.COMPLEX[dtype], name)
        return data is not None and len(data) == (1 << dtype.bits) ** operands

    def warn_emulated(self, dtype: Dtype, node: ast.AST) -> None:
        """Warn a kernel once for each function that has no form for the narrow `dtype`, so computes wider."""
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
        """The table read of `function` for floats of 8 bits or fewer, or None for any other operands."""
        operands = [arg for arg in args if isinstance(arg, Expr) and not isinstance(arg.type, SliceType)]
        tables = (tabled.TABLED, tabled.COMPLEX, tabled.PAIRS)
        narrow = next((dtype for arg in operands if any((dtype := arg.dtype) in table for table in tables)), None)
        if narrow is None or len(operands) != len(args) or function.__name__ in tabled.SELECTING:
            return None
        return self.table_read(function.__name__, narrow, operands, node)

    def table_read(self, name: str, dtype: Dtype, operands: Sequence[Expr], node: ast.AST) -> Expr:
        """A function or an operator of the narrow float `dtype`, read from its table of every code."""
        if dtype in tabled.PAIRS:
            return self.pair_read(name, dtype, operands, node)
        paired = dtype in tabled.COMPLEX
        data = tabled.complex_table(tabled.COMPLEX[dtype], name) if paired else tabled.table(tabled.TABLED[dtype], name)
        if data is None or len(data) != (1 << dtype.bits) ** len(operands):
            raise self.lacking(
                f"{name} of a {dtype} operand",
                f"{name} has no table for {dtype}: a float of 8 bits or fewer computes by the tables of the basic "
                "functions of one or 2 operands, and of 3 where the type has 6 bits or fewer, and krn computes no "
                "function in a wider type for its caller",
                f"convert the operand with .to(T.{'c64' if paired else 'f32'}) and the result back with .to(T.{dtype})",
                node,
            )
        coerced = tuple(self.coerce(operand, dtype, node) for operand in operands)
        shape = self.shape_of(coerced, node)
        whole = dtype.part if paired and name in tabled.COMPLEX_REAL and dtype.part is not None else dtype
        result = U1 if name in tabled.TESTS or name in tabled.ORDERS or name == "signbit" else whole
        kind = shaped(result, shape)
        return Intrinsic(kind, tabled.intrinsic(dtype.bits, data), coerced, span=self.module.span(node))

    def pair_read(self, name: str, dtype: Dtype, operands: Sequence[Expr], node: ast.AST) -> Expr:
        """The function `name` of a complex value of 2 narrow floats of a byte each, such as a `c16`."""
        if name in STORED_FUNCTIONS and len(operands) == 1:
            return self.call_row(STORED_FILE, STORED_FUNCTIONS[name], list(operands), node)
        fmt = tabled.PAIRS[dtype]
        tables = tabled.part_tables(fmt, name) if len(operands) == 1 else None
        if tables is None:
            raise self.lacking(
                f"{name} of a {dtype} operand",
                f"{name} has no table for {dtype}: a complex value of 2 narrow floats computes `+ - * /` on its parts "
                "and the basic functions of one value by tables",
                f"convert the operand with .to(T.c64) and the result back with .to(T.{dtype})",
                node,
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
        """The arguments of a float function, an integer or a fraction as the widest float one of them takes.

        Python numbers alone have no type of their own, and compute in f32."""
        module, definition = self.definition_of_function(function)
        if returns_integer(module, definition):
            return args
        typevars = {p.name: p for p in definition.type_params if isinstance(p, ast.TypeVar)}
        site, family = self.module.span(node), type(self.target)
        found = []
        for index, (param, value) in enumerate(zip(parameters(definition), args, strict=True)):
            if isinstance(value, Expr) and (bound := self.element_binding(module, param, value, set(typevars), site)):
                found.append((index, value, *bound))
        plain = bool(found) and all(dtype in (PY_INT, PY_FLOAT) for *_, dtype in found)
        if plain and not any(self.admits(module, typevars[name], I32) for _, _, name, _ in found):
            numbers = {index: self.convert(F32, value, node) for index, value, *_ in found}
            return [numbers.get(index, given) for index, given in enumerate(args)]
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
        if target == F64 and not self.target.has(Feature.FLOAT64) and not source.is_rational:
            raise self.error(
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
        """The float a function of the reals computes an integer or a fraction in, else None."""
        if dtype.is_rational:
            return F64 if part_of(dtype).bits > 16 else F32
        return FLOAT_OF.get(dtype) if dtype.is_int else None

    def held_float(self, dtype: Dtype) -> Dtype | None:
        """`float_of` on this target: with no f64, a `q64` computes in f32 and a `q128` is refused by name."""
        return F32 if dtype == Q64 and not self.target.has(Feature.FLOAT64) else self.float_of(dtype)

    def float_operand(self, value: Expr, target: Dtype, node: ast.Call) -> Expr:
        """An integer or a fraction operand converted to the float `target` of its call."""
        if value.dtype.is_rational:
            self.fractions.setdefault(node, value)
            return self.user_convert(target, value, node)
        digits = value.dtype.bits - int(value.dtype.kind is Kind.SINT)
        if digits <= target.man + 1:
            return self.convert(target, value, node)
        span = self.module.span(node)
        operand = self.temporary(value)
        wide = self.temporary(self.convert(target, operand, node))
        back = Cast(operand.type, wide, span=span)
        changed = Binary(retype(operand.type, U1), Op.NE, back, operand, span=span)
        message = f"{value.dtype} value is not held exactly by {target}"
        for cond in (*(check.cond for check in Checks(back, explicit=True).conditions()), changed):
            self.out.append(self.failure(Check(cond, OverflowError, message), span))
        return wide

    def lower_operation(
        self,
        function: FunctionType,
        args: Sequence[Binding | None],
        node: ast.Call,
        pushed: list[tuple[FunctionType, OperationKey]],
    ) -> Lowered:
        """What a call lowers to: a printed name, built IR, or a body to expand with its arguments filled."""
        args = self.defaulted(function, args, node)
        key = self.operation_key(function, args, node)
        version = key.route or operation.PRECISE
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
        self.enter_body(function, key, version, pushed)
        module, definition = self.definition(lowering.site, lowering.name)
        self.bodies.add(definition)
        return module, definition, self.adopted_literals(module, definition, list(args), 0, node)

    def refuse_whole_tensor(
        self, function: FunctionType, key: OperationKey, args: Sequence[Binding | None], node: ast.Call
    ) -> None:
        """Refuse by name a function given a whole tensor where its rows are written for numbers."""
        if key.operands or not any(isinstance(arg, TensorVal) for arg in args):
            return
        try:
            resolved = operation.resolve(key)
        except operation.ShapeError:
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
        """The arguments, each one left out or None filled with the operation's default for this target."""
        fills = operation.defaults_for(function, self.target)
        if not fills:
            return list(args)
        module, definition = self.definition_of_function(function)
        named = parameters(definition)
        filled: list[Binding | None] = []
        for index, arg in enumerate(args):
            parameter = named[index] if index < len(named) else None
            if arg is None and parameter is not None and parameter.arg in fills:
                fill = fills[parameter.arg]
                declared = self.declared_dtype(module, parameter.annotation) if parameter.annotation else None
                literal = Const(PY_FLOAT if isinstance(fill, float) else PY_INT, fill, span=self.module.span(node))
                arg = literal if declared is None else self.literal_as(literal, declared, node)
            filled.append(arg)
        return filled

    @staticmethod
    def left_fold(node: ast.Call) -> ast.Call:
        """`f(a, b, c)` as `f(f(a, b), c)`: a variadic operation is its binary form, folded from the left."""
        folded = located(ast.Call(node.func, node.args[:2], []), node)
        for operand in node.args[2:]:
            folded = located(ast.Call(node.func, [folded, operand], []), node)
        return folded

    def operation_key(
        self, function: FunctionType, args: Sequence[Binding | None], node: ast.Call | None = None
    ) -> OperationKey:
        """The signature of a call, in the version its `node` names with `method=`."""
        module, definition = self.definition_of_function(function)
        operands, plain = self.declared_operands(module, definition, args)
        typed = next((dtype for dtype in operands if not dtype.is_py and dtype not in (U1, PY_COMPLEX)), None)
        adopted = [dtype if keep else adopted_dtype(dtype, typed) for dtype, keep in zip(operands, plain, strict=True)]
        bound = {
            parameter.arg: arg.dtype
            for parameter, arg in zip(parameters(definition), args, strict=False)
            if isinstance(arg, TypeVal)
        }
        selectors = [i for i, (dtype, keep) in enumerate(zip(adopted, plain, strict=True)) if keep and dtype == PY_INT]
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
        """`key` in the version in force."""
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
        """The version a call takes: the one it names, else that of the body it is written in, else its own."""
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
        """The type of each operand of a call, and whether its parameter is a plain `int`."""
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
        """The type each bare type parameter takes from the operand that is annotated with it."""
        generic = generic_names(definition)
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
        """The first member of an annotation, which may be a union, that is a number type; None without one."""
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
        if isinstance(fn, ast.ClassDef):
            return self.construct(module, fn, node)
        if isinstance(fn, ast.FunctionDef):
            module.check_decorators(fn)
        if isinstance(fn, ast.AsyncFunctionDef):
            raise self.error(node, f"`{fn.name}` is async, and async functions are not lowered in this slice")
        constants = not node.keywords and len(node.args) == len(fn.args.args)
        if foldable(fn) and constants and all(self.known_constant(a) for a in node.args):
            self.roles[fn.name] |= {Role.CALLEE, Role.FOLDED}
            return self.folded(module, fn, node)
        return self.inline(module, fn, node, None)

    def construct(self, module: Module, cls: ast.ClassDef, node: ast.Call) -> StructVal:
        """A struct built in the kernel, each field from the call or from its default."""
        if "struct" not in decorators(cls):
            raise self.error(node, f"`{cls.name}` is not a @struct")
        definition = module.struct(cls)
        if definition.type_params:
            raise self.error(node, f"construct generic struct {cls.name} on the host")
        given = self.arguments(node, (), tuple(field.name for field in definition.fields))
        values: dict[str, Binding] = {}
        for field in definition.fields:
            if field.name in given:
                value = self.binding(given[field.name])
            elif field.default is None:
                raise self.error(node, f"`{cls.name}` is missing {field.name}")
            else:
                saved, self.module = self.module, module
                try:
                    value = self.binding(field.default)
                finally:
                    self.module = saved
            if value is None:
                raise self.error(node, f"field `{field.name}` needs a value")
            if definition.folds(field) and not isinstance(value, Const | TypeVal | Auto | ScheduleVal):
                raise self.capture_constant(node, f"field `{field.name}`")
            if not definition.folds(field) and isinstance(value, Expr):
                dtype = module.resolve(field.annotation, self.types)
                if isinstance(dtype, Dtype) and dtype not in (PY_INT, PY_FLOAT):
                    value = self.exact(value, dtype, node, f"field `{field.name}`")
            if isinstance(value, Expr) and not isinstance(value, Const | Var):
                value = self.expr(self.hold(value, node, field.name))
            values[field.name] = self.settled(value, self.module.span(node))
        return StructVal(definition, values, {})

    def target_has(self, node: ast.Call) -> Const:
        """`target.has(Feature.TENSOR_CORE)`: a flag of the capture, so a branch on it folds."""
        feature = self.module.evaluate(node.args[0])
        if not isinstance(feature, Feature):
            raise self.error(node, f"`target.has` takes a Feature, got `{ast.unparse(node.args[0])}`")
        return Const(U1, self.target.has(feature), span=self.module.span(node))

    def call_partial(self, node: ast.Call) -> FunctionVal:
        """`partial(f, ...)` in a body: the @kernel function `f` with the values and `Placeholder`s it binds."""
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
        return replace(target, args=args, keywords=keywords)

    def call_isinstance(self, node: ast.Call) -> Const:
        """`isinstance(target, targets.CPU)`: the family of the target, a constant of the capture."""
        subject, family = node.args
        kind = self.module.evaluate(family)
        if not (isinstance(subject, ast.Name) and subject.id == "target" and isinstance(kind, type)):
            raise self.error(node, "only `isinstance(target, <target class>)` is a capture-time test")
        return Const(U1, isinstance(self.target, kind), span=self.module.span(node))

    def folded(self, module: Module, fn: ast.FunctionDef, node: ast.Call) -> Const:
        """Evaluate a foldable function, one `return <expression>` over `int`s and `bool`s, on constants."""
        (expression,) = (s.value for s in fn.body if isinstance(s, ast.Return) and s.value is not None)
        args = [self.const_value(a, f"an argument of the folded `{fn.name}`") for a in node.args]
        scope = dict(zip((a.arg for a in fn.args.args), args, strict=True))
        value = eval(
            compile(ast.Expression(expression), module.file, "eval"), {"__builtins__": COMPTIME_BUILTINS}, scope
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
        """Bind the arguments of a call by Python's rules, in the order written, and expand the function."""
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
            given[source] = None if omitted else self.argument(by_source[source], value)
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
        """The specialization that a called `@kernel` helper routes to here, or None for its own definition."""
        if not isinstance(node.func, ast.Name):
            return None
        callee = module.known(node.func.id) or module.namespace.get(node.func.id)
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

    def type_bindings(
        self, module: Module, fn: ast.FunctionDef, param: ast.arg, value: Binding | None, wanted: set[str], site: Span
    ) -> Iterator[tuple[str, Dtype]]:
        """Each type parameter of `fn` an argument binds through its annotation, with the dtype it binds.

        That is one for a number, a tile or a tensor, and one for each type argument of a storage class. A storage, a
        sequence or a tensor reads a union through the first member it has."""
        members = union_members(param.annotation) if param.annotation is not None else []
        if len(members) > 1 and isinstance(value, StructVal | Seq | Packed | TensorVal):
            if (named := next((m for m in members if self.has(module, fn, m, value)), None)) is not None:
                chosen = located(ast.arg(arg=param.arg, annotation=named), param)
                for part, item in self.typed_members(chosen, value):
                    yield from self.type_bindings(module, fn, part, item, wanted, site)
        elif not isinstance(value, StructVal):
            if (bound := self.element_binding(module, param, value, wanted, site)) is not None:
                yield bound
        elif isinstance(param.annotation, ast.Subscript):
            held = value.definition.type_params
            for written, name in zip(slice_args(param.annotation.slice), held, strict=False):
                if isinstance(written, ast.Name) and written.id in wanted and name in value.types:
                    yield written.id, value.types[name]

    def has(self, module: Module, fn: ast.FunctionDef, member: ast.expr, value: Binding) -> bool:
        """Whether a value is what a member of a union names: a storage class, a sequence or a tensor."""
        match value:
            case StructVal(definition=definition):
                try:
                    wanted = module.resolve(member)
                except CaptureError:
                    return False
                return isinstance(wanted, StructDef) and _derives(definition, wanted)
            case Seq() | Packed():
                return _annotation_head(member) in ("tuple", "list")
            case TensorVal(ref=TensorRef(type=TensorType(dtype=dtype, rank=rank))):
                return self.names_tensor(module, fn, member, dtype, rank)
        return False

    def element_binding(
        self, module: Module, param: ast.arg, value: Binding | None, wanted: set[str], site: Span
    ) -> tuple[str, Dtype] | None:
        """The type parameter that an argument binds through its annotation, with its dtype, or None."""
        annotation = param.annotation
        if annotation is None or len(members := union_members(annotation)) == 1:
            name = element_name(annotation)
            held = value.ref.type if isinstance(value, TensorVal) else value
            if name is None or name not in wanted or not isinstance(held, Expr | TypeVal | TensorType):
                return None
            dtype = held.dtype
            if dtype.part and isinstance(annotation, ast.Subscript) and module.sketch(annotation.value) is cfp:
                return name, dtype.part
            if isinstance(value, TensorVal) and isinstance(annotation, ast.Name):
                raise self.error(
                    site, f"parameter `{param.arg}` takes a {name}; expected a value, got a tensor: `{param.arg}`"
                )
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
            if isinstance(value, Expr) and isinstance(value.type, Dtype | TileType) and isinstance(member, ast.Name):
                return name, value.dtype
        if isinstance(value, Expr) and any(self.names_number(module, member, value.dtype) for member in members):
            return None
        raise self.error(site, f"argument `{param.arg}` matches no member of `{ast.unparse(annotation)}`")

    @staticmethod
    def names_number(module: Module, member: ast.expr, kind: Dtype) -> bool:
        """Whether a union member is the number type `kind`, which binds no type parameter."""
        if isinstance(member, ast.Subscript):
            return False
        return is_sketch_type(sketch := module.sketch(member)) and from_sketch(sketch) == kind

    def check_bound(
        self, module: Module, fn: ast.FunctionDef, param: ast.arg, name: str, dtype: Dtype, site: Span
    ) -> None:
        """Refuse an argument whose number type the bound of its type parameter excludes."""
        typevar = next(p for p in fn.type_params if isinstance(p, ast.TypeVar) and p.name == name)
        if typevar.bound is None or self.admits(module, typevar, dtype):
            return
        members = union_members(typevar.bound)
        bounds = bound_classes(module, members)
        written = [ast.unparse(member) for member in members]
        if None in bounds:
            raise self.error(
                module.span(typevar.bound),
                f"`{name}` is bound to `{ast.unparse(typevar.bound)}`, a name this file does not define; the number "
                "types are in `krn.types`, as `from krn import types as T` and `T.fp`",
            )
        admitted = " or ".join(BOUND_WORDS.get(text.rpartition(".")[2], text) for text in written)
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
        bound = ast.unparse(typevar.bound)
        takes = bound if name.startswith(ANONYMOUS) else f"{name} bound to {bound}"
        raise self.error(
            site,
            f"{fn.name} takes {param.arg}: {takes}, which admits {admitted} types "
            f"only; the argument is {dtype}. Instead: {self.complex_remedy(dtype) or f'convert it with .to(T.{hint})'}",
        )

    @staticmethod
    def complex_remedy(dtype: Dtype) -> str:
        """What to do with a complex argument that a function does not take, or "" for any other type."""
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
            if get_origin(bound) is not None and sketch == bound:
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
        """Expand a function or a struct method with its arguments bound to parameters, as locals or aliases."""
        module.check_decorators(fn)
        written, fn = fn, branch_returns.single(module.set_typed(fn))
        if written in self.bodies:
            self.bodies.add(fn)
        callbacks = tuple(v.binding_path for v in args if isinstance(v, FunctionVal) and v.binding_path)
        expansion = (fn, owner.definition.name if owner is not None else None, callbacks)
        if expansion in self.expanding:
            raise self.error(
                site, f"`{fn.name}` calls itself: recursion is not supported, since a helper is expanded at each call"
            )
        folds = owner is not None and owner.definition.name == "ThreadBlock" and fn.name == "reduce"
        if folds and module.path.resolve() == COLLECTIVE_FILE:
            self.whole_warps = WholeWarps(self.target.arch, self.target.warp_size)
        skip = 1 if owner else 0
        signature, defaults = parameters(fn)[skip:], default_values(fn)[skip:]
        params = [_required(param) for param in signature]
        types = self.expanded_types(module, fn, list(zip(params, args, strict=True)), owner, site)
        generator = _yields(fn)
        if generator and consumer is None:
            raise self.error(
                site, f"`{fn.name}` has `yield`: iterate it with `for ... in {fn.name}(...)` or `sum(...)`"
            )
        assigned = assigned_names(fn)
        self.check_block(module, fn, list(zip(params, args, spans, strict=True)), site, enclosing)
        saved = (self.env, self.module, self.returned, self.consumer, self.types, self.assigned, self.maybe_unbound)
        caller, caller_weak, caller_sequences = self.function, self.weak, self.sequences
        inherited = {name: value for name, value in (enclosing or {}).items() if name not in assigned}
        scope: dict[str, Binding] = {**inherited, **({"self": owner} if owner else {})}
        self.env, self.module, self.returned, self.sequences = scope, module, None, SequenceScope()
        self.weak = {name: weak for name, weak in caller_weak.items() if name in inherited}
        outer = inherited.keys() - {param.arg for param in params}
        self.maybe_unbound = {name: kind for name, kind in self.maybe_unbound.items() if name in outer}
        self.types, self.assigned, self.function = types, assigned, fn
        self.consumer = consumer if generator else self.consumer
        self.call_sites.append(site)
        self.frames.append(fn)
        self.expanding.append(expansion)
        try:
            self.record_captures(fn, enclosing, owner, assigned)
            pure = not self.may_write(module, fn) and not any(isinstance(arg, FunctionVal | StructVal) for arg in args)
            pending: list[tuple[str, Expr]] = []
            bound = len(self.out)
            for optional, param, default, arg, span in zip(signature, params, defaults, args, spans, strict=True):
                if arg is None and default is not None:
                    arg = self.binding(default)
                if generator and arg is not None:
                    arg = self.settled(arg, span)
                if isinstance(arg, Absent):
                    self.bind_absent(fn, optional, span)
                elif local := self.bind_argument(fn, param, arg, span, pure):
                    pending.append(local)
            self.classify(fn, Role.CALLEE, scope.get(params[0].arg) if params else None, owner)
            self.check_returns(fn)
            start = len(self.out)
            for statement in fn.body:
                self.stmt(statement)
            for name, value in pending:
                self.out[start:] = substitute_statements(self.out[start:], name, value)
            result = self.returned
            self.untyped(fn, params, defaults, args, result)
            if "fused" in decorators(fn):
                self.check_fused(fn, [*self.out[start:], *self.out[bound:start]], result)
            result = self.returned_value(module, fn, result)
            for name, value in pending:
                result = self.local_result(name, value, result)
        except CaptureError as error:
            raise _called_from(error, f", called from {site}" if module.file != saved[1].file else "") from None
        finally:
            self.call_sites.pop()
            self.frames.pop()
            self.expanding.pop()
            self.env, self.module, self.returned, self.consumer, self.types, self.assigned, self.maybe_unbound = saved
            self.function, self.weak, self.sequences = caller, caller_weak, caller_sequences
        return result

    def expanded_types(
        self,
        module: Module,
        fn: ast.FunctionDef,
        given: list[tuple[ast.arg, Binding | None]],
        owner: StructVal | None,
        site: Span,
    ) -> dict[str, Dtype]:
        """The dtype of each type parameter in an expanded function: that of its arguments, or of its class."""
        wanted = generic_names(fn)
        types = {name: dtype for name, dtype in owner.types.items() if name not in wanted} if owner else {}
        members = [
            member
            for param, value in given
            if not isinstance(value, Absent)
            for member in self.typed_members(param, value)
        ]
        bound = [
            (param, pair)
            for param, value in members
            for pair in self.type_bindings(module, fn, param, value, wanted, site)
        ]
        for param, (name, dtype) in bound:
            self.check_bound(module, fn, param, name, dtype, site)
            if types.setdefault(name, dtype) != dtype:
                raise self.error(site, f"type parameter `{name}` is {types[name]} and `{param.arg}` is {dtype}")
        if unbound := wanted - types.keys() - _union_only(fn):
            raise self.error(site, f"type parameter `{min(unbound)}` is unbound")
        return types

    def returned_value(self, module: Module, fn: ast.FunctionDef, result: Binding | None) -> Binding | None:
        """The result of an expanded function, checked against the type that it names and converted to it."""
        if (returns := fn.returns) is None:
            return result
        single = len(union_members(returns)) == 1
        if (declared := self.declared(fn, returns)) is not None:
            self.check_tile_result(fn, returns, declared, result)
        elif single and isinstance(result, Expr) and not self.generic_tile(module, fn, result):
            dtype = module.dtype(returns, self.types)
            if dtype == PY_BOOL and not result.dtype.is_py:
                dtype = U1
            if dtype not in (PY_INT, PY_FLOAT):
                return self.exact(result, dtype, returns, f"the result of `{fn.name}`")
        elif single and isinstance(result, TensorVal):
            self.tensor_result(module, fn, result.ref.type)
        elif not single and isinstance(result, Expr | TensorVal):
            self.union_result(module, fn, returns, result)
        elif result is not None and (given := self.misfit(returns, result)):
            raise self.error(returns, f"`{fn.name}` returns `{ast.unparse(returns)}`, and its result is `{given}`")
        return result

    def record_captures(
        self,
        fn: ast.FunctionDef,
        enclosing: Mapping[str, Binding] | None,
        owner: StructVal | None,
        assigned: Counter[str],
    ) -> None:
        """Record the global tensors `fn` reaches without an argument, by name, field or whole struct."""
        skip = 1 if owner else 0
        shadowed = {arg.arg for arg in parameters(fn)[skip:]} | set(assigned)
        scope = {**(enclosing or {}), **({"self": owner} if owner else {})}
        held = {n: v for n, v in scope.items() if isinstance(v, StructVal | TensorVal) and n not in shadowed}
        for use in _reaches(fn) if held else ():
            match held.get(use.name):
                case TensorVal(ref=ref) if use.field is None:
                    self.record_capture(ref, use.access)
                case StructVal(fields=fields) if use.field is not None:
                    if isinstance(field := fields.get(use.field), TensorVal):
                        self.record_capture(field.ref, use.access)
                case StructVal(fields=fields) if use.whole:
                    for field in fields.values():
                        if isinstance(field, TensorVal):
                            self.record_capture(field.ref, Access.READ_WRITE)

    def record_capture(self, ref: TensorRef, access: Access) -> None:
        """Record a global tensor that a callable reaches; a read-write use of it replaces a read-only one."""
        if ref.space is not Space.GLOBAL:
            return
        held = self.captures.get(ref.path)
        if held is None or access is Access.READ_WRITE:
            self.captures[ref.path] = Capture(ref.path, ref.type, access)

    def tensor_result(self, module: Module, fn: ast.FunctionDef, result: TensorType) -> None:
        """Check a tensor that a helper returns against its annotation: the same rank and dtype."""
        annotation = fn.returns
        assert annotation is not None
        if module.resolve(annotation, self.types) != result:
            raise self.error(
                annotation,
                f"the result of `{fn.name}` is declared {ast.unparse(annotation)}, but returns a rank {result.rank} "
                f"tensor of {result.dtype}",
            )

    def argument(self, param: ast.arg, node: ast.expr) -> Binding | None:
        """Evaluate a call argument in the caller's scope; a view of a tensor is refused for a whole tensor."""
        head = _head(param.annotation)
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
        """Bind a parameter to its argument; a tile argument that became a local is returned with its value.

        An entry int the helper never rebinds stays the entry, so a branch on it can ask the launch to key it."""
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
            constant = (
                isinstance(arg, Const) and not carried and (arg.dtype == PY_FLOAT or not self.assigned[param.arg])
            )
            read = arg.operand if isinstance(arg, Cast) else arg
            entry = isinstance(read, Param) and not carried and not self.assigned[param.arg]
            if isinstance(arg, Expr) and not constant and not entry:
                self.assign_argument(param, arg, span, carried=carried)
            else:
                self.keep_argument(param, arg, span)
            return None
        if (given := self.misfit(param.annotation, arg)) is not None:
            declared = ast.unparse(param.annotation)
            raise self.error(
                span,
                f"parameter `{param.arg}` of `{fn.name}` is `{declared}`, and its argument is `{given}`"
                + self.conversion_remedy(param.annotation, arg),
            )
        union = len(union_members(param.annotation)) > 1 or self.module.alias_members(param.annotation) is not None
        held = union and isinstance(arg, StructVal | Seq | Packed | TensorVal)
        if held or isinstance(arg, FunctionVal | TypeVal) or _annotation_head(param.annotation) in HELD_HEADS:
            self.keep_argument(param, arg, span)
            return None
        if is_generic_union(fn, param.annotation) or either:
            if isinstance(arg, Expr) and ((not isinstance(arg, Const) and self.assigned[param.arg]) or carried):
                self.assign_argument(param, arg, span, carried=carried)
            else:
                self.env[param.arg] = arg
            return None
        want = self.module.resolve(param.annotation, self.types)
        if not isinstance(want, Dtype):
            self.keep_argument(param, arg, span)
            return None
        want = U1 if want == PY_BOOL else want
        if not isinstance(arg, Expr):
            what = WHAT.get(type(arg), type(arg).__name__)
            raise self.error(
                span, f"parameter `{param.arg}` takes a {want}; expected a value, got {what}: `{param.arg}`"
            )
        if isinstance(arg.type, TileType):
            raise self.error(
                param.annotation,
                f"parameter `{param.arg}` is annotated as the scalar {want}, but receives "
                f"{arg.dtype} tile: annotate it `Tile[{want}]`, or leave it unannotated",
            )
        value = arg if self.generic(arg, want) else self.exact(arg, want, param, f"argument `{param.arg}`")
        read = value.operand if isinstance(value, Cast) else value
        entry_int = isinstance(read, Param) and read.type == PY_INT
        if (isinstance(value, Const) or entry_int) and not (carried or self.assigned[param.arg]):
            self.env[param.arg] = value
        else:
            self.assign_argument(param, value, span, carried=carried)
        return None

    def conversion_remedy(self, annotation: ast.expr, value: Binding) -> str:
        """The conversion that makes a number the one type its parameter takes, or "" where none does."""
        if not isinstance(value, Expr) or isinstance(value.type, TileType) or len(union_members(annotation)) > 1:
            return ""
        try:
            want = self.module.resolve(annotation, self.types)
        except CaptureError:
            return ""
        return f": convert it with .to(T.{want})" if isinstance(want, Dtype) and not want.is_py else ""

    def misfit(self, annotation: ast.expr, value: Binding) -> str | None:
        """The type of a value that lacks the type an annotation names, as written, or None when it has it.

        A number against a number type is left to the conversion its binding checks, and an annotation this scope cannot
        resolve to the binding."""
        if len(members := union_members(annotation)) > 1:
            reasons = [self.misfit(member, value) for member in members]
            return None if None in reasons else reasons[0]
        given = self.spelled(value)
        match head := _annotation_head(annotation):
            case "tuple" | "list":
                wanted = slice_args(annotation.slice) if isinstance(annotation, ast.Subscript) else []
                if not wanted or not isinstance(value, Seq | Packed):
                    return given
                if head == "list" or (isinstance(wanted[-1], ast.Constant) and wanted[-1].value is ...):
                    wanted = wanted[:1] * len(value.items)
                fits = len(wanted) == len(value.items) and not any(map(self.misfit, wanted, value.items, strict=True))
                return None if fits else given
            case "Kernel" | "Callable":
                return None if isinstance(value, FunctionVal | OperationVal) else given
            case "type":
                return None if isinstance(value, TypeVal) else given
            case "Method":
                return None if isinstance(value, VersionVal) else given
            case "Tile":
                return None
        try:
            wants = self.module.alias_members(annotation) or [self.module.resolve(annotation, self.types)]
        except CaptureError:
            return None
        return None if any(self.typed_as(want, value) for want in wants) else given

    def typed_as(self, want: Resolved, value: Binding) -> bool:
        """Whether a value has the type an annotation resolved to; a kind this does not check counts as had."""
        match want:
            case TensorType():
                return isinstance(value, TensorVal) and value.ref.type == want
            case StructDef():
                return isinstance(value, StructVal) and _derives(value.definition, want)
            case Dtype() if want == PY_BOOL:
                return isinstance(value, Expr) and value.type in (U1, PY_BOOL)
            case Dtype() if isinstance(value, Expr) and isinstance(value.type, Dtype):
                fits = value.type == want or value.type.is_py or self.generic(value, want)
                return fits or self.arith.common(value.type, want) == want
        return True

    def typed_members(self, param: ast.arg, value: Binding | None) -> Iterator[tuple[ast.arg, Binding | None]]:
        """A parameter with its argument, or each member of a `tuple[...]` or `list[...]` one with its item."""
        annotation = param.annotation
        sequence = _annotation_head(annotation) in ("tuple", "list") and isinstance(annotation, ast.Subscript)
        if not sequence or not isinstance(value, Seq | Packed):
            yield param, value
            return
        wanted = [w for w in slice_args(annotation.slice) if not (isinstance(w, ast.Constant) and w.value is ...)]
        for index, item in enumerate(value.items):
            member = located(ast.arg(arg=param.arg, annotation=wanted[min(index, len(wanted) - 1)]), param)
            yield from self.typed_members(member, item)

    def keep_argument(self, param: ast.arg, value: Binding, span: Span) -> None:
        """Bind an argument as it is, and a register sequence the function binds again in locals of its own."""
        if isinstance(value, Seq) and self.assigned[param.arg]:
            self.assigned[param.arg] += 1
            self.assign_name(param.arg, value, param, span)
        else:
            self.env[param.arg] = value

    def assign_argument(self, param: ast.arg, value: Binding, span: Span, *, carried: bool) -> None:
        """Bind an argument to its parameter as a name.

        It is given twice where the function assigns it again. A constant that no loop carries on stays one."""
        if self.assigned[param.arg] and (carried or not isinstance(value, Const)):
            self.assigned[param.arg] += 1
        self.assign_name(param.arg, value, param, span)

    def container_union(self, module: Module, annotation: ast.expr | None) -> Dtype | None:
        """The element type of a union such as `u32 | Tile[u32]`, or None for any other annotation."""
        if annotation is None or len(members := union_members(annotation)) == 1:
            return None
        heads = [module.sketch(member.value) for member in members if isinstance(member, ast.Subscript)]
        return self.declared_dtype(module, annotation) if Tile in heads or Tensor in heads else None

    def number_union(self, annotation: ast.expr | None) -> frozenset[Dtype]:
        """The number types of an annotation that is a union of them, such as `f16 | bf16`, else none."""
        members = union_members(annotation) if annotation is not None else []
        sketches = [self.module.sketch(member) for member in members]
        if len(members) < 2 or not all(is_sketch_type(sketch) for sketch in sketches):
            return frozenset()
        return frozenset(from_sketch(sketch) for sketch in sketches if is_sketch_type(sketch))

    def admitted_argument(
        self, fn: ast.FunctionDef, param: ast.arg, arg: Expr, admitted: frozenset[Dtype], span: Span
    ) -> Expr:
        """The argument of a parameter annotated with a union of number types, which brings one of them."""
        have = arg.dtype
        if have not in admitted:
            wanted = " | ".join(sorted(map(str, admitted)))
            raise self.error(span, f"`{fn.name}` takes {param.arg}: {wanted}, and the argument is {have}")
        return arg

    def union_argument(self, fn: ast.FunctionDef, param: ast.arg, arg: Binding, span: Span) -> tuple[Binding, bool]:
        """An argument checked against `u32 | Tile[u32]`, and whether the parameter is such a union."""
        if admitted := self.number_union(param.annotation):
            return self.admitted_argument(fn, param, self.union_value(param, arg, span), admitted, span), True
        element = self.container_union(self.module, param.annotation)
        if param.annotation is None or element is None or not isinstance(arg, Expr):
            return arg, element is not None
        have = arg.dtype
        if have.is_py:
            return self.coerce(arg, element, param), True
        if not any(self.names_number(self.module, member, have) for member in union_members(param.annotation)):
            raise self.error(
                span,
                f"`{fn.name}` takes {param.arg}: {ast.unparse(param.annotation)}, and the argument is {have}. Instead: "
                f"convert it with .to(T.{element})",
            )
        return arg, True

    def union_value(self, param: ast.arg, arg: Binding, span: Span) -> Expr:
        """The value that a number union such as `u32 | u64` takes; anything else is refused by name."""
        if isinstance(arg, Expr):
            return arg
        what = WHAT.get(type(arg), type(arg).__name__)
        union = "a number" if param.annotation is None else ast.unparse(param.annotation)
        raise self.error(span, f"parameter `{param.arg}` takes {union}; expected a value, got {what}: `{param.arg}`")

    def member_element(self, module: Module, member: ast.expr) -> Dtype | None:
        """The element type a member of a union names."""
        if (name := element_name(member)) in self.types:
            return self.types[name]
        element = member.slice if isinstance(member, ast.Subscript) else member
        return self.declared_dtype(module, element.elts[0] if isinstance(element, ast.Tuple) else element)

    def generic_tile(self, module: Module, fn: ast.FunctionDef, result: Expr) -> bool:
        """Whether a tile result of a function with type parameters keeps its own type."""
        if not isinstance(result.type, TileType) or fn.returns is None or not (generic := generic_names(fn)):
            return False
        return element_name(fn.returns) in generic or module.dtype(fn.returns, self.types) == result.type.dtype

    def scalar_annotated(self, fn: ast.FunctionDef, param: ast.arg) -> bool:
        """Whether a parameter is annotated with a scalar type, which a tile argument is refused for."""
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
        return tile_annotation(self.module, annotation, self.types, generic_names(fn))

    def check_tile_argument(self, param: ast.arg, arg: Binding | None, span: Span, declared: DeclaredTile) -> Expr:
        """The tile argument of a parameter that declares a tile, refused where it does not fit."""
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
        """Refuse a buffer bound both to a parameter that the block writes and to another it reads or writes."""
        buffers = {param.arg: arg.ref.path for param, arg, _ in bound if isinstance(arg, TensorVal)}
        if not self.guards and len(buffers) < 2:
            return
        effects = effects_of(FunctionVal(module, fn, enclosing))
        if self.guards and effects.synchronizes and not is_library(module) and not self.frames:
            self.join(fn.name, effects.group, site)
        if refusal := alias_refusal(fn.name, effects, buffers):
            name, message = refusal
            raise self.error(next(span for param, _, span in bound if param.arg == name), message)

    def bind_tile(
        self, fn: ast.FunctionDef, param: ast.arg, arg: Expr, span: Span, pure: bool
    ) -> tuple[str, Expr] | None:
        """Bind a tile argument as an expression where it is read once, else as a tile or per-element local."""
        reads = sum(isinstance(n, ast.Name) and n.id == param.arg and isinstance(n.ctx, ast.Load) for n in walked(fn))
        if not pure or self.assigned[param.arg] or not reads:
            self.assign_name(param.arg, arg, param, span)
        elif reads == 1:
            self.env[param.arg] = arg
        elif _is_single_return(fn):
            name = self.fresh(param.arg)
            self.env[param.arg] = var = Var(arg.type, name, span=span)
            self.note_opening(var, arg)
            return name, arg
        else:
            self.assign_name(param.arg, arg, param, span)
            if isinstance(var := self.env[param.arg], Var):
                self.note_whole(var, arg)
                if not self.assigned[param.arg]:
                    self.note_opening(var, arg)
        return None

    def note_whole(self, var: Var, value: Expr) -> None:
        """Record the tile variable `var` just bound to `value` as whole, when `value` is."""
        if not has_invalid_lane(value, self.whole_tiles):
            self.whole_tiles |= {var.name}

    def note_opening(self, var: Var, value: Expr) -> None:
        """Record the axes of the tile `var` along which each valid row holds its first element."""
        if isinstance(var.type, TileType):
            self.opening[var.name] = frozenset(
                axis for axis in range(len(var.type.shape)) if opens_at_zero(value, axis, self.opening)
            )

    def may_write(self, module: Module, fn: ast.FunctionDef, seen: frozenset[ast.FunctionDef] = frozenset()) -> bool:
        """Whether a helper's body can write memory, by a store, a barrier, a raise or a call that can."""
        for item in walked(fn):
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
        """Whether a call of `name` can write: a function value, or a function of the program that writes."""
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
        """The result of a helper whose tile argument `name` became a local, read as it where elementwise."""
        if not isinstance(result, Expr) or not mentions(result, name):
            return result
        if reads_elementwise(result, name):
            return Local(result.type, name, value, result, span=result.span)
        return substitute(result, name, value)

    def check_fused(self, fn: ast.FunctionDef, emitted: Sequence[Stmt], result: Binding | None) -> None:
        """Refuse the first step of a `@fused` helper that ends its expression, a statement or its result."""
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
        """The error for a tile argument that a step forced into a name, at the call in `fn` that passes it."""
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
        have = arg.dtype
        scalar = not isinstance(arg.type, TileType)
        return scalar and (
            (want == PY_INT and (have.is_int or have == PY_INT))
            or (want == PY_FLOAT and (have.is_float or have == PY_FLOAT))
        )

    def method_where(self, base: Expr, node: ast.Call) -> Expr:
        """`x.where(c, y)` is `where(c, x, y)`, and a callable `c` is applied to the receiver first."""
        args = self.arguments(node, ("condition", "other"))
        found = self.binding(args["condition"])
        if isinstance(found, FunctionVal):
            found = self.apply(found, base, args["condition"], node)
        condition = self.require_expr(found, args["condition"])
        call = located(
            ast.Call(node.func, [self.held_operand(condition, node), self.held_operand(base, node), args["other"]], []),
            node,
        )
        return self.operation_call(operation_source.named_function("krn.math.where"), call)

    def where(self, condition: Expr, x: Expr, y: Expr, site: Span) -> Expr:
        """Select `x` where the condition holds and `y` elsewhere; `site` is where the step is written."""
        if condition.dtype != U1:
            raise self.error(site, f"`where` needs a u1 condition, got {condition.type}; compare with <, > or ==")
        dtype = self.arith.common(x.dtype, y.dtype)
        if dtype is None:
            raise self.error(site, f"`where` branches have types {x.type} and {y.type}; convert one with .to(...)")
        condition, x, y = self.aligned((condition, x, y), site)
        shape = self.broadcast(condition.type, x.type, site)
        shape = self.broadcast(shaped(U1, shape), y.type, site)
        self.check_broadcast_effects((condition, x, y), shape, site)
        x, y = self.coerce(x, dtype, site), self.coerce(y, dtype, site)
        return Select(shaped(dtype, shape), condition, x, y, span=site)

    def call_arange(self, node: ast.Call) -> Expr:
        """`arange(n, axis, rank=2, start=s)`: an int32 tile of extent n along `axis`, s + the index."""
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
        """`x.transpose()` swaps the two axes of a matrix tile, whose swapped element is read directly."""
        if node.args or node.keywords:
            raise self.error(node, "`transpose()` takes no arguments; a tile has two axes")
        if not (isinstance(base.type, TileType) and len(base.type.shape) == 2):
            raise self.error(node, f"`transpose()` needs a rank-2 tile, got {base.type}")
        rows, cols = base.type.shape
        return Transpose(TileType(base.dtype, (cols, rows)), base, span=self.module.span(node))

    def method_scaled(self, base: Expr, node: ast.Call) -> Expr:
        """`codes.scaled(scales)`: a tile of narrow float codes with a scale for each run of its columns.

        It is the operand of a product that the matrix unit multiplies in block-scaled form."""
        scales = self.expr(self.arguments(node, ("scales",))["scales"])
        span = self.module.span(node)
        if not (isinstance(base.type, TileType) and len(base.type.shape) == 2 and base.dtype in INSTRUCTED):
            raise self.error(node, f"`scaled` takes a rank-2 tile of fp8, fp6 or fp4 codes, got {base.type}")
        if not (isinstance(scales.type, TileType) and len(scales.type.shape) == 2 and scales.dtype in SCALES):
            raise self.error(
                node, f"the scales are a rank-2 tile of e8m0 or f8e4m3fn, one per run of columns, got {scales.type}"
            )
        (rows, cols), (scale_rows, runs) = base.type.shape, scales.type.shape
        if scale_rows != rows or runs == 0 or cols % runs:
            raise self.error(
                node, f"the scales {scales.type.shape} are one row of whole runs for each of the {rows}x{cols} codes"
            )
        self.tiled = True
        return ScaledTile(TileType(base.dtype, base.type.shape), base, scales, span=span)

    def method_fragment(self, base: Expr, node: ast.Call) -> Seq:
        """`x.fragment()`: the elements of tile `x` that the warp's lanes hold, one a register."""
        if node.args or node.keywords:
            raise self.error(node, "`fragment()` takes no arguments")
        layout, span = self.layout_of(base, node), self.module.span(node)
        reads = tuple(
            FragmentRead(base.dtype, base, register, layout, span=span) for register in range(layout.registers)
        )
        return Seq(reads, "list")

    def method_from_fragment(self, base: Expr, node: ast.Call) -> Expr:
        """`x.from_fragment(values)`: a tile like `x` of each lane's `values`, the inverse of `fragment()`."""
        layout = self.layout_of(base, node)
        values = self.binding(self.arguments(node, ("values",))["values"])
        if not isinstance(values, Seq) or len(values.items) != layout.registers:
            raise self.error(node, f"`from_fragment` takes one value per register, {layout.registers} for this tile")
        items = tuple(self.coerce(self.require_expr(item, node), base.dtype, node) for item in values.items)
        return FromFragment(TileType(base.dtype, base.shape, layout.kind), items, layout, span=self.module.span(node))

    def method_cumprod(self, base: Expr, node: ast.Call) -> Expr:
        """`x.cumprod(axis=-1, exclusive=False)`: the running product along one axis of a tile."""
        axis = self.scan_arguments(base, node, "cumprod")
        return self.running(ScanOp.MUL, self.numbered(Op.MUL, base, base, node), axis, node)

    def running(self, op: ScanOp, operand: Expr, axis: tuple[int, bool], node: ast.Call) -> Scan:
        """The running combination of a tile along an axis, exclusive or not, as `scan_arguments` gives them."""
        span = self.module.span(node)
        return Scan(operand.type, operand=operand, axis=axis[0], op=op, exclusive=axis[1], span=span)

    def scan_arguments(self, base: Expr, node: ast.Call, name: str) -> tuple[int, bool]:
        """The axis and `exclusive` of `x.<name>(axis=-1, exclusive=False)`, a collective of a block.

        The bound of an `items` loop over rows is no guard of it, since the whole block of a row passes it together."""
        args = self.arguments(node, (), ("axis", "exclusive"))
        axis = self.tile_axis(base, node, name, int(self.const_value(args["axis"], "axis")) if "axis" in args else -1)
        exclusive = bool(self.const_value(args["exclusive"], "exclusive")) if "exclusive" in args else False
        guards = tuple(guard for guard in self.guards if guard not in self.item_bounds)
        if guards and not is_library(self.module):
            self.joins.append(Join(site=self.module.span(node), name=f"{name}()", group="block", guards=guards))
        return axis, exclusive

    def tile_axis(self, base: Expr, node: ast.Call, name: str, axis: int) -> int:
        """`axis` of the tile `base` from its first; a tile of three axes, or an axis it has not, is refused."""
        rank = len(base.type.shape) if isinstance(base.type, TileType) else 0
        if rank not in (1, 2):
            raise self.error(node, f"`{name}()` takes a tile of one or two axes, got {base.type}")
        if not -rank <= axis < rank:
            raise self.error(node, f"axis {axis} is out of range for a tile of {rank} axes")
        return axis % rank

    def unlowered(self, name: str, instead: str, node: ast.AST) -> str:
        """The refusal of a tile step today's lowering does not take yet, in the words of that lowering."""
        error = self.lacking(name, f"{name} has no lowering here yet", instead, node)
        return error.message

    def method_flip(self, base: Expr, node: ast.Call) -> Expr:
        """`x.flip(axis)`: a tile reversed along an axis, which today's lowering refuses."""
        axis = int(self.const_value(self.arguments(node, ("axis",), ())["axis"], "axis"))
        refusal = self.unlowered("`flip()`", "reverse the axis on the host, before the launch", node)
        axis = self.tile_axis(base, node, "flip", axis)
        return Reverse(base.type, operand=base, axis=axis, span=self.module.span(node), refusal=refusal)

    def method_cumsum(self, base: Expr, node: ast.Call) -> Expr:
        """`x.cumsum(axis=-1, exclusive=False)`: the running sum along one axis of a tile."""
        axis = self.scan_arguments(base, node, "cumsum")
        acc, result = reductions.accumulation(base.dtype, None, None, "sum", self.module.span(node))
        if self.canonical_numerics() and acc.is_float and (reason := canonical_refusal(self.target, acc, "cg.plus")):
            raise self.error(
                node,
                f"`cumsum()` of {base.dtype} is refused under reproducibility=portable on {self.target.arch}: "
                f"{reason}. Instead: request reproducibility=native or repeatable, or reduce the tile on the host",
            )
        return self.running(ScanOp.ADD, self.convert(result, base, node), axis, node)

    def method_relayout(self, base: Expr, node: ast.Call) -> Expr:
        """`x.relayout("blocked")` or `x.relayout("cyclic")`: the same tile under another lane layout."""
        match self.arguments(node, ("order",))["order"]:
            case ast.Constant(value=str(name)) if name in LAYOUT_ORDERS:
                kind = LAYOUT_ORDERS[name]
            case _:
                raise self.error(node, f"`relayout` takes one order: {' or '.join(map(repr, LAYOUT_ORDERS))}")
        return self.relayout(base, kind, node)

    def aligned(self, operands: Sequence[Expr], node: ast.AST | Span) -> tuple[Expr, ...]:
        """The operands of an elementwise step under one lane layout, that of the first one fixed in any.

        Each later operand fixed in another is relaid out to it, a region of its own in `explain()`."""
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
        """`base` under the lane layout `kind`, its moved elements exchanged through shared memory."""
        if kind is LayoutKind.BLOCKED and self.target.warp_size == 1:
            raise self.lacking(
                'relayout("blocked")',
                "a CPU warp is one lane, so a blocked layout has no warp registers to fragment",
                'use relayout("cyclic"), or launch on a target with 32-lane warps',
                node,
            )
        source = self.layout_of(base, node)
        target = lane_map(kind, base.shape, source.lanes)
        self.check_exchange(base, source, target, node)
        return Relayout(TileType(base.dtype, base.shape, kind), base, source, target, span=self.site(node))

    def site(self, node: ast.AST | Span) -> Span:
        """Where a node or a span of the kernel is written."""
        return node if isinstance(node, Span) else self.module.span(node)

    def held_as(self, value: Expr, var: Var, node: ast.AST) -> Expr:
        """`value` under the lane layout that the tile variable `var` holds."""
        if not isinstance(var.type, TileType):
            raise self.error(node, f"`{var.name}` is not a tile")
        if self.lane_kind(value, node) == var.type.layout:
            return value
        return self.relayout(value, var.type.layout, node)

    def layout_of(self, tile: Expr, node: ast.AST | Span) -> Layout:
        """The lane layout of `tile`: its own, else the one its elements are fixed in, else cyclic."""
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
        """The one lane layout the elements of `tile` are fixed in, cyclic when none is; two are refused."""
        kinds = fixed_kinds(tile)
        if len(kinds) > 1:
            raise self.error(
                node,
                f"a tile combines elements held in {' and '.join(sorted(kinds))} lane layouts: `relayout` one operand "
                "to the other's layout first",
            )
        return next(iter(kinds), LayoutKind.CYCLIC)

    def check_exchange(self, base: Expr, source: Layout, target: Layout, node: ast.AST | Span) -> None:
        """Refuse a relayout whose exchange in shared memory is not bank free (`Layout.verify_exchange`)."""
        if not source.moves_between_lanes(target):
            return
        try:
            target.verify_exchange(source, exchange_layout(source, target, base.dtype.storage_bytes))
        except (OwnershipError, SwizzleError) as error:
            raise self.error(node, f"`relayout` {error}") from None

    def space_arg(self, node: ast.expr) -> Space:
        """A storage space, which the source spells as a name such as "shared" or a member of `Space`."""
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
        """`zeros(dtype, *extent, space=...)`: a tile of zeros, or with no dtype one its first sum types."""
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
        """`eye(dtype, rows, cols, offset=0)`: one where the column is the row plus the offset, else zero."""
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
        """A tile extent: a compile-time integer above zero, since an empty tile holds no element."""
        size = int(self.const_value(node, what))
        if size <= 0:
            raise self.error(node, f"{what} must be positive, got {size}; an empty tile holds no element")
        return size

    def fill(self, node: ast.Call, dtype: Dtype, value: Const, extent: Sequence[ast.expr]) -> Expr:
        """A tile of `value` in registers, or in shared memory that the block fills before a barrier."""
        space = next((self.space_arg(k.value) for k in node.keywords if k.arg == "space"), Space.REGISTERS)
        callee, span = ast.unparse(node.func), self.module.span(node)
        if space is Space.TENSOR_MEMORY:
            self.tensor_memory_tile(node, callee, dtype, value, len(extent))
        elif space not in (Space.REGISTERS, Space.SHARED):
            raise self.lacking(
                f"{callee}(space)",
                f"`space={space.value}` is not lowered in this slice: only registers and shared tiles are",
                'use space="shared" or omit space for the register tile',
                span,
            )
        if space is Space.SHARED and self.is_guarded():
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
            raise self.lacking(
                f"shared {callee}",
                f"the tile needs {needed} bytes of shared memory, and the target has {self.target.shared_bytes}",
                'use a smaller tile or space="registers"',
                span,
            )
        self.tiled = True
        return Fill(TileType(dtype, shape), value=value, space=space, span=span)

    def tensor_memory_tile(self, node: ast.Call, callee: str, dtype: Dtype, value: Const, rank: int) -> None:
        """Admit a tile of float32 zeros in tensor memory, which only some matrix units have, or refuse it."""
        if not self.target.has(Feature.TENSOR_MEMORY):
            having = ", ".join(t.arch for t in all_targets() if t.has(Feature.TENSOR_MEMORY))
            raise self.lacking(
                f"{callee}(space)",
                f"`space={Space.TENSOR_MEMORY.value}` needs TENSOR_MEMORY, which target {self.target.arch} lacks; "
                f"targets that have it: {having}",
                "omit space, and the accumulator stays where this target's matrix unit keeps it",
                node,
            )
        if dtype != F32 or value.value != 0 or rank != 2:
            raise self.error(
                node,
                "a tile in tensor memory is the float32 accumulator of matrix products, which starts from zeros: write "
                f'`zeros(T.f32, rows, columns, space="{Space.TENSOR_MEMORY.value}")`',
            )
        if self.is_guarded():
            raise self.error(
                node, "the whole block allocates its tensor memory, so declare the tile outside every `if` and loop"
            )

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
        return self.lane_test(node, "any") if self.is_lane_comparison(node) else self.fold(node, "any")

    def call_all(self, node: ast.Call) -> Expr:
        return self.lane_test(node, "all") if self.is_lane_comparison(node) else self.fold(node, "all")

    @staticmethod
    def is_lane_comparison(node: ast.Call) -> bool:
        return len(node.args) == 1 and isinstance(node.args[0], ast.Compare)

    def lane_test(self, node: ast.Call, name: str) -> Expr:
        """`all(a OP b)` and `any(a OP b)` over the lanes of two packed words, by the SIMD set row."""
        compare = node.args[0]
        assert isinstance(compare, ast.Compare)
        if len(compare.ops) != 1:
            raise self.error(node, f"`{name}` takes one comparison of two packed words, such as {name}(a == b)")
        lhs, rhs = self.expr(compare.left), self.expr(compare.comparators[0])
        if lhs.dtype.kind is not Kind.PACKED or rhs.dtype != lhs.dtype:
            raise self.error(
                node, f"`{name}` takes a comparison of two packed words of one type, such as `{name}(a == b)`"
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
            self.stmt(located(statement, node))

    def generator_loops(self, generator: ast.GeneratorExp, body: list[ast.stmt]) -> list[ast.stmt]:
        """The loops and tests of a generator around `body`, whose places are filled from them later."""
        for clause in reversed(generator.generators):
            if clause.is_async:
                raise self.error(generator, "async generators are not supported")
            for condition in reversed(clause.ifs):
                body = [ast.copy_location(ast.If(condition, body, []), condition)]
            body = [ast.copy_location(ast.For(clause.target, clause.iter, body, []), clause.iter)]
        return body

    def fold(self, node: ast.Call, name: str) -> Expr:
        """Fold terms in their own type, or sum in `acc`, widening each term once after it is evaluated."""
        if name != "sum" and any(k.arg == "Acc" for k in node.keywords):
            raise self.error(node, "only sum takes Acc=")
        extreme = name in ("min", "max")
        args = self.arguments(node, ("terms",), ("default",) if extreme else ("Acc",))
        accumulator, default = self.dtype_arg(args["Acc"]) if "Acc" in args else None, args.get("default")
        generator = self.fold_terms(args["terms"], name, accumulator, node)
        bound = [each for clause in generator.generators for each in ast.walk(clause.target)]
        taken = sorted({each.id for each in bound if isinstance(each, ast.Name)} & {*self.env})
        generator = renamed(generator, {each: self.fresh(f"_{each}") for each in taken})
        outer, *inner = generator.generators
        outer, lead, empty = self.fold_over(outer, leads=extreme and not inner and not outer.ifs and default is None)
        if empty and extreme and default is None:
            raise self.error(node, f"`{name}()` of an empty sequence: nothing to fold")
        generator = ast.GeneratorExp(generator.elt, [outer, *inner])
        result = self.fresh(f"_{name}")
        self.assigned[result] = 2
        prefix: list[ast.stmt]
        body: list[ast.stmt]
        suffix: list[ast.stmt] = []
        if name == "sum":
            prefix, body = self.fold_sum(result, generator.elt, accumulator, node)
        elif not extreme:
            prefix, body = self.fold_test(result, name, generator)
        elif lead is not None:
            prefix = [ast.Assign([outer.target], lead), assign_to(result, generator.elt)]
            body = [assign_to(result, call_to(name, name_read(result), generator.elt))]
        else:
            prefix, body, suffix = self.fold_extreme(result, name, generator.elt, default)
        self.synthetic([*prefix, *self.generator_loops(generator, body), *suffix], node)
        return self.require_expr(self.env[result], node)

    def fold_terms(self, source: ast.expr, name: str, accumulator: Dtype | None, node: ast.Call) -> ast.GeneratorExp:
        """The terms of a fold as a generator: the one written, or the items of a sequence or a `range`."""
        if isinstance(source, ast.GeneratorExp):
            return source
        if accumulator is not None and isinstance(source, ast.List | ast.Tuple):
            items: list[ast.expr] = [
                item if isinstance(item, ast.Starred) else self.fold_cast(item, accumulator) for item in source.elts
            ]
            source = located(ast.List(items, ast.Load()), source)
        if self.sequence_candidate(source) or (isinstance(source, ast.Call) and dotted(source.func) == "range"):
            item = self.fresh("_fold_item")
            return ast.GeneratorExp(name_read(item), [ast.comprehension(name_set(item), source, [], 0)])
        message = (
            "min/max lower only the two-operand form"
            if name in ("min", "max")
            else f"in a kernel `{name}` takes one generator expression, a range or a register sequence"
        )
        raise self.error(node, message)

    def fold_over(self, outer: ast.comprehension, *, leads: bool) -> tuple[ast.comprehension, ast.Name | None, bool]:
        """The outer loop of a fold, its iterable evaluated, its first item apart, and whether it is empty.

        leads: whether the fold may start from the first item of a sequence, which the loop then leaves out."""
        lead, loop = None, outer.iter
        if self.sequence_candidate(loop):
            sequence = self.compile_sequence(loop)
            empty = not sequence.items
            if leads and sequence.items:
                lead = name_read(self.fresh("_fold_lead"))
                self.env[lead.id], sequence = sequence.items[0], Seq(sequence.items[1:], sequence.name)
            held = self.fresh("_fold_sequence")
            self.env[held] = sequence
            iterable: ast.expr = name_read(held)
        elif isinstance(loop, ast.Call) and dotted(loop.func) == "range" and all(map(self.known_constant, loop.args)):
            low, high, step = self.range_bounds(loop)
            constant = isinstance(low, Const) and isinstance(high, Const)
            empty = constant and not range(int(low.value), int(high.value), step)
            bounds = self.hold(low, loop, "_fold_lo"), self.hold(high, loop, "_fold_hi")
            iterable = located(call_to("range", *bounds, ast.Constant(step)), loop)
        else:
            return outer, None, False
        return ast.comprehension(outer.target, iterable, outer.ifs, outer.is_async), lead, empty

    def fold_sum(
        self, result: str, term: ast.expr, accumulator: Dtype | None, node: ast.Call
    ) -> tuple[list[ast.stmt], list[ast.stmt]]:
        """A sum of `term` from 0, or from 0.0 where a term is written as a float."""
        if accumulator is not None:
            zero = self.fresh("_fold_zero")
            self.env[zero] = Const(accumulator, 0, span=self.module.span(node))
            initial, term = name_read(zero), self.fold_cast(term, accumulator)
        else:
            arms = [term.body, term.orelse] if isinstance(term, ast.IfExp) else [term]
            floats = any(isinstance(each, ast.Constant) and isinstance(each.value, float) for each in arms)
            initial = ast.Constant(0.0 if floats else 0)
        return [assign_to(result, initial)], [ast.AugAssign(name_set(result), ast.Add(), term)]

    @staticmethod
    def fold_test(result: str, name: str, generator: ast.GeneratorExp) -> tuple[list[ast.stmt], list[ast.stmt]]:
        """`any` or `all` of the terms; a single loop over numbers ends at the first one that decides."""
        found: list[ast.stmt] = [assign_to(result, ast.Constant(name == "any"))]
        match generator.generators:
            case [ast.comprehension(iter=ast.Call(func=func))] if dotted(func) in ("range", "reversed", "zip"):
                found.append(ast.Break())
        test = ast.If(generator.elt, *((found, []) if name == "any" else ([], found)))
        return [assign_to(result, ast.Constant(name == "all"))], [test]

    def fold_extreme(
        self, result: str, name: str, term: ast.expr, default: ast.expr | None
    ) -> tuple[list[ast.stmt], list[ast.stmt], list[ast.stmt]]:
        """The least or the greatest of the terms, started by the first; none give `default` or an error."""
        first, held = self.fresh("_first"), self.fresh("_term")
        self.assigned[first] = self.assigned[held] = 2
        prefix: list[ast.stmt] = [assign_to(first, ast.Constant(True)), assign_to(result, ast.Constant(0))]
        starts: list[ast.stmt] = [assign_to(result, name_read(held)), assign_to(first, ast.Constant(False))]
        joins: list[ast.stmt] = [assign_to(result, call_to(name, name_read(result), name_read(held)))]
        error = call_to("ValueError", ast.Constant(f"{name}() iterable argument is empty"))
        none = ast.Raise(error, None) if default is None else assign_to(result, default)
        body: list[ast.stmt] = [assign_to(held, term), ast.If(name_read(first), starts, joins)]
        return prefix, body, [ast.If(name_read(first), [none], [])]

    def fold_cast(self, node: ast.expr, dtype: Dtype) -> ast.Call:
        """Delay widening until the synthetic fold visits a term, before any snapshot or multiplication."""
        name = self.fresh("_fold_widen")
        self.fold_types[name] = dtype
        return located(call_to(name, node), node)

    def fold_term(self, node: ast.expr, dtype: Dtype) -> Expr:
        """Evaluate a term in its own type, then widen once, so a product keeps its own rounding."""
        term = self.expr(node)
        source = term.dtype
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
        raise self.error(node, "`pipelined(...)` is the iterable of a for loop: `for ks in pipelined(extent, tile)`")

    def call_copy(self, node: ast.Call) -> None:
        raise self.error(node, "`copy` belongs to async kernels, which are not lowered in this slice")

    def call_breakpoint(self, node: ast.Call) -> None:
        if os.environ.get("PYTHONBREAKPOINT") == "0":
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
        if not (x.dtype.is_int and isinstance(x.type, Dtype)):
            raise self.error(node, f"`{name}` takes a fixed-width integer, got {x.type}")
        self.available(catalog.BY_NAME[name], node)
        return Intrinsic(result or x.type, name, (x,), span=self.module.span(node))

    def method_bit_count(self, base: Expr, node: ast.Call) -> Expr:
        if (count := self.bit_literal(base, node, int.bit_count)) is not None:
            return count
        self.refuse_signed_bits("bit_count", base, node)
        return self.bits("popcount", U32, base, node)

    def method_bit_length(self, base: Expr, node: ast.Call) -> Expr:
        if (length := self.bit_literal(base, node, int.bit_length)) is not None:
            return length
        self.refuse_signed_bits("bit_length", base, node)
        wide = U32 if base.dtype.bits <= 32 else U64
        zeros = self.bits("leading_zeros", U32, self.convert(wide, base, node), node)
        return self.binary(Op.SUB, Const(U32, wide.bits, span=base.span), zeros, node)

    def bit_literal(self, base: Expr, node: ast.Call, read: Callable[[int], int]) -> Const | None:
        """What a method of an integer without arguments gives for a constant, None for any other value."""
        self.arguments(node, ())
        whole = base.dtype == PY_INT or base.dtype.kind is Kind.UINT
        if not isinstance(base, Const) or not isinstance(base.value, int) or not whole:
            return None
        return Const(PY_INT if base.dtype == PY_INT else U32, read(base.value), span=self.module.span(node))

    def refuse_signed_bits(self, name: str, base: Expr, node: ast.Call) -> None:
        if not isinstance(base.type, Dtype) or base.type.kind is not Kind.UINT:
            raise self.error(
                node,
                f"`{name}` needs an unsigned integer scalar: Python counts the magnitude where the kernel "
                "counts the bit pattern; use popc or clz for fixed-width signed bits",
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

    def scoped_atomic(self, entry: catalog.Entry, operands: Sequence[Expr], node: ast.Call) -> Atomic:
        """`atomic_block.add(t[i], value)` or `atomic_system.add(...)`: the atomic that names its scope."""
        target, *values = operands
        assert isinstance(target, Load) and entry.atomic is not None
        op, scope = entry.atomic[0], MemoryScope(entry.atomic[1])
        self.check_update(entry.name, op, target.dtype, node)
        self.check_scope(entry.name, target, op, scope, node)
        span = self.module.span(node)
        if scope is MemoryScope.SYSTEM and not self.target.has(Feature.SYSTEM_ATOMICS):
            raise self.lacking(
                entry.name,
                f"a system-scope atomic reaches host memory coherently, and the {self.target.arch} row does not "
                "list that capability; no row claims it until a card measures it",
                "use a block or device-scope atomic, which the target does list",
                span,
            )
        self.available(entry, node)
        compare, value = values if op is AtomicOp.CAS else (None, *values)
        return Atomic(target.dtype, op, target.tensor, target.index, value, compare, scope=scope, span=span)

    def check_update(self, label: str, op: AtomicOp, dtype: Dtype, node: ast.AST) -> None:
        """Refuse an atomic this device cannot do on the element type, or whose sum has no fixed bits."""
        chosen = plan(op, str(dtype), self.target)
        if chosen.strategy is Strategy.REFUSED:
            raise self.lacking(label, chosen.reason, "use a supported atomic operand type or another target", node)
        self.refuse_unordered_float(label, op, dtype, node)

    def check_scope(self, label: str, target: Expr, op: AtomicOp, scope: MemoryScope, node: ast.AST) -> None:
        """Refuse a scope the memory cannot hold, by the contract that `check_atomic` states."""
        assert isinstance(target, Load)
        try:
            check_atomic(op, target.tensor.space, scope)
        except ValueError as error:
            raise self.error(node, f"`{label}`: {error}") from None

    def refuse_unordered_float(self, label: str, op: AtomicOp, dtype: Dtype, node: ast.AST) -> None:
        """Refuse a float add or sub in no fixed order when the contract asks for bits."""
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
        raise self.lacking(
            f"{label} on {dtype}",
            f"under {request}, a floating sum depends on the order its updates arrive, so its bits are not fixed",
            "accumulate in an integer type, or write a staged reduction whose partial sums combine in a fixed order",
            node,
        )

    def call_slice(self, node: ast.Call) -> Expr:
        return AxisPart(self, None, 0, node).lanes()

    def call_bounded(self, node: ast.Call) -> SliceExpr:
        """`bounded(start, stop, capacity)`: the tile of `capacity` lanes from `start`, valid before `stop`."""
        args = self.arguments(node, ("start", "stop", "capacity"))
        capacity = self.expr(args["capacity"])
        if not (isinstance(capacity, Const) and is_integer(capacity)):
            raise self.error(
                args["capacity"],
                f"`{ast.unparse(node)}` needs a capacity known at capture, got the runtime value "
                f"`{ast.unparse(args['capacity'])}`: the tile is that many lanes wide, so write a literal, a target "
                "fact, a bool, or an int argument or field",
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
            raise self.error(node, "pow lowers only the two-operand form; the third modular argument is unsupported")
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
            raise self.lacking(
                f"{feature} on a tile",
                "packed vector operations are scalar-per-thread for now",
                "index the tile element and call per element",
                node,
            )

    def packed_binary(self, op: Op, lhs: Expr, rhs: Expr, node: ast.AST) -> Expr:
        """Lane-wise `+`, `-` and comparisons, which give a lane mask, of two packed words of one type."""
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

    def raw_intrinsic(self, name: str, node: ast.Call) -> Atomic | Intrinsic | Packed | Seq:
        """A `krn.lang.nv` SIMD call, which is exactly the NVIDIA instruction and is refused elsewhere."""
        entry = catalog.FUNCTIONS[f"simd.{name}"]
        if not entry.lowers(self.target):
            raise self.lacking(
                f"krn.lang.nv.{name}",
                f"`{name}` is one NVIDIA SIMD instruction and {self.target.arch} has no such instruction",
                f"use krn.math on the packed word: it computes these lanes on {self.target.arch} where a row exists",
                node,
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
        """A lane's bit pattern as a u32; a negative lane adds its width first, in i32, to not overflow."""
        if lane.kind is not Kind.SINT:
            return self.convert(U32, value, node)
        wide = self.convert(I32, value, node)
        negative = self.binary(Op.LT, wide, Const(I32, 0, span=wide.span), node)
        width = self.binary(Op.ADD, wide, Const(I32, 1 << lane.bits, span=wide.span), node)
        return self.convert(U32, Select(I32, negative, width, wide, span=wide.span), node)

    def lane_value(self, bits: Expr, lane: Dtype, node: ast.AST) -> Expr:
        """A lane of type `lane` from its bit pattern, whose top bit is the sign of a signed one."""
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
            refusal = self.error(
                node, f"{error.message}; static_assert on {self.target.arch} checks `{text}`: {reason}"
            )
            raise (NeedsConstant(refusal, error.entries) if isinstance(error, NeedsConstant) else refusal) from None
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
                        ast.Call(ast.Attribute(name_read(group_name), "thread_rank", ast.Load()), [], []),
                        [ast.Eq()],
                        [ast.Constant(0)],
                    ),
                    [ast.Expr(call_to(fn_name, *node.args[2:]))],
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
        if self.is_guarded():
            raise self.error(
                node,
                "a shared array belongs to the whole block, so declare it outside every `if` and loop: a name bound "
                "under a branch or a loop would escape the code that declares it",
            )
        dtype = self.dtype_arg(node.args[0])
        self.refuse_sub_byte(node, "a block-shared array", dtype)
        ref = TensorRef((f"shared{len(self.shared)}",), TensorType(dtype, 1), size, span=self.module.span(node))
        self.shared.append(ref)
        return TensorVal(ref)

    def call_type(self, node: ast.Call) -> TypeVal:
        args = self.arguments(node, ("value",))
        return TypeVal(self.expr(args["value"]).dtype)

    def call_int(self, node: ast.Call) -> Expr:
        args = self.arguments(node, ("value",))
        return self.convert(PY_INT, self.expr(args["value"]), node)

    def call_code_bits(self, node: ast.Call) -> Expr:
        """Narrow floats are held as a byte even for sub-byte formats."""
        value = self.expr(self.arguments(node, ("x",))["x"])
        if not isinstance(value.type, Dtype) or not is_narrow(value.type):
            raise self.error(node, "code_bits requires a scalar FP4, FP6 or FP8 value")
        return Bitcast(U8, value, span=self.module.span(node))

    def call_bitcast(self, node: ast.Call) -> Expr:
        """`bitcast(x, dtype)`: the bits of `x` read as `dtype`, of the same width, with no conversion."""
        args = self.arguments(node, ("value", "dtype"))
        return self.bitcast_to(self.expr(args["value"]), self.dtype_arg(args["dtype"]), node)

    def method_view(self, base: Expr, node: ast.Call) -> Expr:
        """`x.view(dtype)`: `bitcast` of every element of a tensor or tile."""
        args = self.arguments(node, ("dtype",))
        return self.bitcast_to(base, self.dtype_arg(args["dtype"]), node)

    def bitcast_to(self, value: Expr, dtype: Dtype, node: ast.AST) -> Expr:
        """The bits of `value` as `dtype`, both floats of 16, 32 or 64 bits or integers, of one width."""
        source = value.dtype
        if source.is_py:
            raise self.error(
                node, "bitcast takes a typed value, got a Python number: write it as f32(x) or u32(x) first"
            )
        whole = (Kind.UINT, Kind.SINT)
        read = [d.kind in whole or (d.kind is Kind.FLOAT and d.bits >= 16) for d in (source, dtype)]
        unsupported = None if all(read) else dtype if read[0] else source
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
        """`x.is_(T.nan | T.inf)`: the class test of a scalar or of each element of a tile.

        Its name ends in an underscore and it updates nothing, so it is read before the in-place forms are."""
        return self.delegated_call(operation_source.named_function("krn.math.is_"), base, node)

    def method_to(self, base: Expr, node: ast.Call) -> Expr:
        """`x.to(dtype)` converts every element, and `x.to(dtype, T.rd)` names the side a rounding goes to."""
        if (exact := self.exact_to(base, node)) is not None:
            return exact
        second = node.args[1] if len(node.args) == 2 else None
        local = isinstance(second, ast.Name) and second.id in self.env
        mode = Rounding.NEAREST if second is None else None if local else self.module.sketch(second)
        if node.keywords or len(node.args) not in (1, 2) or not isinstance(mode, Rounding):
            raise self.error(node, "krn's `.to` takes a dtype; devices are chosen with the launch")
        dtype = self.dtype_arg(node.args[0])
        if second is None and not self.rounds_twice(base.dtype, dtype):
            receiver = node.func.value if isinstance(node.func, ast.Attribute) else node.func
            return self.written_convert(dtype, base, node, receiver, node.args[0])
        return self.rounded_convert(dtype, base, mode, node)

    def exact_to(self, base: Expr, node: ast.Call) -> Expr | None:
        """`x.to(dtype, exact=True)`: an integer as a float that must hold it; None for any other call."""
        if [keyword.arg for keyword in node.keywords] != ["exact"] or len(node.args) != 1:
            return None
        asked = self.const_value(node.keywords[0].value, "`exact`")
        dtype, source = self.dtype_arg(node.args[0]), base.dtype
        if asked is not True or not (source.is_int and dtype.is_float):
            raise self.error(
                node, f"`exact=True` is for an integer that becomes a float, and this converts {source} to {dtype}"
            )
        return self.float_operand(base, dtype, node)

    @staticmethod
    def rounds_twice(source: Dtype, dtype: Dtype) -> bool:
        """Whether the plain conversion of an integer type to a float type would round twice."""
        return dtype == BF16 and source.is_int and source.bits - int(source.kind is Kind.SINT) > F32.man + 1

    def rounded_convert(self, dtype: Dtype, base: Expr, mode: Rounding, node: ast.Call) -> Expr:
        """`x.to(dtype, mode)`: the conversion rounded toward the side `mode` names, where it rounds at all."""
        source = base.dtype
        numbers = (source.is_float or source.is_int) and (dtype.is_float or dtype.is_int)
        if dtype == U1 or not numbers:
            raise self.error(
                node,
                f"a rounding mode names the side a number goes to where a conversion rounds it, and {source} to "
                f"{dtype} is no such conversion: write `.to` with the type alone",
            )
        if dtype.is_float:
            return self.rounded_to_float(dtype, base, mode, node)
        if source.is_int or mode is Rounding.ZERO:
            return self.user_convert(dtype, base, node)
        return self.user_convert(dtype, self.call_row(ROUNDED_FILE, WHOLE[mode], [base], node), node)

    def rounded_to_float(self, dtype: Dtype, base: Expr, mode: Rounding, node: ast.Call) -> Expr:
        """A float or an integer converted to the float type `dtype` toward the side `mode` names."""
        source, nearest = base.dtype, mode is Rounding.NEAREST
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
            return self.call_row(ROUNDED_FILE, NARROWED[mode], [base, node.args[0]], node)
        ends = self.ends_inside(source, F32 if nearest else dtype)
        row = "counted_nearest" if nearest else COUNTED[mode]
        return self.call_row(ROUNDED_FILE, row, [base, node.args[0], *ends], node)

    @staticmethod
    def ends_inside(integer: Dtype, floating: Dtype) -> list[ast.expr]:
        """The lowest and the highest value of a float type in the range of an integer type, as literals."""
        signed = integer.kind is Kind.SINT
        top = integer.bits - int(signed)
        highest = min(2.0**top - 2.0 ** max(top - floating.man - 1, 0), floating.max_finite)
        lowest = max(-(2.0**top), -floating.max_finite) if signed else 0.0
        return [ast.Constant(value=lowest), ast.Constant(value=highest)]

    def method_dtype(self, base: Expr, node: ast.Call) -> Expr:
        """`x.dtype(value)` is `value` in the element type of `x`."""
        if base.dtype.is_complex:
            return self.complex_from_parts(base.dtype, node)
        if base.dtype.is_rational:
            return self.rational_from_parts(base.dtype, node)
        args = self.arguments(node, ("value",))
        return self.user_convert(base.dtype, self.expr(args["value"]), node)

    def method_conj(self, base: Expr, node: ast.Call) -> Expr:
        """`z.conj()` negates the imaginary part of a complex value; a real value has no conjugate here."""
        self.arguments(node, ())
        if base.dtype.kind is not Kind.COMPLEX:
            raise self.error(node, f"`conj` is defined for complex values, got {base.dtype}")
        return self.complex_math(Fn.CONJ, base, node)

    def method_dot(self, base: Expr, node: ast.Call) -> Expr:
        """`a.dot(b, D=D, Acc=A)`: `a @ b` summed in `Acc` and converted once to `D`, both named."""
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
        """`a.mma(b, acc)`: `acc + a @ b` in a fresh float32 tile, the same Accumulate as `+=`."""
        args = self.arguments(node, ("other", "acc"), ("promote_every",))
        if "promote_every" in args:
            raise self.error(
                args["promote_every"],
                "`promote_every` is not lowered yet: the Hopper FP8 partial promotion needs the opaque-instruction "
                "contract (#num-opaque); call `mma` without it",
            )
        return self.fresh_product(base, self.expr(args["other"]), node, "mma", start=self.expr(args["acc"]))

    def method_map(self, base: Expr, node: ast.Call) -> Binding | None:
        """`x.map(f)` applies the device function `f` to the whole tile, its steps named `map`."""
        function = self.arguments(node, ("fn",))["fn"]
        callee = self.binding(function)
        if not isinstance(callee, FunctionVal):
            got = callee.type if isinstance(callee, Expr) else WHAT.get(type(callee), "nothing")
            raise self.error(function, f"map takes a device function, got {got}")
        return self.apply(callee, base, function, node)

    def apply(self, callee: FunctionVal, base: Expr, fn: ast.expr, node: ast.Call) -> Binding | None:
        """Expand a device function on the receiver as `f(base)` does, its steps named after the method."""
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
        """Inline the `cg` kernel of a composed collective, whose shuffles decide which targets have it."""
        if not self.target.has(Feature.WARP_SHUFFLE):
            supported = ", ".join(t.arch for t in all_targets() if t.has(Feature.WARP_SHUFFLE))
            raise self.lacking(
                path,
                f"`{path}` is a shuffle tree and needs WARP_SHUFFLE, which target {self.target.arch} lacks",
                f"targets that have it: {supported}; on this target, reduce the values in one thread with a loop",
                node,
            )
        if path == "block.sum":
            self.refuse_portable_float(node, "block sum", "cg.plus")
            value = self.expr(self.arguments(node, ("x",))["x"])
            counted = self.held_operand(self.numbered(Op.ADD, value, value, node), node)
            node = located(ast.Call(node.func, [counted], []), node)
        name = COMPOSED_COLLECTIVES[path]
        if path in HOST_COMPOSED and self.host_canonical():
            name = HOST_COMPOSED[path]
            self.whole_warps = WholeWarps(self.target.arch, REDUCTION_WARP)
        found = Module.read(COLLECTIVE_FILE).lookup(name)
        if found is None:
            raise self.error(node, f"`{path}` has no kernel in `cg` to inline")
        if not self.frames and self.is_guarded():
            self.join(path, group_of(path), self.module.span(node))
        return self.call_function(found, node)

    def block_tile(self, node: ast.Call) -> SliceExpr | Packed:
        """`block.tile(bn)`, the tile along x, or `block.tile(bm, bn)`, rows along y and columns along x."""
        sizes = [int(self.const_value(a, "a tile size")) for a in node.args]
        if node.keywords or not 1 <= len(sizes) <= 2:
            raise self.error(node, "`block.tile` takes one size (along x) or two (rows along y, columns along x)")
        axes = "yx"[-len(sizes) :]
        tiles = tuple(
            self.tile_slice(self.intrinsic(f"block.index.{axis}", [], node), size, node)
            for axis, size in zip(axes, sizes, strict=True)
        )
        return tiles[0] if len(tiles) == 1 else Packed(tiles)

    def fluent(self, name: str, base: Expr, node: ast.Call) -> Expr:
        """A fluent step, `x.exp()`, or its in-place twin `x.exp_()`, which updates a variable or a slice."""
        pure = name.removesuffix("_")
        if pure != name and (pure in NORMALIZING or self.is_reduction(base, pure)):
            raise self.error(Span.of_method(self.module.file, node), f"`{pure}` has no in-place form")
        if pure == name:
            return self.step(pure, base, node)
        target = node.func.value if isinstance(node.func, ast.Attribute) else node.func
        if isinstance(base, TileLoad) and stands_for(target, ast.Subscript):
            return self.store_back(name, base, target, node)
        if not (stands_for(target, ast.Name) and isinstance(base, Var) and isinstance(base.type, TileType)):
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
        """The value of one fluent step on `base`: its own method, a delegated operation, or an operator."""
        if method := getattr(self, f"method_{name}", None):
            return self.require_expr(method(base, node), node)
        if (function := self.delegated(base, name)) is not None:
            return self.delegated_call(function, base, node)
        return self.binary(ARITHMETIC[name], base, self.expr(self.arguments(node, ("other",))["other"]), node)

    def is_step(self, base: Expr, name: str) -> bool:
        """Whether `base.name(...)` is a fluent step, by the name path or the class of the receiver."""
        return name in STEPS or self.delegated(base, name) is not None

    @staticmethod
    def whole_tensor_step(name: str) -> bool:
        """Whether `x.name()` on a whole tensor is an elementwise step, as each name that delegates is."""
        return name in ELEMENTWISE_METHODS or delegation.delegate_target(Tensor, name) is not None

    def delegated(self, base: Expr, name: str) -> FunctionType | None:
        """The operation that a method of `Tile` lowers as; None on a scalar, which takes the function form."""
        if not isinstance(base.type, TileType):
            return None
        target = delegation.delegate_target(Tile, name)
        return None if target is None else operation_source.named_function(target)

    def scalar_method_refusal(self, name: str, base: Expr, node: ast.Call) -> CaptureError:
        """The refusal of a method on a scalar, which names the function form where there is one."""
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
        """`base.name(*args, **keywords)` as the operation the method delegates to, `base` its first operand."""
        call = located(ast.Call(node.func, [self.held_operand(base, node), *node.args], node.keywords), node)
        return self.operation_call(function, call)

    def operation_call(self, function: FunctionType, call: ast.Call) -> Expr:
        """The value of a call of a registered operation, bound by the operation's own parameters."""
        if not operation.registered(function):
            raise self.error(call, f"`{function.__qualname__}` is delegated to, but it is not an operation")
        return self.require_expr(self.call_operation(function, call), call)

    def held_operand(self, value: Expr, node: ast.AST) -> ast.Name:
        """A value under a fresh name, so that an argument node can name it. It emits no statement."""
        name = self.fresh("_operand")
        self.env[name] = value
        return located(name_read(name), node)

    def is_reduction(self, base: Expr, name: str) -> bool:
        """Whether `base.name` delegates to one of the reductions of `krn.frontend.reductions`."""
        function = self.delegated(base, name)
        return function is not None and reductions.is_reduction(function)

    def store_back(self, name: str, base: TileLoad, target: ast.expr, node: ast.Call) -> Expr:
        """`x[r, c].exp_()` stores the new tile into `x` and returns what `x[r, c]` holds after the store."""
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
        """Refuse an in-place step that changes the dtype or the shape of its receiver `target`."""
        if value.type == base.type:
            return
        kept = "dtype" if value.dtype != base.dtype else "shape"
        raise self.error(
            Span.of_method(self.module.file, node),
            f"`{name}` would make tile `{ast.unparse(target)}` {value.dtype} {value.shape}, it is "
            f"{base.dtype} {base.shape}: an in-place step keeps the {kept}; use `{name.removesuffix('_')}`",
        )

    def whole_tensor(self, name: str, tensor: TensorVal, receiver: ast.expr, node: ast.Call) -> None:
        """`x.sqrt_()` on a whole tensor: the thread of each first index rewrites its elements in place.

        Each element is read and written by the same thread and no other is read, so the update is safe in place. An
        invalid element does what the delegated operation does (#math-domain-policy), and a launch that fails may leave
        `x` partly updated. The pure form is refused (#return-allocation)."""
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
        """An elementwise function over floats: operands broadcast, and literals adopt the others' type."""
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
        """The intrinsic of a printed name, on operands of their common type or of the types of its key."""
        if not (name.startswith(LIBM_PREFIX) or name in catalog.BY_NAME or operation.declares(name)):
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
        declared = operation.declares(name) and not name.startswith(LIBM_PREFIX)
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
        """The IR that a built lowering makes of a call, from operands aligned and converted by its key."""
        if any(arg is not None and not isinstance(arg, Expr | TypeVal) for arg in args):
            whole = any(isinstance(arg, TensorVal) for arg in args)
            numbers = self.error(node, f"`{key.table.name}` takes numbers")
            raise self.function_of_tensor(key.table.name, node) if whole else numbers
        values = [arg for arg in args if isinstance(arg, Expr)]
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
        self.software_fallback(key, expr, operations(result, operands), node)
        return expr

    def software_fallback(self, key: OperationKey, expr: Expr, size: int, node: ast.AST) -> None:
        """Warn once when a GPU runs a function as at least as many software operations as the setting names."""
        settings = current_settings().warn
        warns = self.target.software_fallback_warns and settings.warn_software_fallback
        if isinstance(expr, Intrinsic) or not warns or self.operations:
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
        """The result type and the operands, once broadcast and converted, of a function that takes `floats`."""
        operands = self.aligned(operands, node)
        dtype = operands[0].dtype
        for operand in operands[1:]:
            common = self.arith.common(dtype, operand.dtype)
            if common is None:
                got = ", ".join(str(o.dtype) for o in operands)
                raise self.error(node, f"dtype mismatch in `{name}`: {got}; convert one side with .to(...)")
            dtype = common
        self.computable(name, dtype, node)
        if floats is not None and dtype not in floats:
            needs = " or ".join(str(float_type) for float_type in floats)
            raise self.error(node, f"{name} needs {needs}, got {dtype}; convert with .to(T.f32)")
        shape = self.shape_of(operands, node)
        self.check_broadcast_effects(operands, shape, node)
        args = tuple(self.coerce(operand, dtype, node) for operand in operands)
        return shaped(dtype, shape), args

    def computable(self, name: str, dtype: Dtype, node: ast.AST) -> None:
        """Refuse a type that arithmetic does not compute in: a stored float or a complex value."""
        if not dtype.arithmetic:
            raise self.stored_only(name, dtype, node)
        if dtype.is_complex:
            raise self.error(node, f"{name} is not defined for complex values: {COMPLEX_TAKES}")

    def keyed(
        self, name: str, operands: Sequence[Expr], dtypes: tuple[Dtype, ...], node: ast.AST
    ) -> tuple[Dtype | TileType, tuple[Expr, ...]]:
        """The result type and the operands of a printed name, each converted to the dtype of its key."""
        operands = self.aligned(operands, node)
        for dtype in dtypes:
            self.computable(name, dtype, node)
        shape = self.shape_of(operands, node)
        self.check_broadcast_effects(operands, shape, node)
        args = tuple(self.coerce(operand, dtype, node) for operand, dtype in zip(operands, dtypes, strict=True))
        return shaped(dtypes[0], shape), args

    def shape_of(self, operands: Sequence[Expr], node: ast.AST | Span) -> tuple[int, ...] | None:
        """The tile shape that elementwise operands broadcast to, None when every operand is a scalar."""
        shape, kind = None, operands[0].type
        for operand in operands[1:]:
            shape = self.broadcast(kind, operand.type, node)
            kind = TileType(element_dtype(kind), shape) if shape is not None else kind
        if isinstance(operands[0].type, TileType) and shape is None:
            shape = operands[0].type.shape
        return shape

    def reduce(
        self,
        op: Reduction,
        base: Expr,
        axis: int,
        keepdims: bool,
        node: ast.Call | ast.BinOp | ast.stmt,
        dtype: Dtype | None = None,
        *,
        serves: Serves | None = None,
    ) -> Expr:
        """The reduction, checked: an integer fold must stay in its type, and a maximum needs a valid lane."""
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
            span=Span.of_method(self.module.file, node) if isinstance(node, ast.Call) else self.module.span(node),
        )
        return self.checked(reduced)

    def block_call(self, base: Expr, func: ast.Subscript, node: ast.Call) -> Expr:
        """`x.max[2, 2](step=, dilation=)`: a block template over each block of `x`, all sizes constant."""
        attribute = func.value
        assert isinstance(attribute, ast.Attribute)
        return self.block_template(base, attribute, func.slice, node, sliding=False)

    def slide_call(self, base: Expr, func: ast.Attribute, node: ast.Call) -> Expr:
        """`x.slide[k0, k1].mean()` is `x.mean[k0, k1](step=1)`, whose windows overlap."""
        slide = func.value
        assert isinstance(slide, ast.Subscript) and isinstance(slide.value, ast.Attribute)
        if any(keyword.arg == "step" for keyword in node.keywords):
            site = Span.of_attribute(self.module.file, slide.value)
            raise self.error(site, "`slide` fixes the step at 1; drop step=")
        return self.block_template(base, func, slide.slice, node, sliding=True)

    def block_template(
        self, base: Expr, attribute: ast.Attribute, subscript: ast.expr, node: ast.Call, *, sliding: bool
    ) -> Expr:
        """The block template that `attribute` names over blocks of `base`, of the sizes in `subscript`."""
        name, pure = attribute.attr, attribute.attr.removesuffix("_")
        template, site = BLOCK_TEMPLATES[pure], Span.of_attribute(self.module.file, attribute)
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
        accumulator = folded(base.dtype)[0] if pure in NORMALIZING else base.dtype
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
        value = self.convert(base.dtype, value, node) if pure in NORMALIZING else value
        return value if name == pure else self.stored_block(base, value, attribute, node, site)

    def stored_block(self, base: Expr, value: Expr, attribute: ast.Attribute, node: ast.Call, site: Span) -> Expr:
        """The in-place form of a block template, stored over the tile variable or slice that `base` reads."""
        name, pure, target = attribute.attr, attribute.attr.removesuffix("_"), attribute.value
        if stands_for(target, ast.Name) and isinstance(base, Var):
            self.out.append(TileAssign(base, value, span=self.module.span(node)))
            return base
        if isinstance(base, TileLoad) and stands_for(target, ast.Subscript):
            self.written.add(base.tensor.path)
            self.tiled = True
            self.out.append(TileStore(base.tensor, base.slices, value, span=self.module.span(node)))
            return base
        raise self.error(
            site,
            f"`{name}` updates a tile variable or a tensor slice in place, but `{ast.unparse(target)}` is neither; "
            f"use `{pure}`",
        )

    def block_sizes(self, base: Expr, elements: list[ast.expr], pure: str, site: Span, what: str) -> tuple[int, ...]:
        """The size of a `what` along each axis of the tile `base`, from the sizes a template names."""
        if not isinstance(base.type, TileType):
            raise self.error(site, f"`{pure}` blocks a tile, got {base.type}")
        if len(elements) != len(base.shape):
            raise self.error(site, f"`{pure}` names {len(elements)} {what} sizes for a rank-{len(base.shape)} tile")
        return tuple(
            self.block_size(element, extent, axis)
            for axis, (element, extent) in enumerate(zip(elements, base.shape, strict=True))
        )

    def block_size(self, element: ast.expr, extent: int, axis: int) -> int:
        """A block size on an axis: an integer, or a share of the extent that names a whole block."""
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
        """`step=` or `dilation=`: one positive integer for every axis, or `default` without the keyword."""
        if value is None:
            return default
        number = self.const_value(value, f"the block {what}")
        if type(number) is not int or number < 1:
            raise self.error(value, f"the block {what} is a positive integer, got `{ast.unparse(value)}`")
        return (number,) * len(default)

    def block_count(self, element: ast.expr, extent: int, size: int, stride: int, spread: int, axis: int) -> int:
        """How many blocks of `size` at `stride` with `spread` an axis of `extent` holds, exactly."""
        reach = spread * (size - 1) + 1
        if extent < reach or (extent - reach) % stride:
            if stride == size and spread == 1:
                why = f"{size} does not divide {extent} on axis {axis}"
            else:
                why = (
                    f"a window of {size} with step {stride} and dilation {spread} does not tile {extent} on axis {axis}"
                )
            raise self.error(element, f"{why}: pad, slice or reshape first")
        return (extent - reach) // stride + 1

    def block_dtype(self, template: BlockTemplate, element: Dtype, site: Span) -> Dtype:
        """The dtype a template returns, the element's own; the lowering folds a float block in f32."""
        if not (element.is_float or element.is_int):
            raise self.error(site, f"`{template.name}` needs a number tile, got {element}")
        if template.floats and not element.is_float:
            raise self.error(
                site, f"`{template.name}` needs a float tile, got {element}: convert the operand with .to(T.f32) first"
            )
        return element

    def conv(self, base: Expr, pure: str, site: Span, elements: list[ast.expr], node: ast.Call) -> Expr:
        """`x.conv[k0, k1](w)`: the sum of each valid window of `x` against the tile `w` of its shape."""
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
        """A step that changes a tile's shape by constants: `pad[before, after](fill)` or `reshape[...]()`."""
        attribute = func.value
        assert isinstance(attribute, ast.Attribute)
        name, site = attribute.attr, Span.of_attribute(self.module.file, attribute)
        if not isinstance(base.type, TileType):
            raise self.error(site, f"`{name}` reshapes a tile, got {base.type}")
        elements = func.slice.elts if isinstance(func.slice, ast.Tuple) else [func.slice]
        step = self.pad_step if name == "pad" else self.reshape_step
        return step(base, elements, site, node)

    def pad_step(self, base: Expr, elements: list[ast.expr], site: Span, node: ast.Call) -> Expr:
        """`pad[before, after](fill)` grows every axis by lanes of `fill`, `before` ahead and `after` behind."""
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

    def stmt_Expr(self, node: ast.Expr) -> None:
        if isinstance(node.value, ast.Constant):
            return
        if isinstance(node.value, ast.Yield):
            self.emit_yield(node.value)
            return
        if isinstance(node.value, ast.YieldFrom):
            self.stmt(self._delegated(node.value))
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
        """`assert test, msg`, on every target; without a message the test's text stands in."""
        span = self.module.span(node)
        message = self.payload(node.msg) if node.msg is not None else ast.unparse(node.test)
        self.out.append(
            self.guard(Unary(U1, Op.NOT, self.condition(node.test), span=span), AssertionError, span, message)
        )

    def stmt_Pass(self, node: ast.Pass) -> None:
        pass

    def stmt_FunctionDef(self, node: ast.FunctionDef) -> None:
        """A `def` in a kernel body is a local helper, expanded at its calls and reading its scope."""
        self.env[node.name] = self.local_function(node)

    def local_function(self, node: ast.FunctionDef) -> FunctionVal:
        """The value of a local `def` or `lambda`, whose defaults are read at each call."""
        if node.decorator_list:
            raise self.error(node, "a decorator on a local `def` is not supported: call the helper directly")
        for default in (value for value in default_values(node) if value is not None):
            if not isinstance(self.binding(default), Const):
                raise self.error(
                    default,
                    f"the default `{ast.unparse(default)}` of a local `def` reads a runtime value; "
                    "defaults are read when the helper is called, so use a literal",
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
        if node.value is None or _names_none(node.value):
            return
        value = self.binding(node.value)
        if not self.call_sites:
            self.entry_result(node.value, value)
        if isinstance(value, FunctionVal | OperationVal):
            raise self.error(node, "a local function cannot be returned: call it where it is defined")
        self.returned = value

    def entry_result(self, node: ast.expr, value: Binding | None) -> None:
        """Refuse the value an entry kernel returns where it is no array that the kernel fills."""
        text = ast.unparse(node)
        detail = ": store it into an array of one element, as `out = empty(1, dtype=T.f32)`"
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
        raise self.error(node, f"a kernel returns the arrays it fills or takes, and `{text}` is neither{detail}")

    def union_result(self, module: Module, fn: ast.FunctionDef, returns: ast.expr, result: Expr | TensorVal) -> None:
        """The result of a function that returns a union: the member that its arguments matched."""
        if isinstance(result, Expr) and result.dtype.is_py:
            return
        tile = isinstance(result, Expr) and isinstance(result.type, TileType)
        dtype = result.ref.type.dtype if isinstance(result, TensorVal) else result.dtype
        expected = Tile if tile else Tensor if isinstance(result, TensorVal) else None
        shaped = [
            (member, named)
            for member in union_members(returns)
            if (module.sketch(member.value) if isinstance(member, ast.Subscript) else None) is expected
            and (named := self.member_element(module, member)) is not None
        ]
        if not shaped:
            raise self.error(
                returns, f"the result of `{fn.name}` is {dtype}, which its return annotation does not name"
            )
        if all(dtype != named for _, named in shaped):
            member, named = shaped[0]
            name = element_name(member)
            bound = f"`{name}` is bound to {named}" if name in self.types else f"its return annotation names {named}"
            raise self.error(returns, f"the result of `{fn.name}` is {dtype}, but {bound}")

    def check_returns(self, fn: ast.FunctionDef) -> None:
        """A function returns once, as its last statement; a `return` in a loop or a branch is refused."""
        for item in own_returns(fn):
            if item is not fn.body[-1]:
                raise self.error(
                    item,
                    "`return` must be the last statement; "
                    "assign the result in each branch and return it once at the end",
                )

    def check_none_returns(self, fn: ast.FunctionDef) -> None:
        """Refuse a `return <value>` in a kernel annotated `-> None`, which writes its outputs."""
        if not _names_none(fn.returns):
            return
        for item in own_returns(fn):
            if item.value is not None and not _names_none(item.value):
                raise self.error(
                    item,
                    f"`{fn.name}` is annotated `-> None`, so it returns nothing, but this `return` returns a value: "
                    "drop the annotation to return the array, or write the result into an argument and end with a bare "
                    "`return`",
                )

    def stmt_Assign(self, node: ast.Assign) -> None:
        target, *others = node.targets
        if others:
            raise self.error(node, f"`{ast.unparse(node)}` gives several targets one value: write a statement for each")
        self.assign(target, node.value, node)

    def stmt_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is None:
            raise self.error(node, "an annotated variable needs a value")
        try:
            declared = self.module.resolve(node.annotation, self.types)
        except CaptureError:
            declared = None
        if declared == PY_BOOL:
            declared = U1
        if isinstance(node.target, ast.Name) and isinstance(declared, Dtype) and declared not in (PY_INT, PY_FLOAT):
            value = self.expr(node.value)
            lifted = isinstance(value.type, TileType) and value.type.dtype == declared
            typed = value if lifted else self.exact(value, declared, node, f"variable `{node.target.id}`")
            self.assign_name(node.target.id, typed, node, self.module.span(node))
            return
        self.assign(node.target, node.value, node)

    def assign(self, target: ast.expr, value: ast.expr, node: ast.stmt) -> None:
        span = self.module.span(node)
        match target:
            case ast.Name(id=name):
                if not self.name_part(name, value, node):
                    self.assign_name(name, self.named_allocation(self.binding(value), name), node, span)
            case ast.Tuple(elts=names) if self.names_parts(names, value, node):
                pass
            case ast.Tuple(elts=names) | ast.List(elts=names):
                packed = self.binding(value)
                if isinstance(packed, Seq):
                    stored = any(isinstance(each, ast.Subscript) for each in names)
                    self.unpack(target, self.evaluated(packed, node) if stored else packed, node)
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
                change = changed(target, value)
                if change is None or not self.update_shared(target, change, node):
                    self.store(target, self.expr(value), node, value)
            case _:
                raise self.error(target, f"cannot assign to `{ast.unparse(target)}`")

    def named_allocation(self, value: Binding | None, name: str) -> Binding | None:
        """Name a block-shared array by the first variable bound to it, so a refusal names `tile`."""
        if isinstance(value, TensorVal) and value.ref.space is Space.SHARED:
            self.shared_first.setdefault(value.ref.path, name)
        return value

    def evaluated(self, values: Seq, node: ast.AST) -> Seq:
        """The values as they are now, each in a local, for stores that may change what the next one reads."""
        held: list[Binding] = []
        for value in values.items:
            name = self.fresh("_value")
            self.assign_name(name, value, node, self.module.span(node))
            held.append(self.env[name])
        return Seq(tuple(held), values.name)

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
        if isinstance(target, ast.Subscript) and isinstance(value, Expr) and not self.sequence_candidate(target.value):
            self.store(target, value, node)
            return
        if not isinstance(target, ast.Tuple | ast.List) or not isinstance(value, Seq):
            raise self.error(target, f"cannot unpack {WHAT.get(type(value), 'a value')} into `{ast.unparse(target)}`")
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
            self.unpack(element.value if isinstance(element, ast.Starred) else element, item, node, unrolled=unrolled)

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
        if any(existing in (index, *(var for var, _ in axes)) for _, index, axes in self.item_loops):
            existing = None
        if not isinstance(existing, Var) and isinstance(value, Expr):
            value = self.seeded(value, node)
        if isinstance(value, TensorVal) and value.ref.space is Space.SHARED:
            self.shared_names[value.ref.path[0]] = name
        match value:
            case None:
                raise self.error(node, f"`{name}` is assigned a call that returns nothing")
            case Seq():
                self.env[name] = self.carried(name, value, existing, node, span)
            case (
                TensorVal()
                | StructVal()
                | FunctionVal()
                | OperationVal()
                | TypeVal()
                | Auto()
                | TargetVal()
                | Expr(type=SliceType())
            ):
                self.env[name] = value
            case Packed():
                raise self.error(node, f"`{name}` cannot hold several values; unpack them: `a, b = ...`")
            case Const() | Math(type=Dtype(kind=Kind.COMPLEX, bits=0)) if self.assigned[name] == 1 and not isinstance(
                existing, Var
            ):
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
                    var = self.own(name, TileType(tile.dtype, tile.shape, self.lane_kind(value, node)), node)
                self.out.append(TileAssign(var, value, span=span))
                if tile.dtype.is_py and isinstance(value, Fill):
                    self.weak[name] = Weak([(self.out, len(self.out) - 1)])
                if self.assigned[name] == 1:
                    self.note_whole(var, value)
                    self.note_opening(var, value)
            case Expr():
                if isinstance(existing, Var) and isinstance(existing.type, Dtype):
                    existing = self.retype(name, existing, value.dtype, node) or existing
                    var, value = (existing, self.exact(value, existing.type, node, f"variable `{name}`"))
                else:
                    var = self.own(name, value.type, node)
                    if isinstance(value, Const) and value.dtype.is_py:
                        self.weak[name] = Weak([])
                    if value.dtype.is_py and (
                        isinstance(value, Const) or (isinstance(value, Var) and value.name in self.literal_vars)
                    ):
                        self.literal_vars[var.name] = (
                            [value.value] if isinstance(value, Const) else self.literal_vars[value.name]
                        )
                self.out.append(Assign(var, value, span=span))
                self.held_params[var.name] = (*self.held_params.get(var.name, ()), *self.entry_params(value))
                if self.is_count(value):
                    self.launch_counts.add(var.name)
                else:
                    self.launch_counts.discard(var.name)
                if self.assigned[name] <= 1:
                    self.meanings[var.name] = value
                if name in self.weak:
                    if isinstance(value, Const):
                        self.weak[name].sites.append((self.out, len(self.out) - 1))
                    else:
                        del self.weak[name]

    def seeded(self, value: Expr, node: ast.AST) -> Expr:
        """`value` converted to the type an earlier capture found for the literal local set first at `node`."""
        dtype = self.local_types.get(self.module.span(node))
        if dtype is None or not value.dtype.is_py:
            return value
        if isinstance(value, Fill) and isinstance(value.value, Const):
            return replace(value, type=retype(value.type, dtype), value=self.literal_as(value.value, dtype, node))
        return self.coerce(value, dtype, node)

    def carried(self, name: str, value: Seq, existing: Binding | None, node: ast.AST, span: Span) -> Seq:
        """The sequence bound to `name`, its scalars held in locals when the name is bound again later.

        A loop or a branch may then rebind it to as many values, and the rebinding assigns each local: `h = [h[0] + a,
        h[1] + b]` carries the state of a hash from block to block."""
        news = [item for item in value.items if isinstance(item, Expr)]
        if self.holds(existing, name):
            olds = [item for item in existing.items if isinstance(item, Var)]
            if len(news) != len(value.items) or len(news) != len(olds):
                raise self.error(node, f"`{name}` holds {len(olds)} values, and is bound again to {len(value.items)}")
            nexts = [Var(old.type, self.fresh(f"{name}_next"), span=span) for old in olds]
            for following, new in zip(nexts, news, strict=True):
                self.locals[following.name] = following
                self.out.append(Assign(following, self.exact(new, following.type, node, f"`{name}`"), span=span))
            self.out.extend(Assign(old, following, span=span) for old, following in zip(olds, nexts, strict=True))
            return existing
        value = self.literals_typed(name, value, news, node, span)
        scalar = [
            item
            for item in value.items
            if isinstance(item, Expr) and isinstance(item.type, Dtype) and not item.type.is_py
        ]
        if self.assigned[name] < 2 or not scalar or len(scalar) != len(value.items):
            return self.settled_sequence(value, span)
        return self.held_scalars(name, value, scalar, span)

    def held_scalars(self, name: str, value: Seq, scalar: list[Expr], span: Span) -> Seq:
        """`value` with each of its scalars in a new local, which a later rebinding of `name` assigns."""
        held = [Var(item.type, self.fresh(f"{name}_{index}"), span=span) for index, item in enumerate(scalar)]
        for var, item in zip(held, scalar, strict=True):
            self.locals[var.name] = var
            self.owners[var.name] = name
            self.out.append(Assign(var, item, span=span))
        return Seq(tuple(held), value.name)

    def own(self, name: str, kind: ValueType, node: ast.AST) -> Var:
        """Declare the local that holds `name`, noted as its own where the function binds the name again."""
        var = self.declare(name, kind, node)
        if self.assigned[name] > 1:
            self.owners[var.name] = name
        return var

    def literal_sequence_type(self, name: str, value: Seq, bound: Binding) -> Dtype | None:
        """The type a sequence of literals takes from the typed values that rebind it, or None.

        `sums = [0.0, 0.0]` before a loop that sets `sums = [fma(a, b, s) for s in sums]` holds the type of the
        products."""
        if name not in self.literal_sequences or not isinstance(bound, Seq) or len(bound.items) != len(value.items):
            return None
        found = [item.type for item in value.items if isinstance(item, Expr)]
        dtypes = [dtype for dtype in found if isinstance(dtype, Dtype) and not dtype.is_py]
        return dtypes[0] if len(dtypes) == len(value.items) and len(set(dtypes)) == 1 else None

    def literals_typed(self, name: str, value: Seq, news: Sequence[Expr], node: ast.AST, span: Span) -> Seq:
        """A sequence of literals alone in the type its later rebinding gave it, and noted while none has."""
        if len(news) != len(value.items) or not all(isinstance(e.type, Dtype) and e.type.is_py for e in news):
            return value
        if (dtype := self.local_types.get(span)) is None:
            self.literal_sequences[name] = span
            return value
        return Seq(tuple(self.coerce(item, dtype, node) for item in news), value.name)

    def refuse_rebound_sequence(self, name: str, value: Binding | None, node: ast.AST) -> None:
        """Refuse to rebind a register sequence bound before the innermost runtime branch or loop.

        That code runs once, on one path or in one pass, and the other path or pass reads the sequence that was bound
        before."""
        if not self.sequences.active or name not in (entry := self.sequences.active[-1][1]):
            return
        if not (isinstance(value, Seq) or isinstance(entry[name], Seq)):
            return
        if isinstance(value, Seq) and self.holds(entry[name], name):
            return
        if isinstance(value, Seq) and (typed := self.literal_sequence_type(name, value, entry[name])) is not None:
            raise LocalType(self.literal_sequences[name], typed)
        raise self.error(
            node,
            f"`{name}` is a register sequence bound before this branch, and a runtime branch cannot rebind it: "
            "only one path runs, and the other path reads the sequence it would replace; select each element "
            "instead, as `a = x[5] if c else x[0]`"
            if self.sequences.active[-1][0] == "branch"
            else f"`{name}` is a register sequence bound before this loop, and a runtime loop cannot rebind it: its "
            "body is captured once, so the passes would not add up; loop over a tuple literal, "
            "`for m in (1, 2, 3):`, which unrolls the body",
        )

    def retype(self, name: str, current: Var, dtype: Dtype, node: ast.AST) -> Var | None:
        """The literal local `name` meeting its first typed value, of `dtype`, retyped where it was set."""
        weak = self.weak.get(name)
        if weak is None or dtype.is_py or self.arith.common(current.dtype, dtype) != dtype:
            return None
        dtype = self.holding(name, dtype)
        if weak.read or any(out is done for out, _ in weak.sites for done in self.closed):
            if current.span in self.local_types:
                used = f"`{name}` was used as a plain {current.type} before it met {dtype}"
                raise self.error(node, f"{used}; give it a type: `{name}: {dtype} = ...`")
            raise LocalType(current.span, dtype)
        held = replace(current.type, dtype=dtype) if isinstance(current.type, TileType) else dtype
        typed = Var(held, current.name, span=current.span)
        for out, index in weak.sites:
            out[index] = self.retyped(out[index], typed, dtype, node)
        self.locals[current.name] = self.env[name] = typed
        del self.weak[name]
        return typed

    def retyped(self, site: Stmt, typed: Var, dtype: Dtype, node: ast.AST) -> Stmt:
        """The statement that set a literal local, setting `typed` instead, its value as `dtype`."""
        match site:
            case TileAssign(value=Fill() as fill):
                filled = replace(fill, type=retype(fill.type, dtype), value=zero_const(dtype, site.span))
                return TileAssign(typed, filled, span=site.span)
            case Assign():
                return Assign(typed, self.coerce(site.value, dtype, node), span=site.span)
        return site

    def store(self, target: ast.Subscript, value: Expr, node: ast.AST, spelled: ast.expr | None = None) -> None:
        """Store `value` into the tensor `target` names; `spelled` is the expression an assignment wrote."""
        base = self.based(target.value)
        held = base if isinstance(base, TensorVal) else TensorVal(self.held_tensor(base, target.value))
        ref, items = held.ref, self.indices(target.slice, held.ref, target, held.fixed)
        self.refuse_sub_byte(node, f"a store into `{ast.unparse(target.value)}`", ref.type.dtype)
        self.written.add(ref.path)
        self.settle_pending(ref, value, node)
        if isinstance(spelled, ast.Call):
            self.refuse_stored_conversion(spelled, value, target.value, ref.type.dtype)
        if any(isinstance(i, SliceExpr) for i in items):
            self.store_tile(ref, self.squeezed(items, ref), value, node)
        else:
            self.store_element(ref, items, value, node)

    def refuse_stored_conversion(self, spelled: ast.Call, value: Expr, tensor: ast.expr, wanted: Dtype) -> None:
        """Refuse a conversion written as the whole value of a store that makes the same one.

        A store makes any number the float its tensor holds. An integer tensor converts less by itself, so there the
        conversion stays."""
        if (written := self.conversions.get(spelled)) is None:
            return
        made, found, target = written
        converts = found == wanted or _stores_as(found, wanted)
        same = made is value and value.dtype == wanted and self.names_held_type(target, tensor)
        if same and converts and self.holds_floats(tensor):
            raise self.error(
                spelled,
                f"this conversion changes nothing: `{ast.unparse(tensor)}` holds floats in every call, and a store "
                f"makes a number the float it holds, as it does this {found} one; write the value alone",
            )

    def names_held_type(self, target: ast.expr, tensor: ast.expr) -> bool:
        """Whether `target` names the type `tensor` holds in every call where it does in this one.

        Such a type is the tensor's own `dtype`, the type parameter of its element, or one no argument chooses."""
        if isinstance(target, ast.Attribute) and target.attr == "dtype":
            return ast.unparse(target.value) == ast.unparse(tensor)
        annotation = param.annotation if (param := self.typed_parameter(tensor)) else None
        element = slice_args(annotation.slice)[0] if isinstance(annotation, ast.Subscript) else None
        own = element.id if isinstance(element, ast.Name) else None
        names = [n.id for n in ast.walk(target) if isinstance(n, ast.Name)]
        return all(name == own or (name not in self.env and name not in self.types) for name in names)

    def settle_pending(self, ref: TensorRef, value: Expr, node: ast.AST) -> None:
        """Raise `ReturnedDtype` where `ref` is an output typed by its first typed store.

        A number that the kernel works out of plain numbers alone, as a count, is an i32 or an f32."""
        if len(ref.path) != 1 or ref.path[0] not in self.pending:
            return
        found = value.dtype
        if found.is_py and not isinstance(value, Const):
            found = {PY_FLOAT: F32, PY_INT: I32}.get(found, found)
        if found.is_py:
            raise self.error(
                node,
                f"`{ref.path[0]}` takes its element type from its first typed store, and this store is a Python "
                "number; store a typed value, or name the type with dtype=",
            )
        raise ReturnedDtype(ref.path[0], found)

    def store_element(self, ref: TensorRef, items: list[Expr], value: Expr, node: ast.AST) -> None:
        """Store one element of `ref`: a float rounded once to its type, a literal taking its type."""
        name, dtype = ".".join(ref.path), ref.type.dtype
        if isinstance(value.type, TileType | SliceType):
            raise self.error(node, f"cannot store a tile into a single element of `{name}`")
        value = self.rounded(value, dtype, node)
        found = value.dtype
        adopts = found.is_py and self.arith.common(found, dtype) == dtype
        if found != dtype and not adopts and not (found == PY_COMPLEX and dtype.is_complex):
            raise self.error(node, f"cannot store {value.type} into {dtype} tensor `{name}`")
        checked = tuple(self.checked_indices(ref, items, node))
        self.out.append(Store(ref, checked, self.coerce(value, dtype, node), span=self.module.span(node)))

    def store_tile(self, ref: TensorRef, slices: tuple[SliceExpr, ...], value: Expr, node: ast.AST) -> None:
        """Store a tile, or one number for each of its elements, rounded once to the tensor's float type."""
        name, dtype = ".".join(ref.path), ref.type.dtype
        value, want = self.rounded(value, dtype, node), TileType(dtype, tile_shape(slices))
        if not isinstance(value.type, TileType):
            value = Fill(want, value=self.coerce(value, dtype, node), span=self.module.span(node))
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
        """`value` in the type of the tensor it is stored in, converted as a C assignment does."""
        found = value.dtype
        return self.convert(dtype, value, node) if _stores_as(found, dtype) else value

    def update_shared(self, target: ast.expr, change: tuple[AtomicOp | None, ast.expr], node: ast.stmt) -> bool:
        """Do an update of an element that several passes of an `items` loop may reach as an atomic one.

        False where the place shows that it belongs to one pass alone, which then updates it as any store does."""
        if not isinstance(target, ast.Subscript) or not self.owned or self.sequence_candidate(target.value):
            return False
        held = self.based(target.value)
        if not isinstance(held, TensorVal) or held.ref.space is not Space.GLOBAL:
            return False
        items, (op, term) = self.indices(target.slice, held.ref, target, held.fixed), change
        if self.is_own(items):
            return False
        if op is None or any(isinstance(each, SliceExpr) for each in items):
            raise self.error(
                node,
                f"several passes of the `items` loop may change `{ast.unparse(target)}` at once, and a device adds to, "
                "subtracts from or compares only one element at a time without losing a change: loop with `items` over "
                f"the elements of `{ast.unparse(target.value)}` and fold in each pass what it takes",
            )
        self.refuse_sub_byte(node, f"the update of `{ast.unparse(target)}`", held.ref.type.dtype)
        self.update_element(held.ref, items, (op, term), node)
        return True

    def update_element(
        self, ref: TensorRef, items: list[Expr], change: tuple[AtomicOp, ast.expr], node: ast.stmt
    ) -> None:
        """Do the update `node` of one element as an atomic operation with a term."""
        (op, term), dtype, span = change, ref.type.dtype, self.module.span(node)
        self.check_update(f"`{ast.unparse(node)}`, which several passes may do at once,", op, dtype, node)
        value = self.rounded(self.expr(term), dtype, node)
        value = self.exact(value, dtype, node, f"what `{ast.unparse(node)}` takes")
        self.written.add(ref.path)
        self.settle_pending(ref, value, node)
        place = tuple(self.checked_indices(ref, items, node))
        self.updates.add(span)
        update = Atomic(dtype, op, ref, place, value, None, scope=default_scope(ref.space), span=span)
        self.out.append(Effect(update, span=span))

    def is_own(self, place: Iterable[Expr]) -> bool:
        """Whether the element at `place` belongs to one pass of the `items` loop around alone."""
        return self.standing().tells_apart([each for each in place if not isinstance(each, SliceExpr)])

    def meant(self, value: Expr) -> Expr:
        """`value` without its conversions, and what a local that is assigned once holds."""
        match value:
            case Cast(operand=operand):
                return self.meant(operand)
            case Var(name=name) if name in self.meanings:
                return self.meant(self.meanings[name])
        return value

    def stmt_AugAssign(self, node: ast.AugAssign) -> None:
        self.refuse_augmented(node)
        match node.target:
            case ast.Name(id=name) if isinstance(part := self.env.get(name), TensorVal) and part.fixed:
                whole = ast.Subscript(name_read(name), ast.Slice(), ast.Store())
                node = located(ast.AugAssign(whole, node.op, node.value), node)
        if self.update_shared(node.target, (UPDATES.get(type(node.op)), node.value), node):
            return
        match node.op, node.value:
            case ast.Add(), ast.BinOp(op=ast.MatMult()) as product if not self.holds_fewer_axes(node.target):
                self.accumulate_product(node, product)
                return
        current, operand = self.update_operands(node)
        new = self.operate(type(node.op), current, operand, node)
        if isinstance(node.target, ast.Subscript):
            self.store(node.target, new, node)
        elif isinstance(node.target, ast.Name):
            self.assign_name(node.target.id, new, node, self.module.span(node))

    def holds_fewer_axes(self, target: ast.expr) -> bool:
        """Whether `target` names a number or one row of values, which a product of two tiles never adds to."""
        held = self.env.get(target.id) if isinstance(target, ast.Name) else None
        return isinstance(held, Expr) and not (isinstance(held.type, TileType) and len(held.type.shape) == 2)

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
            acc = self.retype(node.target.id, acc, self.accumulator(lhs.dtype, node), node) or acc
        self.accumulate(node, acc, lhs, rhs, product)

    def update_operands(self, node: ast.AugAssign) -> tuple[Expr, Expr]:
        """The value an augmented assignment updates, and the value it updates it by."""
        current = self.updated(node)
        held = current.dtype
        if isinstance(node.op, ast.Add | ast.Sub) and (held.is_float or held.is_py):
            self.widening = held if held.is_float else AUTO_VALUE
        try:
            operand = self.expr(node.value)
            operand = self.accumulated(operand, node) if self.widening is not None else operand
        finally:
            self.widening = None
        operand = self.numbered(BINOPS[type(node.op)], operand, current, node)
        if isinstance(node.target, ast.Name) and isinstance(current, Var) and node.target.id in self.weak:
            current = self.retype(node.target.id, current, operand.dtype, node) or current
        return current, operand

    def tile_reduction_ein(self, base: Expr, node: ast.Call) -> Expr:
        """`a.ein("a [b] -> a", op="sum")` in a kernel: one bracketed axis folded as tile reductions are."""
        match node.args, node.keywords:
            case [ast.Constant(value=str() as text)], [ast.keyword(arg="op", value=ast.Constant(value=str() as op))]:
                pass
            case _:
                usage = '`a.ein("a [b] -> a", op="sum")`'
                raise self.error(node, f"Tile.ein with an op takes its index string and op as literals: {usage}")
        if not is_reduction(op):
            raise self.error(node, f"op={op!r} is not in slice 1: the ops are {', '.join(REDUCTIONS)}")
        expression = self.ein_expression(text, [base.shape], op, node)
        (operand,) = expression.operands
        if len(operand.reduced) != 1:
            count = f"`{text}` reduces {len(operand.reduced)} axes"
            raise self.error(node, f"{count}: a tile reduction takes one bracketed axis here")
        if [name for group in expression.output for name in group] != [
            name for name in operand.names if name not in operand.reduced
        ]:
            raise self.error(
                node,
                f"`{text}` keeps its axes in another order, but a tile reduction keeps the order of the input axes",
            )
        acc = result = base.dtype
        if op not in ("max", "min"):
            acc, result = reductions.accumulation(base.dtype, None, None, op, self.module.span(node))
        axis = operand.names.index(operand.reduced[0])
        kind = {"max": Reduction.MAX, "min": Reduction.MIN}.get(op, Reduction.SUM)
        total = self.reduce(kind, self.convert(acc, base, node), axis, False, node)
        if op == "mean":
            count = self.convert(acc, self.reduce(Reduction.COUNT, base, axis, False, node), node)
            total = self.binary(Op.DIV, total, count, node)
        return self.convert(result, total, node)

    def tile_ein(self, base: Expr, node: ast.Call) -> Expr:
        """`a.ein("m k, k n -> m n", b)` in a kernel: the matrix product of two rank-2 tiles."""
        combined = next((keyword.value for keyword in node.keywords if keyword.arg == "op"), None)
        if isinstance(combined, ast.Constant) and isinstance(combined.value, str) and combines(combined.value):
            return self.tile_elementwise_ein(base, node, combined.value)
        if combined is not None:
            return self.tile_reduction_ein(base, node)
        usage = 'Tile.ein takes its index string as a literal and one tile: `a.ein("m k, k n -> m n", b)`'
        text, rhs = self.ein_operands(node, usage)
        expression = self.ein_expression(text, [base.shape, rhs.shape], None, node)
        left, right = expression.operands
        (shared,) = set(left.names) & set(right.names)
        lhs = base if left.names[1] == shared else self.swapped(base, node)
        rhs = rhs if right.names[0] == shared else self.swapped(rhs, node)
        rows = next(name for name in left.names if name != shared)
        product = self.fresh_product(lhs, rhs, node, "ein")
        return product if expression.output[0] == (rows,) else self.swapped(product, node)

    def ein_operands(self, node: ast.Call, usage: str) -> tuple[str, Expr]:
        """The index string of a tile's `ein`, which is a literal, and its other tile."""
        match node.args:
            case [ast.Constant(value=str() as text), other]:
                return text, self.expr(other)
        raise self.error(node, usage)

    def ein_expression(self, text: str, shapes: list[tuple[int, ...]], op: EinOp | None, node: ast.Call) -> Expression:
        """An index string read as on the host (`frontend.ein`) and checked against the shapes."""
        try:
            solve(expression := parse(text), shapes, op)
        except EinError as error:
            raise self.error(node, str(error)) from None
        return expression

    def tile_elementwise_ein(self, base: Expr, node: ast.Call, op: Elementwise) -> Expr:
        """The tile operator of two rank-2 tiles in a kernel: `a.ein("m n, n m -> m n", b, op="subtract")`."""
        usage = (
            "a tile elementwise `ein` takes its index string as a literal and one tile: "
            '`a.ein("m n, m n -> m n", b, op="subtract")`'
        )
        text, rhs = self.ein_operands(node, usage)
        if len(base.shape) != 2 or len(rhs.shape) != 2:
            raise self.error(
                node, "a tile elementwise `ein` takes rank-2 tiles: the rank-1 and rank-3 forms are not built"
            )
        expression = self.ein_expression(text, [base.shape, rhs.shape], op, node)
        left, right = expression.operands
        aligned = rhs if right.names == left.names else self.swapped(rhs, node)
        result = self.binary(ELEMENTWISE_OPERATORS[op], base, aligned, node)
        return result if expression.output == tuple((name,) for name in left.names) else self.swapped(result, node)

    def swapped(self, tile: Expr, node: ast.AST) -> Expr:
        """The transpose of a rank-2 tile, the operand an orientation of `Tile.ein` needs."""
        rows, cols = tile.shape
        return Transpose(TileType(tile.dtype, (cols, rows)), tile, span=self.module.span(node))

    def product(self, node: ast.BinOp) -> Expr:
        """`a @ b` outside `acc += a @ b`: the product in a fresh float32 tile, as in `s = q @ kt`."""
        lhs, rhs = (self.whole(self.binding(side), side) for side in (node.left, node.right))
        ranks = [len(o.type.shape) if isinstance(o.type, TileType) else 0 for o in (lhs, rhs)]
        if sorted(ranks) in ([1, 1], [1, 2]):
            return self.row_product(lhs, rhs, node)
        return self.fresh_product(lhs, rhs, node, "@")

    def whole(self, value: Binding | None, node: ast.expr) -> Expr:
        """The value of `node`, bound to `value`; a tensor by itself is all of it, as `v` in `x[i, :] @ v`."""
        if not isinstance(value, TensorVal):
            return self.require_expr(value, node)
        return self.expr(all_of(node))

    def row_product(self, lhs: Expr, rhs: Expr, node: ast.BinOp) -> Expr:
        """`a @ b` where an operand is one row: the products summed along the shared axis, as in NumPy."""
        if lhs.shape[-1] != rhs.shape[0]:
            raise self.error(node, f"`@` sums over one shared axis, got tiles of shape {lhs.shape} and {rhs.shape}")
        matrix, vector, axis = (rhs, lhs, 0) if len(rhs.shape) == 2 else (lhs, rhs, len(lhs.shape) - 1)
        if isinstance(matrix, Transpose):
            matrix, axis = matrix.operand, 1 - axis
        if axis < len(matrix.shape) - 1:
            column = TileType(vector.dtype, (*vector.shape, 1))
            vector = Reshape(type=column, operand=vector, span=self.module.span(node))
        products = self.binary(Op.MUL, self.summand(matrix, node), self.summand(vector, node), node)
        return self.reduce(Reduction.SUM, products, axis, keepdims=False, node=node)

    def summand(self, value: Expr, node: ast.BinOp) -> Expr:
        """`value` in the type a sum of its elements accumulates in."""
        acc, _ = reductions.accumulation(value.dtype, None, None, "sum", self.module.span(node))
        return self.convert(acc, value, node)

    def fresh_product(self, lhs: Expr, rhs: Expr, node: ast.AST, spelling: str, start: Expr | None = None) -> Var:
        """The product of two rank-2 tiles in a new float32 tile, from `start`; `spelling` is the operator."""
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
        """Add a product to a tile, its operands widened losslessly unless the matrix unit takes them."""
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
        scaled = isinstance(lhs, ScaledTile) and isinstance(rhs, Transpose) and isinstance(rhs.operand, ScaledTile)
        carries = isinstance(lhs, ScaledTile) or isinstance(rhs, ScaledTile)
        carries = carries or (isinstance(rhs, Transpose) and isinstance(rhs.operand, ScaledTile))
        if carries and not scaled:
            raise self.error(
                product,
                "a block-scaled product is `a.scaled(sa) @ w.scaled(sw).transpose()`: both operands carry scales along "
                "k, and the right one is the (n, k) tile of the weights, transposed",
            )
        if refused := next((d for d in operands if d in PRODUCT_REFUSED), None):
            refuse_product(refused, self.target, self.module.span(product))
        if fp8 and not scaled and not (isinstance(lhs, TileLoad) and isinstance(rhs, TileLoad)):
            raise self.lacking(
                "fp8 matrix product",
                "fp8 matrix operands must be direct TileLoad operands; no fp8 expression decode exists",
                "load fp8 tiles directly or use f16 or bf16 operands",
                product,
            )
        wide = F64 in operands
        if wide and Feature.FLOAT64 not in self.target.features:
            raise self.lacking(
                "`@` on float64 operands",
                "the target has no float64 arithmetic, and a float64 product needs a float64 accumulator",
                "multiply in float32 (`.to(T.f32)` on both operands), or call la.matmul, which takes float64 where "
                "its library has it",
                product,
            )
        if wide and operands != (F64, F64):
            raise self.lacking(
                "`@` mixing float64 with another dtype",
                f"a product takes two operands of one float dtype, and got {operands[0]} and {operands[1]}",
                "convert both operands to float64, or both to float32, with .to(...) before the product",
                product,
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
        units = {(str(a), str(b)) for a, b, _ in self.target.tensor_core}
        taken = (str(operands[0]), str(operands[1])) in units
        if not (fp8 or taken or scaled) and operands[0] != operands[1]:
            narrow = all(d.kind is Kind.FLOAT and d.bits <= 8 for d in operands)
            held = F16 if narrow and (str(F16), str(F16)) in units else product_dtype
            lhs, rhs = self.convert(held, lhs, product), self.convert(held, rhs, product)
        self.out.append(Accumulate(acc, lhs, rhs, span=self.module.span(node)))

    def stmt_If(self, node: ast.If) -> None:
        cond = self.truth(node.test)
        if isinstance(cond.type, TileType):
            self.select_arms(node, cond)
        elif isinstance(cond, Const):
            for statement in node.body if cond.value else node.orelse:
                self.stmt(statement)
        else:
            self.branch_arms(node, cond)

    def branch_arms(self, node: ast.If, cond: Expr) -> None:
        """An `if` on one runtime value: a branch, with the names each path leaves unbound after it."""
        known, entry = set(self.env), dict(self.maybe_unbound)
        with self.under(cond):
            body = self.open_block(node.body)
        arms = [] if terminates(node.body) else [self.names_here()]
        self.maybe_unbound = {**entry, **{name: "branch" for name in set(self.env) - known}}
        with self.under(Unary(cond.type, Op.NOT, cond, span=cond.span)):
            orelse = self.open_block(node.orelse)
        if not terminates(node.orelse):
            arms.append(self.names_here())
        self.join_arms(known, arms, "branch")
        self.closed.extend((body, orelse))
        self.out.append(If(cond, tuple(body), tuple(orelse), span=self.module.span(node)))

    def select_arms(self, node: ast.If, cond: Expr) -> None:
        """An `if` on a tile: each name its arms assign takes the value of the arm its element picks."""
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
            picked = ast.IfExp(test, chosen[name], name_read(name))
            self.stmt(self.named(name, picked, node))
        for name in {*first, *other}.difference(joined):
            self.maybe_unbound[name] = "branch"

    def held_name(self, name: str, node: ast.AST, prefix: str) -> ast.Name:
        """The value the variable `name` holds now, kept under a fresh name while it is assigned again."""
        current = located(name_read(name), node)
        return self.hold(self.expr(current), node, prefix)

    @staticmethod
    def named(name: str, value: ast.expr, node: ast.AST) -> ast.Assign:
        """The statement `name = value`, written at `node`."""
        assign = assign_to(name, value)
        return located(assign, node)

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
        """The names one statement in an arm of a tile `if` assigns; any other statement is refused by name."""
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
        """Capture code that runs only where `conditions` hold, noted on the path of its collectives."""
        self.guards.extend(conditions)
        try:
            with self.scope("branch"):
                yield
        finally:
            del self.guards[len(self.guards) - len(conditions) :]

    @contextmanager
    def loop_body(self, *, target: str | None = None, runs: bool = False) -> Generator[None]:
        """Capture the body of a runtime loop, which is captured once and runs once per pass."""
        known, entry = set(self.env), dict(self.maybe_unbound)
        self.loop_marks.append((len(self.around), len(self.out)))
        with self.scope("loop"):
            yield
        self.loop_marks.pop()
        if not runs:
            self.join_arms(known, [self.names_here(), (entry, known)], "loop")
        if target is not None:
            self.maybe_unbound[target] = "target"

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

    def join_arms(self, known: set[str], arms: Sequence[tuple[dict[str, str], set[str]]], kind: str) -> None:
        """Set the names unbound after a runtime branch, loop or `try`."""
        bound = set(self.env) - known
        unbound: dict[str, str] = {}
        for maybe, names in arms:
            unbound = {**dict.fromkeys(bound - names, kind), **maybe, **unbound}
        self.maybe_unbound = unbound

    def names_here(self) -> tuple[dict[str, str], set[str]]:
        """The names that may be unbound at this place, and all those that have a value."""
        return dict(self.maybe_unbound), set(self.env)

    def stmt_Try(self, node: ast.Try) -> None:
        self.tries += 1
        if self.tries > MAX_TRY_DEPTH:
            raise self.error(node, f"try statements nest at most {MAX_TRY_DEPTH} deep; this one is depth {self.tries}")
        known, entry = set(self.env), dict(self.maybe_unbound)
        self.caught += bool(node.handlers)
        self.finalized += bool(node.finalbody) and not node.handlers
        body = self.block(node.body)
        self.caught -= bool(node.handlers)
        self.finalized -= bool(node.finalbody) and not node.handlers
        after_body = dict(self.maybe_unbound)
        raised = {**entry, **{name: "try" for name in set(self.env) - known}}
        arms: list[tuple[dict[str, str], set[str]]] = []
        handlers = []
        for handler in node.handlers:
            self.maybe_unbound = dict(raised)
            handlers.append(self.handler(handler))
            if not terminates(handler.body):
                arms.append(self.names_here())
        self.maybe_unbound = after_body
        orelse = self.block(node.orelse)
        if not terminates(node.body) and not terminates(node.orelse):
            arms.append(self.names_here())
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
        """A call of `native_only(name)`, refused as the raise of it on a target with no row."""
        raise self.body_without_row(node, "native_only")

    def call_intercepted_by_capture(self, node: ast.Call) -> NoReturn:
        """A body that capture lowers at its call, refused on a target with no row as a missing row is."""
        raise self.body_without_row(node, "intercepted_by_capture")

    def body_without_row(self, node: ast.Call, declaration: str) -> CaptureError:
        """The refusal of a declared body: on a target with no row, or in a call that a kernel itself makes."""
        if not self.operations:
            return self.error(node, f"`{declaration}(...)` is the body of an operation: a kernel cannot call it")
        return self.native_only(node)

    def native_only(self, node: ast.AST) -> CaptureError:
        """The refusal of a declared body reached on a target with no row."""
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
        return self.lacking(called.name, reason, refusal.instead, node)

    def bare_raise(self, node: ast.Raise) -> Reraise:
        """A bare `raise`: the error pending in the finally block around it, else the innermost handler's.

        With no handler around that block it raises RuntimeError when nothing is pending, as Python does."""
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
        """`raise e`, for the error that the handler at `depth` binds; refused directly in a finally block."""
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
        """Whether this statement sits in a finally block with no handler between it and the block."""
        return bool(self.finalizing) and self.finalizing[-1] == len(self.handling)

    def new_error(self, node: ast.Raise, exc: ast.expr) -> Raise:
        """`raise C(args)`, linked to the handled error by `from e`, by `from None`, or by context."""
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
        """The nesting depth of the innermost handler of this function that binds name, 1 the outermost."""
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
        self,
        cls: type[BaseException],
        span: Span,
        payloads: Sequence[Payload],
        chain: Chain = Chain.CONTEXT,
        cause: int | None = None,
        generated: bool = False,
    ) -> Raise:
        """The raise of cls at span, its site registered once with a tag per argument."""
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
        subject = TargetVal(self.target) if dotted(node.subject) == "target" else self.binding(node.subject)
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
                "(known at capture: a target fact, a dtype, a bool, an int argument or field, or a literal), "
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
        """A `match` on a runtime integer or bool as an `if` chain, the subject evaluated once."""
        kind = subject.dtype
        if not (kind.is_int or kind == PY_INT):
            raise self.error(
                node.subject, f"match on a runtime value needs an integer or u1 subject, got {subject.type}"
            )
        held = self.expr(self.hold(subject, node.subject, "_subject"))
        self.out.extend(self.match_arms(held, node.cases, node))

    def match_arms(self, subject: Expr, cases: Sequence[ast.match_case], node: ast.Match) -> tuple[Stmt, ...]:
        """The arms from the first on, as nested `if`s, each guard evaluated only once its pattern matched."""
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
                    both = ast.BoolOp(ast.And(), [name_read(key), case.guard])
                    guarded = located(both, case.guard)
                    test = self.condition(guarded, case.guard)
            if test is None:
                if rest:
                    raise self.error(rest[0].pattern, "a `case` after an irrefutable pattern is unreachable")
                return self.block(case.body)
            with self.under(test):
                body = self.block(case.body)
            arms = [] if terminates(case.body) else [self.names_here()]
        self.maybe_unbound = {**entry, **{name: "branch" for name in set(self.env) - known}}
        orelse = self.match_arms(subject, rest, node)
        arms.append(self.names_here())
        self.join_arms(known, arms, "branch")
        return (If(test, body, orelse, span=self.module.span(node)),)

    def match_pattern(self, pattern: ast.pattern, subject: Binding, captures: dict[str, Binding]) -> bool:
        match pattern:
            case ast.MatchValue(value=ast.Constant(value=str())):
                raise self.error(
                    pattern, f"a string pattern is not supported in a capture-time match; supported: {MATCH_FORMS}"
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
            pattern, f"unsupported pattern `{ast.unparse(pattern)}` in a capture-time match; supported: {MATCH_FORMS}"
        )

    def runtime_pattern(self, pattern: ast.pattern, subject: Expr, captures: dict[str, Binding]) -> Expr | None:
        """The test of a pattern on a runtime subject, None where it always holds; `captures` gains names."""
        span = self.module.span(pattern)
        match pattern:
            case ast.MatchValue(value=value):
                expected = self.binding(value)
                if not isinstance(expected, Const) or not isinstance(expected.value, int | bool):
                    raise self.error(
                        pattern, f"a runtime `match` arm takes an integer or bool literal, got `{ast.unparse(value)}`"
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
                return reduce(lambda lhs, rhs: self.binary(Op.LOR, lhs, rhs, pattern), alternatives)
        raise self.error(
            pattern,
            f"unsupported pattern `{ast.unparse(pattern)}` in a runtime match; supported: integer and bool literals, "
            "`|`, `as` and `_`",
        )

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

    def prove_bounded(self, node: ast.While) -> None:
        """Refuse a `while` loop whose source proves no bound, with the reason and the forms admitted."""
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
        """A `while` loop, whose test runs again at the end of each pass where a call in it needs statements."""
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
        with self.collecting() as body:
            with self.under(flag), self.loop_body():
                for statement in source:
                    self.stmt(statement)
            self.out.append(Assign(flag, self.condition(test_source), span=span))
        self.closed.append(body)
        self.out.append(While(flag, tuple(body), span=span))

    def leaving(self, node: ast.For | ast.While, leave: str | None) -> loop_exits.Leaving | None:
        """The flags of a loop that a `break` or a `continue` leaves, or None; `leave` is a `for ... else`'s."""
        found = list(loop_exits.exits(node.body))
        if leave is not None:
            return loop_exits.Leaving(skip=self.fresh("_skip"), stop=leave, breaks=True)
        if not found:
            return None
        breaks = any(isinstance(exit_, ast.Break) for exit_ in found)
        stop = self.fresh("_leave")
        if breaks:
            self.synthetic([assign_to(stop, ast.Constant(False))], node)
        return loop_exits.Leaving(skip=self.fresh("_skip"), stop=stop, breaks=breaks)

    def refuse_exits(self, node: ast.For, loop: str, *, continues: bool) -> None:
        """Refuse a `break`, or a `continue` too, in the kind of loop that `loop` names."""
        for exit_ in loop_exits.exits(node.body):
            if continues or isinstance(exit_, ast.Break):
                word = "break" if isinstance(exit_, ast.Break) else "continue"
                raise self.error(exit_, f"`{word}` is not supported in {loop}")

    def stmt_Break(self, node: ast.Break) -> None:
        raise self.exit_outside(node, "break")

    def stmt_Continue(self, node: ast.Continue) -> None:
        raise self.exit_outside(node, "continue")

    def exit_outside(self, node: ast.stmt, word: str) -> CaptureError:
        """A `break` or `continue` that no loop rewrote, outside every loop or inside a `try` of the loop."""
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
        """Bind the loop's names to the values of a `yield` and run the loop's body here."""
        consumer = self.consumer
        if consumer is None or node.value is None:
            raise self.error(node, "`yield` needs a value, and a `for` loop or `sum(...)` that iterates the generator")
        parts = node.value.elts if isinstance(node.value, ast.Tuple) else None
        value = Seq(tuple(self.element(part) for part in parts), "tuple") if parts else self.binding(node.value)
        if value is None:
            raise self.error(node, "a generator must yield a value")
        saved = (self.env, self.module, self.consumer, self.types, self.frames, self.maybe_unbound, self.sequences)
        self.env, self.module, self.consumer, self.types = (
            consumer.env,
            consumer.module,
            consumer.outer,
            consumer.types,
        )
        self.frames, self.sequences = list(consumer.frames), consumer.sequences
        self.maybe_unbound = dict(consumer.unbound)
        try:
            self.unpack(consumer.target, value, consumer.target)
            for statement in consumer.body:
                self.stmt(statement)
        finally:
            self.env, self.module, self.consumer, self.types, self.frames, self.maybe_unbound, self.sequences = saved

    def generator_of(self, call: ast.expr) -> tuple[Module, ast.FunctionDef, StructVal | None] | None:
        """The generator function (or struct method) that `call` calls, if it is one."""
        if not isinstance(call, ast.Call):
            return None
        func = call.func
        if isinstance(func, ast.Name) and func.id not in self.env and (found := self.module.lookup(func.id)):
            module, fn = found
            if isinstance(fn, ast.FunctionDef) and _yields(fn):
                return module, fn, None
        if isinstance(func, ast.Attribute) and (path := dotted(func.value)) and path.split(".")[0] in self.env:
            owner = self.binding(func.value)
            if isinstance(owner, StructVal) and func.attr in owner.definition.methods:
                method = owner.definition.methods[func.attr]
                if _yields(method):
                    return owner.definition.module, method, owner
        return None

    def items_over_tensor(self, call: ast.Call, names: int) -> ast.Call:
        """`items(x)` over a parameter or field as `items` over its first axes, one for each of the `names`.

        So `for i in items(x)` goes over the rows of a matrix, and `for i, j in items(x)` over its elements."""
        if len(call.args) != 1 or call.keywords or not isinstance(whole := call.args[0], ast.Name | ast.Attribute):
            return call
        match self.binding(whole):
            case StructVal(definition=definition) if axes := storage_axes(definition.name):
                rank = len(axes)
            case TensorVal(ref=ref):
                rank = ref.type.rank
            case _:
                return call
        if rank < 1:
            raise self.error(call, f"items(x) takes a tensor of rank 1 or more, and `{ast.unparse(whole)}` has rank 0")
        counts: list[ast.expr] = [shape_of(whole, axis) for axis in range(min(rank, names))]
        return located(ast.Call(call.func, counts, []), call)

    def items(self, node: ast.For, call: ast.Call) -> None:
        """`for i in items(n)`: the passes of this thread, or those of a `range` inside another such loop."""
        targets = node.target.elts if isinstance(node.target, ast.Tuple) else [node.target]
        call = self.items_over_tensor(call, len(targets))
        names = [target.id for target in targets if isinstance(target, ast.Name)]
        if not call.args or call.keywords or len(names) != len(targets) or len(names) != len(call.args):
            raise self.error(
                node,
                "a loop over the items of a thread is `for i in items(n):`, or `for i, j in items(n, m):` with one "
                "name for each count",
            )
        if not self.owned:
            ItemsLoop(self, node, call, names).emit()
            self.maybe_unbound |= dict.fromkeys(names, "target")
            return
        inner: list[ast.stmt] = node.body
        for target, count in reversed([*zip(targets, call.args, strict=True)]):
            inner = [ast.For(target, call_to("range", count), inner, [])]
        self.synthetic(inner, node)

    def whole_rows(self, body: tuple[Stmt, ...], outside: Collection[str]) -> tuple[Stmt, ...]:
        """`body`, which one thread or one block runs, with its loops over rows as whole-row operations."""
        if AS_WRITTEN in self.values:
            return body
        known, loops = {*self.locals, *self.tiles}, RowLoops(self, body, outside)
        whole = loops.forwarded(loops.taken(body))
        used = known | {each.var.name for each in walk(whole) if isinstance(each, Assign | TileAssign)}
        self.locals = {name: var for name, var in self.locals.items() if name in used}
        self.tiles = {name: var for name, var in self.tiles.items() if name in used}
        return whole

    @staticmethod
    def is_placed(body: tuple[Stmt, ...]) -> bool:
        """Whether `body` reads which thread runs it, or meets the others."""
        found = (each for statement in walk(body) for root in children(statement) for each in nested(root))
        return any(isinstance(each, Intrinsic | Atomic) and not is_elementwise(each) for each in found)

    def shared_loops(self) -> dict[Expr, ItemLoop]:
        """The loops over items by the index of their passes, and how the threads share out each."""
        return {
            index: ItemLoop(
                counts=tuple(count for _, count in axes),
                indexes=tuple(var for var, _ in axes),
                shares=(*(self.meant(count) for _, count in axes), run, apart),
            )
            for (total, index, components), (_, run, apart) in zip(self.item_loops, self.item_grids, strict=True)
            for axes in (components or ((index, total),),)
        }

    @staticmethod
    def repeats_items(statement: Stmt) -> bool:
        """Whether a statement is a loop that runs loops over items inside it."""
        inside = isinstance(statement, For | While) and walk(statement.body)
        plain = isinstance(statement, For) or (isinstance(statement, While) and statement.items is None)
        return plain and any(isinstance(each, While) and each.items is not None for each in inside or ())

    def loop_else(self, node: ast.For | ast.While) -> None:
        """The `else` clause of a loop, which runs after it unless the `stop` flag of a `break` is set."""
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
            self.for_loop(located(ast.For(node.target, node.iter, node.body, []), node), leave)
        else:
            self.while_loop(located(ast.While(node.test, node.body, []), node), leave)
        if leaving is not None and breaks:
            self.synthetic(leaving.unless_stopped(node.orelse, node), node)
        else:
            for statement in node.orelse:
                self.stmt(statement)

    def indexes_by_target(self, node: ast.For) -> bool:
        """Whether a `for` over a constant `range` indexes a register sequence, and so is unrolled."""
        if not (isinstance(node.target, ast.Name) and self.sequence_candidate(node.iter, ranges=True)):
            return False
        target = node.target.id
        return any(
            isinstance(found, ast.Subscript)
            and self.sequence_candidate(found.value)
            and any(isinstance(name, ast.Name) and name.id == target for name in ast.walk(found.slice))
            for statement in node.body
            for found in ast.walk(statement)
        )

    def hoisted_calls(self, node: ast.For) -> bool:
        """Loop over what a device function returns by binding each such call to a fresh name first.

        Its result is known to be a register sequence only once it is compiled."""
        loop = node.iter
        wrapped = isinstance(loop, ast.Call) and dotted(loop.func) in ("enumerate", "zip", "reversed")
        iterables = loop.args if wrapped and isinstance(loop, ast.Call) else [loop]
        names = {
            index: self.fresh("_returned")
            for index, iterable in enumerate(iterables)
            if isinstance(iterable, ast.Call)
            and isinstance(iterable.func, ast.Name)
            and iterable.func.id not in self.env
            and (found := self.module.lookup(iterable.func.id)) is not None
            and isinstance(found[1], ast.FunctionDef)
            and self.generator_of(iterable) is None
        }
        if not names:
            return False
        bound = [assign_to(name, iterables[index]) for index, name in names.items()]
        loads = [name_read(names[k]) if k in names else it for k, it in enumerate(iterables)]
        source = ast.Call(loop.func, loads, loop.keywords) if wrapped and isinstance(loop, ast.Call) else loads[0]
        self.synthetic([*bound, ast.For(node.target, source, node.body, [])], node)
        return True

    def stmt_For(self, node: ast.For) -> None:
        if node.orelse:
            self.loop_else(node)
        else:
            self.for_loop(node, None)

    def row_loop(self, node: ast.For) -> ast.For | None:
        """`for value in x[i]` as the `range` loop over the axis the subscript leaves whole, else None.

        `enumerate(x[i])` counts that loop, and `zip(x[i], y[i])` ends it with the shorter row."""
        counter: ast.expr = name_set(self.fresh("_element"))
        targets, rows = [node.target], [node.iter]
        match node.iter, node.target:
            case ast.Call(func=ast.Name(id="enumerate"), args=[row]), ast.Tuple(elts=[ast.Name() as counted, value]):
                counter, targets, rows = counted, [value], [row]
            case ast.Call(func=ast.Name(id="zip"), args=given, keywords=[]), ast.Tuple(elts=elements):
                targets, rows = elements, given
        index = name_read(ast.unparse(counter))
        found = [each for row in rows if (each := self.row_element(row, index)) is not None]
        if not rows or not len(targets) == len(rows) == len(found):
            return None
        firsts = [ast.Assign([target], element) for target, (element, _) in zip(targets, found, strict=True)]
        counts = list({ast.unparse(extent): extent for _, extent in found}.values())
        count = counts[0] if len(counts) == 1 else call_to("min", *counts)
        return located(ast.For(counter, call_to("range", count), [*firsts, *node.body], []), node)

    def row_element(self, row: ast.expr, index: ast.Name) -> tuple[ast.expr, ast.expr] | None:
        """The element of a row `x[i]` or a vector `x` at `index`, and how many it has; None for others."""
        tensor, taken = (row.value, row.slice) if isinstance(row, ast.Subscript) else (row, ast.Slice())
        if not isinstance(tensor, ast.Name | ast.Subscript) or (tensor is row and not self.owned):
            return None
        if self.sequence_candidate(tensor) or root(tensor) not in self.env:
            return None
        if not isinstance(held := self.based(tensor), TensorVal):
            return None
        places = _whole_axes(taken, len(held.free))
        whole = [axis for axis, each in enumerate(places) if isinstance(each, ast.Slice)]
        if len(whole) != 1 or ast.unparse(places[whole[0]]) != ":":
            return None
        places[whole[0]] = index
        return ast.Subscript(tensor, ast.Tuple(places, ast.Load()), ast.Load()), shape_of(tensor, whole[0])

    def for_loop(self, node: ast.For, leave: str | None) -> None:
        """Capture a `for` loop of a form a kernel admits.

        leave: the `stop` flag of a `for ... else` whose `break` ends the loop. Each form that cannot end early
        refuses its `break` at the statement."""
        loop = node.iter
        if isinstance(loop, ast.Call) and self.own_loop(node, loop):
            return
        if not self.sequence_candidate(loop) and self.hoisted_calls(node):
            return
        if self.sequence_candidate(loop) or self.indexes_by_target(node):
            self.unrolled_loop(node, leave)
        elif (row := self.row_loop(node)) is not None:
            self.for_loop(row, leave)
        elif isinstance(loop, ast.Call) and (generator := self.generator_of(loop)) is not None:
            self.generator_loop(node, loop, generator, leave)
        elif not (isinstance(loop, ast.Call) and self.python_loop(node, loop, leave)):
            raise self.error(
                node,
                "a `for` loop in a kernel iterates `range`, `reversed`, `zip`, `enumerate`, `items`, `pipelined`, "
                "`chunks`, a register sequence, or a generator from `krn.itertools`, not "
                f"`{ast.unparse(loop)}`",
            )

    def own_loop(self, node: ast.For, loop: ast.Call) -> bool:
        """Capture a loop over `items`, `pipelined` or `chunks`, and say whether it was one."""
        match getattr(self.module.sketch(loop.func), "__name__", None):
            case "items":
                self.items(node, loop)
            case "pipelined":
                reason = "a `pipelined` loop (each tile is one pass of the target's pipeline)"
                self.refuse_exits(node, reason, continues=True)
                self.pipelined(node, loop)
            case "chunks":
                self.refuse_exits(node, "a `chunks` loop (each tile is one pass of the loop)", continues=True)
                self.chunks(node, loop)
            case _:
                return False
        return True

    def unrolled_loop(self, node: ast.For, leave: str | None) -> None:
        """A loop over the items of a register sequence, whose body is captured once for each."""
        reason = "a loop over a register sequence (its body is copied for each item)"
        self.refuse_exits(node, f"{reason}; loop with `range` and index the sequence", continues=False)
        source = self.pass_source(node, leave)
        stored = [each for part in source for each in ast.walk(part) if isinstance(each, ast.Name)]
        rebound = {each.id for each in stored if isinstance(each.ctx, ast.Store)}
        names = [each.id for each in ast.walk(node.target) if isinstance(each, ast.Name)]
        found = {name: self.env.get(name) for name in names}
        held = {name: var for name, var in found.items() if isinstance(var, Var) and var.name in self.locals}
        for item in self.settled_sequence(self.compile_sequence(node.iter), self.module.span(node), rebound).items:
            self.unpack(node.target, item, node.target, unrolled=True)
            for statement in source:
                self.stmt(statement)
        for name, var in held.items():
            last = self.env[name]
            self.env[name] = var
            if self.is_rebound(node.target):
                self.assign_name(name, last, node, self.module.span(node))

    def pass_source(self, node: ast.For, leave: str | None) -> Sequence[ast.stmt]:
        """The statements of a pass, whose `break` and `continue` set flags."""
        leaving = self.leaving(node, leave)
        return node.body if leaving is None else leaving.body(node.body, node)

    def generator_loop(
        self,
        node: ast.For,
        loop: ast.Call,
        generator: tuple[Module, ast.FunctionDef, StructVal | None],
        leave: str | None,
    ) -> None:
        """A loop over what a generator yields, whose body is captured at each `yield`."""
        reason = "a loop over a generator (its body is expanded at each `yield`)"
        self.refuse_exits(node, f"{reason}; loop with `range` and index the data", continues=False)
        source, (module, fn, owner) = list(self.pass_source(node, leave)), generator
        known, entry = set(self.env), dict(self.maybe_unbound)
        frames, unbound = tuple(self.frames), dict(self.maybe_unbound)
        scope = self.env, self.module, self.types
        consumer = Consumer(*scope, node.target, source, self.consumer, frames, unbound, self.sequences)
        self.inline(module, fn, loop, owner, consumer)
        self.join_arms(known, [(entry, known)], "loop")

    def python_loop(self, node: ast.For, loop: ast.Call, leave: str | None) -> bool:
        """Capture a loop over `enumerate`, `reversed`, `zip` or `range`, and say whether it was one."""
        match dotted(loop.func), node.target:
            case "enumerate", _:
                self.enumerate_loop(node, loop, leave)
            case "reversed", _:
                sequence = self.arguments(loop, ("sequence",))["sequence"]
                self.stride_loop(node, [self.reverse_stride(self.iteration_stride(sequence), node)], leave=leave)
            case "zip", _:
                self.zip_loop(node, loop, leave)
            case "range", ast.Name(id=name):
                self.range_loop(node, loop, name, leave)
            case _:
                return False
        return True

    def enumerate_loop(self, node: ast.For, loop: ast.Call, leave: str | None) -> None:
        """`for i, x in enumerate(iterable, start)` as the loop over the iterable, with a counter beside it."""
        args = self.arguments(loop, ("iterable",), ("start",))
        if not isinstance(node.target, ast.Tuple) or len(node.target.elts) != 2:
            raise self.error(node.target, "a runtime enumerate loop needs a two-tuple target `(index, value)`")
        index, inner = node.target.elts
        counter = self.fresh("_enumerate")
        self.assigned[counter] = 2
        iterable = self.held_iterable(args["iterable"])
        start = self.expr(args["start"]) if "start" in args else Const(PY_INT, 0, span=self.module.span(node))
        self.assign_name(counter, self.coerce(start, I64, node), node, self.module.span(node))
        body = [
            ast.Assign([index], name_read(counter)),
            ast.AugAssign(name_set(counter), ast.Add(), ast.Constant(1)),
            *node.body,
        ]
        self.for_loop(located(ast.For(inner, iterable, body, []), node), leave)

    def zip_loop(self, node: ast.For, loop: ast.Call, leave: str | None) -> None:
        """A loop over ranges in step, which ends with the shortest."""
        self.zip_keywords(loop)
        if any(self.generator_of(a) is not None for a in loop.args):
            raise self.error(
                loop,
                "`zip` cannot step a generator method in lockstep (its body is inlined where it yields): use "
                "`enumerate(generator)`, or zip ranges and register sequences",
            )
        if any(self.sequence_candidate(a) for a in loop.args):
            raise self.error(
                loop,
                "`zip` mixing a runtime range with a register sequence cannot index the sequence: use `enumerate` "
                "over the sequence",
            )
        self.stride_loop(node, [self.iteration_stride(a) for a in loop.args], zipped=True, leave=leave)

    def range_loop(self, node: ast.For, loop: ast.Call, target: str, leave: str | None) -> None:
        """A loop over a `range` of runtime numbers, one loop of the device."""
        if self.is_kept(target, node):
            first, target = ast.Assign([node.target], name_read(counter := self.fresh("_count"))), counter
            node = located(ast.For(name_set(counter), loop, [first, *node.body], []), node)
        start, stop, step = self.range_bounds(loop)
        if step < 0:
            self.stride_loop(node, [self.range_stride(loop, (start, stop, step))], leave=leave)
            return
        span, dtype = self.module.span(node), start.dtype
        stop = self.supplied(stop, span)
        counts = self.is_count(start) and self.is_count(stop)
        if not isinstance(stop, Const):
            stop = self.expr(self.hold(stop, node, "_stop"))
        leaving = self.leaving(node, leave)
        if leaving is not None and leaving.breaks:
            self.leaving_range(node, target, start, stop, step, leaving)
            return
        var = self.declare(target, dtype, node, hoist=False)
        (self.launch_counts.add if counts else self.launch_counts.discard)(var.name)
        self.passing[var.name] = start, stop, step
        source = node.body if leaving is None else leaving.body(node.body, node)
        with self.under(start, stop), self.loop_body(target=target, runs=runs_a_pass(start, stop, step)):
            body = self.block(source)
        self.out.append(
            For(var, self.coerce(start, dtype, node), self.coerce(stop, dtype, node), step, body, span=span)
        )

    def is_kept(self, name: str, loop: ast.For) -> bool:
        """Whether a name that `loop` counts with is changed there, or held a number and is read from then on."""
        if self.function is None or not self.is_rebound(loop.target):
            return False
        inside = [
            each for part in loop.body for each in ast.walk(part) if isinstance(each, ast.Name) and each.id == name
        ]
        if any(isinstance(each.ctx, ast.Store) for each in inside):
            return True
        if name in self.maybe_unbound or self.env.get(name) not in self.locals.values():
            return False
        nodes = walked(self.function)
        ends = loop.end_lineno or 0
        around = [each for each in nodes if isinstance(each, ast.For | ast.While) and (each.end_lineno or 0) >= ends]
        first = min(each.lineno for each in (loop, *around))
        reads = [each for each in nodes if isinstance(each, ast.Name) and each.id == name and each.lineno >= first]
        return any(isinstance(each.ctx, ast.Load) and each not in inside for each in reads)

    def is_rebound(self, target: ast.expr) -> bool:
        """Whether a loop statement binds `target`, not a generator, whose names are its own."""
        nodes = walked(self.function) if self.function else ()
        return any(isinstance(each, ast.For) and target in ast.walk(each.target) for each in nodes)

    def supplied(self, stop: Expr, span: Span) -> Expr:
        """The end of a loop in a row of an `items` loop, by value where the launch has supplied that length.

        A length it has not is noted, for a row of tiles asks the launch for it."""
        extent = self.meant(stop)
        if (
            not self.item_loops
            or self.item_loops[-1][2]
            or not isinstance(extent, Dim)
            or extent.tensor.space is not Space.GLOBAL
        ):
            return stop
        key = f"{'.'.join(extent.tensor.path)}.shape.{extent.axis}"
        if type(found := self.values.get(key)) is int:
            return Const(PY_INT, found, span=span, argument=key)
        self.row_lengths.append(key)
        return stop

    def whole_count(self, count: Expr, node: ast.AST | Span) -> int | None:
        """A count made of constants and of lengths that the launch supplies, None for any other."""
        match self.meant(count):
            case Const(value=int(found)):
                return found
            case Dim(tensor=ref, axis=axis) if self.is_given(ref):
                return self.whole_extent(ref, axis, node)
            case Binary(op=op, lhs=lhs, rhs=rhs) if op in BINARY:
                left, right = self.whole_count(lhs, node), self.whole_count(rhs, node)
                return None if left is None or right is None else int(BINARY[op](left, right))
            case Select(cond=cond, then=then, orelse=orelse):
                holds = self.whole_count(cond, node)
                return None if holds is None else self.whole_count(then if holds else orelse, node)
        return None

    def leaving_range(
        self, node: ast.For, target: str, lo: Expr, hi: Expr, step: int, leaving: loop_exits.Leaving
    ) -> None:
        """A `range` loop that a `break` can end: a `while` over a counter, kept as the `break` left it."""
        span, dtype = self.module.span(node), lo.dtype
        counter, end = self.fresh("_index"), self.fresh("_end")
        if not (isinstance(bound := self.env.get(target), Var) and bound.name in self.locals):
            self.declare(target, dtype, node)
        self.out.append(Assign(self.declare(counter, dtype, node), self.coerce(lo, dtype, node), span=span))
        self.env[end] = hi
        test = ast.Compare(name_read(counter), [ast.Lt()], [name_read(end)])
        step_counter = ast.AugAssign(name_set(counter), ast.Add(), ast.Constant(step))
        body = [
            assign_to(target, name_read(counter)),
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
        if isinstance(lo.type, TileType) or isinstance(hi.type, TileType):
            raise self.error(node, "a loop counts to one number, not to a tile: reduce the tile, or loop per element")
        dtype = self.arith.common(lo.dtype, hi.dtype)
        if dtype is None or not (dtype.is_int or dtype == PY_INT):
            raise self.error(node, f"loop bounds have types {lo.type} and {hi.type}; convert one side")
        return self.coerce(lo, dtype, node), self.coerce(hi, dtype, node), step.value

    def hold(self, value: Expr, node: ast.AST, name: str) -> ast.Name:
        key = self.fresh(name)
        if isinstance(value, Const):
            self.env[key] = value
        else:
            self.assigned[key] = 1
            self.assign_name(key, value, node, self.module.span(node))
        return located(name_read(key), node)

    def held_iterable(self, node: ast.expr) -> ast.expr:
        """The iterable with the values its calls, displays and arguments take evaluated now, as Python does."""
        match node:
            case ast.Call(func=func, args=args, keywords=keywords) if dotted(func) in ("reversed", "zip"):
                return located(ast.Call(func, [self.held_iterable(a) for a in args], keywords), node)
            case ast.Call(func=func, args=args, keywords=keywords) if dotted(func) == "range" or (
                self.generator_of(node) is not None
            ):
                return located(ast.Call(func, [self.held_value(a) for a in args], keywords), node)
            case ast.List(elts=elts):
                return located(ast.List([self.held_value(e) for e in elts], ast.Load()), node)
            case ast.Tuple(elts=elts):
                return located(ast.Tuple([self.held_value(e) for e in elts], ast.Load()), node)
        if self.sequence_candidate(node):
            return self.held_value(node)
        return node

    def held_value(self, node: ast.expr) -> ast.expr:
        """A name that holds the value of an argument, evaluated now; a name or a constant already is one."""
        match node:
            case ast.Name() | ast.Constant():
                return node
            case ast.Starred(value=value):
                return located(ast.Starred(self.held_value(value), ast.Load()), node)
        value = self.binding(node)
        if isinstance(value, Expr):
            return self.hold(value, node, "_argument")
        if value is None:
            raise self.error(node, f"expected a value, got nothing: `{ast.unparse(node)}`")
        key = self.fresh("_argument")
        self.env[key] = value
        return located(name_read(key), node)

    def range_stride(self, node: ast.Call, bounds: tuple[Expr, Expr, int] | None = None) -> Stride:
        start, stop, step = bounds if bounds is not None else self.range_bounds(node)
        span, dtype = self.module.span(node), start.dtype
        if isinstance(start, Const) and isinstance(stop, Const):
            return Stride(start, step, Const(dtype, len(range(int(start.value), int(stop.value), step)), span=span))
        start = self.expr(self.hold(start, node, "_lo"))
        stop = self.expr(self.hold(stop, node, "_hi"))
        lower, upper = (start, stop) if step > 0 else (stop, start)
        condition = self.binary(Op.LT, lower, upper, node)
        count = self.binary(Op.SUB, upper, lower, node)
        if abs(step) != 1:
            count = self.binary(Op.ADD, count, Const(PY_INT, abs(step) - 1, span=span), node)
            count = self.binary(Op.DIV, count, Const(PY_INT, abs(step), span=span), node)
        count = Select(dtype, condition, count, Const(dtype, 0, span=span), span=span)
        return Stride(start, step, self.expr(self.hold(count, node, "_range_count")))

    def iteration_stride(self, node: ast.expr) -> Stride:
        if isinstance(node, ast.Call) and dotted(node.func) == "range":
            return self.range_stride(node)
        if isinstance(node, ast.Call) and dotted(node.func) == "reversed":
            args = self.arguments(node, ("sequence",))
            return self.reverse_stride(self.iteration_stride(args["sequence"]), node)
        if self.generator_of(node) is not None:
            raise self.error(
                node, "`reversed` needs a range or a register sequence: a generator method yields in its own order"
            )
        raise self.error(node, "this runtime iterator needs a range or a register sequence")

    def reverse_stride(self, stride: Stride, node: ast.AST) -> Stride:
        count = self.expr(self.hold(stride.count, node, "_reverse_count"))
        return Stride(self.stride_offset(stride.first, count, stride.step, node, previous=True), -stride.step, count)

    def stride_offset(self, first: Expr, index: Expr, step: int, node: ast.AST, *, previous: bool = False) -> Expr:
        if previous:
            span, dtype = self.module.span(node), index.dtype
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
                raise self.error(node, f"loop bounds have types {dtype} and {stride.first.dtype}; convert one side")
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
            offset: ast.expr = name_read(counter)
            if abs(stride.step) != 1:
                offset = ast.BinOp(offset, ast.Mult(), ast.Constant(abs(stride.step)))
            value = ast.BinOp(start, ast.Add() if stride.step > 0 else ast.Sub(), offset)
            body.append(ast.Assign([target], value))
        loop = ast.For(name_set(counter), call_to("range", ast.Constant(0), stop), [*body, *node.body], [])
        self.for_loop(located(loop, node), leave)

    def chunks(self, node: ast.For, call: ast.Call) -> None:
        """`for cs in chunks(extent, tile)`: the tiles of an axis as slices, `pipelined` without its ring."""
        if len(call.args) > 2 or any(keyword.arg not in ("extent", "tile") for keyword in call.keywords):
            raise self.error(call, "chunks takes extent and tile; pipelined takes stages and schedule")
        self.pipelined(node, call, chunked=True)

    def pipelined(self, node: ast.For, call: ast.Call, *, chunked: bool = False) -> None:
        """`for ks in pipelined(extent, tile)`: a loop over the tiles of an axis, `ks` the slice of each."""
        args = self.arguments(call, ("extent",), ("tile", "stages", "schedule"))
        if not isinstance(node.target, ast.Name) or node.orelse:
            raise self.error(node, "a `pipelined` loop binds one name and has no else branch")
        if isinstance(args["extent"], ast.Call) and dotted(args["extent"].func) == "range":
            raise self.error(args["extent"], "`pipelined(extent, tile)` takes the extent of the axis, not a `range`")
        if "tile" not in args:
            raise self.error(call, "`pipelined(extent, tile)` is missing the tile size")
        extent, span = self.expr(args["extent"]), self.module.span(node)
        size = int(self.const_value(args["tile"], "a tile size"))
        dtype = self.arith.common(PY_INT, extent.dtype)
        if dtype is None or not (dtype.is_int or dtype == PY_INT) or size <= 0:
            raise self.error(
                call, f"`pipelined` needs an integer extent and a positive tile, got {extent.type} and {size}"
            )
        depth = self.check_pipeline(args.get("stages"), args.get("schedule"))
        start = Var(dtype, self.fresh(f"{node.target.id}_start"), span=span)
        self.env[node.target.id] = SliceExpr(SliceType(size), start, span=span)
        self.maybe_unbound.pop(node.target.id, None)
        with self.under(extent), self.loop_body():
            body = self.block(node.body)
        del self.env[node.target.id]
        low, high = self.coerce(Const(PY_INT, 0, span=span), dtype, node), self.coerce(extent, dtype, node)
        loop = For(start, low, high, size, body, pipelined=not chunked, span=span)
        self.out.extend((loop,) if chunked else ReadAhead(self, loop, depth).loops())

    def schedule_name(self, node: ast.expr) -> str | None:
        """The schedule of a `schedule=` argument: a call such as `Uniform()`, or a config field."""
        if isinstance(node, ast.Call):
            return getattr(self.module.sketch(node.func), "__name__", None)
        match self.binding(node):
            case Auto():
                return "AUTO"
            case ScheduleVal(schedule=schedule):
                return type(schedule).__name__
        return None

    def check_pipeline(self, stages: ast.expr | None, schedule: ast.expr | None) -> int | None:
        """The checked stage count of a loop, None where it is left out, None or a config field of None."""
        if schedule is not None:
            self._check_schedule(schedule)
        if stages is None or _names_none(stages):
            return None
        match depth := self.binding(stages):
            case Auto():
                return None
            case Const(value=int() as count) if not isinstance(count, bool) and count > 0:
                return count
        refusal = self.error(
            stages, f"stages is a positive count, or left out for the compiler to pick, got `{ast.unparse(stages)}`"
        )
        entries = self.entry_params(depth) if isinstance(depth, Expr) else ()
        raise NeedsConstant(refusal, entries) if entries else refusal

    def _check_schedule(self, schedule: ast.expr) -> None:
        """A schedule the target cannot run is refused by name."""
        name = self.schedule_name(schedule)
        if name not in ("AUTO", "Uniform", "WarpSpecialized"):
            raise self.error(
                schedule, f"schedule must be AUTO or a schedule such as Uniform(), got `{ast.unparse(schedule)}`"
            )
        if name == "WarpSpecialized":
            why = (
                f"krn has no implemented {name} schedule lowering for this target"
                if self.target.has(Feature.BULK_COPY)
                else f"{name} needs BULK_COPY, which target {self.target.name} lacks"
            )
            instead = "use schedule=AUTO or Uniform()"
            raise self.lacking(name, why, instead, schedule)
