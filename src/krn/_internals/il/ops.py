"""The operations of the IL: one frozen slotted node a kind, over `Value` operands.

Every operation has `results` (the values it defines), `span` (the source line it came from, outside equality) and
`attrs` (open notes such as `("row", "reduce add i32 NV>=sm_80")` or `("why", ...)`, printed after the operation).
The other fields are the operation's own and fall in three kinds, which `schema` lists in declaration order for the
printer, the parser and the generic walkers: operands (a `Value`, a tuple of them, or `Value | None`), regions (a
`Region`), and attributes (anything else: enums, ints, names, types).

`stages` says in which stages an operation may stand. Vendor nodes subclass `VendorOp` (legal only) and are found by
`all_ops()` once their module is imported.
"""

from collections.abc import Callable
from dataclasses import field, fields, replace
from enum import StrEnum, auto
from functools import cache
from types import GenericAlias, UnionType
from typing import TYPE_CHECKING, ClassVar, get_args, get_origin

from ...compiler.dtypes import Dtype
from ...compiler.ir import Fn
from ...compiler.ir import Op as Arith
from ...frontend.atomic import AtomicOp, MemoryScope
from ..dataclass import node
from .regions import Kernel, Region, remap_region, walk
from .types import Level, Stage, Type
from .values import ConstValue, Provenance, ProvenanceKind, Value

if TYPE_CHECKING:
    from ...errors import Span

type Attr = tuple[str, int | str | bool]

# what an operation's own field holds: the argument types of an operation's constructor, for the builder
type OpArg = (
    Value
    | Type
    | ConstValue
    | Provenance
    | StrEnum
    | tuple[Value | None, ...]
    | tuple[int, ...]
    | tuple[bool, ...]
    | None
)

ALL_STAGES = frozenset(Stage)
UP_TO_PLANNED = frozenset({Stage.PORTABLE, Stage.PLANNED})
PORTABLE_ONLY = frozenset({Stage.PORTABLE})
LEGAL_ONLY = frozenset({Stage.LEGAL})

ARITH_NAMES: dict[Arith, str] = {
    Arith.ADD: "add",
    Arith.SUB: "sub",
    Arith.MUL: "mul",
    Arith.DIV: "div",
    Arith.MOD: "mod",
    Arith.AND: "and",
    Arith.OR: "or",
    Arith.XOR: "xor",
    Arith.SHL: "shl",
    Arith.SHR: "shr",
    Arith.LT: "lt",
    Arith.LE: "le",
    Arith.GT: "gt",
    Arith.GE: "ge",
    Arith.EQ: "eq",
    Arith.NE: "ne",
    Arith.LAND: "land",
    Arith.LOR: "lor",
    Arith.NEG: "neg",
    Arith.NOT: "not",
    Arith.INVERT: "invert",
    Arith.WADD: "wrapping_add",
    Arith.WSUB: "wrapping_sub",
    Arith.WMUL: "wrapping_mul",
    Arith.MUL_OVERFLOWS: "mul_overflows",
}
ARITH_BY_NAME = {name: member for member, name in ARITH_NAMES.items()}
COMPARISONS = frozenset({Arith.LT, Arith.LE, Arith.GT, Arith.GE, Arith.EQ, Arith.NE})
LOGICAL = frozenset({Arith.LAND, Arith.LOR, Arith.NOT})
UNARY = frozenset({Arith.NEG, Arith.NOT, Arith.INVERT})
PREDICATES = COMPARISONS | LOGICAL | {Arith.MUL_OVERFLOWS}  # the operations whose result is a boolean


class CastKind(StrEnum):
    CONVERT = auto()  # the value, rounded or saturated as the target dtype's conversion does
    WRAP = auto()  # an integer's low bits (a truncating or modular cast)
    BITCAST = auto()  # the same bits under another type of the same width


class IndexKind(StrEnum):
    BLOCK_ID = "block.id"
    BLOCK_DIM = "block.dim"
    THREAD_ID = "thread.id"
    GRID_DIM = "grid.dim"
    LANE_ID = "lane.id"  # the lane in its group: no axis
    GROUP_ID = "group.id"  # the group in its block: no axis
    THREAD_RANK = "thread.rank"  # the linear thread of its block: no axis
    BLOCK_RANK = "block.rank"  # the linear block of the grid: no axis

    @property
    def has_axis(self) -> bool:
        return self in (IndexKind.BLOCK_ID, IndexKind.BLOCK_DIM, IndexKind.THREAD_ID, IndexKind.GRID_DIM)


class Axis(StrEnum):
    X = auto()
    Y = auto()
    Z = auto()


class BarrierScope(StrEnum):
    GROUP = auto()
    BLOCK = auto()
    DEVICE = auto()


class CollectiveScope(StrEnum):
    GROUP = auto()  # the lanes of one simdgroup or warp
    BLOCK = auto()  # the threads of a block: the collectives pass expands it into group operations and barriers


class CombineOp(StrEnum):
    ADD = auto()
    MUL = auto()
    MAX = auto()
    MIN = auto()
    AND = auto()
    OR = auto()
    XOR = auto()
    COUNT = auto()  # `TileReduce` only: the number of valid elements along the axis, an i32; the values are not read


class VoteKind(StrEnum):
    ALL = auto()
    ANY = auto()
    EQ = auto()
    COUNT = auto()


class OnlineKind(StrEnum):
    SOFTMAX = auto()  # (peak, total): the maximum and the sum of exp(x - peak)
    MOMENTS = auto()  # (mean, m2): the mean and the sum of (x - mean)**2


class FoldKind(StrEnum):
    """What one statistic of a fold is. A collective `Reduce` merges states (`inputs` values in, as many out); a
    `TileFold` yields `outputs` results from one operand tile.

    ADD, MUL, MAX, MIN, AND, OR and XOR are one value. COUNT counts the valid elements of a tile (an i32; a collective
    merges counts, so it is ADD over integers). SOFTMAX is the pair (peak, total): the maximum and the sum of
    exp(x - peak), which doubles as log-sum-exp, peak + log(total). MOMENTS is (mean, m2) from a tile and the state
    (count, mean, m2) in a collective, joined by Chan's update. ARGMAX and ARGMIN are (value, index), the index an
    integer into the row-major flattening of the reduced axes; the join keeps the index of the winning value, the
    smaller index on a tie, and a NaN wins as in torch."""

    ADD = auto()
    MUL = auto()
    MAX = auto()
    MIN = auto()
    AND = auto()
    OR = auto()
    XOR = auto()
    COUNT = auto()
    SOFTMAX = auto()
    MOMENTS = auto()
    ARGMAX = auto()
    ARGMIN = auto()

    @property
    def inputs(self) -> int:
        """The state values a collective merges for this kind."""
        return {FoldKind.SOFTMAX: 2, FoldKind.MOMENTS: 3, FoldKind.ARGMAX: 2, FoldKind.ARGMIN: 2}.get(self, 1)

    @property
    def outputs(self) -> int:
        """The results a `TileFold` yields for this kind."""
        return 2 if self in (FoldKind.SOFTMAX, FoldKind.MOMENTS, FoldKind.ARGMAX, FoldKind.ARGMIN) else 1

    @property
    def combine(self) -> CombineOp | None:
        """The plain combine of a one-value kind (COUNT merges as ADD); None for the pair kinds."""
        if self.inputs != 1:
            return None
        return CombineOp.ADD if self is FoldKind.COUNT else CombineOp(self.value)


class ShuffleMode(StrEnum):
    IDX = auto()
    UP = auto()
    DOWN = auto()
    XOR = auto()


class MatchKind(StrEnum):
    ANY = auto()
    ALL = auto()


class FieldKind(StrEnum):
    OPERAND = auto()  # a `Value`, or `Value | None`
    OPERANDS = auto()  # a tuple of `Value` (an entry may be None when the annotation says `Value | None`)
    REGION = auto()
    ATTR = auto()


@node
class FieldSpec:
    name: str
    kind: FieldKind


_OPTIONAL_VALUE = Value | None


def _kind_of(annotation: type | GenericAlias | UnionType | str) -> FieldKind:
    if annotation is Value or annotation == _OPTIONAL_VALUE:
        return FieldKind.OPERAND
    if annotation is Region:
        return FieldKind.REGION
    if get_origin(annotation) is tuple:
        first = get_args(annotation)[:1]
        if first and (first[0] is Value or first[0] == _OPTIONAL_VALUE):
            return FieldKind.OPERANDS
    return FieldKind.ATTR


_BASE_FIELDS = frozenset({"results", "span", "attrs"})


@node
class Op:
    """The base of every operation. Subclasses are `@node` classes whose own fields follow."""

    results: tuple[Value, ...] = field(default=(), kw_only=True)
    span: Span | None = field(default=None, kw_only=True, compare=False, repr=False)
    attrs: tuple[Attr, ...] = field(default=(), kw_only=True)

    mnemonic: ClassVar[str] = ""
    stages: ClassVar[frozenset[Stage]] = ALL_STAGES
    terminator: ClassVar[bool] = False

    @property
    def head(self) -> str:
        """The name the text prints: the mnemonic, or the operation's own name for `Binary` and `Unary`."""
        return self.mnemonic

    @property
    def ends_region(self) -> bool:
        """Whether this operation, where it stands, ends its region (a terminator; a deferred `Raise` is not)."""
        return self.terminator

    @classmethod
    def schema(cls) -> tuple[FieldSpec, ...]:
        """The operation's own fields in declaration order, each as operand, operands, region or attribute."""
        return _schema(cls)

    def operands(self) -> tuple[Value, ...]:
        found: list[Value] = []
        for spec in _schema(type(self)):
            match spec.kind:
                case FieldKind.OPERAND:
                    if (operand := getattr(self, spec.name)) is not None:
                        found.append(operand)
                case FieldKind.OPERANDS:
                    found.extend(o for o in getattr(self, spec.name) if o is not None)
                case FieldKind.REGION | FieldKind.ATTR:
                    pass
        return tuple(found)

    def regions(self) -> tuple[Region, ...]:
        return tuple(getattr(self, spec.name) for spec in _schema(type(self)) if spec.kind is FieldKind.REGION)

    def map_operands(self, mapper: Callable[[Value], Value]) -> Op:
        """The operation reading `mapper(v)` for every operand `v`; regions and results are untouched."""
        changes: dict[str, Value | tuple[Value | None, ...] | None] = {}
        for spec in _schema(type(self)):
            match spec.kind:
                case FieldKind.OPERAND:
                    if (operand := getattr(self, spec.name)) is not None:
                        changes[spec.name] = mapper(operand)
                case FieldKind.OPERANDS:
                    changes[spec.name] = tuple(None if o is None else mapper(o) for o in getattr(self, spec.name))
                case FieldKind.REGION | FieldKind.ATTR:
                    pass
        return replace(self, **changes)

    def map_regions(self, mapper: Callable[[Region], Region]) -> Op:
        """The operation with `mapper` applied to each of its regions."""
        changes = {
            spec.name: mapper(getattr(self, spec.name)) for spec in _schema(type(self)) if spec.kind is FieldKind.REGION
        }
        return replace(self, **changes) if changes else self

    def remap(self, mapper: Callable[[Value], Value]) -> Op:
        """The operation with `mapper` applied to every value it reads or defines, operands first, then the regions,
        then the results: the order of definition."""
        mapped = self.map_operands(mapper).map_regions(lambda region: remap_region(region, mapper))
        return replace(mapped, results=tuple(map(mapper, self.results)))


@cache
def _schema(cls: type[Op]) -> tuple[FieldSpec, ...]:
    return tuple(FieldSpec(f.name, _kind_of(f.type)) for f in fields(cls) if f.init and f.name not in _BASE_FIELDS)


def all_ops() -> list[type[Op]]:
    """Every concrete operation class defined so far, vendor nodes included once their module is imported.

    `@node` slots a class by building a second one, so the first (which has no `__slots__`) is skipped; `VendorOp` is
    the abstract base of the vendor nodes and not listed."""
    found: list[type[Op]] = []
    pending = list(Op.__subclasses__())
    while pending:
        cls = pending.pop(0)
        if "__slots__" in cls.__dict__ and cls is not VendorOp:
            found.append(cls)
        pending.extend(cls.__subclasses__())
    return found


# scalar arithmetic


@node
class Const(Op):
    """A constant, with the reason it is one (W3). The value's type is the result's type; a `FactType` result holds an
    enum member by its name."""

    mnemonic: ClassVar[str] = "const"

    value: ConstValue = field(compare=False)
    provenance: Provenance
    # What equality and hashing read in place of `value`, so a kernel equals itself and a printer cannot lose a
    # distinction: NaN equals NaN, -0.0 differs from 0.0, True from 1 (Python's == says the opposite on each).
    key: str = field(init=False, repr=False)

    def __post_init__(self) -> None:
        number = float.hex(self.value) if isinstance(self.value, float) else repr(self.value)
        object.__setattr__(self, "key", f"{type(self.value).__name__}:{number}")


@node
class Unary(Op):
    """`neg`, `not` and `invert`. Over scalars, vectors or tiles."""

    op: Arith
    x: Value

    @property
    def head(self) -> str:
        return ARITH_NAMES[self.op]


@node
class Binary(Op):
    """Arithmetic, comparison and logic (today's `Op`). Operands share one type, or one is a scalar of the other's
    element dtype (it broadcasts). A comparison, a logical operation and `mul_overflows` yield booleans."""

    op: Arith
    lhs: Value
    rhs: Value

    @property
    def head(self) -> str:
        return ARITH_NAMES[self.op]


@node
class Math(Op):
    """An elementwise float function of today's `Fn` (exp, log, sqrt, fma, ...). The legal stage picks the fast or
    precise spelling from the numerics contract."""

    mnemonic: ClassVar[str] = "math"

    fn: Fn
    args: tuple[Value, ...]


@node
class Select(Op):
    mnemonic: ClassVar[str] = "select"

    cond: Value
    then: Value
    other: Value


@node
class Cast(Op):
    """The result's type is `results[0].type`."""

    mnemonic: ClassVar[str] = "cast"

    x: Value
    kind: CastKind = CastKind.CONVERT


@node
class Pack(Op):
    """A vector of the scalars `values`, in order. The result is `VecType(len(values), dtype)`."""

    mnemonic: ClassVar[str] = "pack"

    values: tuple[Value, ...]


@node
class Extract(Op):
    """Element `lane` (a constant position) of a vector."""

    mnemonic: ClassVar[str] = "extract"

    x: Value
    lane: int


@node
class Insert(Op):
    """The vector `x` with element `lane` (a constant position) replaced by the scalar `value`."""

    mnemonic: ClassVar[str] = "insert"

    x: Value
    value: Value
    lane: int


@node
class Index(Op):
    """A coordinate of the launch. `axis` is read only by the kinds that have one."""

    mnemonic: ClassVar[str] = "index"

    kind: IndexKind
    axis: Axis = Axis.X

    @property
    def head(self) -> str:
        return f"{self.kind}.{self.axis}" if self.kind.has_axis else str(self.kind)


# memory


@node
class Load(Op):
    """`ptr[index]`, `index` counting elements of the pointer's dtype. A vector result loads that many consecutive
    elements. In the portable stage a view is read through `TileLoad`."""

    mnemonic: ClassVar[str] = "load"

    ptr: Value
    index: Value


@node
class Store(Op):
    mnemonic: ClassVar[str] = "store"

    ptr: Value
    index: Value
    value: Value


@node
class PtrAdd(Op):
    """The pointer `offset` elements past `ptr`, in the same space."""

    mnemonic: ClassVar[str] = "ptr_add"

    ptr: Value
    offset: Value


@node
class AllocShared(Op):
    """`count` elements of block-shared memory, at the top level of the kernel's body. Result: `ptr<shared, dtype>`."""

    mnemonic: ClassVar[str] = "alloc_shared"

    dtype: Dtype
    count: int


@node
class AllocLocal(Op):
    """`count` elements of per-thread memory. Result: `ptr<local, dtype>`."""

    mnemonic: ClassVar[str] = "alloc_local"

    dtype: Dtype
    count: int


@node
class Barrier(Op):
    mnemonic: ClassVar[str] = "barrier"

    scope: BarrierScope


@node
class Atomic(Op):
    """`ptr[index] op= value`, the old value as the result. `compare` is the expected value of a compare-and-swap."""

    mnemonic: ClassVar[str] = "atomic"

    op: AtomicOp
    ptr: Value
    index: Value
    value: Value
    compare: Value | None = None
    scope: MemoryScope = MemoryScope.DEVICE


# collectives, planned and portable


@node
class Reduce(Op):
    """Merges the states `xs` over the lanes of a group, or the threads of a block, into every one of them, in one
    tree and one barrier phase. `kinds` says what each run of values is (a scalar kind takes one value, SOFTMAX and the
    argmax kinds two, MOMENTS three: `sum(k.inputs)` is `len(xs)`); the results are the merged states, one per value,
    of the same types, uniform at the scope. `Reduce.of(op, x, scope)` builds the one-value form."""

    mnemonic: ClassVar[str] = "reduce"
    stages: ClassVar[frozenset[Stage]] = UP_TO_PLANNED

    kinds: tuple[FoldKind, ...]
    xs: tuple[Value, ...]
    scope: CollectiveScope
    width: int | None = None

    @classmethod
    def of(
        cls,
        op: CombineOp | FoldKind,
        x: Value,
        scope: CollectiveScope,
        width: int | None = None,
        *,
        results: tuple[Value, ...] = (),
        attrs: tuple[Attr, ...] = (),
    ) -> Reduce:
        """The one-value reduction of `x` by `op`."""
        return cls((FoldKind(op.value),), (x,), scope, width, results=results, attrs=attrs)


@node
class Scan(Op):
    mnemonic: ClassVar[str] = "scan"
    stages: ClassVar[frozenset[Stage]] = UP_TO_PLANNED

    op: CombineOp
    x: Value
    scope: CollectiveScope
    exclusive: bool = False
    identity: Value | None = None
    width: int | None = None


@node
class Shuffle(Op):
    """`x` as held by another lane of the group: `lane` is the lane (idx), the delta (up, down) or the xor mask."""

    mnemonic: ClassVar[str] = "shuffle"
    stages: ClassVar[frozenset[Stage]] = UP_TO_PLANNED

    mode: ShuffleMode
    x: Value
    lane: Value
    width: int | None = None


@node
class Ballot(Op):
    mnemonic: ClassVar[str] = "ballot"
    stages: ClassVar[frozenset[Stage]] = UP_TO_PLANNED

    pred: Value
    scope: CollectiveScope = CollectiveScope.GROUP


@node
class Vote(Op):
    mnemonic: ClassVar[str] = "vote"
    stages: ClassVar[frozenset[Stage]] = UP_TO_PLANNED

    kind: VoteKind
    pred: Value
    scope: CollectiveScope = CollectiveScope.GROUP


@node
class Match(Op):
    mnemonic: ClassVar[str] = "match"
    stages: ClassVar[frozenset[Stage]] = UP_TO_PLANNED

    kind: MatchKind
    x: Value


# matrix fragments, planned and portable


@node
class FragZero(Op):
    """A zero fragment; its role and shape are the result's `FragType`."""

    mnemonic: ClassVar[str] = "frag.zero"
    stages: ClassVar[frozenset[Stage]] = UP_TO_PLANNED


@node
class FragLoad(Op):
    """The fragment whose element (r, c) is `ptr[offset + r * stride + c]`; `ptr` may point into shared or global
    memory."""

    mnemonic: ClassVar[str] = "frag.load"
    stages: ClassVar[frozenset[Stage]] = UP_TO_PLANNED

    ptr: Value
    offset: Value
    stride: Value


@node
class FragStore(Op):
    mnemonic: ClassVar[str] = "frag.store"
    stages: ClassVar[frozenset[Stage]] = UP_TO_PLANNED

    frag: Value
    ptr: Value
    offset: Value
    stride: Value


@node
class Mma(Op):
    """`a @ b + c` over fragments: a is (m, k), b is (k, n), c and the result are (m, n)."""

    mnemonic: ClassVar[str] = "mma"
    stages: ClassVar[frozenset[Stage]] = UP_TO_PLANNED

    a: Value
    b: Value
    c: Value


# calls


@node
class Call(Op):
    """A call of an IL function of the kernel (`Kernel.function(callee)`); the results are its return values."""

    mnemonic: ClassVar[str] = "call"

    callee: str
    args: tuple[Value, ...]


@node
class Intrinsic(Op):
    """A named primitive the dialect spells (`libm.exp`, `fast.exp`, `table.x`, `header.f`). Today's capture already
    resolves a call to one of these per target, so the bridge emits them; the vendor-free form is `Math`."""

    mnemonic: ClassVar[str] = "intrinsic"

    name: str
    args: tuple[Value, ...]


@node
class VendorOp(Op):
    """The base of the legal stage's vendor nodes (`nv.mma_sync`, `apple.simd_sum`, ...), defined in `il.legal`.
    A subclass sets `mnemonic` to its vendor name and declares its own fields."""

    stages: ClassVar[frozenset[Stage]] = LEGAL_ONLY


# terminators


@node
class Yield(Op):
    """The values a region hands on: the next iteration's carried values, or the results of an `if`."""

    mnemonic: ClassVar[str] = "yield"
    terminator: ClassVar[bool] = True

    values: tuple[Value, ...] = ()


@node
class Condition(Op):
    """Ends the `cond` region of a `while`: continue while `pred`, passing `values` to the body (out when it ends)."""

    mnemonic: ClassVar[str] = "condition"
    terminator: ClassVar[bool] = True

    pred: Value
    values: tuple[Value, ...] = ()


@node
class Return(Op):
    mnemonic: ClassVar[str] = "return"
    terminator: ClassVar[bool] = True

    values: tuple[Value, ...] = ()


@node
class Raise(Op):
    """The lane fails at failure site `site` carrying `values` (the operands of the error's message). Its failure
    stores nothing after this point and every other lane keeps its result (ruling 7). Two forms, by `deferred`:

    - immediate (the default): the lane runs no further. It ends its region in place of the `Yield`, usually the `then`
      of an `If` that tests the check. A lane that leaves would strand a barrier its block still waits at, so the
      verifier refuses it when a barrier can follow and a thread-dependent condition guards it.
    - deferred (exits Rule 5, `exits.deferred_checks`): the lane records the failure and goes on, reaching every later
      barrier with its stores, atomics and raises suppressed, and leaves at the kernel's end. It ends nothing: the
      region continues after it.

    The site table (`Kernel.origin.sites`) holds the text and the span; the legal stage spells it with the report
    helper of the dialect."""

    mnemonic: ClassVar[str] = "raise"
    terminator: ClassVar[bool] = True

    site: int
    values: tuple[Value, ...] = ()
    deferred: bool = False

    @property
    def ends_region(self) -> bool:
        return not self.deferred


# structured control flow


@node
class For(Op):
    """`for index in level(start, stop, step)`. The body's arguments are the index, then one per carried value; it ends
    in a `Yield` of the next carried values. The results are the final carried values. Distributed levels carry
    nothing."""

    mnemonic: ClassVar[str] = "for"

    level: Level
    start: Value
    stop: Value
    step: Value
    inits: tuple[Value, ...]
    body: Region


@node
class If(Op):
    """Both regions end in a `Yield` of the results when there are any; `orelse` is an empty region otherwise."""

    mnemonic: ClassVar[str] = "if"

    cond: Value
    then: Region
    orelse: Region


@node
class While(Op):
    """`cond` takes the carried values and ends in `Condition`; `body` takes what `Condition` passes and ends in
    `Yield`. The results are what `Condition` passes when it stops."""

    mnemonic: ClassVar[str] = "while"

    inits: tuple[Value, ...]
    cond: Region
    body: Region


# portable only: mutable locals, views and tiles


@node
class LocalGet(Op):
    """Today's mutable local read by name; the constants pass turns locals into single-assignment values."""

    mnemonic: ClassVar[str] = "local.get"
    stages: ClassVar[frozenset[Stage]] = PORTABLE_ONLY

    name: str


@node
class LocalSet(Op):
    mnemonic: ClassVar[str] = "local.set"
    stages: ClassVar[frozenset[Stage]] = PORTABLE_ONLY

    name: str
    value: Value


@node
class MakeView(Op):
    """The strided view of a tensor from its flattened parameters: pointer, one extent and one stride a axis, offset."""

    mnemonic: ClassVar[str] = "view"
    stages: ClassVar[frozenset[Stage]] = PORTABLE_ONLY

    ptr: Value
    extents: tuple[Value, ...]
    strides: tuple[Value, ...]
    offset: Value


@node
class ViewDim(Op):
    mnemonic: ClassVar[str] = "view.dim"
    stages: ClassVar[frozenset[Stage]] = PORTABLE_ONLY

    view: Value
    axis: int


@node
class TileLoad(Op):
    """The tile of `extents` elements at `starts` of a view. A `squeezed` axis is dropped from the result's shape.
    `bounds[a]` is the stop index past which the axis is invalid (loads 0), or None when the axis is whole."""

    mnemonic: ClassVar[str] = "tile.load"
    stages: ClassVar[frozenset[Stage]] = PORTABLE_ONLY

    view: Value
    starts: tuple[Value, ...]
    extents: tuple[int, ...]
    squeezed: tuple[bool, ...]
    bounds: tuple[Value | None, ...]


@node
class TileStore(Op):
    mnemonic: ClassVar[str] = "tile.store"
    stages: ClassVar[frozenset[Stage]] = PORTABLE_ONLY

    view: Value
    starts: tuple[Value, ...]
    extents: tuple[int, ...]
    squeezed: tuple[bool, ...]
    bounds: tuple[Value | None, ...]
    value: Value


@node
class TileRaise(Op):
    """Each element of the boolean tile `cond` that is true fails at failure site `site` carrying the matching element
    of each `values` tile (a scalar value is the same for every element), and stores nothing after; every other element
    goes on (ruling 7). It ends nothing: the region continues. `deferred` is the `Raise` meaning (exits Rule 5) per
    element. The tiles pass lowers it into the elements loop as a per-element masked `Raise`; the planned verifier
    refuses it."""

    mnemonic: ClassVar[str] = "tile.raise"
    stages: ClassVar[frozenset[Stage]] = PORTABLE_ONLY

    site: int
    cond: Value
    values: tuple[Value, ...] = ()
    deferred: bool = False


@node
class Fill(Op):
    """A tile of one scalar; the shape is the result's `TileType`."""

    mnemonic: ClassVar[str] = "tile.fill"
    stages: ClassVar[frozenset[Stage]] = PORTABLE_ONLY

    value: Value


@node
class Arange(Op):
    """The tile whose element along `axis` counts from `start`; the shape is the result's `TileType`."""

    mnemonic: ClassVar[str] = "tile.arange"
    stages: ClassVar[frozenset[Stage]] = PORTABLE_ONLY

    axis: int
    start: Value | None = None


@node
class Transpose(Op):
    mnemonic: ClassVar[str] = "tile.transpose"
    stages: ClassVar[frozenset[Stage]] = PORTABLE_ONLY

    x: Value
    perm: tuple[int, ...]


@node
class Broadcast(Op):
    """`x` stretched to the result's shape: the same rank, each axis equal or 1 (an extent-1 axis repeats). Where
    today's `keepdims_broadcast` applies, a keepdims tile meets a bigger one through this, so operand types stay
    exact."""

    mnemonic: ClassVar[str] = "tile.broadcast"
    stages: ClassVar[frozenset[Stage]] = PORTABLE_ONLY

    x: Value


@node
class Reshape(Op):
    mnemonic: ClassVar[str] = "tile.reshape"
    stages: ClassVar[frozenset[Stage]] = PORTABLE_ONLY

    x: Value


@node
class Repeat(Op):
    mnemonic: ClassVar[str] = "tile.repeat"
    stages: ClassVar[frozenset[Stage]] = PORTABLE_ONLY

    x: Value
    factors: tuple[int, ...]


@node
class Pad(Op):
    mnemonic: ClassVar[str] = "tile.pad"
    stages: ClassVar[frozenset[Stage]] = PORTABLE_ONLY

    x: Value
    before: tuple[int, ...]
    after: tuple[int, ...]
    fill: Value


@node
class Unfold(Op):
    mnemonic: ClassVar[str] = "tile.unfold"
    stages: ClassVar[frozenset[Stage]] = PORTABLE_ONLY

    x: Value
    axis: int
    size: int
    step: int


@node
class TileReduce(Op):
    """Combines `x` along `axis`, onto `acc` when one is given."""

    mnemonic: ClassVar[str] = "tile.reduce"
    stages: ClassVar[frozenset[Stage]] = PORTABLE_ONLY

    op: CombineOp
    x: Value
    axis: int
    keepdims: bool = False
    acc: Value | None = None


@node
class TileScan(Op):
    mnemonic: ClassVar[str] = "tile.scan"
    stages: ClassVar[frozenset[Stage]] = PORTABLE_ONLY

    op: CombineOp
    x: Value
    axis: int
    exclusive: bool = False
    reverse: bool = False  # scan from the end of the axis


@node
class TileOnline(Op):
    """Two dependent reductions of the tile `x` along `axis`, folded in one pass (what the pairs pass writes where it
    finds a maximum then a sum of exp(x - maximum), or a mean then a sum of squared deviations). The two results are the
    pair of the kind, typed as the reductions they replace: a scalar of `x`'s dtype, or a tile of that dtype with the
    axis dropped (extent 1 on it with keepdims)."""

    mnemonic: ClassVar[str] = "tile.online"
    stages: ClassVar[frozenset[Stage]] = PORTABLE_ONLY

    kind: OnlineKind
    x: Value
    axis: int


@node
class TileFold(Op):
    """Several statistics of tiles folded over `axes` in one pass: `kinds[k]` of the operand `xs[k]`. Each operand is
    an elementwise map of the one tile that was loaded (ordinary operations written before the fold; the same value
    may serve several kinds), so the lowering reads that tile once for every statistic. The operands share one shape
    of rank 1 to 3, `axes` are 1 to rank distinct axes of it, and no kind repeats for one operand.

    Results, in the order of `kinds`: `outputs` per kind (one for a scalar kind; two for SOFTMAX (peak, total), MOMENTS
    (mean, m2), ARGMAX and ARGMIN (value, index)). Every result has the reduced axes dropped, or every one has them kept
    at extent 1, a scalar when none remains; a scalar kind keeps its operand's dtype, COUNT is an integer, an index is
    an integer."""

    mnemonic: ClassVar[str] = "tile.fold"
    stages: ClassVar[frozenset[Stage]] = PORTABLE_ONLY

    kinds: tuple[FoldKind, ...]
    xs: tuple[Value, ...]
    axes: tuple[int, ...]


@node
class Flip(Op):
    """`x` reversed along `axis`."""

    mnemonic: ClassVar[str] = "tile.flip"
    stages: ClassVar[frozenset[Stage]] = PORTABLE_ONLY

    x: Value
    axis: int


@node
class Dot(Op):
    """`acc + lhs @ rhs` over tiles, in the accumulator's dtype. The matrix pass lowers it."""

    mnemonic: ClassVar[str] = "tile.dot"
    stages: ClassVar[frozenset[Stage]] = PORTABLE_ONLY

    acc: Value
    lhs: Value
    rhs: Value


def argument_constants(kernel: Kernel) -> dict[str, ConstValue]:
    """The entry arguments the specialization fixed, by the name each `argument` constant records. They are not in
    `Kernel.params` (ruling 2: the entry signature lists runtime values only); the cache key carries them."""
    return {
        op.provenance.detail: op.value
        for op in walk(kernel.body)
        if isinstance(op, Const) and op.provenance.kind is ProvenanceKind.ARGUMENT
    }


def block_threads(kernel: Kernel) -> int | None:
    """The threads of a block when every extent of the kernel's launch is a constant, else None."""
    consts = {result: op.value for op in walk(kernel.body) if isinstance(op, Const) for result in op.results}
    total = 1
    for extent in kernel.launch.block:
        value = consts.get(extent)
        if not isinstance(value, int):
            return None
        total *= value
    return total
