"""The typed IR: structured statements over expressions that carry a type and the user's source span.

Scalars are SIMT values. A tile is a value of fixed shape, block-cooperative, and every extent is a capture-time
constant, so an emitter never needs a shape at run time.

Every lowering keeps these or refuses with a `TargetError`: dtype and shape in each type; the strided layout of launch
tensors (`TensorType`, whose shape, element strides and element offset travel in the ABI, row-major being the contiguous
case); the address space of each reference (`TensorRef.space`);
effects as statements (`Store`, `Sync`, and `Effect` around an `Atomic` or intrinsic) and the kernel's `written` set;
the accumulation of `Reduce`, whose operand is typed in its accumulator (capture converts into it, and the result out of
it), and of `Accumulate`, whose accumulator is a float32 tile; and the numerical permissions of `Kernel.contract`.
"""

from collections.abc import Callable, Iterator, Sequence
from dataclasses import field, fields, replace
from enum import StrEnum, auto
from typing import TYPE_CHECKING

from .._internals.dataclass import node, value
from ..errors import CaptureError, Span
from ..frontend.atomic import AtomicOp, MemoryScope, check_atomic
from ..frontend.memory import Space
from .contract import NumericContract
from .dtypes import I64, PY_INT, U1, Dtype, part_of
from .lanes import Layout, LayoutKind
from .memory_model import Scope

if TYPE_CHECKING:
    from ..exceptions import ProgramErrors, RaiseSite

IR_GRAMMAR_VERSION = 27  # the version of docs/ir-grammar.md this IR follows; the round-trip printer reads it


class Op(StrEnum):
    """Integer `DIV` is floor division, as Python's `//`; on floats it is true division. Integer `+`, `-`, `*`, negation
    and `<<` wrap modulo 2**bits, and a shift count at or past the width gives zero (the sign for a signed `>>`). `MOD`
    takes the sign of the divisor."""

    ADD = "+"
    SUB = "-"
    MUL = "*"
    DIV = "/"
    MOD = "%"
    AND = "&"
    OR = "|"
    XOR = "^"
    SHL = "<<"
    SHR = ">>"
    LT = "<"
    LE = "<="
    GT = ">"
    GE = ">="
    EQ = "=="
    NE = "!="
    LAND = "&&"
    LOR = "||"
    NEG = auto()
    NOT = "!"
    INVERT = "~"
    WADD = "wrapping_add"  # modular: the low bits of the exact result, never a range error
    WSUB = "wrapping_sub"
    WMUL = "wrapping_mul"
    MUL_OVERFLOWS = auto()  # a predicate of two integers of one type: whether their product leaves the type


class Fn(StrEnum):
    """The elementwise functions the IR holds as one node: the libm-style functions that the printer computes, and the
    complex functions of `COMPLEX_FUNCTIONS`. The activations and clip are operations of `krn.math`, written in krn."""

    EXP = auto()
    LOG = auto()
    SQRT = auto()
    RSQRT = auto()
    RECIPROCAL = "recip"
    FLOOR = auto()
    CEIL = auto()
    ROUND = auto()
    TRUNC = auto()
    ABS = auto()
    MAXIMUM = auto()
    MINIMUM = auto()
    FMA = auto()
    COMPLEX = auto()  # the complex value of two real parts, `c64(real, imag)`
    REAL = auto()  # the real part of a complex value, a float of its component type
    IMAG = auto()
    CONJ = auto()  # the conjugate of a complex value, the same complex type


COMPLEX_FUNCTIONS = frozenset({Fn.COMPLEX, Fn.REAL, Fn.IMAG, Fn.CONJ})
LIBM_PREFIX = (
    "libm."  # the printed name of a libm function: an `Intrinsic` of this name is an elementwise float function
)
# the name of a read of a constant table by the codes of its operands (`krn.compiler.tabled`): elementwise too
TABLE_PREFIX = "table."
# the printed names each lane evaluates by itself: libm, a table, a vendor's fast instruction and its header function
LANEWISE = (LIBM_PREFIX, TABLE_PREFIX, "fast.", "header.")


class Reduction(StrEnum):
    MAX = auto()
    MIN = auto()
    SUM = auto()
    PROD = auto()
    COUNT = auto()  # the valid lanes as an int32: the denominator of a mean, which capture writes as SUM / COUNT


class Serves(StrEnum):
    """The operation a `count` is the denominator of, so a check over its empty rows names that operation."""

    MEAN = auto()


@node
class TileType:
    """A tile of `dtype` and `shape`, and `layout`, the lane distribution of its elements in a block: cyclic unless a
    relayout or a fragment names another. The kind is symbolic, so capture needs no block size; the printer resolves it
    with the block's lanes (`compiler.lanes.lane_map`). Equality ignores the kind, which type checks do not compare."""

    dtype: Dtype
    shape: tuple[int, ...]
    layout: LayoutKind = field(default=LayoutKind.CYCLIC, compare=False)


@node
class SliceType:
    extent: int


@node
class TensorType:
    """A strided view of global memory. Its shape, element strides and offset travel with the pointer."""

    dtype: Dtype
    rank: int


@node
class StructType:
    """The runtime fields of a struct. Fields typed `Const[...]` are folded at capture and are not here."""

    name: str
    fields: tuple[tuple[str, Dtype | TensorType], ...]


type ValueType = Dtype | TileType | SliceType
type ParamType = Dtype | TensorType | StructType


@node
class TensorRef:
    path: tuple[str, ...]
    type: TensorType
    extent: int = 0  # elements of a block-shared array, 0 for global memory
    span: Span | None = field(default=None, compare=False)  # where a block-shared array is declared, for a refusal

    @property
    def space(self) -> Space:
        """Global memory for a launch tensor, shared memory for a block-shared array (its extent is nonzero)."""
        return Space.SHARED if self.extent else Space.GLOBAL

    def dim(self, axis: int) -> tuple[str, ...]:
        return (*self.path[:-1], f"{self.path[-1]}_n{axis}")

    def offset(self) -> tuple[str, ...]:
        """The element offset of the first element of a launch tensor within its storage."""
        return (*self.path[:-1], f"{self.path[-1]}_off")

    def stride(self, axis: int) -> tuple[str, ...]:
        """The element stride of an axis of a launch tensor, carried by the ABI beside its extent."""
        return (*self.path[:-1], f"{self.path[-1]}_s{axis}")


@node
class Node:
    span: Span = field(kw_only=True, compare=False, repr=False)


@node
class Expr(Node):
    type: ValueType

    @property
    def dtype(self) -> Dtype:
        """The element type: the type of a scalar, the element of a tile."""
        kind = self.type
        match kind:
            case TileType():
                return kind.dtype
            case Dtype():
                return kind
            case SliceType():
                return PY_INT

    @property
    def shape(self) -> tuple[int, ...]:
        return self.type.shape if isinstance(self.type, TileType) else ()


@node
class Const(Expr):
    value: int | float | bool
    argument: str | None = field(default=None, compare=False)  # the entry argument this value was folded from, if any


@node
class Var(Expr):
    """A scalar local, or a tile variable (its type says which)."""

    name: str


@node
class Param(Expr):
    path: tuple[str, ...]


@node
class Dim(Expr):
    tensor: TensorRef
    axis: int


@node
class Load(Expr):
    tensor: TensorRef
    index: tuple[Expr, ...]


@node
class Intrinsic(Expr):
    name: str
    args: tuple[Expr, ...] = ()


@node
class Atomic(Expr):
    """`atomic.<op>(tensor, index, value)`: the value of the element before the update. `compare` is the expected value
    of a compare-and-swap; `scope` is the frozen contract of `frontend.atomic`, carried on every node so that each
    lowering reads it and none can omit it."""

    op: AtomicOp
    tensor: TensorRef
    index: tuple[Expr, ...]
    value: Expr
    compare: Expr | None
    scope: MemoryScope

    def __post_init__(self) -> None:
        check_atomic(self.op, self.tensor.space, self.scope)


@node
class Unary(Expr):
    op: Op
    operand: Expr


@node
class Math(Expr):
    """An elementwise function of one to three operands, over floats unless the function says otherwise."""

    fn: Fn
    args: tuple[Expr, ...]


def is_elementwise(e: Expr) -> bool:
    """Whether `e` computes each element from its own lane's values: an arithmetic node, a local, a math function, or a
    named function of one value (an `Intrinsic` whose printed name is one of `LANEWISE`, which lanes evaluate as `Math`
    does). A match over several of these classes and `Intrinsic` takes the guard for all of them, so every class listed
    here must hold."""
    return isinstance(e, Unary | Binary | Truncate | Cast | Bitcast | Select | Local | Math) or (
        isinstance(e, Intrinsic) and e.name.startswith(LANEWISE)
    )


@node
class Binary(Expr):
    op: Op
    lhs: Expr
    rhs: Expr


@node
class Cast(Expr):
    operand: Expr


@node
class Truncate(Cast):
    """The low bits of an integer in another integer type, which every integer conversion of the program makes. It is a
    `Cast` for every pass that walks conversions, and differs only in that it never raises."""


@node
class Bitcast(Expr):
    """The bits of the operand read as another type of the same width: no value is converted, so a float32 becomes its
    bit pattern in a uint32 and back. It is not a `Cast`, since a pass that walks conversions must not see it as one."""

    operand: Expr


@node
class Select(Expr):
    cond: Expr
    then: Expr
    orelse: Expr


@node
class Transpose(Expr):
    """A matrix tile with its two axes swapped: element (i, j) of the result is element (j, i) of the operand."""

    operand: Expr


class ScanOp(StrEnum):
    """The combination a `Scan` runs: a sum or a product (min and max come later)."""

    ADD = auto()
    MUL = auto()


@node
class Scan(Expr):
    """The running combination `op` of `operand` along `axis` of a rank-2 tile: element i of the result combines
    elements 0 to i of the operand, and with `exclusive` elements 0 to i-1, starting from the identity of `op` (0 for
    add, 1 for mul). A float `add` or `mul` of 32 bits or fewer accumulates in float32, as `reductions.accumulation`
    says, and the result has the operand's dtype."""

    operand: Expr
    axis: int
    op: ScanOp
    exclusive: bool
    fallback: Fallback | None = field(default=None, compare=False)  # today's lowering of this scan, built at capture
    refusal: str | None = field(default=None, compare=False)  # why today's lowering cannot take it, when it cannot
    # `fallback` and `refusal`: scaffolding for the fallback path, exactly one set; inline.py splices or raises them
    # before today's lowering, and the IL bridge never reads either


@node
class Reverse(Expr):
    """A rank-2 tile with the order of its elements reversed along `axis`: element i of the result is element n-1-i of
    the operand along that axis, and the other axis keeps its order."""

    operand: Expr
    axis: int
    refusal: str | None = field(default=None, compare=False)  # scaffolding for the fallback path: today's lowering has
    # no reversal, so inline.py raises this; the IL bridge never reads it


@node
class Call(Expr):
    """A call of a `Function` of the same kernel: `args` bind to its parameters in order, and the call's value is the
    function's result. Each argument is an expression of the caller's scope; the callee reads only its parameters."""

    function: str  # the `Function.name` this call names
    args: tuple[Expr, ...]


@node
class Arange(Expr):
    """The integers along one axis of a tile: an element is `start` plus its index on `axis`, whatever the others."""

    axis: int
    start: Expr


@node
class SliceExpr(Expr):
    """The half-open range [start, start + extent) of one axis. A squeezed axis is one scalar index: it addresses the
    tensor but is not an axis of the tile, so its extent is 1 and the tile type leaves it out. A bounded slice has a
    runtime `stop` before its end: the lanes at or past `stop` are invalid, so its valid extent is `stop - start`. An
    `inside` slice never leaves its axis: it is the whole axis (`:`, whose extent the launch keyed, so it is positive)
    or a scalar index that is an item of the loop over that axis, so its lanes are all valid."""

    start: Expr
    squeeze: bool = False
    stop: Expr | None = None
    inside: bool = False

    @property
    def extent(self) -> int:
        return self.type.extent if isinstance(self.type, SliceType) else 0


@node
class TileLoad(Expr):
    """A tile read. Elements outside the tensor read as zero and are invalid lanes (see `validity`)."""

    tensor: TensorRef
    slices: tuple[SliceExpr, ...]


@node
class RingRead(TileLoad):
    """The tile of a `TileLoad` that a staged loop reads from its ring: the copy into stage `stage` of `buffer` for
    generation `generation`, which the copy statement with that key brought in. Its elements and validity are those of
    the load it replaces, recomputed from its coordinates."""

    buffer: TensorRef
    stage: int
    generation: Expr


@node
class Fill(Expr):
    """The tile whose every element is `value`. In registers each element is the constant where it is read; in shared
    memory the block fills a buffer of it before a uniform barrier, so every thread reads a value that any thread
    wrote."""

    value: Const
    space: Space = Space.REGISTERS


@node
class Reduce(Expr):
    """A reduction of `operand` along `axis`, folded in `acc`, whose result has the node's type: the fold is rounded to
    that dtype once. Capture types the operand in `acc`; `count` folds int32 and ignores the operand's type. Only a
    `count` has `serves`: the mean it divides by."""

    op: Reduction
    operand: Expr
    axis: int
    keepdims: bool
    acc: Dtype
    serves: Serves | None = None

    def __post_init__(self) -> None:
        if self.op is not Reduction.COUNT and self.operand.dtype != self.acc:
            raise ValueError(f"a {self.op} folds in {self.acc}, but its operand is {self.operand.dtype}")
        if self.serves is not None and self.op is not Reduction.COUNT:
            raise ValueError(f"a {self.op} serves no operation: only a count is the denominator of a mean")


@value
class BlockBody:
    """The function of a block map: `expr` reads the block as the tile `placeholder`. It is not an `Expr` field, so the
    walkers that visit an operand do not enter the body, which is evaluated per block."""

    placeholder: str
    expr: Expr


@node
class Blocked(Expr):
    """A block template (`frontend/blocks.py`) applied to each block of `operand`. `block`, `step` and `dilation` hold
    one integer per axis. The type is one element per block for a reduction, and the operand's shape for a template
    that keeps it. A `map` carries its `body` and keeps the operand's shape."""

    template: str
    operand: Expr
    block: tuple[int, ...]
    step: tuple[int, ...]
    dilation: tuple[int, ...]
    body: BlockBody | None = None


@node
class Pad(Expr):
    """`pad[before, after](fill)`: every axis grows by `before` and `after` lanes. A lane the operand does not hold, in
    the new frame or where the operand has an invalid lane, holds `fill`, so the padded tile has no invalid lane."""

    operand: Expr
    before: int
    after: int
    fill: int | float


@node
class Reshape(Expr):
    """The operand's elements in row-major order under the new shape. The reshaped tile is valid only where every
    operand lane is, since a partial tile no longer lines up with its tensor."""

    operand: Expr


@node
class Unfold(Expr):
    """`unfold[size](step=)`: the windows of the last axis, each `size` lanes long and `step` apart, as a new trailing
    axis. A window with an invalid lane is invalid as a whole."""

    operand: Expr
    size: int
    step: int


@node
class Repeat(Expr):
    """Nearest-neighbor upsampling: element `i` of an axis is element `i // factor` of the operand."""

    operand: Expr
    factors: tuple[int, ...]


@node
class Conv(Expr):
    """`conv[k0, k1](w)`: each valid window of the operand, `block` lanes large, summed against `weight` in float32. A
    window with an invalid lane is invalid; a lane of `weight` outside its tensor adds zero."""

    operand: Expr
    weight: Expr
    block: tuple[int, ...]


@node
class FragmentRead(Expr):
    """Register `register` of the fragment of `tile` under `layout`: each lane reads the element that `layout` places
    at its own (lane, register). The element is not in general the one the enclosing expression is evaluated at, so
    the read is a boundary of elementwise regions, as a reduction is."""

    tile: Expr
    register: int
    layout: Layout


@node
class FromFragment(Expr):
    """The tile of `layout.shape` whose element at each lane's (lane, register) is that lane's `values[register]`, the
    inverse of `FragmentRead`. Each lane writes only its own elements, so it needs no barrier."""

    values: tuple[Expr, ...]
    layout: Layout


@node
class Relayout(Expr):
    """`operand`, held under the layout `source`, read under `layout`. An element that changes lane is exchanged through
    shared memory between two barriers that this node carries, so no statement around it orders the exchange."""

    operand: Expr
    source: Layout
    layout: Layout


@node
class Local(Expr):
    """A helper's tile argument used more than once, read as `Var(name)` in `body`. `value` is evaluated once for each
    element, where the body reads it, so no buffer or barrier stages it. The reads are elementwise (see
    `reads_elementwise`), which is why the expression can be declared per element."""

    name: str
    value: Expr
    body: Expr


@node
class Assign(Node):
    var: Var
    value: Expr


@node
class Store(Node):
    tensor: TensorRef
    index: tuple[Expr, ...]
    value: Expr


@node
class TileAssign(Node):
    var: Var
    value: Expr


@node
class TileStore(Node):
    """A tile write. Elements outside the tensor are skipped."""

    tensor: TensorRef
    slices: tuple[SliceExpr, ...]
    value: Expr


@node
class Accumulate(Node):
    """acc += lhs @ rhs, with the products and the sum in float32."""

    acc: Var
    lhs: Expr
    rhs: Expr


@node
class For(Node):
    var: Var
    lo: Expr
    hi: Expr
    step: int
    body: tuple[Stmt, ...]
    pipelined: bool = False
    stages: int = 0


@node
class While(Node):
    """A loop with a condition tested before each pass. `items` names the index variable of a loop that `items(n)`
    builds, the innermost one a raise reads as its record's item; a plain `while` has none."""

    cond: Expr
    body: tuple[Stmt, ...]
    items: Var | None = None


@node
class If(Node):
    cond: Expr
    then: tuple[Stmt, ...]
    orelse: tuple[Stmt, ...]


@node
class Sync(Node):
    pass


@node
class Effect(Node):
    """An intrinsic or an atomic called for its effect: a fence, a warp barrier, an update whose old value is unused."""

    value: Expr


@node
class CopyIssue(Node):
    """Start an asynchronous copy of the tile `source` into stage `stage` of the ring `buffer`, as generation
    `generation`, for the `participants` that complete it. The stage stays occupied until its `Release`, as
    `async_order` states."""

    buffer: TensorRef
    source: TileLoad
    stage: int
    generation: Expr
    participants: Scope


@node
class CopyComplete(Node):
    """Wait until the copy of `generation` into stage `stage` of `buffer` has landed for `participants`. It orders that
    copy alone, not the memory around it."""

    buffer: TensorRef
    stage: int
    generation: Expr
    participants: Scope


@node
class Consume(Node):
    """A consumer's read of a completed stage, the declared use the copy exists for, by `participants` no wider than
    the ones it completed for."""

    buffer: TensorRef
    stage: int
    generation: Expr
    participants: Scope


@node
class Release(Node):
    """Give stage `stage` of `buffer` back to the ring after its consumers, so a later generation may issue into it."""

    buffer: TensorRef
    stage: int
    generation: Expr
    participants: Scope


@node
class Breakpoint(Node):
    """`breakpoint()` in the kernel body."""


@node
class Print(Node):
    """`print(...)` in the kernel body: literal text and values, separated by spaces, ended by a newline."""

    parts: tuple[str | Expr, ...]


class Chain(StrEnum):
    """How a raised error links to the error its handler was handling: as its context, as its explicit cause, or not."""

    CONTEXT = auto()
    CAUSE = auto()
    NONE = auto()


@node
class Raise(Node):
    """`raise C(args)` in the kernel body: the site it names, and one value per scalar slot of the site, in order.

    The lane writes the site's record and ends at the kernel's exit, or jumps to the handler that encloses it. `cause`
    is the nesting depth of the handler whose binding follows `from`, and only `Chain.CAUSE` takes one. `generated`
    marks a check the compiler wrote for a checked operation, which exits.py may defer (Rule 5 of #error-barriers); a
    user's `raise` and `assert` are never generated.

    `cond` makes a masked raise: a bool tile whose true elements fail, each one a separate failure with its own values
    (a scalar value applies to every element). Each lane reports the failing elements it owns, and never ends early, so
    it is always deferred and takes no `from`.
    """

    site: RaiseSite
    values: tuple[Expr, ...]
    chain: Chain = Chain.CONTEXT
    cause: int | None = None
    generated: bool = False
    cond: Expr | None = None

    def __post_init__(self) -> None:
        if len(self.values) != len(self.site.kinds):
            raise ValueError(
                f"a raise at {self.site.file}:{self.site.line} has {len(self.values)} values for "
                f"{len(self.site.kinds)} scalar slots"
            )
        if (self.cause is not None) != (self.chain is Chain.CAUSE):
            raise ValueError(f"a raise at {self.site.file}:{self.site.line} takes a cause depth only with `from e`")
        if self.cond is None:
            return
        if not (isinstance(self.cond.type, TileType) and self.cond.dtype == U1 and self.generated):
            raise ValueError(
                f"a masked raise at {self.site.file}:{self.site.line} needs a generated bool tile condition"
            )
        if any(value.shape not in ((), self.cond.shape) for value in self.values):
            raise ValueError(
                f"a masked raise at {self.site.file}:{self.site.line} takes values of its condition's shape"
            )


@node
class Handler(Node):
    """`except classes [as name]: body`, the classes of its match (a tuple when it names several)."""

    classes: tuple[type[BaseException], ...]
    name: str | None
    body: tuple[Stmt, ...]


@node
class Try(Node):
    """`try` with its handlers, `else` and `final`: `orelse` runs when the body raises nothing, `final` on all paths."""

    body: tuple[Stmt, ...]
    handlers: tuple[Handler, ...]
    orelse: tuple[Stmt, ...]
    final: tuple[Stmt, ...]


@node
class Reraise(Node):
    """A bare `raise`, or `raise e` of a handler's own name: the error of the handler `depth` levels out, unchanged.

    A bare `raise` directly in a finally block re-raises the error pending there, else the handled error (`depth`), else
    `empty`, the RuntimeError Python raises with no active exception. `depth` is None only when no handler surrounds it.
    """

    depth: int | None
    empty: Raise | None = None


type Stmt = (
    Assign
    | Store
    | TileAssign
    | TileStore
    | Accumulate
    | For
    | While
    | If
    | Sync
    | Effect
    | CopyIssue
    | CopyComplete
    | Consume
    | Release
    | Breakpoint
    | Print
    | Raise
    | Try
    | Reraise
)


@node
class Slot:
    """One C-level field of a parameter: a pointer, a dimension of a pointer, or a scalar."""

    name: str
    dtype: Dtype
    role: str


@node
class Axis:
    """One axis of the work a kernel does, read from its body: `items(n)` loops and `block.tile(...)` slices.

    A grid-stride `items` loop (`strided`) is covered by any number of threads. Its extents are its count, first, and
    the global tensors its variable indexes whole, each of which must be at least that long. A block tile is covered by
    one block for each `tile` elements along grid axis `grid`, and its extents are the tensors the kernel stores with
    this tile, else the ones it loads, which must agree at launch. `extents` are integer expressions over parameters and
    tensor dimensions, closed so a launcher can evaluate them from the arguments. An `exact` loop is a whole-array
    return (#api-whole-array-returns): each tensor it indexes must be exactly its count long, so a longer one is
    refused. `counts` are the two counts of an `items(n, m)` loop whose threads can read their pair from the grid
    (`Target.grid_items`), closed like the extents, and empty for any other loop; `run` is how many consecutive second
    indices one thread of that grid walks, which the body was captured for and the launch must cover.
    """

    grid: str
    tile: int
    extents: tuple[Expr, ...]
    strided: bool = False
    exact: bool = False
    counts: tuple[Expr, ...] = ()
    run: int = 1


@value
class Handle:
    """A launch-planned global array that the kernel returns. The host allocates it once per launch and the body fills
    it, so `name` and each alias in `aliases` name one storage: a read of any of them reads the output.

    shape: one extent per axis, each an expression over parameters and tensor dimensions that the host evaluates before
    the launch. dtype: concrete and byte-addressable, since packed and sub-byte stores wait for their physical store.
    fill: the Python number the host writes into every element before the launch, so the body may write part of the
    array or accumulate into it; None for an uninitialized array, whose every element the body writes once.
    space: always global, the one space whose storage outlives the launch; the host plans the allocation in it.
    simt: whether one thread per element writes it under a `grid.thread_rank()` guard, so the launch takes one item per
    element of the extent, rather than an `items(n)` loop that covers it.
    """

    name: str
    dtype: Dtype
    shape: tuple[Expr, ...]
    aliases: tuple[str, ...] = ()
    space: Space = Space.GLOBAL
    simt: bool = False
    fill: bool | int | float | None = None

    @property
    def names(self) -> tuple[str, ...]:
        return (self.name, *self.aliases)

    def __post_init__(self) -> None:
        if not self.shape:
            raise CaptureError(None, f"the returned array `{self.name}` needs one or more axes, got none")
        if self.space is not Space.GLOBAL:
            raise CaptureError(
                None,
                f"a returned array lives in global memory, got {self.space}; on-chip storage ({Space.on_chip()}) "
                "does not outlive the launch",
            )
        if self.dtype.lane is not None or not (self.dtype.standard or self.dtype.one_per_byte) or self.dtype.is_py:
            raise CaptureError(
                None,
                f"a returned array needs a concrete byte-addressable element type, got {self.dtype}; packed and "
                "sub-byte element types are not admitted until their physical store is",
            )
        if len(set(self.names)) < len(self.names):
            raise CaptureError(None, f"the names of a returned array must be distinct, got {list(self.names)}")


class Access(StrEnum):
    """What a callable does to a captured tensor: load from it, or store into it as well."""

    READ = auto()
    READ_WRITE = auto()


@node
class Capture:
    """A tensor that a local function, lambda or struct method reaches without being passed it: a name of its enclosing
    scope, or a tensor field of a struct it reads. It is the kernel operand at `path`, bound by the launch and shared by
    every call of the callable, so it lives exactly as long as the launch. Specialization keys the callable's code and
    the `Const` values, never the operand's contents."""

    path: tuple[str, ...]
    type: TensorType
    access: Access


@node
class Step:
    """A method of a fluent chain as written: `exp` in `x.exp()`, or `exp_` in its in-place twin. Its span names the
    method, so each step points at its own column and not at the start of the chain."""

    name: str
    span: Span


@node
class Route:
    """One operation call as the lowering table routes it on this target: `native` when a printed name is emitted,
    `built` when a row builds IR for the printer to spell, `composed` when a body of krn code is expanded, and `widened`
    when a half precision call is computed in f32 and rounded once. `text` is the table's own account of the call."""

    name: str
    kind: str
    text: str
    span: Span


@node
class WholeWarps:
    """The warp width a block collective of the body reads its slots by: a block of threads that is not a multiple of
    `lanes` on `target` ends in a partial warp, which the collective cannot read, so the launch refuses it."""

    target: str
    lanes: int


@node
class SingleBlock:
    """A whole-tensor reduction of the body: its threads fold every element of the tensor, so one block must cover it.
    `size` is the element count, read at launch; a max or min of no elements has no value, so a launch refuses it.
    `canonical` says the fold is the canonical 32-lane tree, which needs whole warps: a launch of fewer threads, or a
    partial warp of them, is refused."""

    reduction: str
    size: Expr
    span: Span
    canonical: bool = False
    staged: int = 0  # a host stages each thread's lane value in block-shared memory: the most threads that stage holds


@node
class Fallback:
    """The old-path lowering of a `Scan`, built at capture from today's warp form: `statements` hold its temporaries in
    order, `result` is the value of the scan, and `locals` and `tiles` are the variables those statements declare.
    Scaffolding for the fallback path: inline.py splices it in before today's lowering, and the IL bridge never reads
    it."""

    statements: tuple[Stmt, ...]
    result: Expr
    locals: tuple[Var, ...]
    tiles: tuple[Var, ...]


@node
class Function:
    """An operation body or `@kernel` helper, captured once for each route it is called with. It has its own scope: its
    parameters and locals are its variables, so no caller's name reaches it. `name` is unique in the kernel and is the
    key a `Call` names; `result` is the value the body returns, or None when it returns nothing."""

    name: str
    params: tuple[Var, ...]
    locals: tuple[Var, ...]
    body: tuple[Stmt, ...]
    result: Expr | None
    span: Span


@node
class Kernel:
    name: str
    params: tuple[tuple[str, ParamType], ...]
    locals: tuple[Var, ...]
    tiles: tuple[Var, ...]
    shared: tuple[TensorRef, ...]
    body: tuple[Stmt, ...]
    written: frozenset[tuple[str, ...]]
    tiled: bool  # the body needs a block to cooperate, so a CPU runs it as one thread per block
    span: Span
    space: tuple[Axis, ...] = ()  # what the launch geometry is read from; empty when the body does not say
    cooperative: bool = False  # the body calls `grid.sync()`, so the launch must be cooperative
    contract: NumericContract = field(default_factory=NumericContract)  # frozen at capture, never re-read
    outputs: tuple[Handle, ...] = ()  # the arrays the kernel returns, each allocated by the host once per launch
    errors: ProgramErrors | None = (
        None  # the failure transport, when a lane can raise; None for a kernel that cannot fail
    )
    captures: tuple[Capture, ...] = field(default=(), compare=False)  # tensors callables reach without an argument
    steps: tuple[Step, ...] = field(default=(), compare=False)  # the fluent steps as written, in evaluation order
    routes: tuple[Route, ...] = field(default=(), compare=False)  # each operation call's lowering route, for `explain`
    whole_warps: WholeWarps | None = field(default=None, compare=False)  # set when a block collective reads whole warps
    single_block: SingleBlock | None = field(default=None, compare=False)  # set by a whole-tensor reduction
    arch: str = "sm_89"  # the architecture the kernel was captured for, which its printed module is compiled for
    dense: frozenset[str] = frozenset()  # the tensor parameters whose arguments are dense and row-major at capture
    adopted: tuple[tuple[str, Dtype], ...] = ()  # each Python-number parameter with a type it adopts at a use, in order
    functions: tuple[Function, ...] = ()  # each operation body and helper a `Call` names, once per chosen route

    @property
    def abi(self) -> tuple[tuple[str, ParamType], ...]:
        """The parameters the compiled function takes.

        These are the declared ones, then one trailing array per returned array, which the host allocates before the
        launch and the body writes.
        """
        return (*self.params, *((handle.name, TensorType(handle.dtype, len(handle.shape))) for handle in self.outputs))

    @property
    def can_fail(self) -> bool:
        """Whether a lane can end in a failure, so that a launch of this kernel needs an error buffer."""
        return self.errors is not None

    def __post_init__(self) -> None:
        """A returned array owns a name of its own: shared and register scratch do not outlive the launch, so their
        names cannot escape as outputs, and a parameter already names a caller's array."""
        scratch = {ref.path[-1]: "a block-shared array" for ref in self.shared}
        scratch |= {var.name: "a register tile" for var in self.tiles}
        scratch |= {var.name: "a register local" for var in self.locals}
        parameters = dict.fromkeys((name for name, _ in self.params), "a parameter")
        names = [name for handle in self.outputs for name in handle.names]
        for name in names:
            if name in scratch:
                raise CaptureError(
                    self.span,
                    f"`{name}` is {scratch[name]}, which does not outlive the launch, so the kernel cannot return it; "
                    "write its values into an output array",
                )
            if name in parameters:
                raise CaptureError(self.span, f"`{name}` is a parameter, so a returned array cannot take its name")
        if len(set(names)) < len(names):
            raise CaptureError(self.span, f"a name is returned more than once: {names}")


def tile_shape(slices: tuple[SliceExpr, ...]) -> tuple[int, ...]:
    """The extents of a tile read or written at `slices`: the squeezed axes are not in it."""
    return tuple(s.extent for s in slices if not s.squeeze)


def tile_axes(slices: tuple[SliceExpr, ...], idx: tuple[str, ...]) -> list[tuple[SliceExpr, str]]:
    """Pair each tensor axis with its element index in the tile: a squeezed axis has none, so it pairs with 0."""
    tail = iter(idx)
    return [(sl, "0" if sl.squeeze else next(tail)) for sl in slices]


def _mapped[N: Node](node: N, step: Callable[[Expr], Expr]) -> N:
    """`node` with `step` applied to each expression it holds, and each node inside it mapped the same way."""
    changes: dict[str, Node | tuple[Node | str, ...]] = {}
    for item in fields(node):
        value = getattr(node, item.name)
        if isinstance(value, Expr):
            changes[item.name] = step(value)
        elif isinstance(value, Node):
            changes[item.name] = _mapped(value, step)
        elif isinstance(value, tuple) and any(isinstance(v, Node) for v in value):
            changes[item.name] = tuple(
                step(v) if isinstance(v, Expr) else _mapped(v, step) if isinstance(v, Node) else v for v in value
            )
    return replace(node, **changes) if changes else node


def mentions(e: Expr, name: str) -> bool:
    """Whether the tile `name` is read anywhere in `e`."""
    if isinstance(e, Var):
        return e.name == name
    return any(mentions(child, name) for child in _operands(e))


def _operands(node: Node) -> Iterator[Expr]:
    for item in fields(node):
        value = getattr(node, item.name)
        if isinstance(value, Expr):
            yield value
        elif isinstance(value, tuple):
            yield from (v for v in value if isinstance(v, Expr))


def reads_elementwise(e: Expr, name: str) -> bool:
    """Whether every read of the tile `name` in `e` happens at the element `e` is evaluated at. A reduction, a
    transpose or any other step that reads its operand at other indices is not, so a per-element local cannot serve
    those reads."""
    match e:
        case Var():
            return True
        case Unary() | Binary() | Math() | Cast() | Bitcast() | Select() | Local():
            return all(reads_elementwise(child, name) for child in _operands(e))
    return not mentions(e, name)


def boundaries(e: Expr, lane_exchange: Callable[[Intrinsic], bool]) -> Iterator[Expr]:
    """The steps of `e` in evaluation order that end an elementwise expression: a reduction, a transpose, an atomic, a
    fragment or a relayout, or an intrinsic that `lane_exchange` names reads or writes elements other than the one it is
    evaluated at, so it needs a region of its own."""
    if isinstance(e, Reduce | Transpose | Atomic | FragmentRead | FromFragment | Relayout) or (
        isinstance(e, Intrinsic) and lane_exchange(e)
    ):
        yield e
    for child in _operands(e):
        yield from boundaries(child, lane_exchange)


def first_boundary(e: Expr, lane_exchange: Callable[[Intrinsic], bool]) -> Expr | None:
    """The first of `boundaries(e, lane_exchange)`, the step a `@fused` helper refuses."""
    return next(boundaries(e, lane_exchange), None)


def describe(step: Stmt | Expr) -> str:
    """The step a refusal or a region row names, by what it does to the elements it reads or writes."""
    match step:
        case Reduce(op=op):
            return f"the reduction `{op}`"
        case Transpose():
            return "the transpose"
        case FragmentRead():
            return "the fragment read"
        case FromFragment():
            return "the fragment write"
        case Relayout():
            return "the relayout"
        case Atomic(op=op):
            return f"the atomic `{op}`"
        case Intrinsic(name=name):
            return f"the collective `{name}`"
        case Accumulate():
            return "the matrix product"
        case Store():
            return "a store"
        case Sync():
            return "a barrier"
        case For() | While():
            return "a loop"
        case _:
            return "a statement"


def substitute(e: Expr, name: str, value: Expr) -> Expr:
    """`e` with each read of the tile `name` replaced by `value`. A local of the same name shadows it in its body."""
    match e:
        case Var(name=found) if found == name:
            return value
        case Local(name=found, value=bound) if found == name:
            return replace(e, value=substitute(bound, name, value))
    return _mapped(e, lambda child: substitute(child, name, value))


def substitute_statements(body: Sequence[Stmt], name: str, value: Expr) -> list[Stmt]:
    """The statements `body` with each read of the tile `name` replaced by `value`, as `substitute` does."""
    return [_mapped(s, lambda child: substitute(child, name, value)) for s in body]


def ring_reads(body: Sequence[Stmt], copies: Sequence[CopyIssue]) -> list[Stmt]:
    """The statements `body` with each load of a copy's source replaced by a `RingRead` of that copy."""
    return [_mapped(s, lambda child: _ring_read(child, copies)) for s in body]


def _ring_read(e: Expr, copies: Sequence[CopyIssue]) -> Expr:
    if isinstance(e, TileLoad) and not isinstance(e, RingRead):
        for copy in copies:
            if copy.source == e:
                return RingRead(
                    e.type,
                    tensor=e.tensor,
                    slices=e.slices,
                    buffer=copy.buffer,
                    stage=copy.stage,
                    generation=copy.generation,
                    span=e.span,
                )
    return _mapped(e, lambda child: _ring_read(child, copies))


def inlined(e: Expr) -> Expr:
    """`e` with every local replaced by its value: the same lanes and bits, computed again where it is read."""
    if isinstance(e, Local):
        return inlined(substitute(e.body, e.name, inlined(e.value)))
    return _mapped(e, inlined)


def qualified(path: tuple[str, ...]) -> str:
    """The flat name of a parameter or a struct field: its path joined by dots, so `spans.starts` and `tiles.starts`
    are two parameters of one kernel."""
    return ".".join(path)


def slots(name: str, type: ParamType) -> list[Slot]:
    """The flat C fields of one parameter, in declaration order, each named by its qualified path."""
    match type:
        case Dtype(part=Dtype()):  # no C call passes a pair alike, so it is its first part, then the other
            return [Slot(qualified((name, part)), part_of(type), "scalar") for part in type.parts]
        case Dtype():
            return [Slot(name, type, "scalar")]
        case TensorType():
            return [
                Slot(name, type.dtype, "ptr"),
                *(Slot(f"{name}_n{a}", I64, "dim") for a in range(type.rank)),
                *(Slot(f"{name}_s{a}", I64, "stride") for a in range(type.rank)),
                Slot(f"{name}_off", I64, "offset"),
            ]
        case StructType():
            return [
                slot
                for field_name, field_type in type.fields
                for slot in slots(qualified((name, field_name)), field_type)
            ]
