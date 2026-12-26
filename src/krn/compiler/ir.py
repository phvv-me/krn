from collections.abc import Callable, Iterator, Mapping, Sequence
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

if TYPE_CHECKING:
    from ..exceptions import ProgramErrors, RaiseSite


class Op(StrEnum):
    """Integer `DIV` is floor division, as Python's `//`, and on floats it is true division.

    Integer `+`, `-`, `*`, negation and `<<` wrap modulo 2**bits, and a shift count at or past the width gives zero (the
    sign for a signed `>>`)."""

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
    WADD = "wrapping_add"
    WSUB = "wrapping_sub"
    WMUL = "wrapping_mul"
    MUL_OVERFLOWS = auto()


class Fn(StrEnum):
    """The elementwise functions the IR holds as one node: libm-style ones and `COMPLEX_FUNCTIONS`.

    The activations and clip are operations of `krn.math`, written in krn."""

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
    COMPLEX = auto()
    REAL = auto()
    IMAG = auto()
    CONJ = auto()


COMPLEX_FUNCTIONS = frozenset({Fn.COMPLEX, Fn.REAL, Fn.IMAG, Fn.CONJ})
LIBM_PREFIX = "libm."
TABLE_PREFIX = "table."
APPROXIMATE = ("amd.fast_", "apple.fast_", "nv.fast_")
LANEWISE = (LIBM_PREFIX, TABLE_PREFIX, "header.", *APPROXIMATE)


class Reduction(StrEnum):
    MAX = auto()
    MIN = auto()
    SUM = auto()
    PROD = auto()
    COUNT = auto()


class Serves(StrEnum):
    """The operation that a `count` divides, which a check over its empty rows names."""

    MEAN = auto()


@node
class TileType:
    """A tile of `dtype` and `shape`, its elements held in a block under `layout`, cyclic by default."""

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
    storage: str = "dense"


@node
class StructType:
    """The runtime fields of a struct. Fields typed `Const[...]` are folded at capture and are not here."""

    name: str
    fields: tuple[tuple[str, ParamType], ...]
    logical: TensorType | None = None


type ValueType = Dtype | TileType | SliceType
type ParamType = Dtype | TensorType | StructType


@node
class TensorRef:
    path: tuple[str, ...]
    type: TensorType
    extent: int = 0
    span: Span | None = field(default=None, compare=False)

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
    argument: str | None = field(default=None, compare=False)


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
class Part(Expr):
    """Result `index` of the `count` that the instruction `call` returns at once, as registers.

    Part 0 runs the instruction, and the parts after it, read next in the same block, take its other results."""

    call: Intrinsic
    index: int
    count: int


@node
class Atomic(Expr):
    """`atomic.<op>(tensor, index, value)`: the value of the element before the update."""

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
    """Whether `e` computes each element from its own lane's values, as `Math` and `LANEWISE` do."""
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
    """The low bits of an integer in another integer type, as every conversion of the program takes.

    It is a `Cast` for every pass that walks conversions, and differs only in that it never raises."""


@node
class Bitcast(Expr):
    """The bits of the operand read as another type of the same width, with no value converted.

    It is not a `Cast`, since a pass that walks conversions must not see it as one."""

    operand: Expr


@node
class Select(Expr):
    cond: Expr
    then: Expr
    orelse: Expr


@node
class Transpose(Expr):
    """A matrix tile with its axes swapped: element (i, j) is element (j, i) of the operand."""

    operand: Expr


@node
class ScaledTile(Expr):
    """A matrix tile of narrow float codes with a scale for each run of its columns.

    Element (i, j) is `codes[i, j] * scales[i, j // block]`, where `block` is the codes' columns over the scales'. Only
    the operand of a product the matrix unit multiplies in block-scaled form."""

    codes: Expr
    scales: Expr


class ScanOp(StrEnum):
    """The combination a `Scan` runs: a sum or a product (min and max come later)."""

    ADD = auto()
    MUL = auto()


@node
class Scan(Expr):
    """The running combination `op` of `operand` along `axis` of a tile, from the identity of `op`.

    Element i combines elements 0 to i of the operand, and with `exclusive` elements 0 to i-1."""

    operand: Expr
    axis: int
    op: ScanOp
    exclusive: bool


@node
class Reverse(Expr):
    """A rank-2 tile with the order of its elements reversed along `axis`."""

    operand: Expr
    axis: int
    refusal: str | None = field(default=None, compare=False)


@node
class Arange(Expr):
    """The integers along one axis of a tile: an element is `start` plus its index on `axis`."""

    axis: int
    start: Expr


@node
class SliceExpr(Expr):
    """The half-open range [start, start + extent) of one axis, read every `step`-th place from `start`.

    A squeezed axis is one scalar index: it addresses the tensor but is not an axis of the tile, so its extent is 1 and
    the tile type leaves it out. A `step` below 0 reads backward, and `stop` counts the lanes that are valid."""

    start: Expr
    squeeze: bool = False
    stop: Expr | None = None
    inside: bool = False
    step: int = 1

    @property
    def extent(self) -> int:
        return self.type.extent if isinstance(self.type, SliceType) else 0


@node
class TileLoad(Expr):
    """A tile read. Elements outside the tensor read as zero and are invalid lanes (see `validity`)."""

    tensor: TensorRef
    slices: tuple[SliceExpr, ...]


@node
class HeldLoad(TileLoad):
    """A tile read where it is written and kept by each thread in its registers, unlike a `TileLoad`.

    So the reads of several steps are in flight together."""


@node
class Fill(Expr):
    """The tile whose every element is `value`, in registers or in shared memory.

    The block fills a shared buffer before a uniform barrier, so every thread reads what any thread wrote."""

    value: Expr
    space: Space = Space.REGISTERS


@node
class Reduce(Expr):
    """A reduction of `operand` along `axis`, folded in `acc` and rounded to the node's type once.

    Capture types the operand in `acc`; `count` folds int32 and ignores the operand's type."""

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


@node
class Blocked(Expr):
    """A block template (`frontend/blocks.py`) applied to each block of `operand`.

    `block`, `step` and `dilation` hold one integer per axis. The type is one element per block for a reduction, and the
    operand's shape for a template that keeps it."""

    template: str
    operand: Expr
    block: tuple[int, ...]
    step: tuple[int, ...]
    dilation: tuple[int, ...]


@node
class Pad(Expr):
    """`pad[before, after](fill)`: every axis grows by `before` and `after` lanes that hold `fill`.

    So does a lane that is invalid in the operand, so the padded tile has no invalid lane."""

    operand: Expr
    before: int
    after: int
    fill: int | float


@node
class Reshape(Expr):
    """The operand's elements in row-major order under the new shape, valid only where all of them are."""

    operand: Expr


@node
class Conv(Expr):
    """`conv[k0, k1](w)`: each valid window of the operand summed against `weight` in float32.

    A window of `block` lanes with an invalid lane is invalid; a lane of `weight` outside its tensor adds zero."""

    operand: Expr
    weight: Expr
    block: tuple[int, ...]


@node
class FragmentRead(Expr):
    """The element of `tile` that `layout` places at a lane's own (lane, `register`)."""

    tile: Expr
    register: int
    layout: Layout


@node
class FromFragment(Expr):
    """The tile whose element at each lane's (lane, register) of `layout` is `values[register]`.

    It is the inverse of `FragmentRead`. Each lane writes only its own elements, so it needs no barrier."""

    values: tuple[Expr, ...]
    layout: Layout


@node
class Relayout(Expr):
    """`operand`, held under the layout `source`, read under `layout`.

    An element that changes lane is exchanged through shared memory between two barriers that this node carries."""

    operand: Expr
    source: Layout
    layout: Layout


@node
class Local(Expr):
    """A helper's tile argument used more than once, read as `Var(name)` in `body`.

    `value` is evaluated once for each element, where the body reads it, so no buffer or barrier stages it."""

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
    fit: bool = False


@node
class While(Node):
    """A loop with a condition tested before each pass; `items` names the index of a loop over `items`."""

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
    """An intrinsic or an atomic called for its effect: a fence, a barrier, an update read by nobody."""

    value: Expr


@node
class Breakpoint(Node):
    """`breakpoint()` in the kernel body."""


@node
class Print(Node):
    """`print(...)` in the kernel body: literal text and values, separated by spaces, ended by a newline."""

    parts: tuple[str | Expr, ...]


class Chain(StrEnum):
    """How a raised error links to the one its handler was handling: as context, as cause, or not."""

    CONTEXT = auto()
    CAUSE = auto()
    NONE = auto()


@node
class Raise(Node):
    """`raise C(args)` in the kernel body: the site it names, and one value per scalar slot, in order."""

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
    """`try` with its handlers, `orelse`, which runs when the body raises nothing, and `final`, always."""

    body: tuple[Stmt, ...]
    handlers: tuple[Handler, ...]
    orelse: tuple[Stmt, ...]
    final: tuple[Stmt, ...]


@node
class Reraise(Node):
    """A bare `raise`, or `raise e` of a handler: the error of the handler `depth` levels out."""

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
    """One axis of the work of a kernel: its `items(n)` loops and `block.tile(...)` slices."""

    grid: str
    tile: int
    extents: tuple[Expr, ...]
    strided: bool = False
    counts: tuple[Expr, ...] = ()
    run: int = 1
    apart: bool = False
    component_extents: tuple[tuple[Expr, ...], ...] = ()


@value
class Handle:
    """A launch-planned global array that the kernel returns, one storage for `name` and `aliases`.

    The host allocates it once per launch and the body fills it."""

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
    """A tensor that a function reaches without being passed it, by a name of a scope or a struct field."""

    path: tuple[str, ...]
    type: TensorType
    access: Access


@node
class Step:
    """A method of a fluent chain as written, `exp` or `exp_`, whose span names the method."""

    name: str
    span: Span


@node
class Route:
    """One operation call as the lowering table routes it on this target.

    `native` when a printed name is emitted, `built` when a row builds IR for the printer to spell, `composed` when a
    body of krn code is expanded, and `widened` when a half precision call is computed in f32 and rounded once."""

    name: str
    kind: str
    text: str
    span: Span


@node
class WholeWarps:
    """The warp width a block collective of the body reads its slots by.

    A block of threads that is not a multiple of `lanes` on `target` ends in a partial warp, which the collective cannot
    read, so the launch refuses it."""

    target: str
    lanes: int


@node
class SingleBlock:
    """A whole-tensor reduction of the body, whose elements one block must cover, all `size` of them.

    A max or min of no elements has no value, so a launch refuses it."""

    reduction: str
    size: Expr
    span: Span
    canonical: bool = False
    staged: int = 0


@node
class Facts:
    """What the specialization key says of one launch tensor, which the passes may rely on.

    unit: the axis it steps one element along, if any.
    narrow: whether a 32-bit offset reaches every element.
    filled: whether it holds an element.
    extents: the axes whose extent a constant place of the kernel read, each with that extent."""

    name: str
    unit: int | None
    narrow: bool
    filled: bool = False
    extents: tuple[tuple[int, int], ...] = ()


@node
class EntryCheck:
    """A check at the start of a kernel of lengths and integer arguments alone, which the host makes.

    cond: holds where the check fails. raised: what it then raises, one of the program's `errors`."""

    cond: Expr
    raised: Raise
    errors: ProgramErrors


@node
class Kernel:
    name: str
    params: tuple[tuple[str, ParamType], ...]
    locals: tuple[Var, ...]
    tiles: tuple[Var, ...]
    shared: tuple[TensorRef, ...]
    body: tuple[Stmt, ...]
    written: frozenset[tuple[str, ...]]
    tiled: bool
    span: Span
    space: tuple[Axis, ...] = ()
    cooperative: bool = False
    contract: NumericContract = field(default_factory=NumericContract)
    outputs: tuple[Handle, ...] = ()
    workspaces: tuple[tuple[str, ParamType], ...] = ()
    returns: tuple[str, ...] = ()
    errors: ProgramErrors | None = None
    captures: tuple[Capture, ...] = field(default=(), compare=False)
    steps: tuple[Step, ...] = field(default=(), compare=False)
    routes: tuple[Route, ...] = field(default=(), compare=False)
    whole_warps: WholeWarps | None = field(default=None, compare=False)
    single_block: SingleBlock | None = field(default=None, compare=False)
    arch: str = "sm_89"
    dense: frozenset[str] = frozenset()
    adopted: tuple[tuple[str, Dtype], ...] = ()
    facts: tuple[Facts, ...] = ()
    checks: tuple[EntryCheck, ...] = ()

    @property
    def abi(self) -> tuple[tuple[str, ParamType], ...]:
        """What the compiled function takes: the call's arguments, the returned arrays, a phase's workspaces."""
        returned = ((handle.name, TensorType(handle.dtype, len(handle.shape))) for handle in self.outputs)
        return (*self.params, *returned, *self.workspaces)

    @property
    def can_fail(self) -> bool:
        """Whether a lane can end in a failure, so that a launch of this kernel needs an error buffer."""
        return self.errors is not None

    @property
    def writes(self) -> tuple[int, ...]:
        """The places in `abi` of what a launch writes: parameters stored to and returned arrays."""
        names = {path[0] for path in self.written} | {handle.name for handle in self.outputs}
        return tuple(index for index, (name, _) in enumerate(self.abi) if name in names)

    def __post_init__(self) -> None:
        """Refuse a returned array under the name of scratch, which ends with the launch, or of a parameter."""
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


def mapped[N: Node](node: N, step: Callable[[Expr], Expr]) -> N:
    """`node` with `step` applied to each expression it holds, inside its other nodes too."""
    changes: dict[str, Node | tuple[Node | str, ...]] = {}
    for item in fields(node):
        value = getattr(node, item.name)
        if isinstance(value, Expr):
            changes[item.name] = step(value)
        elif isinstance(value, Node):
            changes[item.name] = mapped(value, step)
        elif isinstance(value, tuple) and any(isinstance(v, Node) for v in value):
            changes[item.name] = tuple(
                step(v) if isinstance(v, Expr) else mapped(v, step) if isinstance(v, Node) else v for v in value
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
    """Whether every read of the tile `name` in `e` happens at the element `e` is evaluated at.

    A reduction, a transpose or any other step that reads its operand at other indices is not."""
    match e:
        case Var():
            return True
        case Unary() | Binary() | Math() | Cast() | Bitcast() | Select() | Local():
            return all(reads_elementwise(child, name) for child in _operands(e))
    return not mentions(e, name)


def boundaries(e: Expr, lane_exchange: Callable[[Intrinsic], bool]) -> Iterator[Expr]:
    """The steps of `e` in evaluation order that end an elementwise expression.

    Each reads or writes elements other than the one it is evaluated at, so it needs a region of its own, and
    `lane_exchange` names the intrinsics that do."""
    if isinstance(e, Reduce | Transpose | Atomic | FragmentRead | FromFragment | Relayout) or (
        isinstance(e, Intrinsic) and lane_exchange(e)
    ):
        yield e
    for child in _operands(e):
        yield from boundaries(child, lane_exchange)


def first_boundary(e: Expr, lane_exchange: Callable[[Intrinsic], bool]) -> Expr | None:
    """The first of `boundaries(e, lane_exchange)`, the step a `@fused` helper refuses."""
    return next(boundaries(e, lane_exchange), None)


DESCRIPTIONS: Mapping[type[Node], str] = {
    Accumulate: "the matrix product",
    For: "a loop",
    FragmentRead: "the fragment read",
    FromFragment: "the fragment write",
    Relayout: "the relayout",
    Store: "a store",
    Sync: "a barrier",
    Transpose: "the transpose",
    While: "a loop",
}


def describe(step: Stmt | Expr) -> str:
    """The step a refusal or a region row names, by what it does to the elements it reads or writes."""
    match step:
        case Reduce(op=op):
            return f"the reduction `{op}`"
        case Atomic(op=op):
            return f"the atomic `{op}`"
        case Intrinsic(name=name):
            return f"the collective `{name}`"
    return DESCRIPTIONS.get(type(step), "a statement")


def substitute(e: Expr, name: str, value: Expr) -> Expr:
    """`e` with each read of the tile `name` replaced by `value`, but not of a local of that name."""
    match e:
        case Var(name=found) if found == name:
            return value
        case Local(name=found, value=bound) if found == name:
            return replace(e, value=substitute(bound, name, value))
    return mapped(e, lambda child: substitute(child, name, value))


def substitute_statements(body: Sequence[Stmt], name: str, value: Expr) -> list[Stmt]:
    """The statements `body` with each read of the tile `name` replaced by `value`, as `substitute` does."""
    return [mapped(s, lambda child: substitute(child, name, value)) for s in body]


def swapped(body: Sequence[Stmt], swaps: Sequence[tuple[Expr, Expr]]) -> list[Stmt]:
    """The statements `body` with each expression equal to the first of a pair replaced by its second."""

    def step(e: Expr) -> Expr:
        return next((new for old, new in swaps if e == old), None) or mapped(e, step)

    return [mapped(s, step) for s in body]


def inlined(e: Expr) -> Expr:
    """`e` with every local replaced by its value, computed again where it is read.

    A shared part stays shared."""
    done: dict[int, tuple[Expr, Expr]] = {}

    def step(each: Expr) -> Expr:
        if id(each) not in done:
            made = step(substitute(each.body, each.name, step(each.value))) if isinstance(each, Local) else None
            done[id(each)] = each, made or mapped(each, step)
        return done[id(each)][1]

    return step(e)


def qualified(path: tuple[str, ...]) -> str:
    """The flat name of a parameter or a struct field, its path joined by dots, as `spans.starts`."""
    return ".".join(path)


def ascii_name(name: str) -> str:
    """A name in compiled code, where a device reads ASCII alone: `Γ` is `_u0393`."""
    return name.encode("ascii", "backslashreplace").decode().replace("\\", "_")


def slots(name: str, type: ParamType) -> list[Slot]:
    """The flat C fields of one parameter, in declaration order, each named by its qualified path."""
    match type:
        case Dtype(part=Dtype()):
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
