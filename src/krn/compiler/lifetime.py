from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import replace
from functools import partial
from math import lcm

from .._internals.dataclass import node
from ..errors import CaptureError, Span
from ..frontend.memory import Space
from .dtypes import Dtype
from .ir import (
    Accumulate,
    Assign,
    Atomic,
    Binary,
    Cast,
    Const,
    Expr,
    For,
    If,
    Intrinsic,
    Kernel,
    Load,
    Node,
    Op,
    Stmt,
    Store,
    Sync,
    TensorRef,
    TileAssign,
    TileLoad,
    TileStore,
    Var,
    While,
    WholeWarps,
)
from .signature import collective
from .validity import children, walk


def block_barrier(name: str) -> bool:
    """Whether a call of `name` is a barrier of a block or grid, which every thread of the group must reach."""
    return name.startswith(("block.", "grid.")) and collective(name)


OWN_ELEMENT = frozenset({"block.thread_rank", "grid.thread_rank", "thread.index.x"})


@node
class OwnedRow:
    """A thread owns the same aligned row in every block-sized panel."""

    width: int


@node
class OwnedColumn:
    """A thread owns one column of its aligned square in every block-sized panel."""

    width: int


type Element = tuple[Expr, ...] | OwnedColumn | OwnedRow
type Elements = dict[Element | None, Span | None]
type Accesses = dict[str, Elements]


class LifetimeError(RuntimeError):
    """A shared buffer is used outside the window its copies and barriers allow."""


class SharedLedger:
    """The state of each shared buffer: the elements read, stored and updated since the last barrier. `None` names an
    element no thread can be sure is its own."""

    def __init__(self) -> None:
        self._reads: Accesses = {}
        self._stored: Accesses = {}
        self._updated: Accesses = {}
        self._tile: int | None = None

    def fork(self) -> SharedLedger:
        """A copy of this state, for an arm of a branch to run on."""
        arm = SharedLedger()
        arm._reads, arm._stored, arm._updated = map(_copied, self._accesses())
        arm._tile = self._tile
        return arm

    def join(self, arm: SharedLedger) -> None:
        """Merge the state of an arm into this one: a buffer read, stored or updated in either stays so."""
        for accesses, other in zip(self._accesses(), arm._accesses(), strict=True):
            _merged(accesses, other)
        self._tile = self._tile if self._tile == arm._tile else None

    def store(self, buffer: str, element: Element | None, span: Span | None = None) -> None:
        """Write `element` of `buffer` directly, once the readers and writers since the last barrier are ordered. `span`
        is the write's source position, named by a refusal."""
        self._refill(buffer, element, span)
        if conflicts := self._unordered_writes(buffer, element):
            raise _race(
                buffer, "is written after a write that no barrier orders", ("write", conflicts[0]), ("write", span)
            )
        self._stored.setdefault(buffer, {})[element] = span

    def update(self, buffer: str, element: Element | None, span: Span | None = None) -> None:
        """Atomically update `element` of `buffer`. An update is ordered against reads and plain stores only, since
        updates to one element commute."""
        self._refill(buffer, element, span)
        if conflicts := _unordered(self._stored.get(buffer), element):
            raise _race(
                buffer, "is updated after a store that no barrier orders", ("store", conflicts[0]), ("update", span)
            )
        self._updated.setdefault(buffer, {})[element] = span

    def tile_barrier(self, width: int) -> None:
        """A barrier over each aligned tile of `width` lanes. It orders the writes of a tile's lanes before reads of
        that tile's elements only when every write since the last barrier was a thread's own element."""
        writes = (*self._stored.values(), *self._updated.values())
        self._tile = width if all(isinstance(e, tuple) for elements in writes for e in elements) else None

    def read(self, buffer: str, element: Element | None, span: Span | None = None, tile: int | None = None) -> None:
        """Read `element` of `buffer`."""
        fenced = tile is not None and tile == self._tile
        if not fenced and (conflicts := self._unordered_writes(buffer, element)):
            raise _race(
                buffer,
                "is read after a write that no barrier orders",
                ("write", conflicts[0]),
                ("read", span),
                tail=", or read the element this thread wrote",
            )
        self._reads.setdefault(buffer, {})[element] = span

    def barrier(self) -> None:
        """Every reader has passed the barrier, and every write is visible to the block, so both are cleared."""
        for accesses in self._accesses():
            accesses.clear()
        self._tile = None

    def _accesses(self) -> tuple[Accesses, Accesses, Accesses]:
        return self._reads, self._stored, self._updated

    def _unordered_writes(self, buffer: str, element: Element | None) -> list[Span | None]:
        """The spans of the stores and updates since the last barrier that are unordered against `element`."""
        return _unordered(self._stored.get(buffer), element) + _unordered(self._updated.get(buffer), element)

    def _refill(self, buffer: str, element: Element | None, span: Span | None = None) -> None:
        if conflicts := _unordered(self._reads.get(buffer), element):
            raise _race(
                buffer, "is refilled before its readers passed a barrier", ("read", conflicts[0]), ("write", span)
            )
        self._tile = None


def _copied(accesses: Accesses) -> Accesses:
    return {buffer: dict(elements) for buffer, elements in accesses.items()}


def _merged(into: Accesses, other: Accesses) -> None:
    for buffer, elements in other.items():
        into.setdefault(buffer, {}).update(elements)


def _unordered(accesses: Elements | None, element: Element | None) -> list[Span | None]:
    """The spans of the accesses since the last barrier that are unordered against an access to `element`. Only the same
    own element is ordered without one, since each thread touches its own element alone."""
    return [span for other, span in (accesses or {}).items() if element is None or other != element]


def _race(
    buffer: str, breaks: str, earlier: tuple[str, Span | None], later: tuple[str, Span | None], tail: str = ""
) -> LifetimeError:
    """The refusal of two unordered accesses to `buffer`: the rule broken, the barrier that orders them, and both
    accesses by kind and line. An access without a span is named as an unknown line."""
    (first, first_at), (second, second_at) = earlier, later
    return LifetimeError(
        f"buffer {buffer!r} {breaks}; barrier first{tail}: add block.sync() between the {first} at {_line(first_at)} "
        f"and the {second} at {_line(second_at)}"
    )


def _line(span: Span | None) -> str:
    return f"line {span.line}" if span else "an unknown line"


def check_shared_lifetime(kernel: Kernel, names: dict[tuple[str, ...], str]) -> None:
    """Raise CaptureError at the first access that breaks the window of a block-shared array, reading the body in
    order. An array is named by the variable it is bound to (`names`); one never bound is named by its allocation."""
    labels = {
        ref.path: names.get(ref.path, f"shared array {number}") for number, ref in enumerate(kernel.shared, start=1)
    }
    _Drive(labels, _owned(kernel.body)).block(kernel.body, SharedLedger())


def whole_groups(kernel: Kernel) -> Kernel:
    """`kernel`, whose launch takes whole groups where its threads write columns of their squares (`OwnedColumn`): the
    rows of a partial group would reach into the next panel."""
    own = _owned(kernel.body)
    elements = [_element(each.index, own) for each in walk(kernel.body) if isinstance(each, Store)]
    widths = {element.width for element in elements if isinstance(element, OwnedColumn)}
    if not widths:
        return kernel
    lanes = lcm(*widths, 1 if kernel.whole_warps is None else kernel.whole_warps.lanes)
    return replace(kernel, whole_warps=WholeWarps(kernel.arch, lanes))


def _owned(body: tuple[Stmt, ...]) -> dict[str, Intrinsic]:
    """The locals assigned exactly once, to a thread's own element, with the thread's index: such a local holds the same
    element in its thread for the whole kernel, so it names one element for that thread alone."""
    writes: Counter[str] = Counter()
    own: dict[str, Intrinsic] = {}
    for statement in walk(body):
        match statement:
            case Assign(var=var, value=value):
                writes[var.name] += 1
                if (owner := _owner(value, {})) is not None:
                    own[var.name] = owner
            case TileAssign(var=var) | For(var=var):
                writes[var.name] += 1
            case Accumulate(acc=acc):
                writes[acc.name] += 1
    return {name: value for name, value in own.items() if writes[name] == 1}


def _owner(e: Expr, own: dict[str, Intrinsic]) -> Intrinsic | None:
    """The thread whose element `e` names in every round, or None when another thread may name it: a thread's own index,
    a local that holds one, or the block rank plus a multiple of the block's thread count. A conversion to 32 bits or
    more keeps an index."""
    match _unconverted(e):
        case Var(name=name) if name in own:
            return own[name]
        case Intrinsic(name=name) as index if name in OWN_ELEMENT:
            return index
        case Binary(op=Op.ADD, lhs=lhs, rhs=rhs):
            for rank, width in ((lhs, rhs), (rhs, lhs)):
                owner = _owner(rank, own)
                if owner is not None and owner.name == "block.thread_rank" and _whole_widths(width):
                    return owner
    return None


def _whole_widths(e: Expr) -> bool:
    """Whether `e` is an integer times the block's thread count."""
    return (
        isinstance(e, Binary)
        and e.op is Op.MUL
        and any(
            isinstance(side, Intrinsic) and side.name == "block.num_threads"
            for side in map(_unconverted, (e.lhs, e.rhs))
        )
    )


def _unconverted(e: Expr) -> Expr:
    """`e` without its conversions to integers of 32 bits or more, which keep an index; a narrower one may wrap it."""
    match e:
        case Cast(type=Dtype() as to, operand=operand) if to.is_int and to.bits >= 32:
            return _unconverted(operand)
        case _:
            return e


def _owned_row(index: Expr, own: dict[str, Intrinsic]) -> OwnedRow | None:
    """Recognize (rank + panel * block size) * width + column for disjoint contiguous rows."""
    column = 0
    if isinstance(index, Binary) and index.op is Op.ADD and isinstance(index.rhs, Const):
        column = int(index.rhs.value)
        index = index.lhs
    match index:
        case Binary(op=Op.MUL, lhs=row, rhs=Const(value=int(width))) if 0 <= column < width <= 128:
            return OwnedRow(width) if _ranked(row, own) else None
    return None


def _owned_column(index: Expr, own: dict[str, Intrinsic]) -> OwnedColumn | None:
    """Recognize (rank // width * width + row + panel * block size) * width + rank % width: the threads of an aligned
    group each write a column of their square."""
    match index:
        case Binary(
            op=Op.ADD,
            lhs=Binary(op=Op.MUL, lhs=row, rhs=Const(value=int(width))),
            rhs=Binary(op=Op.MOD, lhs=rank, rhs=Const(value=int(modulus))),
        ) if width == modulus and _ranked(rank, own):
            if isinstance(row, Binary) and row.op is Op.ADD and _whole_widths(row.rhs):
                row = row.lhs
            if isinstance(row, Binary) and row.op is Op.ADD and isinstance(row.rhs, Const):
                row = row.lhs if 0 <= int(row.rhs.value) < width else row
            match row:
                case Binary(
                    op=Op.MUL,
                    lhs=Binary(op=Op.DIV, lhs=first, rhs=Const(value=int(group))),
                    rhs=Const(value=int(times)),
                ) if group == times == width and _ranked(first, own):
                    return OwnedColumn(width)
    return None


def _ranked(e: Expr, own: dict[str, Intrinsic]) -> bool:
    """Whether `e` names the thread's own element by its rank in the block."""
    owner = _owner(e, own)
    return owner is not None and owner.name == "block.thread_rank"


def _element(index: tuple[Expr, ...], own: dict[str, Intrinsic]) -> Element | None:
    """Return an ownership key only when threads cannot touch each other's locations."""
    if len(index) == 1 and (part := _owned_row(index[0], own) or _owned_column(index[0], own)) is not None:
        return part
    parts: list[Expr] = []
    for e in index:
        if isinstance(e, Const):
            parts.append(e)
        elif (owner := _owner(e, own)) is not None:
            parts.append(owner)
        else:
            return None
    return tuple(parts) if any(isinstance(part, Intrinsic) for part in parts) else None


def _tile_local(index: tuple[Expr, ...], own: dict[str, Intrinsic]) -> int | None:
    """The width W of the aligned tile that a one-dimensional index names inside, when the index is a thread's tile base
    `owner // W * W` plus a rank `r % W`: the element is then the own element of a lane of the reader's tile."""
    match index:
        case (Binary(op=Op.ADD, lhs=lhs, rhs=rhs),):
            for base, rank in ((lhs, rhs), (rhs, lhs)):
                match rank:
                    case Binary(op=Op.MOD, rhs=Const(value=int(modulus))) if _tile_base(base, own) == modulus:
                        return modulus
    return None


def _tile_base(e: Expr, own: dict[str, Intrinsic]) -> int | None:
    """The width W when `e` is `owner // W * W` for a thread's own index, the first lane of its aligned tile."""
    match e:
        case Binary(
            op=Op.MUL, lhs=Binary(op=Op.DIV, lhs=owner, rhs=Const(value=int(width))), rhs=Const(value=int(times))
        ):
            return width if width == times and _owner(owner, own) is not None else None
    return None


@node
class _Drive:
    """Runs a SharedLedger over a body in source order: a load reads, a store or an atomic update refills, a barrier
    clears the readers and the writes."""

    labels: dict[tuple[str, ...], str]
    own: dict[str, Intrinsic]

    def block(self, body: tuple[Stmt, ...], ledger: SharedLedger) -> None:
        for statement in body:
            self.statement(statement, ledger)

    def statement(self, statement: Stmt, ledger: SharedLedger) -> None:
        match statement:
            case Store(tensor=ref, index=index, value=value):
                self.evaluate((*index, value), ledger)
                self.access(ref, statement, _element(index, self.own), ledger.store)
            case TileStore(tensor=ref, slices=slices, value=value):
                self.evaluate((*slices, value), ledger)
                self.access(ref, statement, None, ledger.store)
            case Sync():
                ledger.barrier()
            case If(cond=cond, then=then, orelse=orelse):
                self.evaluate((cond,), ledger)
                arm = ledger.fork()
                self.block(then, ledger)
                arm.join(ledger)
                self.block(orelse, arm)
                ledger.join(arm)
            case For(lo=lo, hi=hi, body=body):
                self.evaluate((lo, hi), ledger)
                self.repeat(body, (), ledger)
            case While(cond=cond, body=body):
                self.repeat(body, (cond,), ledger)
            case _:
                self.evaluate(tuple(children(statement)), ledger)

    def repeat(self, body: tuple[Stmt, ...], conditions: tuple[Expr, ...], ledger: SharedLedger) -> None:
        """A loop body runs twice in order, so a read at its end meets a refill at the start of the next iteration."""
        for _ in range(2):
            self.evaluate(conditions, ledger)
            self.block(body, ledger)

    def evaluate(self, expressions: Iterable[Expr], ledger: SharedLedger) -> None:
        """The reads, updates and barriers inside each expression, operands before the operation they feed."""
        for expression in expressions:
            self.evaluate(tuple(children(expression)), ledger)
            match expression:
                case Load(tensor=ref, index=index):
                    tile = _tile_local(index, self.own)
                    self.access(ref, expression, _element(index, self.own), partial(ledger.read, tile=tile))
                case TileLoad(tensor=ref):
                    self.access(ref, expression, None, ledger.read)
                case Atomic(tensor=ref, index=index):
                    self.access(ref, expression, _element(index, self.own), ledger.update)
                case Intrinsic(name="warp.sync", args=(_, Const(value=int(width)))):
                    ledger.tile_barrier(width)
                case Intrinsic(name=name) if block_barrier(name):
                    ledger.barrier()

    def access(
        self,
        ref: TensorRef,
        node: Node,
        element: Element | None,
        action: Callable[[str, Element | None, Span], None],
    ) -> None:
        """Run one access to a shared array through the ledger; a refusal is reported at the node that makes it."""
        if ref.space is not Space.SHARED:
            return
        try:
            action(self.labels[ref.path], element, node.span)
        except LifetimeError as error:
            raise CaptureError(node.span, str(error)) from None
