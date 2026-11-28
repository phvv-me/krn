"""The operation core: one table per operation function, resolved from a full signature key.

An operation is a function with a generic body (`@operation`) or with none (`@declaration`). Rows refine it:
`add_row` gives a typed body for targets, a minimum, requirements, operand types, a result or a reproducibility
mode; `refuse` gives an explicit refusal with its way out; `native` gives a printed name per dialect and operand types;
`only` makes a table vendor-only. The directives `missing`, `numerics`, `work` and `Family` state facts of the table.

`resolve` picks the row of highest rank, compared as a tuple: the MRO depth of the most derived target class, then the
required features, then the arch minimum by value, then the bound type parameters, then the reproducibility modes a row
is restricted to. Two rows of equal rank that could match one signature raise `AmbiguousLowering` at registration, never
at a call. Every write to a table bumps its
version and the generation, and clears the resolution cache, so a key never returns a stale lowering. A capture records
the versions of the tables it consulted (`recording`), and a cached capture or plan is reused only while they hold.

A body is identified by its function object: the capture resolves each callee in the caller's namespace (see
`operation_source.function_named`), so an alias, a renamed import, a factory closure and an attribute reach the row of
the function they name. A body records the digest of every source it reaches at registration, and `verify` refuses a
body whose source changed since, once per capture.

A row lowers in one of five ways: a body is expanded, a printed name becomes the `Intrinsic` node of that name, which
the printer spells per dialect, a `compose` row builds the IR itself from the operands, a `compose_aligned` row builds
it from one operand per argument (None where the call leaves one out), or a refusal names its way out. An operation
may declare a default for a parameter per target (`defaults`), so every row receives concrete operands. The flags a
printed name carries (`collective`, `impure`) and the names rows print are indexed here, so the passes and admission
read them from the operation that prints a name. The `FloatFamily` of the float functions refuses a half-precision
operand by name in every table. `collective` declares that a call of an operation joins a collective group: the call
is judged by that group under its runtime conditions, by its public name, and the names its rows print join the group.

A method of a receiver's class lowers as its operation's call does when its body is `math.<name>(self, ...)`, or when
it is a reduction property (`delegation.delegate_target`), with the receiver as the first operand, with keywords bound
by the operation's own parameters (B5a). The reductions of a tile are operations of `krn.frontend.reductions` (B5b-1);
the Tensor methods and the other name-path methods still take krn's own path, and the operator primitive `binary(...)`
as a capture target is not built yet (B8).

Imports: the core may import the compiler's value types (dtypes, IR, errors, source), since an operation builds IR. It
must not import a backend printer: a printer registers its spelling with `register_spelling`, and `explain` reads it.
"""

import ast
import inspect
import re
import textwrap
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable, Generator, Hashable, Iterable, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from enum import Enum, StrEnum, auto
from functools import cache
from types import FunctionType, GenericAlias, MappingProxyType, UnionType
from typing import Literal, TypeAliasType, cast, get_args, get_origin

from ..backends import choose, routes
from ..compiler.contract import Reproducibility
from ..compiler.dtypes import BF16, F16, F32, F64, F128, HALF, SKETCH, Dtype, from_sketch, is_sketch_type, to_sketch
from ..compiler.ir import LIBM_PREFIX, Expr, Fn, Op, Reduction, Serves
from ..compiler.source import Location, location_of
from ..errors import CaptureError, Span, TargetError
from ..facts.catalog import BY_NAME, HOST_LIBM, LIBDEVICE_LACKS, METAL_HALF, METAL_LIBM, NV_HALF, NV_QUAD
from ..facts.catalog import Entry as CatalogEntry
from ..facts.targets import AMD, NV, Apple, Condition, Feature, Level, Target, Vendor, all_targets
from . import annotations, forms
from .dataclass import value
from .operation_source import closure_digest

type Entry = type[Target] | Target | Level
type Concrete = int | float | bool
type Lowering = Body | Built | Aligned | Native | Refused
type Builder = Callable[[Services, tuple[Expr, ...], tuple[int, ...] | None, Span], Expr | tuple[Expr, ...]]
type AlignedBuilder = Callable[
    [Services, tuple[Expr | None, ...], tuple[int, ...] | None, Span], Expr | tuple[Expr, ...]
]
type Spelling = Callable[[Target, str, Dtype], str]
type Stamp = tuple[tuple[Table, int], ...]
type Chosen = tuple[FunctionType | None, Mapping[str, int]]

DIALECT_REFUSED: Mapping[tuple[str, Dtype], tuple[str, str]] = {
    ("air", F64): ("Metal has no 64-bit float", "use float32, or launch on an NVIDIA device"),
}  # the dialect and the dtype it refuses for every operation: (reason, instead); atomic.py refuses 64-bit atomics
FLOAT32_64 = frozenset({F32, F64})
CONVERT_HALF = "convert the operand to f32 with .to(T.f32), then call the function"
PRECISE = "precise"  # the version of the rows with no version name, which every operation has
NATIVE = "native"  # the version of the device's own function alone: the rows that print a name or build an instruction
APPROX_BITS = 11  # an approximate version is within 2**-11 of the value on every device, as NVIDIA states its own
NO_SHUFFLE = "it is a tree of warp shuffles, and this target has no WARP_SHUFFLE: no lane reads another lane's value"
NO_SHUFFLE_INSTEAD = "run it on an NVIDIA, AMD or Apple GPU, or reduce the values in one thread with a loop"


def no_backend_instead() -> str:
    """The way out of a target no backend builds: run it on a device one of the registered backends serves."""
    return "run it on a device of one of these backends: " + ", ".join(route.name for route in routes())


NO_HIP = "no HIP lowering of this approximate function has been verified against the compiler yet"
_SPELLINGS: dict[str, Spelling] = {}  # a printed name's spelling by dialect, registered by each backend
_LOWERS: dict[str, list[Callable[[str], bool]]] = {}  # the names each dialect's printer spells, by its name tables


class Numerics(StrEnum):
    STRICT = auto()
    FAST = auto()


class Work(StrEnum):
    ALU = auto()
    SFU = auto()


class Group(StrEnum):
    """The threads a collective needs, narrowest first: every thread of a warp, of a block, or of a grid."""

    WARP = auto()
    BLOCK = auto()
    GRID = auto()


class NotAnOperation(LookupError):
    """A directive or row named a function that was never declared with @operation or @declaration."""


class AmbiguousLowering(LookupError):
    """Two rows match one signature with equal rank. Raised at registration, never at a call."""


class ShapeError(ValueError):
    """A declaration, row, directive or call does not match what the operation declares."""


class Container(StrEnum):
    """The container of a call's operands: a scalar, a Tensor (whole-array storage) or a Tile (a block of lanes). A row
    restricted to some kinds never answers for the others, so a composed body can serve scalars and tensors while a
    tile call takes the native row."""

    SCALAR = auto()
    TENSOR = auto()
    TILE = auto()


@value
class Rule:
    """Where a row applies. Empty fields do not restrict. `binds` names type parameters and their allowed dtypes,
    `reproducibility` the modes a call is captured under for the row to apply (None: every mode), and `kinds` the
    containers of the operands (None: every kind). `route` is the version the row belongs to, `method="approx"`: a
    row with none is of the precise version, which every type on every target has."""

    targets: tuple[type[Target], ...] = ()
    archs: frozenset[str] = frozenset()  # the architectures of those targets it applies to, such as `neon`
    minimum: Level | None = None
    requires: frozenset[Feature] = frozenset()
    operands: frozenset[Dtype] | None = None
    binds: tuple[tuple[str, frozenset[Dtype]], ...] = ()
    ranks: tuple[tuple[str, int], ...] = ()  # the literal rank a node's annotation names for a parameter
    result: frozenset[Dtype] | None = None
    reproducibility: frozenset[Reproducibility] | None = None
    kinds: frozenset[Container] | None = None
    route: str | None = None


@value
class Body:
    """A Python body that lowers an operation: the site of its definition, its name, and the digest of every source it
    reaches at registration (BL1). The digest is empty when the body had no source text, so it is never captured."""

    site: Location
    name: str
    digest: str


@value
class Effects:
    """What the printed name of a row does to its group, as the operation that prints it declares: a collective makes
    every lane of the group join, and an impure name changes state that a second evaluation would repeat. None means
    the operation does not state the flag, so the catalog row of the name decides it."""

    collective: bool | None
    impure: bool | None


@value
class Collective:
    """What a call of an operation that declares a collective group joins: the group whose every thread must reach it,
    and the name a refusal gives it, its public name such as `warp.sum`."""

    name: str
    group: Group


@value
class Printed:
    """Printer names keyed by (dialect, operand dtypes). A key the dialect has no name for does not match. Every name of
    the row carries the same `Effects`, where None leaves a flag to the catalog. `results` declares the result dtype of
    the operand keys whose result is not the first operand's."""

    names: Mapping[tuple[str, tuple[Dtype, ...]], str]
    collective: bool | None = None
    impure: bool | None = None
    results: tuple[tuple[tuple[Dtype, ...], Dtype], ...] = ()

    def result(self, operands: tuple[Dtype, ...]) -> Dtype | None:
        """The dtype the row declares for `operands`. A row that declares no result keeps the first operand's dtype; a
        row that declares some declares one for every operand key it prints, so any other key is refused by name."""
        if not self.results:
            return None
        declared = dict(self.results)
        if operands not in declared:
            raise ShapeError(
                f"this row declares result dtypes, but none for the operand types {operands}: declare the result of "
                "every operand key it prints, or none of them to keep the first operand's dtype"
            )
        return declared[operands]


@value
class Native:
    name: str
    result: Dtype | None = None  # the declared result dtype, None for the first operand's


@value
class Built:
    """IR built at the call: `build` gets the operands converted to the row's dtypes, the tile shape they broadcast to
    (None for scalars) and the span, and returns the expression that lowers the call."""

    build: Builder


@value
class Aligned:
    """IR built at the call, as `Built` is, except that `build` gets one operand per argument: None where the call
    leaves the argument out with no default or binds a type parameter, so the builder decides what that means."""

    build: AlignedBuilder


@value
class Refused:
    reason: str
    instead: str


@value
class Specialization:
    rule: Rule
    lowering: Body | Built | Aligned | Printed | Refused


@value
class Selection:
    """A mode of an operation: an argument capture reads as a constant of `kind`, written after the operation's own
    operands or by the keyword `parameter`. `choose` gives the operation a value selects, None for the operation
    itself, and the integer constants that operation takes by keyword. `default` is the value of a call without it."""

    parameter: str
    kind: type[Enum]
    choose: Callable[[Enum], Chosen]
    default: Enum | None = None


@value
class Key:
    """The full signature of one call: what `resolve` is a function of. It holds the operation's table, whose identity
    is the operation's identity; `function` names the function object the table belongs to. `reproducibility` is the
    mode the call is captured under, so a row restricted to other modes never answers for it. `selectors` names the
    operand positions that are a plain `int` parameter given a Python integer: a selector is not a dtype, so no row's
    operand set has to name PY_INT for it. `kind` is the container of the operands (a tile call and a tensor call of one
    dtype are different calls). `route` is the version the call takes by `method=`, and None for the precise
    one, the rows with no version name."""

    table: Table
    target: Target
    operands: tuple[Dtype, ...]
    binds: tuple[tuple[str, Dtype], ...]
    result: Dtype | None
    reproducibility: Reproducibility
    generation: int
    selectors: tuple[int, ...] = ()
    ranks: tuple[tuple[str, int], ...] = ()  # the rank of each array argument of a kernel call, by parameter name
    kind: Container = Container.SCALAR
    route: str | None = None

    @property
    def function(self) -> FunctionType:
        return self.table.function


@value
class Shape:
    """What the checkers under-check of a signature, as values: type parameters, parameters and the return."""

    type_parameters: tuple[tuple[str, str, str], ...]
    parameters: tuple[tuple[str, str, bool, str], ...]  # name, kind, has a default, annotation
    returns: str


class Table:
    """The rows and facts of one operation. Its state changes only through the methods below, each of which ends in
    `_changed`, so the version a capture records is the version of every change."""

    def __init__(self, function: FunctionType, *, kernel: bool = False) -> None:
        self.function = function
        self.kernel = kernel  # a `@kernel` with `.on` nodes: a kernel's call is not an operation's
        self.name = function.__qualname__  # the name a message gives; a family names its members by their printed name
        self.version = 0
        self.specs: list[Specialization] = []
        self.only: tuple[Entry, ...] = ()
        self.only_requires: frozenset[Feature] = frozenset()
        self.instead = ""
        self.numerics: Numerics | None = None
        self.work: Work | None = None
        self.collective: Collective | None = None
        self.fills: dict[str, Callable[[Target], Concrete]] = {}
        self.selection: Selection | None = None
        self.explicit: set[str] = set()
        self.method: str | None = None  # the version a call that names none takes, where there are versions
        self.bounds: dict[tuple[str, type[Target], Dtype], float] = {}  # the units each version states

    def _changed(self) -> None:
        self.version += 1
        _bump()

    def set_method(self, default: str) -> None:
        """Declare that a call picks a version with `method=`, and the version a call that names none takes."""
        self.method = default
        self._changed()

    def set_fills(self, fills: Mapping[str, Callable[[Target], Concrete]]) -> None:
        if "fills" in self.explicit:
            raise ShapeError(f"{self.name} already declares defaults")
        named = annotations.signature(self.function).parameters
        unknown = sorted(set(fills) - set(named))
        if unknown:
            raise ShapeError(f"{self.name} has no parameter {', '.join(unknown)} to default")
        for parameter, fill in fills.items():  # a default obeys the literal rule of its parameter, on every target
            annotation = named[parameter].annotation
            if get_origin(annotation) is UnionType:  # `T.u32 | None`: the dtype is the arm that is not None
                annotation = next(arg for arg in get_args(annotation) if arg is not type(None))
            if not is_sketch_type(annotation):
                continue
            dtype = from_sketch(annotation)
            for target in all_targets():
                if (reason := dtype.literal_error(fill(target))) is not None:
                    raise ShapeError(f"{self.name}: the default of {parameter} on {target.arch} is refused: {reason}")
        self.fills = dict(fills)
        self.explicit.add("fills")
        self._changed()

    def set_selection(self, selection: Selection) -> None:
        if self.selection is not None:
            raise ShapeError(f"{self.name} already selects by {self.selection.parameter}")
        if selection.parameter in annotations.signature(self.function).parameters:
            reason = "is no operand, so its function does not list it"
            raise ShapeError(f"{self.name}: the mode {selection.parameter} {reason}")
        self.selection = selection
        self._changed()

    def set_only(self, entries: tuple[Entry, ...], requires: frozenset[Feature], instead: str) -> None:
        if any(_is_generic(spec) for spec in self.specs):
            raise ShapeError(f"{self.name} has a generic body, so it is not vendor-only")
        if "instead" in self.explicit:
            raise ShapeError(f"{self.name} already has an instead text")
        self.only, self.only_requires, self.instead = entries, requires, instead
        self.explicit.add("instead")
        self._changed()

    def set_numerics(self, mode: Numerics) -> None:
        if "numerics" in self.explicit:
            raise ShapeError(f"{self.name} already declares numerics {self.numerics}")
        self.numerics = mode
        self.explicit.add("numerics")
        self._changed()

    def set_work(self, model: Work) -> None:
        if "work" in self.explicit:
            raise ShapeError(f"{self.name} already declares work {self.work}")
        self.work = model
        self.explicit.add("work")
        self._changed()

    def set_instead(self, text: str) -> None:
        if "instead" in self.explicit:
            raise ShapeError(f"{self.name} already has an instead text")
        self.instead = text
        self.explicit.add("instead")
        self._changed()

    def set_collective(self, group: Group) -> None:
        """Declare the group a call joins. The table takes the name its module and function give, such as `warp.sum`, as
        `Fast` takes its printed name, so a refusal and a join name the operation as a user spells it."""
        if "collective" in self.explicit:
            raise ShapeError(f"{self.name} already declares a collective group")
        name = f"{self.function.__module__.rpartition('.')[2]}.{self.function.__name__}"
        if name in _COLLECTIVES:
            raise ShapeError(f"{name} names two operations, so one of them cannot be called by its name")
        self.name = name
        self.collective = Collective(name=name, group=group)
        _COLLECTIVES[name] = self.collective
        self.explicit.add("collective")
        self._changed()

    def refuse_without_row(self, target: Target) -> Refused:
        """The refusal of a native-only body that reaches `raise NotImplementedError` on a target with no row: the way
        out is the one the table states, else the targets whose rows it has."""
        targets = " or ".join(
            dict.fromkeys(
                cls.__name__
                for spec in self.specs
                if not isinstance(spec.lowering, Refused)
                for cls in spec.rule.targets
            )
        )
        return Refused(
            reason=f"{self.name} has no portable form, and {target.arch} has no native row",
            instead=self.instead or f"run it on {targets}",
        )

    def defaults(self, numerics: Numerics, work: Work, instead: str) -> None:
        """What a family writes where the table has none, so an explicit fact applied earlier survives (M13)."""
        if self.numerics is None:
            self.numerics = numerics
        if self.work is None:
            self.work = work
        if not self.instead:
            self.instead = instead
        self._changed()


class Services(ABC):
    """What a builder asks of the call it lowers. Each service does what the call does for its own operations, so a
    row's IR is the one the call always produced: the same temporaries, guards and conversions, in the same order."""

    @abstractmethod
    def binary(self, op: Op, lhs: Expr, rhs: Expr) -> Expr: ...

    @abstractmethod
    def bound(self, name: str) -> Dtype | None:
        """The dtype the call binds the type parameter `name` to, or None when the call leaves it unbound."""

    @abstractmethod
    def checked(self, result: Expr, explicit: bool = False) -> Expr: ...

    @abstractmethod
    def coerce(self, value: Expr, dtype: Dtype) -> Expr: ...

    @abstractmethod
    def convert(self, dtype: Dtype, value: Expr) -> Expr: ...

    @abstractmethod
    def hold(self, value: Expr, name: str) -> Expr: ...

    @abstractmethod
    def lane_bits(self, value: Expr, lane: Dtype) -> Expr: ...

    @abstractmethod
    def lane_value(self, bits: Expr, lane: Dtype) -> Expr: ...

    @abstractmethod
    def math(self, fn: Fn, operands: Sequence[Expr]) -> Expr: ...

    @abstractmethod
    def reduce(
        self,
        op: Reduction,
        operand: Expr,
        axis: int,
        keepdims: bool,
        dtype: Dtype | None = None,
        serves: Serves | None = None,
    ) -> Expr:
        """The reduction of `operand` along `axis`, folded in the operand's type and returned in `dtype`, which defaults
        to that type. A reduction checks its own failures, as the call does."""

    @abstractmethod
    def row_maximum(self, operand: Expr, axis: int, name: str) -> Expr:
        """The kept maximum of each row along `axis`, held in a variable whose failures the normalizing `name` checks.

        The failures are masked raises over the logical rows, emitted before the exponentials read the maximum."""

    @abstractmethod
    def temporary(self, value: Expr) -> Expr: ...


_ALIASES: dict[Hashable, FunctionType] = {}  # a builtin that is the same operation as a krn function, by its object


def same_as[B: Hashable, R](builtin: B, operation_function: Callable[..., R]) -> None:
    """Make a Python builtin a name of an operation: a call of the builtin lowers as a call of the operation."""
    _ALIASES[builtin] = _function(operation_function)


def aliased[C: Hashable](callee: C) -> FunctionType | None:
    return _ALIASES.get(callee)


_TABLES: dict[FunctionType, Table] = {}
_EFFECTS: dict[str, Effects] = {}  # the flags of each printed name, from the row that prints it
_PRINTERS: dict[str, list[Table]] = {}  # the tables that print each name, which admission asks for a refusal
_COLLECTIVES: dict[str, Collective] = {}  # the collective operations by their public name, such as `warp.sum`
_LOCK = threading.Lock()  # free-threaded 3.14t is a target: registration is serialized
_GENERATION = 0  # bumped by every write, so a key built before a write is never resolved again
_RECORDER: ContextVar[dict[Table, int] | None] = ContextVar("operation_recorder", default=None)


def _function[**P, R](fn: Callable[P, R]) -> FunctionType:
    """The function object behind an operation, which a Unary or Binary form wraps. A Callable type does not carry
    `__qualname__`, `__code__` or `__type_params__`, which the registry reads, so this cast states that every other
    operation is a function object."""
    return fn.function if isinstance(fn, forms.Form) else cast(FunctionType, fn)


def _bump() -> None:
    global _GENERATION
    _GENERATION += 1
    resolve.cache_clear()


def _table(function: FunctionType) -> Table:
    try:
        return _TABLES[function]
    except KeyError as error:
        message = f"{function.__qualname__} is not an operation: decorate it with @operation first"
        raise NotAnOperation(message) from error


def registered(function: FunctionType) -> bool:
    """Whether a function is an operation. A call to any other function takes krn's own path, and a kernel's rows
    (`kernel=True`) live in the same registry without making its calls operations."""
    return (table := _TABLES.get(function)) is not None and not table.kernel


def has_row_for(function: FunctionType, dtype: Dtype, family: type[Target]) -> bool:
    """Whether a row of `function` lowers a `dtype` operand on targets of `family`.

    A row that names the type and does not refuse it does, and so does a row that builds IR for any type when no row
    names this one."""
    named = _rows_naming(function, dtype, family)
    if named:
        return any(not isinstance(spec.lowering, Refused) for spec in named)
    return any(
        spec.rule.operands is None and isinstance(spec.lowering, Built | Aligned) for spec in _rows(function, family)
    )


def names_type(function: FunctionType, dtype: Dtype, family: type[Target]) -> bool:
    """Whether a row of `function` was written for `dtype` on targets of `family` and lowers it."""
    return any(not isinstance(spec.lowering, Refused) for spec in _rows_naming(function, dtype, family))


def refuses_type(function: FunctionType, dtype: Dtype, family: type[Target]) -> bool:
    """Whether the rows of `function` that name `dtype` all refuse it, with at least one such row."""
    named = _rows_naming(function, dtype, family)
    return bool(named) and all(isinstance(spec.lowering, Refused) for spec in named)


def names_operands(key: Key) -> bool:
    """Whether the row `key` resolves to was written for its operand types, by naming them or by naming the type a
    type parameter takes, and not for any type."""
    matches = [spec for spec in key.table.specs if _matches(spec, key)]
    if not matches:
        return False
    rule = max(matches, key=_rank).rule
    return rule.operands is not None or bool(rule.binds)


def _rows(function: FunctionType, family: type[Target]) -> list[Specialization]:
    return [spec for spec in _table(function).specs if not spec.rule.targets or issubclass(family, spec.rule.targets)]


def _rows_naming(function: FunctionType, dtype: Dtype, family: type[Target]) -> list[Specialization]:
    """The rows written for `dtype`: the rule names the type, or the row prints a name for it."""

    def names(spec: Specialization) -> bool:
        if spec.rule.operands is not None:
            return dtype in spec.rule.operands
        return isinstance(spec.lowering, Printed) and any(dtype in operands for _, operands in spec.lowering.names)

    return [spec for spec in _rows(function, family) if names(spec)]


def any_registered() -> bool:
    return bool(_TABLES)


def generation() -> int:
    return _GENERATION


@contextmanager
def recording() -> Generator[dict[Table, int]]:
    """Record the operation tables a capture consults, with their versions, for the caller to keep with the capture."""
    consulted: dict[Table, int] = {}
    token = _RECORDER.set(consulted)
    try:
        yield consulted
    finally:
        _RECORDER.reset(token)


def stamp_of(consulted: Mapping[Table, int]) -> Stamp:
    return tuple(consulted.items())


def replay(stamp: Stamp) -> None:
    """Record again the tables of a reused capture, so the caller that reuses it keeps the same dependencies."""
    if (consulted := _RECORDER.get()) is not None:
        for table, version in stamp:
            consulted.setdefault(table, version)


def current(stamp: Stamp) -> bool:
    """Whether every table of a stamp is at the version it had when the stamp was taken."""
    # every launch asks, mostly of an empty stamp, for which a generator would cost more than the test
    return not stamp or all(table.version == version for table, version in stamp)


def declares(name: str) -> bool:
    """Whether a row of some operation prints `name`, so a call that lowers to it needs no catalog row."""
    return name in _EFFECTS


def collective_of(function: FunctionType) -> Collective | None:
    """The public name and the group of an operation that joins a collective group at each call, or None."""
    return _table(function).collective


def group_named(name: str) -> Group | None:
    """The group an operation declares for a name a call uses: an operation's public name, or a name one of its rows
    prints. None when no operation declares one, so the prefix of the name decides its group."""
    if (collective := _COLLECTIVES.get(name)) is not None:
        return collective.group
    for table in _PRINTERS.get(name, ()):
        if (collective := table.collective) is not None:
            return collective.group
    return None


def is_collective(name: str) -> bool:
    """Whether a call of the name makes every thread of its group join: a name an operation declares a group for, else
    the flag its operation states, else the catalog row's."""
    if group_named(name) is not None:
        return True
    if (declared := _EFFECTS.get(name)) is not None and declared.collective is not None:
        return declared.collective
    return (row := BY_NAME.get(name)) is not None and row.collective


def is_impure(name: str) -> bool:
    """Whether a call of the printed name changes state that a second evaluation would repeat: the flag its operation
    states, else the catalog row's. The only consumer is single evaluation of index operands, which holds an impure
    operand once so it runs once; no optimizer reorders or repeats the others, so nothing else reads the flag."""
    if (declared := _EFFECTS.get(name)) is not None and declared.impure is not None:
        return declared.impure
    return (row := BY_NAME.get(name)) is not None and row.impure


def defaults_for(function: FunctionType, target: Target) -> Mapping[str, Concrete]:
    """The value each defaulted parameter of an operation takes on `target`, such as the lane count of a warp."""
    return {name: fill(target) for name, fill in _table(function).fills.items()}


def printed_refusal(
    name: str, target: Target, operands: tuple[Dtype, ...], reproducibility: Reproducibility
) -> Refused | None:
    """The refusal the operations that print `name` give for these operands on `target` under `reproducibility`, or None
    when one admits them. Admission asks it, so a printed name with no catalog row is refused with its operation's own
    way out."""
    refusal: Refused | None = None
    for table in _PRINTERS.get(name, ()):
        key = Key(
            table=table,
            target=target,
            operands=operands,
            binds=(),
            result=None,
            reproducibility=reproducibility,
            generation=_GENERATION,
        )
        match resolve(key):
            case Refused() as found:
                refusal = found if refusal is None else refusal
            case _:
                return None
    return refusal


def states_target(name: str, target: Target, operands: tuple[Dtype, ...], reproducibility: Reproducibility) -> bool:
    """Whether an operation that prints `name` states a printed row for these operands on `target` under
    `reproducibility`. Admission skips the catalog availability check of a name only then, since the row names the
    target itself."""
    for table in _PRINTERS.get(name, ()):
        key = Key(
            table=table,
            target=target,
            operands=operands,
            binds=(),
            result=None,
            reproducibility=reproducibility,
            generation=_GENERATION,
        )
        if isinstance(resolve(key), Native):
            return True
    return False


def _is_generic(spec: Specialization) -> bool:
    """A body with no restriction applies to every signature; any restriction makes it a row (m2, E12)."""
    return spec.rule == Rule() and isinstance(spec.lowering, Body)


def _classes(targets: tuple[type[Target], ...]) -> tuple[type[Target], ...]:
    """Rules name target classes. An arch is a minimum read from the catalog, never an instance (E5)."""
    for target in targets:
        if not (isinstance(target, type) and issubclass(target, Target)):
            raise ShapeError(f"{target!r} is not a target class; name the class and use minimum=NV[80] for an arch")
    return targets


def _features(values: Iterable[Feature]) -> frozenset[Feature]:
    """`requires` holds Feature members only, so a string cannot match nothing silently (E6)."""
    features = frozenset(values)
    if not all(isinstance(feature, Feature) for feature in features):
        raise ShapeError(f"requires takes Feature members, got {sorted(str(f) for f in features)}")
    return features


def _modes(values: frozenset[Reproducibility] | None) -> frozenset[Reproducibility] | None:
    """`reproducibility` holds Reproducibility members and names at least one mode, so a row cannot match nothing
    silently. A set of every mode restricts nothing, so it is None, as a row without the keyword is."""
    if values is None:
        return None
    if not values or not all(isinstance(mode, Reproducibility) for mode in values):
        names = sorted(map(str, values))
        raise ShapeError(f"reproducibility takes a non-empty set of Reproducibility members, got {names}")
    return None if values == frozenset(Reproducibility) else values


def _binds(bound: Mapping[str, frozenset[Dtype]] | None) -> tuple[tuple[str, frozenset[Dtype]], ...]:
    return tuple(sorted((bound or {}).items()))


def _check_binds(function: FunctionType, bound: Mapping[str, frozenset[Dtype]] | None) -> None:
    """A row binds type parameters of its operation, and a name that is not one of them is refused (m-3)."""
    names = {param.__name__ for param in function.__type_params__}
    unknown = sorted(set(bound or {}) - names)
    if unknown:
        raise ShapeError(f"{function.__qualname__} has no type parameter {', '.join(unknown)} to bind")


def rank(rule: Rule, *, written: bool = True) -> tuple[int, ...]:
    """The order of rows that answer one call, the last one first. `written` is False for a printed row, which counts
    one level of depth when it names no target.

    First the MRO depth of the most derived class, then a row written for named architectures of it, then
    the required features, then the arch minimum by value, then the bound type parameters, then a mode
    restriction, then a restriction to kinds of operand. A printed name counts as one level and the generic
    body as zero (M5, MJ1). Requirements rank above a minimum, so a row that needs a feature beats one that only needs
    an arch (M-3). The mode and the kinds rank last, so a restricted row beats an unrestricted row only where every
    element before it ties, and no row without a restriction changes its order: a body with a branch, which takes
    one value, is chosen over the body for any operand, which a tile keeps. Last of all, a body is chosen over a
    printed name: a function's file that writes a body for a family of devices replaces the vendor's function
    there, with no architecture named. The two final terms prefer a concrete dtype to a union of dtypes, and a row
    that names fewer operands to one that names more; they change no order that the terms before them settle."""
    depth = max((len(cls.__mro__) - 1 for cls in rule.targets), default=int(not written))
    minimum = (rule.minimum.number or 0) if rule.minimum is not None else 0
    named, moded = int(bool(rule.archs)), int(rule.reproducibility is not None)
    allowed = -sum(len(dtypes) for _, dtypes in rule.binds)
    operands = -(len(rule.operands) if rule.operands is not None else 1 << 16)
    return (
        depth,
        named,
        len(rule.requires),
        minimum,
        len(rule.binds) + len(rule.ranks),
        moded,
        int(rule.kinds is not None),
        int(written),
        allowed,
        operands,
    )


def _rank(spec: Specialization) -> tuple[int, ...]:
    return rank(spec.rule, written=not isinstance(spec.lowering, Printed))


def _printed_keys(spec: Specialization) -> frozenset[tuple[str, tuple[Dtype, ...]]] | None:
    return frozenset(spec.lowering.names) if isinstance(spec.lowering, Printed) else None


def _keys_admitted(keys: frozenset[tuple[str, tuple[Dtype, ...]]], allowed: frozenset[Dtype] | None) -> bool:
    return allowed is None or any(all(dtype in allowed for dtype in operands) for _, operands in keys)


def _operands_overlap(a: Specialization, b: Specialization) -> bool:
    """Whether one operand signature could match both rows. Printed rows compare their exact keys (MJ1, R2)."""
    keys_a, keys_b = _printed_keys(a), _printed_keys(b)
    if keys_a is not None and keys_b is not None:
        return bool(keys_a & keys_b)
    if keys_a is not None:
        return _keys_admitted(keys_a, b.rule.operands)
    if keys_b is not None:
        return _keys_admitted(keys_b, a.rule.operands)
    return a.rule.operands is None or b.rule.operands is None or bool(a.rule.operands & b.rule.operands)


def _modes_overlap(a: frozenset[Reproducibility] | None, b: frozenset[Reproducibility] | None) -> bool:
    """Whether one reproducibility mode could match both rows. A row with no restriction admits every mode."""
    return a is None or b is None or bool(a & b)


def overlaps(a: Rule, b: Rule, *, operands: bool = True) -> bool:
    """Whether one signature could match both rules. Conservative: an unknown overlap counts as an overlap. `operands`
    checks the operand dtypes the rules name; a caller whose rows name exact operand keys decides that part itself."""
    classes = (
        not a.targets
        or not b.targets
        or any(issubclass(x, y) or issubclass(y, x) for x in a.targets for y in b.targets)
    )
    bound = all(allowed & other for name, allowed in a.binds for other_name, other in b.binds if name == other_name)
    results = a.result is None or b.result is None or bool(a.result & b.result)  # MJ1, R3
    modes = _modes_overlap(a.reproducibility, b.reproducibility)
    kinds = a.kinds is None or b.kinds is None or bool(a.kinds & b.kinds)
    archs = not a.archs or not b.archs or bool(a.archs & b.archs)
    routes = a.route == b.route  # no call takes rows of 2 versions
    ranked = all(x == y for name, x in a.ranks for other, y in b.ranks if name == other)  # two ranks are disjoint
    shared = not operands or a.operands is None or b.operands is None or bool(a.operands & b.operands)
    return classes and archs and routes and bound and ranked and results and modes and kinds and shared


def _overlaps(a: Specialization, b: Specialization) -> bool:
    """Whether one signature could match both rows; printed rows compare their exact operand keys."""
    return overlaps(a.rule, b.rule, operands=False) and _operands_overlap(a, b)


def _add(table: Table, spec: Specialization) -> None:
    """Register a row, refusing a second generic body, a vendor-only table with one, and an overlap of equal rank. A
    printed row is indexed first, so a row that is refused leaves no half-registered entry behind."""
    if _is_generic(spec) and table.only:
        raise ShapeError(f"{table.name} is vendor-only, so it cannot have a generic body")
    if _is_generic(spec) and any(_is_generic(other) for other in table.specs):
        raise ShapeError(f"{table.name} has two generic bodies")
    for other in table.specs:
        if _rank(other) == _rank(spec) and _overlaps(other, spec) and other.lowering != spec.lowering:
            names = ", ".join(cls.__name__ for cls in spec.rule.targets) or "any target"
            raise AmbiguousLowering(
                f"{table.name}: two rows for {names} tie on target, minimum, operands, dtypes and modes, so neither is "
                "more specific, and a call on that signature would pick one by accident. Instead: write the node that "
                "settles them, which holds where both do (their meet: the levels and dtypes of both), give one a "
                "level the other lacks, name fewer dtypes in its annotation, or remove one of the rows"
            )
    if isinstance(spec.lowering, Printed):
        _index(table, spec.lowering)
    table.specs.append(spec)
    table._changed()


def _agrees(effects: Effects, row: CatalogEntry) -> bool:
    """Whether the flags an operation states agree with the catalog row of the same name; an unstated flag agrees."""
    return effects.collective in (None, row.collective) and effects.impure in (None, row.impure)


def _index(table: Table, printed: Printed) -> None:
    """Index the names a printed row declares with the flags it states. Two operations that print one name must state
    the same flags, and a stated flag must agree with the catalog row of that name, since the passes read one flag per
    name. Every check runs before the first name is recorded, so a refused row records nothing."""
    effects = Effects(collective=printed.collective, impure=printed.impure)
    names = set(printed.names.values())
    for name in names:
        if _EFFECTS.get(name, effects) != effects:
            raise ShapeError(f"{table.name} prints {name} with other effects than another operation states")
        if (row := BY_NAME.get(name)) is not None and not _agrees(effects, row):
            raise ShapeError(f"{table.name} states effects for {name} that the catalog row of {name} disagrees with")
    for name in names:
        _EFFECTS.setdefault(name, effects)
        tables = _PRINTERS.setdefault(name, [])
        if table not in tables:
            tables.append(table)


def _body(function: FunctionType) -> Body:
    site = location_of(function)
    return Body(site=site, name=function.__name__, digest=closure_digest(site))


def _declare(function: FunctionType, body: Body | None) -> None:
    with _LOCK:
        if function in _TABLES:
            raise NotAnOperation(f"{function.__qualname__} is declared twice")
        table = Table(function)
        if body is not None:
            _add(table, Specialization(rule=Rule(), lowering=body))
        _TABLES[function] = table  # last, so a row that fails leaves no half-declared operation (m-8)
        _bump()


def operation[**P, R](fn: Callable[P, R]) -> Callable[P, R]:
    """An operation with its generic body: the lowering of every target without a more specific row. Innermost."""
    function = _function(fn)
    _declare(function, _body(function))
    return fn


def declaration[**P, R](fn: Callable[P, R]) -> Callable[P, R]:
    """An operation with no generic body: every target gets a printed name, a row, or a refusal."""
    _declare(_function(fn), None)
    return fn


class Directive:
    """A declaration on one operation. Applied to the function, it changes the table and returns the function."""

    def __init__(self, apply: Callable[[Table], None]) -> None:
        self._apply = apply

    def __call__[**P, R](self, fn: Callable[P, R]) -> Callable[P, R]:
        function = _function(fn)
        with _LOCK:
            self._apply(_table(function))
        return fn

    def declare(self, table: Table) -> None:
        """Apply the declaration to a table that is already locked, as a family does for each of its members."""
        self._apply(table)


class Family(Directive):
    """A set of operations sharing one printing rule. Above a declaration it writes its defaults where the table has
    none (M13), requires a generic signature (K5), refuses a work model that conflicts with an explicit directive
    (MJ7), and prints its names for `targets` when it is given them (M-8)."""

    def __init__(
        self,
        name: str,
        *targets: type[Target],
        work: Work | None = None,
        instead: str = "",
        **by_dialect: Mapping[Dtype | tuple[Dtype, ...], str],
    ) -> None:
        self.name = name
        self.member_work = work
        self.instead = instead or f"the {name} family prints no name on this target: launch on a target that prints it"
        self.targets = _classes(targets)
        self.printed = _printed(self.targets, by_dialect) if by_dialect else None
        if self.printed is not None and not self.targets:
            raise ShapeError(f"Family {name} prints names, so it names the targets they print for")
        super().__init__(self._declare)

    def _declare(self, table: Table) -> None:
        if not _function(table.function).__type_params__:
            raise ShapeError(f"{table.name} is a family member with no type parameter (K5): make it generic")
        self._take_work(table)
        table.defaults(Numerics.STRICT, Work.ALU, self.instead_for(table))
        if self.printed is not None:
            _add(table, Specialization(rule=Rule(targets=self.targets), lowering=self.printed))

    def _take_work(self, table: Table) -> None:
        """Give a member the work model of the family, refusing one that it declares otherwise (MJ7)."""
        if self.member_work is None:
            return
        if "work" in table.explicit and table.work is not self.member_work:
            raise ShapeError(
                f"{table.name}: family {self.name} takes work {self.member_work}, but it declares {table.work}"
            )
        if "work" not in table.explicit:
            table.set_work(self.member_work)

    def instead_for(self, table: Table) -> str:
        """The way out a table's refusal names when no row takes its operands."""
        return self.instead


class FloatFamily(Family):
    """A family of float functions, whose rows take f32 or f64.

    A half-precision operand takes the row a function declares for its type on the target: the device's own half
    function, the vendor header's definition, or a form on the bits. With no such row the call computes in f32 and
    rounds once, with a warning when the kernel is compiled (`Builder.narrow_call`), so the family refuses nothing."""

    def instead_for(self, table: Table) -> str:
        return f"{table.name} takes f32 or f64 operands: {CONVERT_HALF}, and integers take the integer form"


class Libm(FloatFamily):
    """The libm functions: each member prints `libm.<its name>` on every target, and the dialect spells it (libdevice on
    NVIDIA; the precise Metal function on Apple). A member Metal has no precise form of, as `METAL_LIBM` lists them,
    prints nothing on Apple, so the family's way out names the target instead. A vendor's own function of another
    type comes from that vendor's catalog, so no member names it: Metal's function of a half, and NVIDIA's header
    function of each half and of a binary128."""

    @staticmethod
    def _vendor_rows(name: str) -> list[Directive]:
        """The rows the vendors' catalogs give the libm function `name` for a half and for a binary128."""
        rows: list[Directive] = []
        if name in METAL_HALF:
            rows.append(native(Apple, air={F16: f"{LIBM_PREFIX}{name}"}))
        if name in NV_HALF:
            fp16, bf16 = f"header.cuda_fp16.__half.h{name}", f"header.cuda_bf16.__nv_bfloat16.h{name}"
            rows.append(native(NV, nvvm={F16: fp16, BF16: bf16}))
        if name in NV_QUAD:
            quad = f"header.builtin.__float128.__nv_fp128_{name}"
            rows.append(native(NV, requires=[Feature.FLOAT128], nvvm={F128: quad}))
        return rows

    def _declare(self, table: Table) -> None:
        super()._declare(table)
        name = table.function.__name__
        for row in self._vendor_rows(name):
            row.declare(table)
        arity = len(annotations.signature(table.function).parameters)
        for cls in self.targets:
            dialect = cls.dialect
            if dialect == "air" and name not in METAL_LIBM:
                continue
            if dialect == "host" and name not in HOST_LIBM:
                continue
            if dialect == "nvvm" and name in LIBDEVICE_LACKS:
                continue
            names = {(dialect, (dtype,) * arity): f"{LIBM_PREFIX}{name}" for dtype in (F32, F64)}
            _add(table, Specialization(rule=Rule(targets=(cls,)), lowering=Printed(names=names)))


@value
class Approximation:
    """What a fast form states of its own result on one vendor: its accuracy, with the vendor and its source, and what
    the call relaxes around it. `explain` and the precision warning read both from the fast operation's definition.

    `ulp` is the bound as a number: the largest error in units in the last place over the finite normal results of the
    measured domain, measured as math-semantics rule 4 says, or None where no bound is measured. `sample` names the
    domain and how it was covered, so a sampled figure is never read as exhaustive."""

    accuracy: str
    relaxation: str
    ulp: float | None = None
    sample: str = ""


_APPROXIMATIONS: dict[tuple[str, str], Approximation] = {}  # by printed name and printer dialect, from each fast row


def approximation(name: str, target: Target) -> Approximation | None:
    """The accuracy a fast call states on `target`, for the printed name `name`; None where the fast form states none
    for the target's dialect."""
    return _APPROXIMATIONS.get((name, target.dialect))


class Fast(Family):
    """The fast form of a float function. NVIDIA and Apple print an approximate name and state its accuracy in their own
    definitions. A CPU has no approximate native form, so its call is the exact implementation: the body, which is the
    strict function of the same name, with the accuracy measured for it on the CPU. A half-precision or double operand
    has no row on a target that states an accuracy, so each refuses it by name with its way out (rule 14). AMD refuses
    every fast name, since no HIP lowering of an approximate function is verified; a target that states no accuracy
    takes the body."""

    def __init__(self, *, nv: Approximation, apple: Approximation, cpu: Approximation) -> None:
        self.approximations = {"nv": nv, "apple": apple, "cpu": cpu}
        super().__init__(
            "fast",
            NV,
            Apple,
            work=Work.SFU,
            instead="use a float32 operand, or the strict krn.math function of the same name, which takes f32 and f64",
        )

    def _declare(self, table: Table) -> None:
        super()._declare(table)
        name = table.function.__name__
        table.name = f"fast.math.{name}"
        printed = f"fast.{name}"
        arity = len(annotations.signature(table.function).parameters)
        for cls in (target for target in Target.__subclasses__() if target.vendor in self.approximations):
            if cls.prints_fast_form:
                names = {(cls.dialect, (F32,) * arity): printed}
                _add(table, Specialization(rule=Rule(targets=(cls,)), lowering=Printed(names=names)))
            half = Refused(reason=f"{table.name} takes f32 operands, not a half-precision float", instead=CONVERT_HALF)
            _add(table, Specialization(rule=Rule(targets=(cls,), operands=HALF), lowering=half))
            # the AIR dialect refuses float64 before any row (DIALECT_REFUSED), so a target with no float64 needs none
            if not cls.no_float64:
                strict = f"call the strict `krn.math.{name}`, which takes f64"
                double = Refused(
                    reason=f"{table.name} takes f32 operands, not float64",
                    instead=f"convert the operand to f32 with .to(T.f32) for the fast form, or {strict}",
                )
                _add(table, Specialization(rule=Rule(targets=(cls,), operands=frozenset({F64})), lowering=double))
            _APPROXIMATIONS[printed, cls.dialect] = self.approximations[cls.vendor]
        unverified = Refused(reason=NO_HIP, instead=f"the strict `krn.math.{name}`")
        _add(table, Specialization(rule=Rule(targets=(AMD,)), lowering=unverified))


def numerics(mode: Numerics) -> Directive:
    return Directive(lambda table: table.set_numerics(mode))


def work(model: Work) -> Directive:
    return Directive(lambda table: table.set_work(model))


def collective(group: Group) -> Directive:
    """The group every thread of which must reach each call of the operation, as for a collective intrinsic: a call
    under a runtime `if` that some threads of the group skip is refused at the call, by the operation's name."""
    return Directive(lambda table: table.set_collective(group))


def missing(*, instead: str) -> Directive:
    """The way out when no row matches: a refusal names it, and `seal` requires it for a table with no generic body."""
    if not instead.strip():
        raise ValueError("missing(...) needs the instead text")
    return Directive(lambda table: table.set_instead(instead))


def defaults(**fills: Callable[[Target], Concrete]) -> Directive:
    """The value a parameter takes when a call leaves it out, or passes None, resolved on the target:
    `defaults(width=lambda target: target.warp_size)`. A row receives the filled operand, so it never sees an omitted
    argument that has a default."""
    return Directive(lambda table: table.set_fills(fills))


def selects[E: Enum, **P, R](parameter: str, rows: Mapping[E, Callable[P, R]], *, default: E) -> Directive:
    """A mode of the operation, read as a constant when a kernel is captured.

    Each value of `rows` selects the operation that computes it, and `default`, the value of a call that names
    none, keeps the operation itself. So `add(a, b, T.rd)` lowers as the operation `rows[T.rd]` does for
    `(a, b)`, at no cost in the kernel."""
    chosen: dict[Enum, FunctionType] = {mode: _function(row) for mode, row in rows.items()}

    def choose(mode: Enum) -> Chosen:
        return (None if mode is default else chosen[mode]), {}

    selection = Selection(parameter=parameter, kind=type(default), choose=choose, default=default)
    return Directive(lambda table: table.set_selection(selection))


def selects_by[**P, R](
    parameter: str, kind: type[Enum], row: Callable[P, R], constants: Callable[[Enum], Mapping[str, int]]
) -> Directive:
    """A mode with no default and too many values for a row each, as a flag has.

    Every value selects `row`, and `constants` turns it into the integer constants `row` takes by keyword."""
    chosen = _function(row)
    selection = Selection(parameter=parameter, kind=kind, choose=lambda mode: (chosen, constants(mode)))
    return Directive(lambda table: table.set_selection(selection))


def selection_of(function: FunctionType) -> Selection | None:
    """The mode a call of the operation may name, or None."""
    return _table(function).selection


def only(*entries: Entry, instead: str, requires: frozenset[Feature] = frozenset()) -> Directive:
    """The vendor-only marker. An arch minimum is checked, its features are stated, and `instead` is required."""
    if not instead:
        raise ValueError("only(...) needs the instead text: the way out the refusal names")
    features = _features(requires)
    return Directive(lambda table: table.set_only(entries, features, instead))


def _printed(
    classes: tuple[type[Target], ...],
    by_dialect: Mapping[str, Mapping[Dtype | tuple[Dtype, ...], str]],
    *,
    collective: bool | None = None,
    impure: bool | None = None,
    results: Mapping[Dtype | tuple[Dtype, ...], Dtype] | None = None,
) -> Printed:
    """The printed names of a set of dialect keywords for target classes, each dialect keyword checked (m5, E13). A
    declared result must belong to an operand key that some name prints."""
    valid = {target.dialect for target in all_targets()} | {*_SPELLINGS, *_LOWERS}
    names: dict[tuple[str, tuple[Dtype, ...]], str] = {}
    for dialect, rows in by_dialect.items():
        if dialect.lower() not in valid:
            raise KeyError(f"{dialect!r} is not a printer dialect; the dialects are {', '.join(sorted(valid))}")
        for operands, name in rows.items():
            names[(dialect.lower(), operands if isinstance(operands, tuple) else (operands,))] = name
    for cls in classes:
        if cls.dialect not in {dialect for dialect, _ in names}:
            raise ShapeError(f"{cls.__name__} prints {cls.dialect}: a native for another dialect never applies")
    declared = tuple(
        (operands if isinstance(operands, tuple) else (operands,), dtype) for operands, dtype in (results or {}).items()
    )
    printed_keys = {operands for _, operands in names}
    for operands, _ in declared:
        if operands not in printed_keys:
            raise ShapeError(f"a result dtype is declared for {operands}, which no name of this row prints")
    if declared and (undeclared := printed_keys - {operands for operands, _ in declared}):
        raise ShapeError(
            f"a row that declares result dtypes must declare one for every operand key it prints, and "
            f"{sorted(undeclared, key=str)} has none"
        )
    return Printed(names=names, collective=collective, impure=impure, results=declared)


def native(
    *targets: type[Target],
    minimum: Level | None = None,
    requires: Iterable[Feature] = (),
    collective: bool | None = None,
    impure: bool | None = None,
    reproducibility: frozenset[Reproducibility] | None = None,
    results: Mapping[Dtype | tuple[Dtype, ...], Dtype] | None = None,
    **by_dialect: Mapping[Dtype | tuple[Dtype, ...], str],
) -> Directive:
    """Printed names keyed by dialect keyword and then operand dtypes; a bare Dtype is a one-operand key. The rule takes
    the same `minimum`, `requires` and `reproducibility` as `add_row`, and an `a` arch minimum needs its `requires`.
    `collective` and `impure` state the effects of every name the row prints; a flag left out falls to the catalog row
    of the name, and a stated flag must agree with that row. `results` gives the result dtype of an operand key whose
    result is not the first operand's, such as a count of bits that is u32."""
    classes = _classes(targets)
    printed = _printed(classes, by_dialect, collective=collective, impure=impure, results=results)
    rule = Rule(
        targets=classes,
        minimum=minimum,
        requires=_features(requires),
        reproducibility=_modes(reproducibility),
    )
    return Directive(lambda table: _add(table, Specialization(rule=rule, lowering=printed)))


def _rule(
    targets: tuple[type[Target], ...],
    minimum: Level | None,
    requires: Iterable[Feature],
    operands: frozenset[Dtype] | None,
    binds: Mapping[str, frozenset[Dtype]] | None,
    result: frozenset[Dtype] | None,
    reproducibility: frozenset[Reproducibility] | None,
    kinds: frozenset[Container] | None = None,
) -> Rule:
    """The rule of a typed row: its targets, arch minimum, requirements, operand, bind and result types, and modes."""
    return Rule(
        targets=_classes(targets),
        minimum=minimum,
        requires=_features(requires),
        operands=operands,
        binds=_binds(binds),
        result=result,
        reproducibility=_modes(reproducibility),
        kinds=kinds,
    )


def compose(
    build: Builder,
    *targets: type[Target],
    minimum: Level | None = None,
    requires: frozenset[Feature] = frozenset(),
    operands: frozenset[Dtype] | None = None,
    binds: Mapping[str, frozenset[Dtype]] | None = None,
    result: frozenset[Dtype] | None = None,
    reproducibility: frozenset[Reproducibility] | None = None,
) -> Directive:
    """Lower the operation on the targets by building its IR: `build` returns the expression, and the row's rule is that
    of `add_row`, so a row for each operand type or target composes without a second table."""
    rule = _rule(targets, minimum, requires, operands, binds, result, reproducibility)
    return Directive(lambda table: _add(table, Specialization(rule=rule, lowering=Built(build=build))))


def compose_aligned(
    build: AlignedBuilder,
    *targets: type[Target],
    minimum: Level | None = None,
    requires: frozenset[Feature] = frozenset(),
    operands: frozenset[Dtype] | None = None,
    binds: Mapping[str, frozenset[Dtype]] | None = None,
    result: frozenset[Dtype] | None = None,
    reproducibility: frozenset[Reproducibility] | None = None,
) -> Directive:
    """Lower the operation on the targets by building its IR, as `compose` does, with one operand per argument: None
    where the call leaves an argument out with no default, so the builder decides what that omission means."""
    rule = _rule(targets, minimum, requires, operands, binds, result, reproducibility)
    return Directive(lambda table: _add(table, Specialization(rule=rule, lowering=Aligned(build=build))))


def alternatives(
    conditions: Sequence[Level | Condition | UnionType | Vendor],
) -> tuple[tuple[tuple[type[Target], ...], Level | None], ...]:
    """The rows a node of `.on` stands for: the `(targets, minimum)` of each alternative of its condition, and one row
    for every target when it has none. Several conditions are refused: `|` joins them as alternatives, `&` as one."""
    if not conditions:
        return (((), None),)
    if len(conditions) > 1:
        raise ShapeError("`.on` takes one condition: join several with `|` (either holds) or `&` (both hold)")
    rows: list[tuple[tuple[type[Target], ...], Level | None]] = []
    never: list[str] = []
    for term in Condition.of(conditions[0]).terms:
        vendors = {level.vendor for level in term}
        if len(vendors) != 1:  # an alternative that joins two vendors never holds: it is dropped, not refused
            never.append(" & ".join(map(str, term)))
            continue
        # a Vendor is the metaclass of the Target classes, which the checkers do not follow to `type[Target]`
        (vendor,) = cast("set[type[Target]]", vendors)
        strongest = max(
            (level for level in term if level.number is not None), key=lambda each: each.number or 0, default=None
        )
        rows.append(((vendor,), strongest))
    if not rows:
        joined = ", ".join(f"`{each}`" for each in never)
        raise ShapeError(f"{joined} join levels of two vendors, so no target meets them: use `|` for either")
    return tuple(rows)


def add_row[R, S](
    op: Callable[..., R],
    *targets: type[Target],
    minimum: Level | None = None,
    requires: frozenset[Feature] = frozenset(),
    operands: frozenset[Dtype] | None = None,
    binds: Mapping[str, frozenset[Dtype]] | None = None,
    result: frozenset[Dtype] | None = None,
    reproducibility: frozenset[Reproducibility] | None = None,
    kinds: frozenset[Container] | None = None,
) -> Callable[[Callable[..., S]], Callable[..., S]]:
    """Register a typed body for `op` on the targets, which applies under the `reproducibility` modes it names (every
    mode when it names none) and to the operand containers in `kinds` (every kind when it names none). The body must
    match the operation's shape, checked at import. A body registered for the very rule of a refusal takes its place:
    a family refuses a type on each of its targets, and the member that has a form in that type says so with a row."""
    operation_function = _function(op)
    _check_binds(operation_function, binds)
    rule = _rule(targets, minimum, requires, operands, binds, result, reproducibility, kinds)

    def register(impl: Callable[..., S]) -> Callable[..., S]:
        implementation = _function(impl)
        _check_shape(operation_function, implementation, operands)
        body = _body(implementation)
        with _LOCK:
            table = _table(operation_function)
            table.specs[:] = [s for s in table.specs if not (isinstance(s.lowering, Refused) and s.rule == rule)]
            _add(table, Specialization(rule=rule, lowering=body))
        return impl

    return register


_IMPLS: dict[Location, FunctionType] = {}  # the function of each registered body, by the site its definition starts at


def kernel_parameter_type(base: FunctionType, annotation: Hashable) -> str | None:
    """The type parameter of the kernel that an annotation names: `E` for `x: E`, and `Tile[E]` for `x: Tile[E]`."""
    params = base.__type_params__
    if named := [param.__name__ for param in params if param == annotation]:
        return named[0]
    return next((param.__name__ for arg in get_args(annotation) for param in params if param == arg), None)


def annotated_binds(
    base: FunctionType, impl: FunctionType, inherited: Mapping[str, frozenset[Dtype]] = MappingProxyType({})
) -> dict[str, frozenset[Dtype]]:
    """The dtypes a body of `@kernel.on` admits for each type parameter of the kernel.

    A parameter the kernel annotates with a type parameter (`x: E`, `x: Tile[E]`) takes the number types the body names
    for it. A body that names a type outside the bound of that type parameter is refused at registration."""
    binds: dict[str, frozenset[Dtype]] = {}
    for base_p, impl_p in zip(
        annotations.signature(base).parameters.values(), annotations.signature(impl).parameters.values(), strict=True
    ):
        if (name := kernel_parameter_type(base, base_p.annotation)) is None or impl_p.annotation is impl_p.empty:
            continue  # a parameter the body leaves unannotated keeps what its parent node says of it
        spelled = impl_p.annotation
        if base_p.annotation not in base.__type_params__:
            spelled = get_args(spelled)[0]  # the body spells the container, as the kernel does: `Tile[T.f16]`
        members = _named_types(spelled)
        if not (bounded := _bounded(spelled)) and not all(is_sketch_type(member) for member in members):
            raise ShapeError(f"a body of {base.__qualname__}.on names number types for {name}: {spelled!r}")
        dtypes = bounded or frozenset(from_sketch(member) for member in members)  # a bound names every type of it
        binds[name] = binds[name] & dtypes if name in binds else dtypes
    for name, dtypes in inherited.items():
        binds[name] = binds[name] & dtypes if name in binds else dtypes
    for name, dtypes in binds.items():
        bounded = _bounded(next(p for p in base.__type_params__ if p.__name__ == name))
        if bounded and not dtypes <= bounded:
            raise ShapeError(
                f"a body of {base.__qualname__}.on takes {name} outside its bound: {sorted(map(str, dtypes))}"
            )
    return binds


def _annotated_rank[A: Hashable](annotation: A) -> int | None:
    """The literal rank an annotation names: `Matrix[E]` is 2, `Vector[E]` is 1, and `Tensor[E, L[3]]` or
    `Tile[E, L[1]]` their literal; any other annotation, such as a `Tile[E]` of a rank the call decides, names none."""
    if isinstance(origin := get_origin(annotation), TypeAliasType):
        annotation = origin.__value__
    args = get_args(annotation)
    if len(args) == 2 and get_origin(args[1]) is Literal:
        return get_args(args[1])[0]
    return None


def annotated_ranks(base: FunctionType, impl: FunctionType, inherited: Mapping[str, int] | None) -> dict[str, int]:
    """The rank a node of `base` names for each parameter: its own annotation's literal rank, else its parent's. The
    kernel's own annotations are the default of a node that is a child of the root."""
    ranks = {
        name: found for name, found in (inherited if inherited is not None else annotated_ranks(base, base, {})).items()
    }
    for parameter in annotations.signature(impl).parameters.values():
        if parameter.annotation is not parameter.empty and (found := _annotated_rank(parameter.annotation)) is not None:
            ranks[parameter.name] = found
    return ranks


def _check_kernel_shape(base: FunctionType, impl: FunctionType) -> None:
    """A body of `@kernel.on` takes the parameters of the kernel: the same names, kinds and defaults."""
    names = [
        (p.name, p.kind, p.default is inspect.Parameter.empty) for p in annotations.signature(base).parameters.values()
    ]
    if names != [
        (p.name, p.kind, p.default is inspect.Parameter.empty) for p in annotations.signature(impl).parameters.values()
    ]:
        raise ShapeError(f"a body of {base.__qualname__}.on takes the parameters of {base.__qualname__}: {names}")


def add_node(
    base: FunctionType,
    impl: FunctionType,
    *,
    key: Condition | None,
    requires: frozenset[Feature],
    inherited: Mapping[str, frozenset[Dtype]] = MappingProxyType({}),
    inherited_ranks: Mapping[str, int] | None = None,
) -> tuple[dict[str, frozenset[Dtype]], dict[str, int]]:
    """Register `impl` as a node of the kernel `base`: one row for each alternative of its key, for the dtypes and the
    ranks its annotations name and its parent's. Both are returned, which its own children inherit."""
    _check_kernel_shape(base, impl)
    binds = annotated_binds(base, impl, inherited)
    ranks = annotated_ranks(base, impl, inherited_ranks)
    body = _body(impl)
    with _LOCK:
        if (table := _TABLES.get(base)) is None:
            table = _TABLES[base] = Table(base, kernel=True)
        for targets, minimum in alternatives(() if key is None else (key,)):
            rule = replace(
                _rule(targets, minimum, requires, None, binds, None, None, None), ranks=tuple(sorted(ranks.items()))
            )
            _add(table, Specialization(rule=rule, lowering=body))
        _IMPLS[body.site] = impl
    _bump()
    return binds, ranks


def routed(function: FunctionType) -> bool:
    """Whether a kernel has a registered specialization, so a call of it is routed to one."""
    return (table := _TABLES.get(function)) is not None and table.kernel


def function_of[**P, R](fn: Callable[P, R]) -> FunctionType:
    """The plain function a kernel or a body wraps, which the routes and the rows are keyed by."""
    return _function(fn)


def specialization_function(body: Body) -> FunctionType:
    """The function of a registered specialization body, by the site its definition starts at."""
    return _IMPLS[body.site]


def kernel_route(
    base: FunctionType,
    target: Target,
    binds: Mapping[str, Dtype],
    reproducibility: Reproducibility,
    ranks: Mapping[str, int] = MappingProxyType({}),
) -> Body | None:
    """The body a call of the kernel `base` runs on `target` with these bound dtypes: the best row that applies, or None
    for the kernel's own body.

    When no row applies, the kernel's own body is the route, so the call must be one its annotations admit: a dtype
    outside its bound is refused by name with the pair, which is the coverage check of each caller."""
    table = _TABLES.get(base)
    if table is None:
        return None
    key = Key(
        table=table,
        target=target,
        operands=(),
        binds=tuple(sorted(binds.items(), key=lambda item: item[0])),
        result=None,
        reproducibility=reproducibility,
        generation=generation(),
        ranks=tuple(sorted(ranks.items())),
    )
    if (consulted := _RECORDER.get()) is not None:
        consulted.setdefault(table, table.version)
    if matches := [spec for spec in table.specs if _matches(spec, key)]:
        best = max(matches, key=_rank).lowering
        if isinstance(best, Body):  # a kernel's rows are bodies only, registered by `add_node`
            return best
        raise ShapeError(f"{base.__qualname__} has a row that is not a body, which only `.on` registers")
    if misfit := [(n, r) for n, r in annotated_ranks(base, base, {}).items() if n in ranks and ranks[n] != r]:
        name, expected = misfit[0]
        variants = ", ".join(
            f"{name} of rank {rank}" for spec in table.specs for pname, rank in spec.rule.ranks if pname == name
        )
        raise TargetError(
            base.__qualname__,
            target.arch,
            f"`{name}` has rank {ranks[name]}, which no node of {base.__name__} takes ({variants or 'none'}) and its "
            f"own annotation does not either (rank {expected})",
            f"add a node, `@{base.__name__}.on` over a body that annotates `{name}` with the rank",
        )
    if _is_stub(base):  # no body of its own: a pair no row takes has no route, so it is refused by name
        pairs = ", ".join(f"{name}={dtype}" for name, dtype in key.binds) or "no dtype"
        raise TargetError(
            base.__qualname__,
            target.arch,
            f"no specialization of {base.__name__} takes {pairs} on {target.arch}, and its own body is `...`",
            f"add a `@{base.__name__}.on(<target>)` for this pair, or give the kernel a body",
        )
    return None  # the kernel's own body runs: it is the generic implementation, so specializing quietly is correct


@cache
def _is_stub(base: FunctionType) -> bool:
    """Whether a kernel's body is only `...`, after an optional docstring: a declaration with no body of its own, which
    a call can run only through a specialization. Read from the source, so the body is what the text says."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(base)))
    fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef))
    statements = [
        s
        for s in fn.body
        if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str))
    ]
    return (
        len(statements) == 1
        and isinstance(statements[0], ast.Expr)
        and isinstance(statements[0].value, ast.Constant)
        and statements[0].value.value is Ellipsis
    )


def overload[R, S](
    op: Callable[..., R],
    *targets: type[Target],
    minimum: Level | None = None,
    archs: Iterable[str] = (),
    scalar: bool = False,
    method: str | None = None,
) -> Callable[[Callable[..., S]], Callable[..., S]]:
    """Register a body for the types its parameters are annotated with: what `@exp.on` does.

    `def _(x: T.f16 | T.bf16)` is the form of the operation for those 2 types, on `targets` or on every target, and
    on the architectures `archs` names of them where the route is the fastest on some only. A row
    that a target has of its own for a type outranks it, as it outranks any body written for every target. The body
    has the parameter names of its operation; its annotations are its own, and they are the row. A body whose
    `if` does more than pick a value (`_branches`), or one registered as `scalar`, is a row for scalar operands
    alone. A body registered for a `method` is of that version of the operation, `tanh(x, method="approx")`,
    and one registered for none is of the precise version."""
    operation_function = _function(op)

    def register(impl: Callable[..., S]) -> Callable[..., S]:
        implementation = _function(impl)
        operands = annotated_operands(operation_function, implementation)
        kinds = frozenset({Container.SCALAR}) if scalar or _branches(implementation) else None
        general = _rule(targets or (Target,), minimum, frozenset(), operands, None, None, None, kinds)
        rule = replace(general, archs=frozenset(archs), route=method)
        with _LOCK:  # a refusal of the same types on the same target gives way to the body, as in `add_row`
            table = _table(operation_function)
            table.specs[:] = [s for s in table.specs if not (isinstance(s.lowering, Refused) and s.rule == rule)]
            _add(table, Specialization(rule=rule, lowering=_body(implementation)))
        return impl

    return register


def _branches(implementation: FunctionType) -> bool:
    """Whether a body holds an `if` that does more than pick a value: an arm with a raise, a store or a loop.

    Such an `if` takes one path for one value, so the body serves a scalar operand, and a tile, whose elements may
    take different paths, keeps the other rows of its operation. An `if` whose arms only assign names or return
    serves a tile too: capture computes both arms and selects, element by element (`Builder.select_arms`)."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(implementation)))
    picking = (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Return, ast.If, ast.Pass)
    arms = (item for node in ast.walk(tree) if isinstance(node, ast.If) for item in (*node.body, *node.orelse))
    return any(not isinstance(item, picking) for item in arms)


def _named_types[A](annotation: A) -> tuple[A, ...]:
    """The types one annotation of a body of `@op.on` names: the members of a union, the constraints of a
    type parameter, or the annotation itself."""
    if isinstance(annotation, UnionType):
        return get_args(annotation)
    return getattr(annotation, "__constraints__", ()) or (annotation,)


def _bounded[A](annotation: A) -> frozenset[Dtype]:
    """Every number type the bound of a type parameter admits, as `def _[I: Integer](x: I)` names every integer
    type; none where the annotation is no bounded type parameter."""
    if not isinstance(bound := getattr(annotation, "__bound__", None), type):
        return frozenset()
    return frozenset(dtype for dtype, sketch in SKETCH.items() if issubclass(get_origin(sketch) or sketch, bound))


def annotated_operands(op: FunctionType, impl: FunctionType) -> frozenset[Dtype]:
    """The number types the parameters of a body of `@op.on` are annotated with.

    Each annotation is a number type of `krn.types`, a union of them, a type parameter constrained to them
    (`def _[C: (c64, c128)](x: C)`, which keeps the operand's type for a checker where a union mixes its members),
    or one bounded by a class of them (`def _[I: Integer](x: I)`, every integer type).
    The parameters are named and ordered as the operation's are."""
    declared = [parameter[:2] for parameter in _shape(op).parameters]
    if declared != [parameter[:2] for parameter in _shape(impl).parameters]:
        raise ShapeError(f"a body of {op.__qualname__}.on takes the parameters of {op.__qualname__}: {declared}")
    named = [parameter.annotation for parameter in annotations.signature(impl).parameters.values()]
    admitted = frozenset().union(*(_bounded(annotation) for annotation in named))
    members = [member for annotation in named if not _bounded(annotation) for member in _named_types(annotation)]
    if not (members or admitted) or not all(is_sketch_type(member) for member in members):
        raise ShapeError(f"a body of {op.__qualname__}.on annotates each parameter with number types: {named}")
    return admitted | frozenset(from_sketch(member) for member in members if is_sketch_type(member))


def refuse[R](
    op: Callable[..., R],
    *targets: type[Target],
    reason: str,
    instead: str,
    minimum: Level | None = None,
    operands: frozenset[Dtype] | None = None,
    binds: Mapping[str, frozenset[Dtype]] | None = None,
    result: frozenset[Dtype] | None = None,
    reproducibility: frozenset[Reproducibility] | None = None,
) -> None:
    """An explicit refusal row. `instead` is required and may not be empty: a refusal names its way out (rule 14)."""
    if not instead.strip():
        raise ValueError(f"refuse({_function(op).__qualname__}): instead is required")
    _check_binds(_function(op), binds)
    rule = Rule(
        targets=_classes(targets),
        minimum=minimum,
        operands=operands,
        binds=_binds(binds),
        result=result,
        reproducibility=_modes(reproducibility),
    )
    with _LOCK:
        _add(_table(_function(op)), Specialization(rule=rule, lowering=Refused(reason=reason, instead=instead)))


def _bound_admits(param: Hashable, operands: frozenset[Dtype] | None) -> bool:
    """Whether the bound or the constraints of a body's type parameter admit every operand dtype of its row. A row that
    admits every dtype (`operands` None) is admitted by no narrowing bound. A complex operand is admitted by a bound on
    its own type and by a bound on the float type of its parts, which a body spells `x: cfp[F]`."""
    if operands is None:
        return False
    bound = getattr(param, "__bound__", None)
    accepts = [bound] if bound is not None else list(getattr(param, "__constraints__", ()))

    def kinds(dtype: Dtype) -> list[Hashable]:
        """The class of a dtype (`fp[...]` is the class `fp`), and of its parts when it has two."""
        own = [dtype] if dtype.part is None else [dtype, dtype.part]
        return [get_origin(to_sketch(each)) or to_sketch(each) for each in own]

    return all(
        any(
            isinstance(cls, type) and isinstance(kind, type) and issubclass(kind, cls)
            for cls in accepts
            for kind in kinds(dtype)
        )
        for dtype in operands
    )


def _check_shape(op: FunctionType, impl: FunctionType, operands: frozenset[Dtype] | None) -> None:
    """Refuse a body that has not the shape of its operation.

    A body may give a type parameter its own bound, and then only when that bound or its constraints admit every
    operand dtype of its row. An Apple body typed for FloatingPoint under an operation typed for any Scalar is admitted
    by a row of f32 operands and refused by a row that admits an integer.

    A body whose bound is another kind of number than the operation's (a complex body of a float function) is a row for
    that kind: its parameters keep the operation's names, kinds and defaults, and its annotations are its own, since
    the result of such a row may be another type (the modulus of a complex value is a float)."""
    expected, actual = _shape(op), _shape(impl)
    mismatch = ShapeError(f"{impl.__qualname__} has shape {actual}, {op.__qualname__} has {expected}")
    if len(expected.type_parameters) != len(actual.type_parameters):
        raise mismatch
    if _rebinds(impl, expected, actual, operands):
        if [parameter[:3] for parameter in expected.parameters] != [parameter[:3] for parameter in actual.parameters]:
            raise mismatch
        return
    # a specialization is scalar; the compiler lifts it elementwise
    if not _same_shape(expected, _narrowed(expected, actual)):
        raise mismatch


def _rebinds(impl: FunctionType, expected: Shape, actual: Shape, operands: frozenset[Dtype] | None) -> bool:
    """Whether a body gives a type parameter a bound in place of the operation's own.

    Each bound a body gives is checked against the operands of its row, and one that does not admit them is refused."""
    rebound = False
    for param, own, (_, expected_bound, _) in zip(
        impl.__type_params__, actual.type_parameters, expected.type_parameters, strict=True
    ):
        narrows = getattr(param, "__bound__", None) is not None or getattr(param, "__constraints__", ())
        if own[1] == expected_bound or not narrows:
            continue
        if not _bound_admits(param, operands):
            row = "every dtype" if operands is None else ", ".join(map(str, operands))
            raise ShapeError(
                f"{impl.__qualname__} bounds {param.__name__} to {getattr(param, '__bound__', None)}, which does "
                f"not admit every operand of its row ({row}), so the row is refused"
            )
        rebound = rebound or expected_bound != "None"
    return rebound


def _narrowed(expected: Shape, actual: Shape) -> Shape:
    """A body's shape with each bound it gives an unbounded type parameter of the operation left out."""
    narrowed = tuple(
        (kind, "None", "()") if expected_bound == "None" else (kind, bound, constraints)
        for (kind, bound, constraints), (_, expected_bound, _) in zip(
            actual.type_parameters, expected.type_parameters, strict=True
        )
    )
    return Shape(type_parameters=narrowed, parameters=actual.parameters, returns=actual.returns)


_CONTAINERS = ("krn.frontend.tile.Tile[", "krn.frontend.tensor.Tensor[")


def _same_shape(expected: Shape, actual: Shape) -> bool:
    """Whether a body's shape is the operation's. Where the operation spells an elementwise union of a type parameter,
    its Tile and its Tensor, with or without a literal beside them, the body may spell the scalar members alone, or
    the bare type parameter, which a literal operand has taken by then; every other spelling must be equal, and so
    must the names, kinds, defaults and type parameters."""

    def admits(spelled: str, written: str) -> bool:
        members = spelled.split(" | ")
        scalars = [member for member in members if not member.startswith(_CONTAINERS)]
        lifted = len(scalars) < len(members) and re.fullmatch(r"P\d+", scalars[0]) is not None
        return written == spelled or (lifted and written in (" | ".join(scalars), scalars[0]))

    return (
        expected.type_parameters == actual.type_parameters
        and len(expected.parameters) == len(actual.parameters)
        and all(
            (name, kind, default) == (other, other_kind, other_default) and admits(annotation, written)
            for (name, kind, default, annotation), (other, other_kind, other_default, written) in zip(
                expected.parameters, actual.parameters, strict=True
            )
        )
        and admits(expected.returns, actual.returns)
    )


def _shape(function: FunctionType) -> Shape:
    """Type parameters are renamed by position, so `F` and `T` compare equal; the rest is compared as written."""
    slots = {param.__name__: f"P{i}" for i, param in enumerate(function.__type_params__)}

    def normal(spelled: str) -> str:
        for name, slot in slots.items():
            spelled = re.sub(rf"\b{name}\b", slot, spelled)
        return spelled

    signature_of = annotations.signature(function)
    return Shape(
        type_parameters=tuple(
            (
                repr(type(param)),
                normal(repr(getattr(param, "__bound__", None))),
                normal(repr(getattr(param, "__constraints__", ()))),
            )
            for param in function.__type_params__
        ),
        parameters=tuple(
            (p.name, p.kind.name, p.default is not inspect.Parameter.empty, normal(repr(p.annotation)))
            for p in signature_of.parameters.values()
        ),
        returns=normal(repr(signature_of.return_annotation)),
    )


def signature[R](
    op: Callable[..., R],
    target: Target,
    operands: Iterable[Dtype] = (),
    *,
    result: Dtype | None = None,
    reproducibility: Reproducibility = Reproducibility.NATIVE,
    binds: Mapping[str, Dtype] | None = None,
    inferred: Mapping[str, Dtype] | None = None,
    selectors: Iterable[int] = (),
    kind: Container = Container.SCALAR,
    **keywords: Dtype,
) -> Key:
    """The key of a call under the mode `reproducibility` it is captured under. A keyword whose parameter is annotated
    `type[X]` binds the type parameter X to its dtype, so `Acc=F64` binds `A` in `sum(x, *, Acc: type[A] | None)`.
    `binds` maps parameter names to dtypes the same way, for a caller that binds them from its arguments. `inferred`
    maps a type parameter to the dtype of the operand annotated with it, so a row can name the type of that one
    operand; a type argument wins over it. `selectors` lists the operand positions that are plain `int` selectors
    (see Key)."""
    function = _function(op)
    named = {**(binds or {}), **keywords}
    bound: dict[str, Dtype] = dict(inferred or {})
    if named:  # only a call that binds a type parameter reads the signature
        parameters = annotations.signature(function).parameters
        for keyword, dtype in named.items():
            if keyword not in parameters:
                raise ShapeError(f"{function.__qualname__} has no parameter {keyword} to bind {dtype}")
            bound[_type_parameter(parameters[keyword].annotation)] = dtype
    return Key(
        table=_table(function),
        target=target,
        operands=tuple(operands),
        binds=tuple(sorted(bound.items())),
        result=result,
        reproducibility=reproducibility,
        generation=_GENERATION,
        selectors=tuple(selectors),
        kind=kind,
    )


def _type_parameter(annotation: GenericAlias | UnionType | type) -> str:
    """The type parameter X of an annotation `type[X]` or `type[X] | None`."""
    if get_origin(annotation) is UnionType:
        annotation = next(arg for arg in get_args(annotation) if get_origin(arg) is type)
    if get_origin(annotation) is not type:
        raise ShapeError(f"a type-parameter keyword must be annotated type[X], got {annotation!r}")
    return get_args(annotation)[0].__name__


def _admits(entry: Entry, target: Target) -> bool:
    if isinstance(entry, Level):
        return entry.matches(target)
    if isinstance(entry, type):
        return isinstance(target, entry)
    return target == entry


def _entry_names(entries: tuple[Entry, ...]) -> str:
    return " or ".join(
        f"{e.vendor.__name__} >= {e.number}" if isinstance(e, Level) else e.__name__ if isinstance(e, type) else e.arch
        for e in entries
    )


def versions[R](op: Callable[..., R], default: str) -> None:
    """Declare that a call of `op` picks a version with `method=`; one that names none takes `default`."""
    with _LOCK:
        _table(_function(op)).set_method(default)


def state(function: FunctionType, dtype: Dtype, method: str, bounds: Mapping[type[Target], float]) -> None:
    """Record the largest error one version of `function` states for `dtype` on each family of devices.

    The bounds are in units of the type at the value. An approximate version means the same on every device, at
    most 2**-11 of the value, so a bound past that is refused when it is stated."""
    ceiling = 2.0 ** (dtype.man + 1 - APPROX_BITS)
    if method != PRECISE and any(units > ceiling for units in bounds.values()):
        reason = f"an approximate version is within 2**-{APPROX_BITS} of the value, {ceiling:g} units of {dtype}"
        raise ShapeError(f"{function.__qualname__}: {reason}")
    with _LOCK:
        _table(function).bounds.update({(method, family, dtype): units for family, units in bounds.items()})


def stated(function: FunctionType, target: Target, dtype: Dtype, method: str) -> float | None:
    """The error a version of `function` states on `target` for `dtype`, or None where it states none."""
    bounds = _table(function).bounds.items()
    here = ((version, kind) == (method, dtype) and isinstance(target, family) for (version, family, kind), _ in bounds)
    return next((units for (_, units), found in zip(bounds, here, strict=True) if found), None)


def has_versions(function: FunctionType) -> bool:
    """Whether a call of `function` picks its version with `method=`."""
    return _table(function).method is not None


def methods(function: FunctionType) -> list[str]:
    """The names `method=` takes for `function`, the default first; none for a function with one version."""
    table = _table(function)
    if table.method is None:
        return []
    named = {spec.rule.route for spec in table.specs if spec.rule.route is not None}
    return [table.method, *sorted(({PRECISE, NATIVE} | named) - {table.method})]


def version(function: FunctionType, named: str | None) -> str:
    """The version a call of `function` takes: the one in force where it is written, else its own.

    `named` is the version the call names or the body around it runs in. With neither, a function with versions
    takes its default, and a function with one version is precise, as are the calls its body makes."""
    return named or _table(function).method or PRECISE


def on_route(key: Key, name: str) -> Key | None:
    """`key` in the version `name`, or None where no row of that version answers it.

    The precise version is the rows with no version name: a body of krn's where one is kept, else the device's
    own function. The native version is the device's own function alone (`_of_version`)."""
    if name == PRECISE:
        return key
    asked = replace(key, route=name)
    return asked if any(_matches(spec, asked) for spec in key.table.specs) else None


def available(key: Key) -> list[str]:
    """The versions that have a row for `key`, of those its function names."""
    return [name for name in methods(key.function) if on_route(replace(key, route=None), name) is not None]


def _of_version(spec: Specialization, route: str | None) -> bool:
    """Whether a row is of the version `route`; a native row has no version name and no body of krn's."""
    if route == NATIVE:
        return spec.rule.route is None and isinstance(spec.lowering, Printed | Built)
    return spec.rule.route == route


def _matches(spec: Specialization, key: Key, *, with_result: bool = True) -> bool:
    rule = spec.rule
    if not _of_version(spec, key.route) or (rule.targets and not isinstance(key.target, rule.targets)):
        return False
    if rule.archs and key.target.arch not in rule.archs:
        return False
    if rule.minimum is not None and not rule.minimum.matches(key.target):
        return False
    if not rule.requires <= key.target.features:
        return False
    typed = [d for position, d in enumerate(key.operands) if position not in key.selectors]
    if rule.operands is not None and not all(d in rule.operands for d in typed):
        return False
    if rule.kinds is not None and key.kind not in rule.kinds:
        return False
    if rule.reproducibility is not None and key.reproducibility not in rule.reproducibility:
        return False
    bound = dict(key.binds)
    if any(bound.get(name) not in allowed for name, allowed in rule.binds):
        return False
    known = dict(key.ranks)  # a rank the call does not state is no reason to refuse the row
    if any(name in known and known[name] != rank for name, rank in rule.ranks):
        return False
    if with_result and rule.result is not None and key.result not in rule.result:
        return False
    if isinstance(spec.lowering, Printed):
        return (key.target.dialect, key.operands) in spec.lowering.names
    return True


@cache
def resolve(key: Key) -> Lowering:
    """The lowering of one signature. Pure in the key, which carries the generation and the reproducibility mode."""
    table = key.table
    if table.only and not (
        any(_admits(entry, key.target) for entry in table.only) and table.only_requires <= key.target.features
    ):
        reason = f"runs only on {_entry_names(table.only)}, not on {key.target.arch}"
        return Refused(reason=reason, instead=table.instead)
    dialect = key.target.dialect
    for dtype in (*key.operands, *([key.result] if key.result is not None else [])):
        if (dialect, dtype) in DIALECT_REFUSED:
            reason, instead = DIALECT_REFUSED[(dialect, dtype)]
            return Refused(reason=f"{dtype} operands: {reason}", instead=instead)
    if key.result is None and any(
        spec.rule.result is not None and _matches(spec, key, with_result=False) for spec in table.specs
    ):
        raise ShapeError(f"{table.name} has a row for a named result that applies here, so a call must name its result")
    matches = [spec for spec in table.specs if _matches(spec, key)]
    if not matches:  # no_backend_instead names the backends; a target that one builds takes the table's types
        if choose(key.target).chosen is None:
            return Refused(reason=f"{table.name} has no backend on {key.target.arch} yet", instead=no_backend_instead())
        restricted = any(spec.rule.reproducibility is not None for spec in table.specs)
        mode = f" under reproducibility={key.reproducibility}" if restricted else ""
        operands = ", ".join(map(str, key.operands))
        return Refused(reason=f"no lowering for the operand types {operands}{mode}", instead=table.instead)
    best = max(matches, key=_rank)
    match best.lowering:
        case Printed(names=names) as printed:
            return Native(name=names[(dialect, key.operands)], result=printed.result(key.operands))
        case Body() | Built() | Aligned() | Refused():
            return best.lowering


def lower_at(key: Key, span: Span) -> Body | Built | Aligned | Native:
    """What a capture lowers a call to: a body it expands, IR it builds, a printed name it emits as the node the printer
    reads, or the refusal it raises with its way out. The consulted table is recorded for the capture that asks."""
    try:
        lowering = resolve(key)
    except ShapeError as error:
        raise CaptureError(span, str(error)) from error
    if (consulted := _RECORDER.get()) is not None:
        consulted.setdefault(key.table, key.table.version)
    match lowering:
        case Refused(reason=reason, instead=instead):
            raise TargetError(key.table.name, key.target.arch, reason, instead, span=span)
        case Native() | Body() | Built() | Aligned():
            return lowering


def native_lowering(key: Key) -> Native | None:
    """The printed row of `key`'s operation for `key`'s target, whatever bodies the table also holds: what a composed
    body calls for the native form its guard keeps below the bound. None where the target has no printed row."""
    for spec in key.table.specs:
        if isinstance(spec.lowering, Printed) and _matches(spec, key):
            printed = spec.lowering
            return Native(name=printed.names[(key.target.dialect, key.operands)], result=printed.result(key.operands))
    return None


def verify(body: Body, span: Span) -> None:
    """Refuse a body whose source changed since it was registered, or that had no source text then (BL1). A capture
    calls it once per body, since it reads every file the body reaches."""
    if not body.digest:
        reason = "had no source text when it was registered, so its edits cannot be checked"
        raise CaptureError(span, f"`{body.name}` {reason}: define it in a file and re-register")
    if closure_digest(body.site) != body.digest:
        raise CaptureError(span, f"`{body.name}` was edited after it was registered: re-register or restart")


def register_spelling(dialect: str, spell: Spelling) -> None:
    """A backend's spelling of printed names for its dialect, which `explain` reads so it names the symbol emitted."""
    _SPELLINGS[dialect] = spell


def register_lowers(dialect: str, lowers: Callable[[str], bool]) -> None:
    """The printed names a dialect's printer has a spelling for, from its own name tables. Capture asks it, so a name
    the printer cannot spell is refused where the call is, not when the kernel prints."""
    _LOWERS.setdefault(dialect, []).append(lowers)


def lowers(target: Target, name: str) -> bool:
    """Whether the printer of `target` spells the printed name `name`: a name none of its dialect's tables holds is not
    spelled, and a target whose dialect registers no tables spells none."""
    return any(predicate(name) for predicate in _LOWERS.get(target.dialect, ()))


def dialect_name(target: Target) -> str:
    """The printer dialect of `target`, as a message names it: `nvvm` for NVIDIA, `air` for Apple."""
    return target.dialect


def _emitted(key: Key, name: str) -> str:
    spell = _SPELLINGS.get(key.target.dialect)
    return spell(key.target, name, key.operands[0]) if spell is not None and key.operands else name


def explain(key: Key) -> str:
    match resolve(key):
        case Body() if key.table.numerics is Numerics.FAST:
            how = f"exact implementation used: {key.target.arch} has no approximate native form"
        case Body():
            how = f"composed by {key.table.name}"
        case Built() | Aligned():
            how = f"built by {key.table.name}, which the printer spells for the target"
        case Native(name=name):
            how = f"emitted as {_emitted(key, name)}"
        case Refused(reason=reason, instead=instead):
            how = f"refused: {reason}. {instead}".rstrip()
    operands = ", ".join(map(str, key.operands))
    return f"{key.table.name} on {key.target.arch} ({operands}): {how}"


def lowering_kind(key: Key) -> str:
    """The route of a call that lowers: `native` when the table prints a name, `built` when a row builds IR for the
    printer to spell, and `composed` when a body of krn code is expanded."""
    match resolve(key):
        case Native():
            return "native"
        case Built() | Aligned():
            return "built"
        case _:
            return "composed"


def seal[**P, R](op: Callable[P, R]) -> None:
    """The import check that a table can always say why it refuses: no generic body needs an instead text."""
    table = _table(_function(op))
    if table.kernel:
        return  # a kernel's own body is its generic route; a `...` body refuses in `kernel_route`, with its own instead
    if table.selection is not None and table.selection.default is None:
        return  # every call selects another operation, whose table says why it refuses
    if not any(_is_generic(spec) for spec in table.specs) and not table.instead:
        raise ShapeError(f"{table.name} has no generic body, so it needs an instead text for the missing lowering")


def seal_all() -> None:
    """Seal every operation registered so far, so a refusal that reaches the user always names its way out (m4)."""
    for table in tuple(_TABLES.values()):
        seal(table.function)
