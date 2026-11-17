"""The boundary between the common semantic IR and a backend: ordered adapter passes that lower a kernel for one target,
and the typed records that carry what a pass must keep across them.

A pass declares the IR kinds it accepts and the kinds it produces. `lower` checks both sides of every pass: an illegal
node is refused before the pass runs or after it, and a kernel that loses or moves an effect, a source span, an
exception region, a memory declaration or a numeric guarantee fails at the boundary of the pass that did it, never
inside a backend. Every failure names the pass, the target and the original source location. The records are in-process
dataclasses; a serialized schema waits for a process that needs one.
"""

import hashlib
import marshal
from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from dataclasses import field
from enum import StrEnum, auto
from functools import cache
from itertools import zip_longest
from types import CodeType, FunctionType
from typing import ClassVar, get_args

from krn._internals.dataclass import value
from krn._internals.forms import underlying

from ..errors import CaptureError, Span
from ..facts.targets import Target
from ..frontend.atomic import MemoryScope
from .contract import NumericContract
from .ir import (
    Accumulate,
    Atomic,
    Breakpoint,
    Consume,
    CopyComplete,
    CopyIssue,
    Effect,
    Expr,
    Intrinsic,
    Kernel,
    Node,
    Print,
    Release,
    Reraise,
    Stmt,
    Store,
    Sync,
    TensorRef,
    TileStore,
    Try,
)
from .space import expressions, nested
from .validity import walk


class EffectKind(StrEnum):
    STORE = auto()
    ACCUMULATE = auto()
    SYNC = auto()
    EFFECT = auto()
    ATOMIC = auto()
    COPY_ISSUE = auto()
    COPY_COMPLETE = auto()
    CONSUME = auto()
    RELEASE = auto()
    BREAKPOINT = auto()
    PRINT = auto()


COPY_EFFECTS = frozenset({EffectKind.COPY_ISSUE, EffectKind.COPY_COMPLETE, EffectKind.CONSUME, EffectKind.RELEASE})

_STATEMENT_KINDS: dict[type[Stmt], EffectKind] = {
    Store: EffectKind.STORE,
    TileStore: EffectKind.STORE,
    Accumulate: EffectKind.ACCUMULATE,
    Sync: EffectKind.SYNC,
    Effect: EffectKind.EFFECT,
    CopyIssue: EffectKind.COPY_ISSUE,
    CopyComplete: EffectKind.COPY_COMPLETE,
    Consume: EffectKind.CONSUME,
    Release: EffectKind.RELEASE,
    Breakpoint: EffectKind.BREAKPOINT,
    Print: EffectKind.PRINT,
}


def _classes(base: type[Node]) -> set[type[Node]]:
    """`base` and every class below it, so a node that subclasses another node, such as `Truncate`, is a kind too."""
    return {base, *(cls for sub in base.__subclasses__() for cls in _classes(sub))}


EVERY_KIND: frozenset[type[Node]] = frozenset({*_classes(Expr) - {Expr}, *get_args(Stmt.__value__)})


@value
class EffectRecord:
    """One effect of a body: its kind, the source span that wrote it and the tensor it names, when it names one."""

    kind: EffectKind
    span: Span
    tensor: tuple[str, ...] | None = None


@value
class PassIdentity:
    """What fixes one pass's output: its name, declared version, the digest of its `run` bytecode with the package
    functions it reaches, and its options."""

    name: str
    version: str
    digest: str
    options: tuple[tuple[str, str], ...]


@value
class Lowered:
    """A kernel that passed every adapter pass, with the effects it had on entry and the identities of the passes that
    ran, in the order they ran."""

    kernel: Kernel
    effects: tuple[EffectRecord, ...]
    passes: tuple[PassIdentity, ...]

    @property
    def snapshot(self) -> str:
        """The digest of the pass identities in order and the numeric contract: the compilation identity that cache keys
        carry, so a changed pass, version, option or order yields a new artifact."""
        return hashlib.sha256(repr((self.passes, self.kernel.contract)).encode()).hexdigest()


class BoundaryError(CaptureError):
    """A pass broke the boundary, or a verifier rejected its kernel. The message names the pass and the target; the
    span is the original source location of the node, effect or declaration that broke."""

    def __init__(self, pass_name: str, target: str, span: Span | None, message: str) -> None:
        super().__init__(span, f"pass {pass_name!r} on {target} {message}")


class AdapterPass(ABC):
    """One step of lowering for one target. It names itself, declares the IR kinds it accepts and produces, and returns
    a kernel that keeps what its input had: effects, source map, exception regions, memory and numeric contract."""

    name: ClassVar[str]
    version: ClassVar[str] = "1"
    accepts: ClassVar[frozenset[type[Node]]] = EVERY_KIND
    produces: ClassVar[frozenset[type[Node]]] = EVERY_KIND

    @abstractmethod
    def run(self, kernel: Kernel, target: Target) -> Kernel: ...

    def identity(self) -> PassIdentity:
        """The identity a compile records for this pass. The digest covers the bytecode of `run` and of the functions
        and classes of its package that `run` names, so an edited helper changes it too. A method called on an object
        that `run` does not name is not followed, so bump `version` for that. Instance attributes are the options."""
        return PassIdentity(
            name=self.name,
            version=self.version,
            digest=_digest(type(self).run, type(self)),
            options=tuple(sorted((key, repr(value)) for key, value in vars(self).items())),
        )


@cache
def _digest(run: FunctionType, owner: type) -> str:
    """The digest of `run` and of the functions it reaches, in the order the walk meets them."""
    package = run.__module__.partition(".")[0]
    reached: dict[FunctionType, None] = {}
    pending = [run]
    while pending:
        function = pending.pop()
        if function not in reached:
            reached[function] = None
            pending.extend(_reached(function, owner, package))
    digest = hashlib.sha256()
    for function in reached:
        digest.update(_code_bytes(function.__code__))
    return digest.hexdigest()


def _code_bytes(code: CodeType) -> bytes:
    """The fields that fix what `code` computes, nested code objects included. Marshal copies the live bytecode, which a
    free-threaded build may be specializing while another thread runs the function, so the digest of a running function
    would change; these fields are not rewritten by execution."""
    consts = tuple(_code_bytes(const) if isinstance(const, CodeType) else const for const in code.co_consts)
    return marshal.dumps(
        (
            consts,
            code.co_code,
            code.co_names,
            code.co_varnames,
            code.co_cellvars,
            code.co_freevars,
            code.co_exceptiontable,
            code.co_linetable,
            code.co_filename,
            code.co_name,
            code.co_qualname,
            code.co_firstlineno,
            code.co_flags,
            code.co_argcount,
            code.co_posonlyargcount,
            code.co_kwonlyargcount,
            code.co_stacksize,
        )
    )


def _reached(function: FunctionType, owner: type, package: str) -> Iterator[FunctionType]:
    """The functions of `package` that `function` names: a function or an operation form's function, or every method of
    a class, found as a global of its module, else as an attribute of `owner`."""
    for name in _names(function.__code__):
        found = function.__globals__.get(name, getattr(owner, name, None))
        candidates = _methods(found) if isinstance(found, type) else (underlying(found),)
        yield from (
            candidate
            for candidate in candidates
            if candidate is not None and candidate.__module__.partition(".")[0] == package
        )


def _methods(cls: type) -> Iterator[FunctionType]:
    """The functions a class defines, with a static or class method unwrapped to its function and a form to its
    function."""
    for member in vars(cls).values():
        function = underlying(member.__func__ if isinstance(member, (staticmethod, classmethod)) else member)
        if function is not None:
            yield function


def _names(code: CodeType) -> Iterator[str]:
    """The names `code` loads, including those of the functions and lambdas nested in it."""
    yield from code.co_names
    for const in code.co_consts:
        if isinstance(const, CodeType):
            yield from _names(const)


@value
class _Region:
    """A `try` without its statements: how many each part holds, and what each handler catches. The statements are kept
    as effects and source spans, so a rewritten value inside a region does not change the region."""

    span: Span = field(compare=False)
    parts: tuple[int, ...]
    catches: tuple[tuple[tuple[type[BaseException], ...], str | None], ...]


@value
class _Ledger:
    """What a pass must keep: the kernel span, the effects, the source map (every statement's span and each handler's),
    the exception regions, the memory the kernel declares and its numeric contract."""

    span: Span
    effects: tuple[EffectRecord, ...]
    sources: tuple[Span, ...]
    regions: tuple[_Region | Reraise, ...]
    written: frozenset[tuple[str, ...]]
    shared: tuple[TensorRef, ...]
    contract: NumericContract

    @classmethod
    def of(cls, kernel: Kernel) -> _Ledger:
        return cls(
            span=kernel.span,
            effects=tuple(_effects(kernel.body)),
            sources=tuple(_sources(kernel.body)),
            regions=tuple(_regions(kernel.body)),
            written=kernel.written,
            shared=kernel.shared,
            contract=kernel.contract,
        )

    def require(self, name: str, target: str, after: _Ledger) -> None:
        if after.span != self.span:
            raise BoundaryError(name, target, self.span, f"moved the kernel span to {after.span}")
        for index, (was, now) in enumerate(zip_longest(self.effects, after.effects)):
            if was != now:
                message = f"changed effect {index}: {_describe(was)} became {_describe(now)}"
                raise BoundaryError(name, target, (was or now).span, message)
        for index, (was, now) in enumerate(zip_longest(self.sources, after.sources)):
            if was != now:
                raise BoundaryError(name, target, was or now, f"changed source span {index}: {was} became {now}")
        for index, (was, now) in enumerate(zip_longest(self.regions, after.regions)):
            if was != now:
                raise BoundaryError(name, target, (was or now).span, f"changed exception region {index}")
        if (self.written, self.shared) != (after.written, after.shared):
            raise BoundaryError(name, target, self.span, "changed the memory the kernel declares")
        if self.contract != after.contract:
            raise BoundaryError(name, target, self.span, "changed the numeric contract the kernel requests")


def lower(kernel: Kernel, target: Target, passes: Sequence[AdapterPass]) -> Lowered:
    """The kernel after `passes` for `target`, with the effects it had on entry. A pass whose input or output is
    illegal, or that changes what the boundary keeps, raises `BoundaryError`."""
    entry = _Ledger.of(kernel)
    for adapter in passes:
        kernel = _run(adapter, kernel, target)
        entry.require(adapter.name, target.arch, _Ledger.of(kernel))
    return Lowered(kernel=kernel, effects=entry.effects, passes=tuple(adapter.identity() for adapter in passes))


def _run(adapter: AdapterPass, kernel: Kernel, target: Target) -> Kernel:
    """The kernel after one pass, with its declared input and output checked and a verifier's rejection named."""
    _check_legal(adapter, kernel, target, adapter.accepts, "takes in")
    try:
        produced = adapter.run(kernel, target)
    except CaptureError as error:
        raise BoundaryError(adapter.name, target.arch, error.span, f"rejected the kernel: {error.message}") from error
    _check_legal(adapter, produced, target, adapter.produces, "gives out")
    return produced


def _check_legal(
    adapter: AdapterPass, kernel: Kernel, target: Target, kinds: frozenset[type[Node]], direction: str
) -> None:
    node = _illegal(kernel, kinds)
    if node is not None:
        raise BoundaryError(
            adapter.name,
            target.arch,
            node.span,
            f"{direction} IR node {type(node).__name__}, which it does not declare",
        )


def _illegal(kernel: Kernel, kinds: frozenset[type[Node]]) -> Node | None:
    """The first statement or expression of `kernel`, in source order, whose kind is not in `kinds`."""
    for statement in walk(kernel.body):
        for node in (statement, *(inner for root in expressions(statement) for inner in nested(root))):
            if type(node) not in kinds:
                return node
    return None


def effects_of(kernel: Kernel) -> tuple[EffectRecord, ...]:
    """The effects of a kernel's body in source order: each statement's own effect, then the atomics its expressions
    perform, with nested bodies after the statement that holds them."""
    return tuple(_effects(kernel.body))


def system_scope_atomics(kernel: Kernel) -> bool:
    """Whether the kernel holds an atomic that must be seen system-wide: a system-scope `Atomic`, or an `atomic_system.`
    intrinsic, which carries its scope in its name."""
    return any(
        (isinstance(found, Atomic) and found.scope is MemoryScope.SYSTEM)
        or (isinstance(found, Intrinsic) and found.name.startswith("atomic_system."))
        for statement in walk(kernel.body)
        for root in expressions(statement)
        for found in nested(root)
    )


def _effects(body: tuple[Stmt, ...]) -> Iterator[EffectRecord]:
    for s in walk(body):
        if kind := _STATEMENT_KINDS.get(type(s)):
            yield EffectRecord(kind=kind, span=s.span, tensor=_tensor(s))
        for e in expressions(s):
            for found in nested(e):
                if isinstance(found, Atomic):
                    yield EffectRecord(kind=EffectKind.ATOMIC, span=found.span, tensor=found.tensor.path)


def _sources(body: tuple[Stmt, ...]) -> Iterator[Span]:
    for s in walk(body):
        yield s.span
        if isinstance(s, Try):
            yield from (handler.span for handler in s.handlers)


def _regions(body: tuple[Stmt, ...]) -> Iterator[_Region | Reraise]:
    for s in walk(body):
        match s:
            case Try(body=inner, handlers=handlers, orelse=orelse, final=final):
                parts = (len(inner), len(orelse), len(final), *(len(h.body) for h in handlers))
                yield _Region(span=s.span, parts=parts, catches=tuple((h.classes, h.name) for h in handlers))
            case Reraise():
                yield s


def _tensor(s: Stmt) -> tuple[str, ...] | None:
    match s:
        case Store(tensor=ref) | TileStore(tensor=ref):
            return ref.path
        case CopyIssue(buffer=ref) | CopyComplete(buffer=ref) | Consume(buffer=ref) | Release(buffer=ref):
            return ref.path
    return None


def _describe(record: EffectRecord | None) -> str:
    if record is None:
        return "nothing"
    named = f" on {'.'.join(record.tensor)}" if record.tensor else ""
    return f"{record.kind}{named} at {record.span}"
