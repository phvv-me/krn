"""The order of asynchronous copies: each copy is issued, completed, consumed and released, in that order.

A copy fills one stage of a ring buffer, named by its buffer, its stage index and its generation (the lap of the ring
that it belongs to). A consumer reads a stage only after the completion of that same generation, and a completion
orders only the copy it names: it does not complete a later matrix operation or any other memory, a barrier does not
complete a copy, and a token from an earlier lap cannot satisfy a later dependency. A stage stays occupied from its
issue until its release, so a new generation waits for the release of the one before it.

This is the serialized reading: a loop body must leave each copy stage as it found it, so each iteration finishes its
copies before the next one starts. Overlapping schedules are a later lowering's concern and need none of these rules
changed.
"""

from dataclasses import replace
from functools import reduce

from krn._internals.dataclass import value

from ..errors import CaptureError, Span
from .ir import (
    Atomic,
    Binary,
    Const,
    Consume,
    CopyComplete,
    CopyIssue,
    Expr,
    For,
    If,
    Load,
    Release,
    RingRead,
    Stmt,
    Store,
    TensorRef,
    TileLoad,
    TileStore,
    Try,
    Var,
    While,
)
from .memory_model import Scope
from .space import expressions, nested
from .validity import walk

type Key = tuple[tuple[str, ...], int]
type Copies = dict[Key, _Copy]
SCOPES = tuple(Scope)


@value
class _Copy:
    """A copy issued and not yet released, with how far it has got."""

    generation: Expr
    participants: Scope
    issued_at: Span
    complete: bool = False
    consumed: bool = False


def check(body: tuple[Stmt, ...]) -> None:
    """Raise a `CaptureError` at the first copy effect that breaks the order, or at a copy the kernel never releases."""
    leftover = next(iter(_Order().block(body, {}).values()), None)
    if leftover is not None:
        raise CaptureError(leftover.issued_at, "this copy is never released: release each stage after its consumers")


def has_copies(body: tuple[Stmt, ...]) -> bool:
    """Whether a body holds any copy effect, at any depth."""
    return any(isinstance(s, CopyIssue | CopyComplete | Consume | Release) for s in walk(body))


def _name(path: tuple[str, ...]) -> str:
    return ".".join(path)


def _generation(e: Expr) -> str:
    match e:
        case Var(name=name):
            return name
        case Const(value=value):
            return str(value)
        case Binary(op=op, lhs=lhs, rhs=rhs):
            return f"({_generation(lhs)} {op} {_generation(rhs)})"
    return type(e).__name__.lower()


def _settled(before: Copies, after: Copies) -> bool:
    """Whether a loop body left every copy as it found it. A consumer may run once per iteration, so `consumed` may
    change; the issue, the generation and the completion may not."""
    return before.keys() == after.keys() and all(
        before[key].generation == after[key].generation and before[key].complete == after[key].complete
        for key in before
    )


class _Order:
    """Walks a body in program order, carrying the copies in flight. Each statement returns the copies after it."""

    def block(self, body: tuple[Stmt, ...], copies: Copies) -> Copies:
        for s in body:
            copies = self.statement(s, copies)
        return copies

    def statement(self, s: Stmt, copies: Copies) -> Copies:
        for e in expressions(s):
            for found in nested(e):
                match found:
                    case RingRead(buffer=ref, stage=stage, generation=generation):
                        self.live(found.span, (ref.path, stage), generation, copies)
                        if not copies[(ref.path, stage)].complete:
                            raise CaptureError(
                                found.span,
                                f"stage {stage} of `{_name(ref.path)}` is read before its copy completes: complete "
                                f"generation {_generation(generation)} first",
                            )
                    case Load(tensor=ref) | TileLoad(tensor=ref):
                        self.not_in_flight(found.span, ref, copies, "read")
                    case Atomic(tensor=ref):
                        self.not_in_flight(found.span, ref, copies, "written")
        match s:
            case Store(tensor=ref) | TileStore(tensor=ref):
                self.not_in_flight(s.span, ref, copies, "written")
            case CopyIssue(buffer=ref, stage=stage, generation=generation, participants=scope):
                key = (ref.path, stage)
                if key in copies:
                    raise CaptureError(
                        s.span,
                        f"stage {stage} of `{_name(ref.path)}` still holds generation "
                        f"{_generation(copies[key].generation)}: release it before issuing generation "
                        f"{_generation(generation)}",
                    )
                return {**copies, key: _Copy(generation=generation, participants=scope, issued_at=s.span)}
            case CopyComplete(buffer=ref, stage=stage, generation=generation, participants=scope):
                key = (ref.path, stage)
                current = self.live(s.span, key, generation, copies)
                self.same_scope(s.span, key, current, scope)
                return {**copies, key: replace(current, complete=True)}
            case Consume(buffer=ref, stage=stage, generation=generation, participants=scope):
                key = (ref.path, stage)
                current = self.live(s.span, key, generation, copies)
                if not current.complete:
                    raise CaptureError(
                        s.span,
                        f"stage {stage} of `{_name(ref.path)}` is consumed before its copy completes: complete "
                        f"generation {_generation(generation)} first",
                    )
                if SCOPES.index(scope) > SCOPES.index(current.participants):
                    raise CaptureError(
                        s.span,
                        f"stage {stage} of `{_name(ref.path)}` is consumed by {scope}, wider than the "
                        f"{current.participants} its copy completed for",
                    )
                return {**copies, key: replace(current, consumed=True)}
            case Release(buffer=ref, stage=stage, generation=generation, participants=scope):
                key = (ref.path, stage)
                current = self.live(s.span, key, generation, copies)
                if not current.complete:
                    raise CaptureError(
                        s.span, f"stage {stage} of `{_name(ref.path)}` is released before its copy completes"
                    )
                if not current.consumed:
                    raise CaptureError(
                        s.span, f"stage {stage} of `{_name(ref.path)}` is released before any consumer used it"
                    )
                self.same_scope(s.span, key, current, scope)
                return {k: v for k, v in copies.items() if k != key}
            case For(body=body) | While(body=body):
                if not _settled(copies, self.block(body, copies)):
                    raise CaptureError(
                        s.span,
                        "a loop body must leave each copy stage as it found it: issue, complete and release a copy "
                        "within one iteration",
                    )
                return copies
            case If(then=then, orelse=orelse):
                return self.merge(s.span, self.block(then, copies), self.block(orelse, copies))
            case Try(body=body, handlers=handlers, orelse=orelse, final=final):
                ends = [self.block(orelse, self.block(body, copies)), *(self.block(h.body, copies) for h in handlers)]
                merged = reduce(lambda a, b: self.merge(s.span, a, b), ends)
                return self.block(final, merged)
        return copies

    def live(self, span: Span, key: Key, generation: Expr, copies: Copies) -> _Copy:
        """The copy in flight at `key`, which must be of `generation`: an earlier lap's token satisfies nothing."""
        path, stage = key
        current = copies.get(key)
        if current is None:
            raise CaptureError(span, f"stage {stage} of `{_name(path)}` has no copy in flight: issue it first")
        if current.generation != generation:
            raise CaptureError(
                span,
                f"stale token: stage {stage} of `{_name(path)}` holds generation {_generation(current.generation)}, "
                f"so generation {_generation(generation)} cannot satisfy this dependency",
            )
        return current

    def same_scope(self, span: Span, key: Key, current: _Copy, scope: Scope) -> None:
        if scope is not current.participants:
            raise CaptureError(
                span, f"stage {key[1]} of `{_name(key[0])}` was issued for {current.participants}, not {scope}"
            )

    def not_in_flight(self, span: Span, ref: TensorRef, copies: Copies, verb: str) -> None:
        for (path, stage), current in copies.items():
            if path == ref.path and not current.complete:
                raise CaptureError(
                    span,
                    f"`{_name(ref.path)}` is {verb} while its copy into stage {stage} is in flight: complete the copy "
                    "first",
                )

    def merge(self, span: Span, left: Copies, right: Copies) -> Copies:
        """The copies after a branch point. A copy on one path only counts as in flight, so no later use passes it."""
        merged: Copies = {}
        for key in left.keys() | right.keys():
            a, b = left.get(key), right.get(key)
            if a is not None and b is not None:
                if a.generation != b.generation:
                    raise CaptureError(
                        span,
                        f"stage {key[1]} of `{_name(key[0])}` holds generation {_generation(a.generation)} on one "
                        f"path and {_generation(b.generation)} on the other",
                    )
                merged[key] = replace(a, complete=a.complete and b.complete, consumed=a.consumed and b.consumed)
            else:
                present = a if a is not None else b
                if present is not None:
                    merged[key] = replace(present, complete=False, consumed=False)
        return merged
