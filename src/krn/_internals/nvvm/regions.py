"""Prints the try regions of a kernel that can fail, as CPython runs them. A raise in a try body branches to the
region's dispatch, which tests the pending record's class against the handlers in source order and branches to the
first that matches. An error that no handler matches, or that a handler or `else` raises, leaves for the enclosing
target, which is the enclosing region's dispatch or the kernel's return block. A `finally` body runs once on every path
with the pending error saved, and the saved error is restored afterwards unless the body raised.

A raise links the innermost live error around it as its context: the record of a handler, or the error a finally block
has pending. `raise ... from e` links the handler's record as its explicit cause. A checked operation that Rule 5
of #error-barriers defers keeps running after it fails, so inside a try region a later raise could not be told from
it, and that form is refused by name.
"""

from typing import TYPE_CHECKING

from krn._internals.dataclass import value
from krn.compiler.ir import Chain, Handler, Raise, Reraise, Stmt, Try, Var
from krn.errors import TargetError
from krn.exceptions.table import ErrorClassTable

from .failure import FLAG, RECORD, RETURN, Link
from .llvm_type import TARGET
from .record import TYPE

if TYPE_CHECKING:
    from .statements import Statements

HANDLED = "krn.handled"  # the record a handler of nesting depth d took when it matched, named HANDLED + d
DEFERRED_OPEN = (
    "a checked operation inside a try region keeps running after it fails, so the region cannot tell its error from a "
    "later raise (#error-barriers, Rule 5)"
)


@value
class Saved:
    """The pending record and flag of a `finally` body, which it saves on entry and restores when it completes."""

    record: str
    flag: str


class Regions:
    """The try regions of one kernel. `targets` holds where a raise leaves to, the innermost region's dispatch in a try
    body and the enclosing target in a handler, an `else` or a `finally`. `depth` is the handler nesting, `links` the
    handled records around the statement, innermost last, `finals` the pending state of the finally blocks around it,
    and `tries` the try statements, which the refusal of a deferred check reads."""

    def __init__(self, statements: Statements) -> None:
        self.statements = statements
        self.targets: list[str] = [] if statements.failure is None else [RETURN]
        self.depth = 0
        self.links: list[Link] = []
        self.tries = 0
        self.finals: list[Saved] = []

    def try_(self, stmt: Try) -> None:
        """A try statement. Its body, handlers and `else` branch to a dispatch that tests the pending record; its
        `finally` is entered on every path that leaves the statement, with the pending error saved. A lane that failed
        before the statement keeps its record and skips the handlers: only a raise in the body reaches the dispatch, and
        a body that completes runs `else` as Python does."""
        if self.statements.failure is None:  # nothing in the statement can fail, so no handler runs
            for body in (stmt.body, stmt.orelse, stmt.final):
                self.statements.run(body)
            return
        function = self.statements.function
        outer = self.targets[-1]
        dispatch, match, normal, unmatched, join = self._labels(
            "try.dispatch", "try.match", "try.normal", "try.unmatched", "try.join"
        )
        entry = function.label("finally.enter") if stmt.final else None
        leave = entry or outer
        entered, flagged = self.statements.failure.failed(), self.statements.failure.flagged()
        self.tries += 1
        self.targets.append(dispatch)
        self.statements.run(stmt.body)
        self.targets.pop()
        self._leave_body(stmt.body, normal)
        function.open(dispatch)
        function.emit(f"br i1 {entered}, label %{leave}, label %{match}")
        function.open(match)
        names = [function.label("except") for _ in stmt.handlers]
        cls = self.statements.failure.class_id()
        function.emit(f"switch i16 {cls}, label %{unmatched} [ {self._cases(stmt, names)} ]")
        for handler, name in zip(stmt.handlers, names, strict=True):
            function.open(name)
            self._handle(handler, leave)
            self._leave_body(handler.body, join)
        function.open(unmatched)
        function.emit(f"br label %{leave}")
        function.open(normal)
        self._body(stmt.orelse, leave)
        self._leave_body(stmt.orelse, join)
        function.open(join)
        if entry is not None:
            with function.located_artificial():  # the join of three bodies, which no statement owns
                function.emit(f"br label %{entry}")
            self._finally(stmt, entry, outer, entered, flagged)
        self.tries -= 1

    def reraise(self, stmt: Reraise) -> None:
        """A bare `raise` or `raise e` of a handler's name. Directly in a finally block the error pending there goes
        first, then the handled error of `depth`, and with neither the RuntimeError the statement carries."""
        target = self.targets[-1]
        if stmt.empty is None:
            self._forward(f"{HANDLED}{stmt.depth}", target)
            self.statements.function.open(self.statements.function.label("reraise.after"))
            return
        function = self.statements.function
        saved = self.finals[-1]
        pending, handled, after = self._labels("reraise.pending", "reraise.handled", "reraise.after")
        function.emit(f"br i1 {function.load(saved.flag)}, label %{pending}, label %{handled}")
        function.open(pending)
        self._forward(saved.record, target)
        function.open(handled)
        if stmt.depth is None:  # no pending error and no handler: the RuntimeError, with nothing to link
            failure = self.statements.failure
            assert failure is not None, "a re-raise is captured only in a kernel with a failure transport"
            failure.raise_(stmt.empty, self.statements.scalars, self._item(), target, ())
            return
        self._forward(f"{HANDLED}{stmt.depth}", target)
        function.open(after)

    def raise_(self, stmt: Raise) -> None:
        """A raise in a body, at the innermost target, linked as `stmt` says. A deferred check is refused in a try
        region, since its region could not tell it from a later raise."""
        failure = self.statements.failure
        assert failure is not None, "a raise is captured only in a kernel with a failure transport"
        if self.tries and stmt.site.id in failure.deferred:
            what = f"the checked operation at line {stmt.span.line}"
            raise TargetError(
                what, TARGET, DEFERRED_OPEN, "move the checked operation out of the try block", span=stmt.span
            )
        if stmt.cond is not None:
            self.statements.tiles.raise_masked(stmt, stmt.cond, self._item())
            return
        failure.raise_(stmt, self.statements.scalars, self._item(), self.targets[-1], self._links(stmt))

    def _links(self, stmt: Raise) -> tuple[Link, ...]:
        """The handled records a raise may link: its `from` handler, none for `from None`, else the live ones inside."""
        if stmt.chain is Chain.CAUSE:
            return (Link(source=f"{HANDLED}{stmt.cause}", explicit=True),)
        if stmt.chain is Chain.NONE:
            return ()
        return tuple(reversed(self.links))

    def _handle(self, handler: Handler, leave: str) -> None:
        """A handler body: its record is kept under its depth, the flag is cleared, and the body runs with the enclosing
        target, so a raise in it leaves this try and links the record it handles."""
        function = self.statements.function
        self.depth += 1
        kept = f"{HANDLED}{self.depth}"
        function.local(kept, TYPE)
        function.store(kept, function.load(RECORD))
        function.store(FLAG, "false")
        self.links.append(Link(source=kept))
        self._body(handler.body, leave)
        self.links.pop()
        self.depth -= 1

    def _finally(self, stmt: Try, entry: str, outer: str, entered: str, flagged: str) -> None:
        """The finally block: it saves the pending record and flag, and runs the body with the scalar flag the lane
        entered the statement with, so a raised error does not suppress its stores, as Python runs it. A lane that
        entered failed keeps its stores suppressed through `entered`, which a masked failure also sets. A body that
        completes restores the saved error, and a raised error then leaves for the outer target; an entered lane's error
        was never raised, so the statement's end is reached."""
        function = self.statements.function
        done = function.label("finally.done")
        function.open(entry)
        saved = Saved(record=function.label("saved.record"), flag=function.label("saved.flag"))
        function.local(saved.record, TYPE)
        function.local(saved.flag, "i1")
        function.store(saved.record, function.load(RECORD))
        function.store(saved.flag, function.load(FLAG))
        function.store(FLAG, flagged)
        self.finals.append(saved)
        self.links.append(Link(source=saved.record, flag=saved.flag))
        self._body(stmt.final, outer)
        self.links.pop()
        self.finals.pop()
        function.store(RECORD, function.load(saved.record))
        function.store(FLAG, function.load(saved.flag))
        unentered = function.compute(f"xor i1 {entered}, true")
        raised = function.compute(f"and i1 {function.load(saved.flag)}, {unentered}")
        function.emit(f"br i1 {raised}, label %{outer}, label %{done}")
        function.open(done)

    def _body(self, body: tuple[Stmt, ...], target: str) -> None:
        self.targets.append(target)
        self.statements.run(body)
        self.targets.pop()

    def _leave_body(self, body: tuple[Stmt, ...], target: str) -> None:
        """Branches from the end of a try body, handler or `else` to `target`, the block after it. The branch takes the
        line of the body's last statement, as an arm's does. An empty body has no statement to take a line from, and its
        fall-through belongs to no statement, so the branch takes line 0."""
        function = self.statements.function
        with self.statements.closing(body) if body else function.located_artificial():
            function.emit(f"br label %{target}")

    def _forward(self, source: str, target: str) -> None:
        """Leaves for `target` with the record in `source` as the pending error. The caller opens the next block."""
        function = self.statements.function
        function.store(RECORD, function.load(source))
        function.store(FLAG, "true")
        function.emit(f"br label %{target}")

    def _cases(self, stmt: Try, names: list[str]) -> str:
        """The `switch` cases: each class id goes to the first handler whose classes match it, in source order."""
        claimed: set[int] = set()
        cases: list[str] = []
        for handler, name in zip(stmt.handlers, names, strict=True):
            for cls in handler.classes:
                for identifier in self._classes().handler_ids(cls):
                    if identifier not in claimed:
                        claimed.add(identifier)
                        cases.append(f"i16 {identifier}, label %{name}")
        return " ".join(cases)

    def _classes(self) -> ErrorClassTable:
        classes = self.statements.classes
        assert classes is not None, "a try region is printed only in a kernel with a failure transport"
        return classes

    def _item(self) -> Var | None:
        return self.statements.indices[-1] if self.statements.indices else None

    def _labels(self, *prefixes: str) -> tuple[str, ...]:
        return tuple(self.statements.function.label(prefix) for prefix in prefixes)
