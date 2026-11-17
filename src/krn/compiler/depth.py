"""How much of a launch one thread runs in sequence, read from the loops of a kernel's body.

A launch has a width, the threads it starts, and a depth, the loop passes one of those threads runs one after another.
On a GPU a thread waits for each load of a pass in turn (about 100 ns a pass on the Apple M4 Pro, 2026-11-14), so the
time of a launch is at least its depth times that latency, however many threads run beside it: a row walked by one
thread is slow whatever the device. A thread with nearly nothing to do is the opposite waste, since starting it is the
cost. `passes` counts the depth before anything runs, so `explain()` can say which of the two a launch risks.
"""

from collections import defaultdict
from collections.abc import Mapping, Sequence

from .._internals.dataclass import value
from .ir import Assign, Expr, For, If, Kernel, Stmt, Try, While
from .space import Operand, Unreadable, closed, evaluate
from .validity import walk

DEEP = 4096  # passes beyond which one thread's chain, not the device's rate, is likely to set the time of a launch


@value
class Passes:
    """The loop passes one thread of a launch runs in sequence.

    count: the passes of its loops, nested loops multiplied and loops in a row added. A tile operation is one pass
        whatever it does inside, and a body with no loop is one pass.
    open: a loop whose trips the arguments do not give was counted as one pass, so `count` is a lower bound.
    """

    count: int
    open: bool

    def rows(self, threads: int) -> tuple[tuple[str, str, str], ...]:
        """The rows `explain()` prints: the width, the depth and what the depth says."""
        bound = "at least " if self.open else ""
        if self.count > DEEP:
            verdict = "one thread runs a long chain: its time is at least this many load latencies, whatever the width"
        elif self.count == 1:
            verdict = "one pass per thread: starting the thread is most of its cost"
        else:
            verdict = "a short chain per thread"
        return (
            ("threads", str(threads), "the grid times the threads of a block"),
            ("passes per thread", f"{bound}{self.count}", verdict),
        )


class _Counter:
    """The walk of one kernel's body with its arguments bound. `strided` is the trips of an `items` loop in one thread:
    the loop's count over the threads the launch starts, since the threads share its items. `definitions` are the
    locals the body gives one value, which a loop bound may read a dimension through."""

    def __init__(self, arguments: Mapping[str, Operand], strided: int, definitions: Mapping[str, Expr]) -> None:
        self.arguments = arguments
        self.strided = strided
        self.definitions = definitions
        self.open = False

    def of(self, body: Sequence[Stmt]) -> int:
        return sum(self._statement(statement) for statement in body)

    def _statement(self, statement: Stmt) -> int:
        match statement:
            case For(lo=lo, hi=hi, step=step, body=body):
                return self._trips(lo, hi, step) * max(1, self.of(body))
            case While(items=index, body=body):  # a plain `while` has no count to read
                self.open |= index is None
                return (1 if index is None else self.strided) * max(1, self.of(body))
            case If(then=then, orelse=orelse):
                return max(self.of(then), self.of(orelse))
            case Try(body=body, orelse=orelse, final=final):
                return self.of(body) + self.of(orelse) + self.of(final)
        return 0

    def _trips(self, lo: Expr, hi: Expr, step: int) -> int:
        """The trips of a counted loop, or one where a bound reads a local the host cannot evaluate."""
        first, last = closed(lo, self.definitions), closed(hi, self.definitions)
        try:
            return max(0, -((evaluate(first, self.arguments) - evaluate(last, self.arguments)) // step))
        except Unreadable:
            self.open = True
            return 1


def passes(kernel: Kernel, arguments: Mapping[str, Operand], threads: int) -> Passes:
    """The passes one thread runs in a launch of `kernel` on `arguments` that starts `threads` threads."""
    counts = [evaluate(axis.extents[0], arguments) for axis in kernel.space if axis.strided]
    written: defaultdict[str, list[Expr]] = defaultdict(list)
    for statement in walk(kernel.body):
        if isinstance(statement, Assign):
            written[statement.var.name].append(statement.value)
    # a local the two forms of an `items(n, m)` loop both write holds one value when the writes are one expression
    single = {name: values[0] for name, values in written.items() if all(value == values[0] for value in values)}
    counter = _Counter(arguments, -(-max(counts, default=1) // threads), single)
    count = counter.of(kernel.body)
    return Passes(count=max(1, count), open=counter.open)
