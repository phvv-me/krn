"""Prints the asynchronous calls of a kernel. The `async_copy` calls: a copy is one `cp.async` of 4, 8 or 16 bytes from
global to block-shared memory, a commit closes the calling thread's group, and a wait keeps at most a count of groups in
flight. The copies are the ones the `pipelined` ring prints in pipeline.py, which this module reuses. The transaction
calls: a shared mbarrier, whose phase completes once its arrivals and the bytes its bulk copies carry have all landed,
and the bulk copies in each direction."""

from typing import TYPE_CHECKING

from krn.compiler.ir import Const, Expr, Intrinsic, Load

from .function import Function
from .memory import GLOBAL_SPACE, SHARED_SPACE
from .pipeline import CopyRing
from .pointer import Pointer

if TYPE_CHECKING:
    from .failure import Failure
    from .scalars import Scalars

BYTES_PER_ELEMENT = 4  # the element types of `async_copy.copy` are 4 bytes wide
SHARED = Pointer.of(SHARED_SPACE)
GLOBAL = Pointer.of(GLOBAL_SPACE)
MBARRIER_INIT = "llvm.nvvm.mbarrier.init.shared"
MBARRIER_ARRIVE = "llvm.nvvm.mbarrier.arrive.shared"
MBARRIER_ARRIVE_EXPECT = "llvm.nvvm.mbarrier.arrive.expect.tx.scope.cta.space.cta"
MBARRIER_TRY_WAIT = "llvm.nvvm.mbarrier.try.wait.parity.scope.cta.space.cta"
MBARRIER_TRY_WAIT_STATE = "llvm.nvvm.mbarrier.try.wait.scope.cta.space.cta"
BULK_LOAD = "llvm.nvvm.cp.async.bulk.global.to.shared.cta"
BULK_STORE = "llvm.nvvm.cp.async.bulk.shared.cta.to.global"
BULK_COMMIT = "llvm.nvvm.cp.async.bulk.commit.group"
BULK_WAIT = "llvm.nvvm.cp.async.bulk.wait.group"
WAIT_TRIES = 1 << 26  # the tries of a barrier wait before its kernel traps
TRANSACTION_PREFIXES = ("mbarrier.", "bulk.")


def sized(function: Function, failure: Failure | None, nbytes: str) -> str:
    """The bytes a copy moves or a barrier expects: `nbytes`, or zero in a failed lane, which then moves and expects
    nothing, so the barrier it arrives at still completes. A kernel that cannot fail passes `nbytes` through."""
    if failure is None:
        return nbytes
    return function.compute(f"select i1 {failure.failed()}, i32 0, i32 {nbytes}")


class AsyncCopy:
    """Prints one `async_copy` call into a function, its operands read by the scalar printer. `failure` is the kernel's
    failure state, None for a kernel that cannot fail."""

    def __init__(self, function: Function, scalars: Scalars, failure: Failure | None) -> None:
        self.function = function
        self.scalars = scalars
        self.failure = failure

    def value(self, expr: Intrinsic) -> str:
        match expr.name:
            case "async_copy.copy":
                destination, source, count = expr.args
                assert isinstance(destination, Load) and isinstance(source, Load) and isinstance(count, Const)
                self._copy(destination, source, count)
            case "async_copy.commit":
                CopyRing(self.function, stages=2).commit()
            case _:
                CopyRing(self.function, stages=2).wait_pending(self.scalars.value(expr.args[0]))
        return ""

    def _copy(self, destination: Load, source: Load, count: Const) -> None:
        """Copies `count` elements from the global `source` to the shared `destination`. Each element is one 4-byte
        word, so the copy is 4, 8 or 16 bytes. A failed lane gives the copy a source size of zero: it reads no global
        bytes and its slot is zero-filled, which is the same result a suppressed store leaves."""
        nbytes = BYTES_PER_ELEMENT * int(count.value)
        memory = self.scalars.memory
        CopyRing(self.function, stages=2).copy(
            memory.pointer(destination),
            memory.pointer(source),
            sized(self.function, self.failure, str(nbytes)),
            nbytes,
        )


class Transactions:
    """Prints the transaction calls of one function. An mbarrier's init sets its arrival count. Its arrive arrives, and
    its arrive_expect_tx arrives and also expects the bytes a bulk copy will land; its wait spins until the phase of
    the given parity, or the phase an arrival token belongs to, completes. A bulk copy into shared memory completes on
    the barrier it names. A bulk store waits for its group before the thread goes on, so its values are in global
    memory when the call returns."""

    def __init__(self, function: Function, scalars: Scalars, failure: Failure | None) -> None:
        self.function = function
        self.scalars = scalars
        self.failure = failure

    def value(self, expr: Intrinsic) -> str:
        memory = self.scalars.memory
        match expr.name:
            case "mbarrier.arrive":
                return self.function.invoke(MBARRIER_ARRIVE, "i64", ((SHARED, memory.bare_address(expr.args[0])),))
            case "mbarrier.arrive_expect_tx":
                bar, nbytes = expr.args
                return self.function.invoke(
                    MBARRIER_ARRIVE_EXPECT,
                    "i64",
                    ((SHARED, memory.bare_address(bar)), ("i32", self._size_of(nbytes))),
                )
            case "mbarrier.init":
                bar, count = expr.args
                self.function.invoke(
                    MBARRIER_INIT, "void", ((SHARED, memory.bare_address(bar)), ("i32", self.scalars.value(count)))
                )
            case "mbarrier.wait":
                bar, token = expr.args
                self._wait(
                    MBARRIER_TRY_WAIT_STATE,
                    ((SHARED, memory.bare_address(bar)), ("i64", self.scalars.value(token))),
                )
            case "mbarrier.wait_parity":
                bar, parity = expr.args
                self._wait(
                    MBARRIER_TRY_WAIT,
                    ((SHARED, memory.bare_address(bar)), ("i32", self.scalars.value(parity))),
                )
            case "bulk.copy":
                destination, source, nbytes, bar = expr.args
                self.function.invoke(
                    BULK_LOAD,
                    "void",
                    (
                        (SHARED, memory.bare_address(destination)),
                        (SHARED, memory.bare_address(bar)),
                        (GLOBAL, memory.bare_address(source)),
                        ("i32", self._size_of(nbytes)),
                        ("i64", "0"),
                        ("i1", "false"),
                    ),
                )
            case "bulk.store":
                destination, source, nbytes = expr.args
                self.function.invoke(
                    BULK_STORE,
                    "void",
                    (
                        (GLOBAL, memory.bare_address(destination)),
                        (SHARED, memory.bare_address(source)),
                        ("i32", self._size_of(nbytes)),
                        ("i64", "0"),
                        ("i1", "false"),
                    ),
                )
                self.function.invoke(BULK_COMMIT, "void", ())
                self.function.invoke(BULK_WAIT, "void", (("i32", "0"),))
        return "0"

    def _size_of(self, nbytes: Expr) -> str:
        return sized(self.function, self.failure, self.scalars.value(nbytes))

    def _wait(self, check: str, operands: tuple[tuple[str, str], ...]) -> None:
        """Spins until the `check` try-wait intrinsic, called on `operands`, reports its phase complete. Each try
        suspends the thread for a bounded time, and a try that finds the phase still open counts one toward WAIT_TRIES.
        At the bound the kernel traps, since krn has no named error for a barrier that never completes, and a hang would
        hold the device."""
        tries = self.function.generated("tries")
        self.function.local(tries, "i64")
        self.function.store(tries, "0")
        head, retry, expired, done = (
            self.function.label(prefix) for prefix in ("wait.head", "wait.retry", "wait.expired", "wait.done")
        )
        self.function.emit(f"br label %{head}")
        self.function.open(head)
        ready = self.function.invoke(check, "i1", operands)
        self.function.emit(f"br i1 {ready}, label %{done}, label %{retry}")
        self.function.open(retry)
        count = self.function.compute(f"add i64 {self.function.load(tries)}, 1")
        self.function.store(tries, count)
        exhausted = self.function.compute(f"icmp eq i64 {count}, {WAIT_TRIES}")
        self.function.emit(f"br i1 {exhausted}, label %{expired}, label %{head}")
        self.function.open(expired)
        self.function.invoke("llvm.trap", "void", ())
        self.function.emit("unreachable")
        self.function.open(done)
