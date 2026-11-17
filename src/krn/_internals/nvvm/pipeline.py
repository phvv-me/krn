"""The copy ring of a `pipelined(stages=S)` loop. The asynchronous copies of iteration k land in stage `k mod S` of one
shared buffer while earlier stages are computed. Each iteration commits one group of copies and waits until at most
S-2 groups are in flight, so its own group has landed, and one barrier then publishes every lane's copies. The loop
printer in statements.py orders these calls, and tiles.py prints the chunks of each copy."""

from krn._internals.dataclass import value
from krn.compiler.ir import TensorRef

from .function import Function
from .memory import GLOBAL_SPACE, SHARED_SPACE
from .pointer import bare

COPY = "llvm.nvvm.cp.async.{kind}.shared.global.{nbytes}.s"  # the source-size form zero-fills past the bytes it copies
COMMIT = "llvm.nvvm.cp.async.commit.group"
WAIT = "llvm.nvvm.cp.async.wait.group"
WAIT_ALL = "llvm.nvvm.cp.async.wait.all"
COPY_SIZES = (4, 8, 16)


@value
class Ring:
    """The copy ring of one staged loop: its shared buffer and its stage count. Copy k is stage k, and its tile has the
    shape `shapes[k]` at element `offsets[k]` of each stage, which takes `stage_elements` elements. `slot` is the i64
    local that holds the stage of the iteration being computed."""

    buffer: TensorRef
    stages: int
    shapes: tuple[tuple[int, ...], ...]
    offsets: tuple[int, ...]
    stage_elements: int
    slot: str


class CopyRing:
    """Prints the calls of a ring of `stages` stages into `function`: the copies, the commit of each iteration's group,
    the wait that keeps `stages - 2` groups in flight, the barrier, and the drain after the loop. A target without
    asynchronous copies moves each copy's bytes as a load and a store, so its commit, wait and drain print nothing."""

    def __init__(self, function: Function, stages: int) -> None:
        if stages < 2:
            raise ValueError(f"a copy ring needs at least two stages, got {stages}")
        self.function = function
        self.stages = stages

    def copy(self, destination: str, source: str, size: str, nbytes: int) -> None:
        """One copy of `nbytes` (4, 8 or 16) from the global pointer `source` to the shared pointer `destination`, both
        typed operands such as `ptr addrspace(1) %x`. Only the first `size` bytes, an i32 operand, are read: the rest
        are zero-filled, so a ragged chunk reads nothing beyond its tensor. On NVIDIA it is one cp.async, where 16-byte
        copies bypass L1 (`cg`) and smaller ones cache (`ca`)."""
        if nbytes not in COPY_SIZES:
            raise ValueError(f"cp.async copies 4, 8 or 16 bytes, not {nbytes}")
        if not self.function.asynchronous:
            self._copy_bytes(destination, source, size, nbytes)
            return
        kind = "cg" if nbytes == 16 else "ca"
        self.function.invoke(
            COPY.format(kind=kind, nbytes=nbytes),
            "void",
            (("ptr addrspace(3)", bare(destination)), ("ptr addrspace(1)", bare(source)), ("i32", size)),
        )

    def _copy_bytes(self, destination: str, source: str, size: str, nbytes: int) -> None:
        """The copy as one load and one store per byte, each byte below `size` read from `source` and every other byte
        of the destination stored as zero. A byte past `size` is never loaded, so the copy reads nothing past its
        tensor."""
        f, dialect = self.function, self.function.dialect
        shared, global_ = dialect.pointer(SHARED_SPACE), dialect.pointer(GLOBAL_SPACE)
        to = f.compute(f"bitcast {destination} to {shared}")
        frm = f.compute(f"bitcast {source} to {global_}")
        for byte in range(nbytes):
            target = f.compute(f"getelementptr i8, {shared} {to}, i64 {byte}")
            inside = f.compute(f"icmp sgt i32 {size}, {byte}")
            taken, missed, merged = (f.label(prefix) for prefix in ("copy.taken", "copy.missed", "copy.merged"))
            f.emit(f"br i1 {inside}, label %{taken}, label %{missed}")
            f.open(taken)
            read = f.compute(f"getelementptr i8, {global_} {frm}, i64 {byte}")
            loaded = f.compute(f"load i8, {global_} {read}, align 1")
            f.emit(f"store i8 {loaded}, {shared} {target}, align 1")
            f.emit(f"br label %{merged}")
            f.open(missed)
            f.emit(f"store i8 0, {shared} {target}, align 1")
            f.emit(f"br label %{merged}")
            f.open(merged)

    def commit(self) -> None:
        if self.function.asynchronous:
            self.function.invoke(COMMIT, "void", ())

    def wait(self) -> None:
        """Waits until at most `stages - 2` groups are in flight, which leaves the group of the iteration being computed
        landed."""
        self.wait_pending(str(self.stages - 2))

    def wait_pending(self, pending: str) -> None:
        """Waits until at most `pending`, an i32 operand, groups are in flight."""
        if self.function.asynchronous:
            self.function.invoke(WAIT, "void", (("i32", pending),))

    def barrier(self) -> None:
        self.function.barrier()

    def drain(self) -> None:
        if self.function.asynchronous:
            self.function.invoke(WAIT_ALL, "void", ())
