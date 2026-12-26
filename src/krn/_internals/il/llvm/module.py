from typing import TYPE_CHECKING

from ....facts.targets import Target
from .argument_block import ArgumentBlock
from .dialect import Dialect, dialect_for
from .function import Function, Lines, Metadata
from .names import llvm_name
from .parameter import Parameter
from .record import ErrorRecord
from .shared_arrays import SharedArrays

if TYPE_CHECKING:
    from ....errors import Span


CHUNK = ".chunk"
EXTENTS = ("krn.nctaid.x", "krn.nctaid.y", "krn.nctaid.z", "krn.ntid.x", "krn.ntid.y", "krn.ntid.z")
FRAME_CALLS = (
    "declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)",
    "declare ptr @malloc(i64)",
    "declare void @free(ptr)",
)
GRID = ".grid"
NEVER_WAITS = "  %krn.any.next = or i1 %krn.any, false"
THREAD = ".thread"


def _chunk_entry(thread: Function) -> str:
    """The kernel as a host fan-out calls it, on chunk `krn.i` of the grid's blocks.

    Each argument of the grid entry is read from the launch's frame of 8-byte words, followed by the blocks of a chunk
    and the blocks of the grid."""
    name = thread.name.removesuffix(THREAD)
    kinds = [p.type for p in thread.parameters] + ["i32"] * len(EXTENTS)
    words = [
        line
        for index, kind in enumerate([*kinds, "i64", "i64"])
        for line in (
            f"  %krn.w{index}.at = getelementptr i8, ptr %krn.frame, i64 {8 * index}",
            f"  %krn.w{index} = load {kind}, ptr %krn.w{index}.at, align 8",
        )
    ]
    step, blocks = f"%krn.w{len(kinds)}", f"%krn.w{len(kinds) + 1}"
    passed = [f"{kind} %krn.w{index}" for index, kind in enumerate(kinds)] + ["i64 %krn.lo", "i64 %krn.hi"]
    return "\n".join(
        [
            f"define void @{llvm_name(name + CHUNK)}(ptr %krn.frame, i64 %krn.i) {{",
            "entry:",
            *words,
            f"  %krn.lo = mul i64 %krn.i, {step}",
            f"  %krn.end = add i64 %krn.lo, {step}",
            f"  %krn.past = icmp ugt i64 %krn.end, {blocks}",
            f"  %krn.hi = select i1 %krn.past, i64 {blocks}, i64 %krn.end",
            f"  call void @{llvm_name(name + GRID)}({', '.join(passed)})",
            "  ret void",
            "}",
        ]
    )


def _chunk_arrays(chunks: tuple[tuple[int, int], ...]) -> tuple[list[str], list[str]]:
    """The stack arrays a grid loop allocates for one chunk of blocks, each cast to the shared space, and the operands
    that pass them to the thread."""
    allocas: list[str] = []
    operands: list[str] = []
    for index, (size, align) in enumerate(chunks):
        allocas += [
            f"  %krn.chunk.{index} = alloca i8, i64 {size}, align {align}",
            f"  %krn.chunk.{index}.shared = addrspacecast ptr %krn.chunk.{index} to ptr addrspace(3)",
        ]
        operands.append(f"ptr addrspace(3) %krn.chunk.{index}.shared")
    return allocas, operands


def _grid_entry(thread: Function, chunks: tuple[tuple[int, int], ...]) -> str:
    """The kernel as the launch calls it on a host dialect: a loop over the blocks of the grid, and inside it a loop
    over the threads of each block, which calls the per-thread function with the thread's coordinates and the extents.

    A thread that waits at block barriers keeps a frame and returns at each one, so the threads are called in rounds
    until none of them waits."""
    name, waits = thread.name.removesuffix(THREAD) + GRID, thread.resumable
    parameters = [f"{p.type} %{llvm_name(p.name)}" for p in thread.parameters]
    passed = [*(["ptr %krn.frame.t"] if waits else []), *parameters]
    passed += [f"i32 %{llvm_name(s.name)}" for s in thread.arguments[len(thread.parameters) :]]
    parameters += [f"i32 %{extent}" for extent in EXTENTS] + ["i64 %krn.lo", "i64 %krn.hi"]
    allocas, shared = _chunk_arrays(chunks)
    called = f"@{llvm_name(thread.name)}({', '.join([*passed, *shared])})"
    return "\n".join(
        [
            *(FRAME_CALLS if waits else ()),
            f"define void @{llvm_name(name)}({', '.join(parameters)}) {{",
            "entry:",
            "  %krn.grid.x = zext i32 %krn.nctaid.x to i64",
            "  %krn.grid.y = zext i32 %krn.nctaid.y to i64",
            "  %krn.grid.z = zext i32 %krn.nctaid.z to i64",
            "  %krn.block.x = zext i32 %krn.ntid.x to i64",
            "  %krn.block.y = zext i32 %krn.ntid.y to i64",
            "  %krn.block.z = zext i32 %krn.ntid.z to i64",
            "  %krn.grid.xy = mul i64 %krn.grid.x, %krn.grid.y",
            "  %krn.block.xy = mul i64 %krn.block.x, %krn.block.y",
            "  %krn.block.n = mul i64 %krn.block.xy, %krn.block.z",
            f"  %krn.frame.bytes = mul i64 %krn.block.n, {thread.frame_bytes}" if waits else "",
            "  %krn.frames = call ptr @malloc(i64 %krn.frame.bytes)" if waits else "",
            *allocas,
            "  br label %block.head",
            "block.head:",
            "  %krn.b = phi i64 [ %krn.lo, %entry ], [ %krn.b.next, %block.latch ]",
            "  %krn.b.more = icmp ult i64 %krn.b, %krn.hi",
            "  br i1 %krn.b.more, label %block.body, label %end",
            "block.body:",
            "  %krn.bx = urem i64 %krn.b, %krn.grid.x",
            "  %krn.byq = udiv i64 %krn.b, %krn.grid.x",
            "  %krn.by = urem i64 %krn.byq, %krn.grid.y",
            "  %krn.bz = udiv i64 %krn.b, %krn.grid.xy",
            "  %krn.ctaid.x = trunc i64 %krn.bx to i32",
            "  %krn.ctaid.y = trunc i64 %krn.by to i32",
            "  %krn.ctaid.z = trunc i64 %krn.bz to i32",
            "  call void @llvm.memset.p0.i64(ptr %krn.frames, i8 0, i64 %krn.frame.bytes, i1 false)" if waits else "",
            "  br label %round.head",
            "round.head:",
            "  br label %thread.head",
            "thread.head:",
            "  %krn.t = phi i64 [ 0, %round.head ], [ %krn.t.next, %thread.body ]",
            "  %krn.any = phi i1 [ false, %round.head ], [ %krn.any.next, %thread.body ]",
            "  %krn.t.more = icmp ult i64 %krn.t, %krn.block.n",
            "  br i1 %krn.t.more, label %thread.body, label %round.end",
            "thread.body:",
            "  %krn.tx = urem i64 %krn.t, %krn.block.x",
            "  %krn.tyq = udiv i64 %krn.t, %krn.block.x",
            "  %krn.ty = urem i64 %krn.tyq, %krn.block.y",
            "  %krn.tz = udiv i64 %krn.t, %krn.block.xy",
            "  %krn.tid.x = trunc i64 %krn.tx to i32",
            "  %krn.tid.y = trunc i64 %krn.ty to i32",
            "  %krn.tid.z = trunc i64 %krn.tz to i32",
            *(_frame_call(called, thread.frame_bytes) if waits else (f"  call void {called}", NEVER_WAITS)),
            "  %krn.t.next = add i64 %krn.t, 1",
            "  br label %thread.head",
            "round.end:",
            "  br i1 %krn.any, label %round.head, label %block.latch",
            "block.latch:",
            "  %krn.b.next = add i64 %krn.b, 1",
            "  br label %block.head",
            "end:",
            "  call void @free(ptr %krn.frames)" if waits else "",
            "  ret void",
            "}",
        ]
    )


def _frame_call(called: str, frame: int) -> tuple[str, ...]:
    """The call of a thread that keeps `frame` bytes, and whether it or one before it still waits."""
    return (
        f"  %krn.frame.offset = mul i64 %krn.t, {frame}",
        "  %krn.frame.t = getelementptr i8, ptr %krn.frames, i64 %krn.frame.offset",
        f"  %krn.status = call i32 {called}",
        "  %krn.more = icmp ne i32 %krn.status, 0",
        "  %krn.any.next = or i1 %krn.any, %krn.more",
    )


class Module:
    """The kernels of one module, each a `ptx_kernel` function that libNVVM compiles as an entry point, and the
    block-shared arrays they use, each a global in address space 3."""

    def __init__(self, target: Target) -> None:
        self.target = target
        self.dialect: Dialect = dialect_for(self.target)
        self._kernels: list[Function] = []
        self._shared = SharedArrays(self.dialect)
        self._record: ErrorRecord | None = None
        self._threads = 0
        self._metadata = Metadata()
        self._lines: Lines | None = None

    @property
    def arrays(self) -> SharedArrays:
        """The block-shared arrays the module declares, which its accesses print by symbol."""
        return self._shared

    @property
    def dynamic_shared(self) -> int:
        """The extern shared bytes a launch requests beyond the static arrays the text declares."""
        return self._shared.dynamic_bytes

    def function(
        self,
        name: str,
        parameters: tuple[Parameter, ...] = (),
        span: Span | None = None,
        block: ArgumentBlock | None = None,
    ) -> Function:
        """A kernel `name`. Its def is `span`, which names its DISubprogram once the module has line tables. `block` is
        the argument block that carries an AIR kernel's numbers, if it has any."""
        kernel = Function(
            f"{name}{THREAD}" if self.dialect.grid_loops else name,
            parameters,
            self._lines,
            span,
            dialect=self.dialect,
            metadata=self._metadata,
            block=block,
        )
        self._kernels.append(kernel)
        return kernel

    def block(self, threads: int) -> None:
        """Bounds the threads of each kernel's block to `threads`, a one-dimensional block, so ptxas does not allocate
        registers for the largest block the target allows. Zero leaves the block unbounded."""
        self._threads = threads

    def line_tables(self, file: str, *, debug: bool = False) -> None:
        """Keeps line tables for the kernels, whose source is `file`: each instruction names the line of the statement
        that lowers it, so libNVVM and the cubin carry the Python lines."""
        self._lines = Lines(self._metadata, file, debug=debug)

    def shared(self, symbol: str, element: str, count: int, align: int, width: int) -> None:
        """Declares a block-shared array of `count` elements of `width` bytes, typed `element`, seen by every thread of
        the block. Past the static 48 KiB it lives in the module's dynamic array."""
        if not self.dialect.block_shared:
            raise self.dialect.refuse(
                f"a block-shared array of {count} {element} elements",
                "the CPU backend runs the threads of a block one after another, so no array is shared by them yet",
                "keep each thread's values in its own locals, or launch the kernel on a GPU",
            )
        self._shared.declare(symbol, element, count, align, width)

    def report(self, record: ErrorRecord) -> None:
        """Declares the record type and `_krn_report`, which the kernels that can fail call from their return block."""
        self._record = record

    def text(self) -> str:
        """The functions, the dialect's named metadata and the numbered nodes, as LLVM text.

        The printer's own nodes come first, then the ones the dialect makes as it prints. Those are not stored, so a
        second call gives the same text."""
        nodes = self._metadata.pending()
        declared = dict.fromkeys(line for kernel in self._kernels for line in kernel.declarations())
        kernels = [
            f"\n{kernel.text(self._shared.parameters(), self.dialect.definition(kernel, self._threads, nodes))}"
            for kernel in self._kernels
        ]
        if self.dialect.grid_loops:
            chunks = self._shared.chunk()
            kernels += [f"\n{_grid_entry(kernel, chunks)}\n{_chunk_entry(kernel)}" for kernel in self._kernels]
        reporting = [] if self._record is None else [self._record.definition(), self._record.report()]
        named = () if self._lines is None else self._lines.named
        lines = [
            f'target datalayout = "{self.dialect.datalayout}"',
            f'target triple = "{self.dialect.triple}"',
            *self._shared.lines(),
            *declared,
            *reporting,
            *kernels,
            *self.dialect.tail(named, self._kernels, self._threads, nodes),
            *self._metadata.text(nodes.bodies),
        ]
        return "\n".join(lines) + "\n"
