"""The module libNVVM compiles: its target DataLayout and triple, its kernels, and the IR version libNVVM reads.

The DataLayout is the NVPTX target string. libNVVM with `-nvvm-latest` rejects a shorter one (trial 135), so it is
printed whole. Every function of a module is a `ptx_kernel`, which needs no `!nvvm.annotations` mark; the block size of
a launch is the one mark a kernel carries, `maxntidx`, so that ptxas allocates registers for that many threads.
"""

from typing import TYPE_CHECKING

from ...errors import TargetError
from ...facts.targets import Feature, Target
from .argument_block import ArgumentBlock
from .dialect import AIR_LIMITS, AIR_VERSION, METAL_VERSION, Dialect, dialect_for, named_for
from .function import Function, Lines, Metadata
from .names import llvm_name
from .parameter import Parameter
from .record import ErrorRecord
from .shared_arrays import SharedArrays

if TYPE_CHECKING:
    from ...errors import Span

IR_VERSION = (2, 0, 3, 2)


def _air_argument(index: int, parameter: Parameter) -> str:
    """The node Metal reads for argument `index`: an `air.buffer` node for a buffer, or the attribute node of a system
    value. Every AIR argument carries its metadata, so one without it is a printer bug and is refused."""
    if parameter.air is None:
        raise TypeError(f"the AIR argument {parameter.name} has no argument metadata")
    meta = parameter.air
    if meta.system is not None:
        return (
            f'!{{i32 {index}, !"air.{meta.system}", !"air.arg_type_name", !"{meta.type_name}", '
            f'!"air.arg_name", !"{meta.system}"}}'
        )
    fields = [f"i32 {index}", '!"air.buffer"']
    if meta.buffer_size is not None:
        fields += ['!"air.buffer_size"', f"i32 {meta.buffer_size}"]
    fields += [
        '!"air.location_index"',
        f"i32 {index}",
        "i32 1",
        f'!"{meta.access}"',
        '!"air.address_space"',
        f"i32 {meta.space}",
        '!"air.arg_type_name"',
        f'!"{meta.type_name}"',
    ]
    return f"!{{{', '.join(fields)}}}"


THREAD = ".thread"  # the suffix of the per-thread function a grid loop calls, which the kernel's own name entered by
GRID = ".grid"  # the suffix of the grid loop a host launch enters: a kernel named `exp` is no symbol of libm
EXTENTS = ("krn.nctaid.x", "krn.nctaid.y", "krn.nctaid.z", "krn.ntid.x", "krn.ntid.y", "krn.ntid.z")


def _chunk_arrays(chunks: tuple[tuple[int, int], ...]) -> tuple[list[str], list[str]]:
    """The stack arrays a grid loop allocates for one chunk of blocks, each cast to the shared space, and the operands
    that pass them to the thread. A chunk runs its blocks one after another, so its arrays serve each of them in turn,
    and two chunks never share one."""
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
    Blocks and threads run one after another, so the loops keep the order of a launch that has no barrier."""
    name = thread.name.removesuffix(THREAD) + GRID
    parameters = [f"{p.type} %{llvm_name(p.name)}" for p in thread.parameters]
    parameters += [f"i32 %{extent}" for extent in EXTENTS] + ["i64 %krn.lo", "i64 %krn.hi"]
    passed = [f"{p.type} %{llvm_name(p.name)}" for p in thread.parameters]
    passed += [f"i32 %{llvm_name(s.name)}" for s in thread.arguments[len(thread.parameters) :]]
    allocas, shared = _chunk_arrays(chunks)
    passed += shared
    return "\n".join(
        [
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
            "  br label %thread.head",
            "thread.head:",
            "  %krn.t = phi i64 [ 0, %block.body ], [ %krn.t.next, %thread.body ]",
            "  %krn.t.more = icmp ult i64 %krn.t, %krn.block.n",
            "  br i1 %krn.t.more, label %thread.body, label %block.latch",
            "thread.body:",
            "  %krn.tx = urem i64 %krn.t, %krn.block.x",
            "  %krn.tyq = udiv i64 %krn.t, %krn.block.x",
            "  %krn.ty = urem i64 %krn.tyq, %krn.block.y",
            "  %krn.tz = udiv i64 %krn.t, %krn.block.xy",
            "  %krn.tid.x = trunc i64 %krn.tx to i32",
            "  %krn.tid.y = trunc i64 %krn.ty to i32",
            "  %krn.tid.z = trunc i64 %krn.tz to i32",
            f"  call void @{llvm_name(thread.name)}({', '.join(passed)})",
            "  %krn.t.next = add i64 %krn.t, 1",
            "  br label %thread.head",
            "block.latch:",
            "  %krn.b.next = add i64 %krn.b, 1",
            "  br label %block.head",
            "end:",
            "  ret void",
            "}",
        ]
    )


def _resumable_grid_entry(thread: Function, chunks: tuple[tuple[int, int], ...]) -> str:
    """The kernel of a thread that waits at block barriers, as the launch calls it on a host dialect. The threads of a
    block run in rounds: a round calls each thread, and a call runs its thread to the next barrier or to its end, so the
    threads of a block reach each barrier together. Rounds repeat while a thread is still running. Each thread's locals
    live in its own frame, in one heap buffer per call that the block zeroes before it runs: a block of many threads
    with a large frame needs more bytes than a thread's stack holds."""
    name = thread.name.removesuffix(THREAD) + GRID
    frame = thread.frame_bytes
    parameters = [f"{p.type} %{llvm_name(p.name)}" for p in thread.parameters]
    parameters += [f"i32 %{extent}" for extent in EXTENTS] + ["i64 %krn.lo", "i64 %krn.hi"]
    passed = ["ptr %krn.frame.t"] + [f"{p.type} %{llvm_name(p.name)}" for p in thread.parameters]
    passed += [f"i32 %{llvm_name(s.name)}" for s in thread.arguments[len(thread.parameters) :]]
    allocas, shared = _chunk_arrays(chunks)
    passed += shared
    return "\n".join(
        [
            "declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)",
            "declare ptr @malloc(i64)",
            "declare void @free(ptr)",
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
            f"  %krn.frame.bytes = mul i64 %krn.block.n, {frame}",
            "  %krn.frames = call ptr @malloc(i64 %krn.frame.bytes)",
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
            "  call void @llvm.memset.p0.i64(ptr %krn.frames, i8 0, i64 %krn.frame.bytes, i1 false)",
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
            f"  %krn.frame.offset = mul i64 %krn.t, {frame}",
            "  %krn.frame.t = getelementptr i8, ptr %krn.frames, i64 %krn.frame.offset",
            f"  %krn.status = call i32 @{llvm_name(thread.name)}({', '.join(passed)})",
            "  %krn.more = icmp ne i32 %krn.status, 0",
            "  %krn.any.next = or i1 %krn.any, %krn.more",
            "  %krn.t.next = add i64 %krn.t, 1",
            "  br label %thread.head",
            "round.end:",
            "  br i1 %krn.any, label %round.head, label %block.latch",
            "block.latch:",
            "  %krn.b.next = add i64 %krn.b, 1",
            "  br label %block.head",
            "end:",
            "  call void @free(ptr %krn.frames)",
            "  ret void",
            "}",
        ]
    )


class Module:
    """The kernels of one module, each a `ptx_kernel` function that libNVVM compiles as an entry point, and the
    block-shared arrays they use, each a global in address space 3. The text does not name its architecture, so `arch`
    is the one libNVVM compiles it for."""

    def __init__(self, arch: str = "sm_89") -> None:
        self.arch = arch
        self.target = Target.of(arch)
        self.dialect: Dialect = dialect_for(self.target)
        self._kernels: list[Function] = []
        self._shared = SharedArrays(self.dialect)
        self._record: ErrorRecord | None = None
        self._threads = 0
        self._metadata = Metadata()
        self._lines: Lines | None = None
        self._decisions: list[tuple[str, str, str]] = []

    def decide(self, what: str, value: str, why: str) -> None:
        """Records a choice the printer made for this text, such as a dot's route, as its (what, value, why) row."""
        self._decisions.append((what, value, why))

    @property
    def decisions(self) -> tuple[tuple[str, str, str], ...]:
        return tuple(self._decisions)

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
        inner = f"{name}{THREAD}" if self.dialect.grid_loops else name
        kernel = Function(
            inner,
            parameters,
            self._lines,
            span,
            dialect=self.dialect,
            block=block,
            asynchronous=self.target.has(Feature.ASYNC_COPY),
        )
        self._kernels.append(kernel)
        return kernel

    def block(self, threads: int) -> None:
        """Bounds the threads of each kernel's block to `threads`, a one-dimensional block, so ptxas does not allocate
        registers for the largest block the target allows. Zero leaves the block unbounded."""
        self._threads = threads

    def line_tables(self, file: str, *, debug: bool = False) -> None:
        """Keeps line tables for the kernels, whose source is `file`: each instruction names the line of the statement
        that lowers it, so libNVVM and the cubin carry the Python lines. `debug` adds the variable records of the named
        scalars, under full debug emission. Kernels are declared after this call."""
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
        """The text of the module, with each refusal of the shared printer named for this module's dialect."""
        try:
            return self._text()
        except TargetError as error:
            raise named_for(self.dialect, error) from error

    def _text(self) -> str:
        declared = dict.fromkeys(line for kernel in self._kernels for line in kernel.declarations())
        kernels = [f"\n{kernel.text(self._shared.parameters())}" for kernel in self._kernels]
        if self.dialect.grid_loops:
            chunks = self._shared.chunk()
            kernels += [
                f"\n{_resumable_grid_entry(kernel, chunks) if kernel.resumable else _grid_entry(kernel, chunks)}"
                for kernel in self._kernels
            ]
        reporting = [] if self._record is None else [self._record.definition(), self._record.report()]
        lines = [
            f'target datalayout = "{self.dialect.datalayout}"',
            f'target triple = "{self.dialect.triple}"',
            *self._shared.lines(),
            *declared,
            *reporting,
            *kernels,
        ]
        if self.dialect.typed:
            return self._air_text(lines)
        named = [] if self._lines is None else list(self._lines.named)
        if self.dialect.grid_loops:  # host IR names no NVVM version and bounds no block: its kernels are plain
            return "\n".join([*lines, *named, *self._metadata.text()]) + "\n"
        version = ", ".join(f"i32 {field}" for field in IR_VERSION)
        annotation, bounds = self._bounds()
        numbered = self._metadata.text(bounds)
        tail = ["!nvvmir.version = !{!0}", f"!0 = !{{{version}}}", *named, *annotation, *numbered]
        return "\n".join([*lines, *tail]) + "\n"

    def _air_text(self, lines: list[str]) -> str:
        """The AIR module: its functions, then the named metadata Metal reads, whose nodes take the numbers after the
        printer's own. The nodes are printed without being stored, so a second call gives the same text."""
        first = self._metadata.next_number
        bodies: list[str] = []

        def node(body: str) -> str:
            bodies.append(body)
            return f"!{first + len(bodies) - 1}"

        empty = node("!{}")
        kernels = []
        for kernel in self._kernels:
            entries = [node(_air_argument(index, parameter)) for index, parameter in enumerate(kernel.arguments)]
            signature = ", ".join(parameter.type for parameter in kernel.arguments)
            listed = node(f"!{{{', '.join(entries)}}}")
            kernels.append(node(f"!{{void ({signature})* @{llvm_name(kernel.name)}, {empty}, {listed}}}"))
        version = node("!{" + ", ".join(f"i32 {field}" for field in AIR_VERSION) + "}")
        language = node(f'!{{!"Metal", {", ".join(f"i32 {field}" for field in METAL_VERSION)}}}')
        options = [node(f'!{{!"air.compile.{option}"}}') for option in ("denorms_disable", "fast_math_disable")]
        flags = [node('!{i32 1, !"wchar_size", i32 4}')]
        flags += [node(f'!{{i32 7, !"{key}", i32 {count}}}') for key, count in AIR_LIMITS]
        named = [
            f"!air.kernel = !{{{', '.join(kernels)}}}",
            f"!air.version = !{{{version}}}",
            f"!air.language_version = !{{{language}}}",
            f"!air.compile_options = !{{{', '.join(options)}}}",
            f"!llvm.module.flags = !{{{', '.join(flags)}}}",
        ]
        return "\n".join([*lines, *named, *self._metadata.text(bodies)]) + "\n"

    def _bounds(self) -> tuple[list[str], list[str]]:
        """The `!nvvm.annotations` line of every kernel, which bounds its block to the threads of the launch, and the
        bodies of the kernel nodes it names. The nodes take the numbers after the module's own, and are printed without
        being stored, so the text does not change between calls."""
        if not self._threads:
            return [], []
        first = self._metadata.next_number
        bodies = [
            f'!{{ptr @{llvm_name(kernel.name)}, !"maxntidx", i32 {self._threads}, '
            f'!"maxntidy", i32 1, !"maxntidz", i32 1}}'
            for kernel in self._kernels
        ]
        references = [f"!{first + index}" for index in range(len(bodies))]
        return [f"!nvvm.annotations = !{{{', '.join(references)}}}"], bodies
