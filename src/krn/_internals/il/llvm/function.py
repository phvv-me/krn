import hashlib
import re
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING

from ....compiler.dtypes import U1, Kind
from ...dataclass import node, value
from .argument_block import ArgumentBlock
from .dialect import Dialect
from .names import llvm_name
from .parameter import AirArgument, Parameter

if TYPE_CHECKING:
    from ....compiler.dtypes import Dtype
    from ....errors import Span

ENTRY = "krn.entry"
LINE_TABLES = "DebugDirectivesOnly"
TOKEN = re.compile(r"@@phi\.(?P<number>\d+)\.(?P<part>value|label)@@")
FULL_DEBUG = "FullDebug"
LANGUAGE = "DW_LANG_Python"
PYTHON_BITS = 64
DWARF_ENCODING = {
    Kind.SINT: "DW_ATE_signed",
    Kind.PY_INT: "DW_ATE_signed",
    Kind.UINT: "DW_ATE_unsigned",
    Kind.FLOAT: "DW_ATE_float",
    Kind.PY_FLOAT: "DW_ATE_float",
}


class Metadata:
    """The numbered metadata of a module. `!0` is the IR version, so the first node made is `!1`. Each node takes the
    next number when it is made, so the reference it returns is final."""

    def __init__(self) -> None:
        self._nodes: list[str] = []

    @property
    def next_number(self) -> int:
        """The number the next node made takes."""
        return len(self._nodes) + 1

    def node(self, body: str) -> str:
        """Adds a node whose text after `!N =` is `body`, and returns its reference, such as `!4`."""
        self._nodes.append(body)
        return f"!{len(self._nodes)}"

    def text(self, pending: Sequence[str] = ()) -> list[str]:
        """The lines of the nodes made so far, then the bodies of `pending`, which take the numbers after them. Printing
        adds no node, so a second call gives the same lines."""
        return [f"!{number} = {body}" for number, body in enumerate([*self._nodes, *pending], start=1)]

    def pending(self) -> Nodes:
        """The nodes a module's dialect makes as it prints, numbered after these."""
        return Nodes(self.next_number)


class Nodes:
    """The metadata nodes a dialect makes while a module prints, numbered from `first` in the order they are made. They
    are kept apart from the module's own, so a second printing gives the same text."""

    def __init__(self, first: int) -> None:
        self.first = first
        self.bodies: list[str] = []

    def __call__(self, body: str) -> str:
        """Adds a node whose text after `!N =` is `body`, and returns its reference, such as `!4`."""
        self.bodies.append(body)
        return f"!{self.first + len(self.bodies) - 1}"


class Lines:
    """The line tables of a module: the compile unit of `main`, the kernels' file, and the DIFile of each file a
    statement names. The `named` lines are the module's `!llvm.dbg.cu` and its `Debug Info Version` flag."""

    def __init__(self, metadata: Metadata, main: str, *, debug: bool = False) -> None:
        self.metadata = metadata
        self.debug = debug
        self._files: dict[str, str] = {}
        self._types: dict[str, str] = {}
        emission = FULL_DEBUG if debug else LINE_TABLES
        self.unit = metadata.node(
            f'distinct !DICompileUnit(language: {LANGUAGE}, file: {self.file(main)}, producer: "krn", '
            f"isOptimized: false, runtimeVersion: 0, emissionKind: {emission})"
        )
        flag = metadata.node('!{i32 1, !"Debug Info Version", i32 3}')
        self.named = (f"!llvm.dbg.cu = !{{{self.unit}}}", f"!llvm.module.flags = !{{{flag}}}")

    def file(self, path: str) -> str:
        """The DIFile of the source file `path`, made once."""
        if path not in self._files:
            directory = path.rpartition("/")[0]
            self._files[path] = self.metadata.node(
                f'!DIFile(filename: "{_quoted(path)}", directory: "{_quoted(directory)}")'
            )
        return self._files[path]

    def variable(self, name: str, dtype: Dtype, scope: str, span: Span) -> str | None:
        """The DILocalVariable of the named scalar `name` of `dtype`, declared at `span` in `scope`.

        None when the dtype has no DWARF base type, so the variable is not recorded."""
        if (base := self._basic(dtype)) is None:
            return None
        return self.metadata.node(
            f'!DILocalVariable(name: "{name}", scope: {scope}, file: {self.file(span.file)}, '
            f"line: {span.line}, type: {base})"
        )

    def _basic(self, dtype: Dtype) -> str | None:
        """The DIBasicType of a scalar dtype, made once per name."""
        if (encoding := "DW_ATE_boolean" if dtype == U1 else DWARF_ENCODING.get(dtype.kind)) is None:
            return None
        name = str(dtype)
        if name not in self._types:
            size = dtype.bits or PYTHON_BITS
            self._types[name] = self.metadata.node(f'!DIBasicType(name: "{name}", size: {size}, encoding: {encoding})')
        return self._types[name]

    def subprogram(self, name: str, span: Span) -> str:
        """The DISubprogram of kernel `name`, defined at the line of `span`, its `def`."""
        file = self.file(span.file)
        signature = self.metadata.node("!DISubroutineType(types: !{})")
        return self.metadata.node(
            f'distinct !DISubprogram(name: "{name}", scope: {file}, file: {file}, line: {span.line}, '
            f"type: {signature}, scopeLine: {span.line}, spFlags: DISPFlagDefinition, unit: {self.unit})"
        )


def _quoted(text: str) -> str:
    """`text` as the body of an LLVM string, with its backslashes and quotes escaped."""
    return text.replace("\\", "\\5C").replace('"', "\\22")


def _argument_name(parameter: Parameter) -> str:
    """The name of the function argument of `parameter`. A folded scalar's argument is unread, since the entry block
    defines the value under the parameter's own name."""
    return f"{parameter.name}.arg" if parameter.folded else parameter.name


def _folded(arguments: Sequence[Parameter]) -> list[str]:
    """The entry block's definitions of the folded scalars that are arguments."""
    return [f"  %{llvm_name(each.name)} = {each.folded}" for each in reversed(arguments) if each.folded]


RESUME_BYTES = 8
FRAME_ALIGN = 16
ARRAY_TYPE = re.compile(r"[\[<](?P<count>\d+) x (?P<element>.+)[\]>]")
SCALAR_BYTES = {"i1": 1, "i8": 1, "i16": 2, "i32": 4, "i64": 8, "half": 2, "float": 4, "double": 8, "ptr": 8}


@value
class FrameLayout:
    """The byte offset of each local of a thread's frame, by name, and the bytes the whole frame takes."""

    offsets: dict[str, int]
    frame: int


def _frame_layout(scalars: dict[str, str], arrays: dict[str, tuple[str, str]], structs: dict[str, int]) -> FrameLayout:
    """The offsets of the scalar locals and the arrays in a thread's frame, after the resume word."""
    offsets: dict[str, int] = {}
    cursor = RESUME_BYTES
    for name, llvm_type in scalars.items():
        size = structs.get(llvm_type) or _llvm_bytes(llvm_type)
        cursor = -(-cursor // (8 if llvm_type in structs else size)) * (8 if llvm_type in structs else size)
        offsets[name] = cursor
        cursor += size
    for name, (array, _) in arrays.items():
        cursor = -(-cursor // 8) * 8
        offsets[name] = cursor
        cursor += _llvm_bytes(array)
    return FrameLayout(offsets=offsets, frame=-(-cursor // FRAME_ALIGN) * FRAME_ALIGN)


def _llvm_bytes(llvm_type: str) -> int:
    """The bytes a local of `llvm_type` takes in a frame: a scalar, or an array or vector of one."""
    if (found := ARRAY_TYPE.fullmatch(llvm_type.strip())) is not None:
        return int(found["count"]) * _llvm_bytes(found["element"])
    if (size := SCALAR_BYTES.get(llvm_type.strip())) is None:
        raise TypeError(f"a frame local of type {llvm_type} has no size: the printer must give the host a sized type")
    return size


@node
class Phi:
    """One loop-carried phi: its name, and the number of the slot that its back edge fills."""

    name: str
    number: int


class Function:
    """A `void` kernel of basic blocks, whose loops carry phis. Instructions go to the open block, `open` starts the
    next one, and `fresh` and `label` name each value and block once so that no two share a name."""

    def __init__(
        self,
        name: str,
        parameters: tuple[Parameter, ...] = (),
        lines: Lines | None = None,
        span: Span | None = None,
        *,
        dialect: Dialect,
        metadata: Metadata,
        block: ArgumentBlock | None = None,
    ) -> None:
        self.name = name
        self.parameters = parameters
        self.dialect = dialect
        self.block = block
        self._metadata = metadata
        self._back: dict[int, tuple[str, str]] = {}
        self._once: dict[str, str] = {}
        self._phis = 0
        self._systems: dict[str, Parameter] = {}
        self._blocks: list[tuple[str, list[str]]] = [(ENTRY, [])]
        self._slots: dict[str, str] = {}
        self._arrays: dict[str, tuple[str, str]] = {}
        self._declared: dict[str, str] = {}
        self._names = 0
        self._lines: Lines | None = None
        self._file = ""
        self._subprogram = ""
        self._scopes: dict[str, str] = {}
        self._places: dict[tuple[str, int, int], str] = {}
        self._anchor = ""
        if lines is not None and span is not None:
            self._lines, self._file = lines, span.file
            self._subprogram = lines.subprogram(name, span)
            self._anchor = self._place(span)
        self._at = self._anchor
        self._unowned = ""
        self._named: set[str] = set()
        self._entry: list[str] = []
        self._phases: list[tuple[int, str]] = []
        self.frame_bytes = 0
        self.struct_bytes: dict[str, int] = {}

    @contextmanager
    def located(self, span: Span) -> Generator[None]:
        """Gives each instruction emitted inside the line of `span`, the statement it lowers, and restores the line of
        the statement around it afterwards."""
        outer = self._at
        self._at = self._place(span)
        try:
            yield
        finally:
            self._at = outer

    @contextmanager
    def located_artificial(self) -> Generator[None]:
        """Gives the instructions emitted inside it DILocation line 0, which LLVM reserves for compiler-made code."""
        outer = self._at
        self._at = self._unowned_place()
        try:
            yield
        finally:
            self._at = outer

    def fresh(self) -> str:
        """A value name with a dot, which no parameter name can have, so a parameter `t1` never collides with it."""
        return f"%t.{self._number()}"

    def label(self, prefix: str) -> str:
        """A block name that no other block of the function has, such as `if.then.4`: its dot keeps a parameter named
        `then4` from taking it."""
        return f"{prefix}.{self._number()}"

    def generated(self, prefix: str) -> str:
        """A scalar slot name for a value the printer makes, such as `krn.count.4`. Its dot is one no user name can
        carry, so it never meets a parameter or a local of the same spelling."""
        return f"krn.{prefix}.{self._number()}"

    def open(self, label: str) -> None:
        self._blocks.append((label, []))

    def here(self) -> str:
        """The label of the open block, which is the predecessor of whatever the open block branches to."""
        return self._blocks[-1][0]

    def emit(self, instruction: str) -> None:
        self._blocks[-1][1].append(f"  {instruction}{self._at}")

    def _place(self, span: Span) -> str:
        """The `!dbg` attachment of an instruction at `span`: its DILocation, or none without line tables."""
        lines = self._lines
        if lines is None:
            return ""
        key = (span.file, span.line, span.col)
        if key not in self._places:
            scope = self._scope(lines, span.file)
            self._places[key] = lines.metadata.node(
                f"!DILocation(line: {span.line}, column: {span.col}, scope: {scope})"
            )
        return f", !dbg {self._places[key]}"

    def _unowned_place(self) -> str:
        """The `!dbg` attachment of a branch no statement owns: DILocation line 0 in the kernel's subprogram, made once,
        or none without line tables."""
        if self._lines is None:
            return ""
        if not self._unowned:
            self._unowned = self._lines.metadata.node(f"!DILocation(line: 0, scope: {self._subprogram})")
        return f", !dbg {self._unowned}"

    def _scope(self, lines: Lines, path: str) -> str:
        """The scope of the locations in `path`: the subprogram in the kernel's own file, and a DILexicalBlockFile of
        another file under the subprogram, so an inlined statement of that file names its own lines."""
        if path == self._file:
            return self._subprogram
        if path not in self._scopes:
            self._scopes[path] = lines.metadata.node(
                f"!DILexicalBlockFile(scope: {self._subprogram}, file: {lines.file(path)}, discriminator: 0)"
            )
        return self._scopes[path]

    def compute(self, instruction: str) -> str:
        """Emits `instruction` as the value of a fresh name and returns the name."""
        name = self.fresh()
        self.emit(f"{name} = {instruction}")
        return name

    def widened(self, opcode: str, llvm_type: str, text: str) -> str:
        """An integer widened to i64 by `opcode`; a 64-bit value is its own widening."""
        return text if llvm_type == "i64" else self.compute(f"{opcode} {llvm_type} {text} to i64")

    def call(self, symbol: str, llvm_type: str, operands: tuple[str, ...]) -> str:
        """Calls the external function `symbol`, whose operands and result all have `llvm_type`, and returns the result.
        A `void` call has no result and returns an empty name. The declaration goes to the module once, whatever the
        number of calls."""
        return self.invoke(symbol, llvm_type, tuple((llvm_type, operand) for operand in operands))

    def invoke(self, symbol: str, llvm_type: str, operands: tuple[tuple[str, str], ...]) -> str:
        """Calls `symbol` on `(type, value)` operands of their own types, as the vote and match intrinsics take a mask
        beside a predicate. The result has `llvm_type`, or is empty when it is `void`."""
        symbol = self.dialect.intrinsic(symbol)
        signature = f"{llvm_type} @{symbol}({', '.join(t for t, _ in operands)})"
        self._declared[symbol] = f"declare {signature}{self.dialect.attributes(symbol)}"
        arguments = ", ".join(f"{t} {value}" for t, value in operands)
        if llvm_type == "void":
            self.emit(f"call void @{symbol}({arguments})")
            return ""
        return self.compute(f"call {llvm_type} @{symbol}({arguments})")

    def barrier(self) -> None:
        """The block-wide barrier, spelled by the dialect of the target."""
        self.dialect.barrier(self)

    @property
    def arguments(self) -> tuple[Parameter, ...]:
        """Every argument of the function in order: its parameters, then the system values its body reads."""
        return (*self.parameters, *self._systems.values())

    def system_value(self, attribute: str, type_name: str) -> str:
        """The SSA name of the system value `attribute`, a `<3 x i32>` argument Metal binds to the thread's position. It
        is added to the arguments once, after the parameters."""
        name = f"krn.{attribute}"
        if name not in self._systems:
            self._systems[name] = Parameter(
                type="<3 x i32>", name=name, air=AirArgument(type_name=type_name, system=attribute)
            )
        return f"%{name}"

    @property
    def resumable(self) -> bool:
        """Whether the function waits at block barriers: a host thread whose locals live in its frame, so it can
        resume."""
        return bool(self._phases)

    def suspend(self) -> None:
        """Ends this thread's phase at a block barrier. The resume id is stored in the frame and the function returns
        it, so the grid loop runs every thread of the block to this barrier before any thread passes it."""
        point = len(self._phases) + 1
        label = self.label(f"resume.{point}")
        self._phases.append((point, label))
        self.emit(f"store i32 {point}, ptr %krn.frame")
        self.emit(f"ret i32 {point}")
        self.open(label)

    def coordinate(self, name: str) -> str:
        """The SSA name of the coordinate `name`, such as `tid.x`, which a per-thread function takes as an i32 argument
        after its parameters: the grid loop passes each thread's position and the launch's extents."""
        argument = f"krn.{name}"
        if argument not in self._systems:
            self._systems[argument] = Parameter(type="i32", name=argument)
        return f"%{argument}"

    def constant(self, text: str, space: int = 0) -> str:
        """A module constant holding `text` as a byte array ending in NUL, in address space `space`, and the name of its
        global. Each call makes a new constant, so a format string is declared once where it is printed."""
        name = f"@krn.text{self._number()}"
        data = text.encode() + b"\0"
        spelled = "".join(chr(byte) if 32 <= byte < 127 and byte not in (34, 92) else f"\\{byte:02X}" for byte in data)
        qualifier = f"addrspace({space}) " if space else ""
        self._declared[name] = f'{name} = private unnamed_addr {qualifier}constant [{len(data)} x i8] c"{spelled}"'
        return name

    def table(self, data: bytes, space: int = 0) -> str:
        """A module constant holding the bytes `data`, in address space `space`, and the name of its global: one for
        each distinct table, however many reads name it."""
        name = f"@krn.table.{hashlib.sha256(data).hexdigest()[:16]}"
        spelled = "".join(f"\\{byte:02X}" for byte in data)
        qualifier = f"addrspace({space}) " if space else ""
        self._declared[name] = f'{name} = private unnamed_addr {qualifier}constant [{len(data)} x i8] c"{spelled}"'
        return name

    def declarations(self) -> tuple[str, ...]:
        """The declarations of the external functions this function calls, and the constants it reads."""
        return tuple(self._declared.values())

    def local(self, name: str, llvm_type: str) -> None:
        """Declares the scalar local `name`. A second declaration of the name is the same slot."""
        self._slots.setdefault(name, llvm_type)

    @property
    def debugged(self) -> bool:
        """Whether the build keeps variable records, so a named local has a stack slot the debugger reads."""
        return self._lines is not None and self._lines.debug

    def variable(self, name: str, dtype: Dtype, span: Span) -> None:
        """Declares the scalar local `name`, already declared with `local`, to the debugger at its stack slot, from the
        statement that first assigns it. Without variable records, or for a dtype with no base type, it does nothing."""
        if name in self._named or self._lines is None or not self._lines.debug:
            return
        if (record := self._lines.variable(name, dtype, self._subprogram, span)) is None:
            return
        self._named.add(name)
        self._declare(self.slot(name), record, self._at, self._slots[name])

    def struct(self, name: str, fields: str) -> str:
        """The named type `name` of `fields`, which the module defines once.

        A function that another module holds is linked by its exact types."""
        self._declared[name] = f"{name} = type {fields}"
        return name

    def _declare(self, slot: str, record: str, attachment: str, llvm_type: str) -> None:
        """Adds a call that tells the debugger the variable `record` lives at `slot`, to the entry block."""
        self._declared["llvm.dbg.declare"] = "declare void @llvm.dbg.declare(metadata, metadata, metadata)"
        self._entry.append(
            f"  call void @llvm.dbg.declare(metadata {self.dialect.stack_pointer(llvm_type)} {slot}, "
            f"metadata {record}, "
            f"metadata !DIExpression()){attachment}"
        )

    def array(self, name: str, element: str, count: int) -> None:
        """Declares the local array `name` of `count` elements of type `element`. Each thread has its own array, in
        local memory, which the entry block allocates and casts to address space 5. A second declaration is the same
        array."""
        self._arrays.setdefault(name, (f"[{count} x {element}]", element))

    def element(self, name: str, element: str, index: str) -> str:
        """The pointer text of element `index` (an i64 operand) of the local array `name`, in address space 5."""
        space = self.dialect.local_pointer(element)
        pointer = self.compute(f"getelementptr {element}, {space} {self._spelled(name, 'local')}, i64 {index}")
        return f"{space} {pointer}"

    def slot(self, name: str) -> str:
        """The address of the stack slot of the scalar local `name`, which the entry block allocates."""
        return self._spelled(name, "slot")

    def load(self, name: str) -> str:
        llvm_type = self._slots[name]
        return self.compute(f"load {llvm_type}, {self.dialect.stack_pointer(llvm_type)} {self.slot(name)}")

    def store(self, name: str, operand: str) -> None:
        llvm_type = self._slots[name]
        self.emit(f"store {llvm_type} {operand}, {self.dialect.stack_pointer(llvm_type)} {self.slot(name)}")

    def counted(self, extent: int, body: Callable[[str], None]) -> None:
        """Runs `body` with the i64 index 0, 1, ... below `extent`, in order. The counter is a stack slot, so every
        block of the body reads the current index. The back-edge is the loop's own, which no statement owns, so it takes
        line 0."""
        counter = self.generated("count")
        self.local(counter, "i64")
        self.store(counter, "0")
        head, inside, end = (self.label(prefix) for prefix in ("count.head", "count.body", "count.end"))
        self.emit(f"br label %{head}")
        self.open(head)
        test = self.compute(f"icmp slt i64 {self.load(counter)}, {extent}")
        self.emit(f"br i1 {test}, label %{inside}, label %{end}")
        self.open(inside)
        body(self.load(counter))
        self.store(counter, self.compute(f"add i64 {self.load(counter)}, 1"))
        with self.located_artificial():
            self.emit(f"br label %{head}")
        self.open(end)

    def unrolled(self) -> str:
        """The attachment of a loop's back edge that has LLVM unroll the loop whole: a distinct node, since a loop's
        metadata names that loop alone, holding `llvm.loop.unroll.full` (LLVM merges the equal property nodes)."""
        full = self._metadata.node('!{!"llvm.loop.unroll.full"}')
        loop = f"!{self._metadata.next_number}"
        self._metadata.node(f"distinct !{{{loop}, {full}}}")
        return f", !llvm.loop {loop}"

    @contextmanager
    def entry(self) -> Generator[None]:
        """Emit into the entry block, where a stack block whose size is computed belongs."""
        self._blocks.append(("entry", self._entry))
        yield
        self._blocks.pop()

    def once(self, name: str, make: Callable[[], str]) -> str:
        """The value that `make` emits, emitted one time in the entry block for every use under `name`."""
        if name not in self._once:
            with self.entry():
                self._once[name] = make()
        return self._once[name]

    def phi(self, llvm_type: str, entry: str, entry_label: str) -> Phi:
        """A phi at the head of the open block, taking `entry` from block `entry_label`; `close` fills its back edge."""
        self._phis += 1
        n, name = self._phis, self.fresh()
        self.emit(f"{name} = phi {llvm_type} [ {entry}, %{entry_label} ], [ @@phi.{n}.value@@, %@@phi.{n}.label@@ ]")
        return Phi(name, n)

    def close(self, phi: Phi, value: str) -> None:
        """Fills the back edge of `phi`: `value` arrives from the block open now, the end of the loop's body."""
        self._back[phi.number] = (value, self.here())

    def local_base(self, name: str) -> str:
        """The operand of the local array `name` (declared by `array`), a pointer in the dialect's local space."""
        return self._spelled(name, "local")

    def text(self, parameters: tuple[str, ...] = (), carried: str = "") -> str:
        """The function's text. `parameters` are the pointer arguments that follow its own, such as a host thread's
        block-shared arrays (`SharedArrays.parameters`), and `carried` the attributes and metadata its definition
        carries (`Dialect.definition`)."""
        whole = self._resumable_text(parameters) if self._phases else self._plain_text(parameters, carried)
        return TOKEN.sub(self._fill, whole)

    def _fill(self, found: re.Match[str]) -> str:
        """The back edge of a phi, in place of the token its line holds."""
        arrived, label = self._back[int(found["number"])]
        return arrived if found["part"] == "value" else label

    def _plain_text(self, parameters: tuple[str, ...], carried: str) -> str:
        """The function of a thread that runs from its entry to its end."""
        spelled = (f"{p.type}{p.attributes} %{llvm_name(_argument_name(p))}" for p in self.arguments)
        signature = ", ".join([*spelled, *parameters])
        attached = f"{carried} !dbg {self._subprogram}" if self._subprogram else carried
        loads = [] if self.block is None else self.block.loads(self.dialect)
        entry = [*loads, *_folded(self.arguments), *self._stack(), *self._entry]
        (first, opening), *others = self._blocks
        body = [f"{first}:", *entry, *opening, *(line for label, lines in others for line in (f"{label}:", *lines))]
        kernel = self.dialect.kernel_header
        header = f"define {kernel + ' ' if kernel else ''}void @{llvm_name(self.name)}({signature}){attached} {{"
        return "\n".join([header, *body, f"  ret void{self._anchor}", "}"])

    def _stack(self) -> list[str]:
        """The stack slots of the thread: its scalars, its arrays, and the view of each array's elements."""
        space = f"{self.dialect.alloca_space}{self._anchor}"
        held = {**self._slots, **{name: array for name, (array, _) in self._arrays.items()}}
        views = (
            f"  {self._spelled(name, 'local')} = "
            f"{self.dialect.local_view(self.slot(name), array, element)}{self._anchor}"
            for name, (array, element) in self._arrays.items()
        )
        return [*(f"  {self.slot(name)} = alloca {kind}{space}" for name, kind in held.items()), *views]

    def _resumable_text(self, parameters: tuple[str, ...]) -> str:
        """The function of a thread that waits at block barriers, on a host dialect."""
        layout = _frame_layout(self._slots, self._arrays, self.struct_bytes)
        self.frame_bytes = layout.frame
        dispatch = [
            f"  {self.slot(name)} = getelementptr i8, ptr %krn.frame, i64 {offset}"
            for name, offset in layout.offsets.items()
        ]
        dispatch += [
            f"  {self._spelled(name, 'local')} = {self.dialect.local_view(self.slot(name), array, element)}"
            for name, (array, element) in self._arrays.items()
        ]
        dispatch += self._entry
        prologue = [] if self.block is None else self.block.loads(self.dialect)
        prologue += _folded(self.arguments)
        cases = "".join(f" i32 {point}, label %{label}" for point, label in self._phases)
        body = ["krn.dispatch:", *prologue, *dispatch]
        switch = f"  switch i32 %krn.resume.value, label %{ENTRY} [ i32 -1, label %krn.done{cases} ]"
        body += ["  %krn.resume.value = load i32, ptr %krn.frame", switch]
        for label, lines in self._blocks:
            body.extend([f"{label}:", *lines])
        finish = [f"  store i32 -1, ptr %krn.frame{self._anchor}", f"  ret i32 0{self._anchor}"]
        body.extend([*finish, "krn.done:", "  ret i32 0", "}"])
        signature = ", ".join(
            [
                "ptr %krn.frame",
                *(f"{p.type}{p.attributes} %{llvm_name(_argument_name(p))}" for p in self.arguments),
                *parameters,
            ]
        )
        attached = f" !dbg {self._subprogram}" if self._subprogram else ""
        return "\n".join([f"define i32 @{llvm_name(self.name)}({signature}){attached} {{", *body])

    def _spelled(self, name: str, suffix: str) -> str:
        """The LLVM name of a local's `suffix` slot or array, such as `%x.slot`, quoted when the name needs it."""
        return f"%{llvm_name(f'{name}.{suffix}')}"

    def _number(self) -> int:
        self._names += 1
        return self._names
