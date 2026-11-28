"""What a kernel's code does, as counts: instructions, loads and stores with how many are vectors, branches, loops and
the instructions inside them, calls and float operations. Read from LLVM-family text (AIR, NVVM IR) or from a SASS
listing, so a krn kernel and a reference compare by numbers before anyone reads either listing."""

import re
from collections.abc import Iterator, Sequence

from .._values import value

_DEFINE = re.compile(r"^define .*?^}$", re.MULTILINE | re.DOTALL)
_LABEL = re.compile(r"^(?:; <label>:)?([\w.$-]+):")
_TARGET = re.compile(r"label %([\w.$-]+)")
_CALLED = re.compile(r"\bcall\b[^@]*@([\w.$-]+)")
_SASS = re.compile(r"/\*[0-9a-f]{4,}\*/\s+(?:@!?P\d+\s+)?([A-Z][A-Z0-9_]*)[.\w]*\s*([^;]*);")
_SASS_LABEL = re.compile(r"^(\.L_\w+):")
_SASS_TARGET = re.compile(r"`\((\.L_\w+)\)")
_FLOAT = frozenset({"fadd", "fsub", "fmul", "fdiv", "frem", "fneg", "fcmp"})
_SASS_LOADS, _SASS_STORES = frozenset({"LDG", "LDS", "LDL", "LD"}), frozenset({"STG", "STS", "STL", "ST"})


@value
class Fingerprint:
    """The counts of one function. `hot` is the instructions inside its loops, where a kernel spends its time, and
    `called` the distinct functions it calls, which tells a strict `exp` from a fast one."""

    level: str
    instructions: int
    loads: int
    stores: int
    vector_loads: int
    vector_stores: int
    branches: int
    loops: int
    hot: int
    float_ops: int
    called: tuple[str, ...] = ()

    @classmethod
    def llvm(cls, text: str, function: str = "") -> Fingerprint:
        """The fingerprint of one function of LLVM-family `text`: AIR, NVVM IR or LLVM IR, optimized or not.

        The function is the one named `function` when the text defines it, else the longest one: a module holds the
        kernel beside the helpers it calls, and a library may name its kernel as no file can."""
        bodies = [found.group(0) for found in _DEFINE.finditer(text)]
        named = [body for body in bodies if function and f"@{function}(" in body.split("\n", 1)[0]]
        lines = max(named or bodies, key=len).splitlines()[1:]
        labels = {found.group(1): index for index, line in enumerate(lines) if (found := _LABEL.match(line))}
        body = [(index, _operation(line)) for index, line in enumerate(lines) if line.startswith("  ")]
        edges = [
            (labels[target], index)
            for index, operation in body
            if operation[0] == "br"
            for target in _TARGET.findall(lines[index])
            if labels.get(target, index) < index
        ]
        return cls(
            level="llvm",
            instructions=len(body),
            loads=_count(body, "load"),
            stores=_count(body, "store"),
            vector_loads=sum(operation[:2] == ["load", "<"] for _, operation in body),
            vector_stores=sum(operation[:2] == ["store", "<"] for _, operation in body),
            branches=sum(operation[:2] == ["br", "i1"] for _, operation in body),
            loops=len({head for head, _ in edges}),
            hot=sum(any(head <= index <= tail for head, tail in edges) for index, _ in body),
            float_ops=sum(operation[0] in _FLOAT for _, operation in body),
            called=tuple(sorted({name for index, _ in body for name in _CALLED.findall(lines[index])})),
        )

    @classmethod
    def sass(cls, listing: str) -> Fingerprint:
        """The fingerprint of a cubin's SASS as `nvdisasm` prints it.

        Every instruction of the listing counts, the kernel's and those of the helpers linked beside it (a division or
        an `expf`), since they run in the kernel's loops. A loop is a branch back to a label above it."""
        lines = listing.splitlines()
        labels = {found.group(1): index for index, line in enumerate(lines) if (found := _SASS_LABEL.match(line))}
        found = [(index, *match.groups()) for index, line in enumerate(lines) if (match := _SASS.search(line))]
        edges = [
            (labels[target], index)
            for index, opcode, operands in found
            if opcode == "BRA"
            for target in _SASS_TARGET.findall(operands)
            if labels.get(target, index) < index
        ]
        return cls(
            level="sass",
            instructions=len(found),
            loads=sum(opcode in _SASS_LOADS for _, opcode, _ in found),
            stores=sum(opcode in _SASS_STORES for _, opcode, _ in found),
            vector_loads=0,
            vector_stores=0,
            branches=sum(opcode == "BRA" for _, opcode, _ in found),
            loops=len({head for head, _ in edges}),
            hot=sum(any(head <= index <= tail for head, tail in edges) for index, _, _ in found),
            float_ops=sum(opcode.startswith(("F", "MUFU")) for _, opcode, _ in found),
        )

    def row(self) -> Iterator[str]:
        """The counts as the cells of one table row, in the order of `HEADER`."""
        yield from map(str, (self.instructions, self.hot, self.loops, self.loads, self.vector_loads))
        yield from map(str, (self.stores, self.vector_stores, self.branches, self.float_ops))
        yield " ".join(self.called)


HEADER = ("instr", "hot", "loops", "loads", "vector", "stores", "vector", "branches", "float", "calls")


def _count(body: Sequence[tuple[int, list[str]]], opcode: str) -> int:
    return sum(operation[0] == opcode for _, operation in body)


def _operation(line: str) -> list[str]:
    """The opcode of an instruction line and the first character of its type: `load` and `<` for a vector load."""
    words = line.split(" = ", 1)[-1].split()
    kind = next((word for word in words[1:] if word not in ("volatile", "atomic", "inbounds")), "")
    return [words[0], kind if kind == "i1" else kind[:1]]
