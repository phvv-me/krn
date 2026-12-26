"""SASS instructions read out of a cuobjdump listing and sorted into classes, shared by the anatomy plugin, which counts
them as a session runs, and the census, which reads the kept listings afterwards on any machine."""

import re
from collections import Counter
from dataclasses import dataclass

MEMORY_CLASSES = ("global load", "global store", "shared load", "shared store", "async copy", "local (spill)")
OPCODES = {
    "async copy": ("LDGSTS", "LDGDEPBAR", "UTMALDG", "UTMASTG", "UTMAPF", "UBLKCP", "UBLKRED", "SYNCS"),
    "global load": ("LDG",),
    "global store": ("STG",),
    "shared load": ("LDS", "LDSM"),
    "shared store": ("STS",),
    "local (spill)": ("LDL", "STL"),
    "constant load": ("LDC", "ULDC"),
    "fp32 math": ("FFMA", "FADD", "FMUL", "FMNMX", "FSETP", "FSEL", "FCHK", "FSWZADD"),
    "half math": ("HFMA2", "HADD2", "HMUL2", "HMNMX2", "HSETP2"),
    "fp64 math": ("DFMA", "DADD", "DMUL", "DSETP"),
    "special function": ("MUFU",),
    "convert": ("F2F", "F2FP", "I2F", "F2I", "I2I", "FRND", "I2FP", "F2IP"),
    "matrix": ("HMMA", "HGMMA", "QMMA", "IMMA", "DMMA", "WARPGROUP", "UTC"),
    "shuffle and vote": ("SHFL", "VOTE", "REDUX", "MATCH"),
    "atomic and reduce": ("RED", "ATOM", "ATOMS", "ATOMG"),
    "barrier and fence": ("BAR", "WARPSYNC", "BSSY", "BSYNC", "DEPBAR", "MEMBAR", "FENCE", "ERRBAR", "CCTL"),
    "branch": ("BRA", "BRX", "JMP", "JMX", "CALL", "RET", "EXIT", "BREAK", "BPT", "YIELD"),
    "integer and address": (
        "IMAD",
        "IADD3",
        "IADD",
        "LEA",
        "SHF",
        "SHL",
        "SHR",
        "LOP3",
        "ISETP",
        "IABS",
        "SEL",
        "PRMT",
        "IMNMX",
        "FLO",
        "POPC",
        "BMSK",
        "SGXT",
        "PLOP3",
        "P2R",
        "R2P",
        "S2R",
        "S2UR",
        "CS2R",
        "MOV",
        "UMOV",
        "UIADD3",
        "ULEA",
        "USHF",
        "UIMAD",
        "ULOP3",
        "UISETP",
        "USEL",
        "UPRMT",
        "UFLO",
        "UPOPC",
        "USGXT",
        "UBMSK",
        "R2UR",
        "VIADD",
        "VIMNMX",
        "IDP",
        "VABSDIFF",
    ),
}
CLASSES = {label: re.compile("^(" + "|".join(bases) + ")$") for label, bases in OPCODES.items()}
INSTRUCTION = re.compile(r"/\*([0-9a-f]{4,})\*/\s+(@!?U?P[T0-9]+\s+)?([A-Z][A-Z0-9_.]*)([^;]*);")
TARGET = re.compile(r"(?:0x([0-9a-f]+)|\((\.L_x_\d+)\))`?\s*$")
ONLY_TARGET = re.compile(r"\s*(`?\()?(0x[0-9a-f]+|\.L_x_\d+)\)?`?\s*")
LABEL = re.compile(r"^\s*(\.L_x_\d+):")
SECTION = re.compile(r"^//-+ \.text\.")
WIDTH = {".128": 16, ".64": 8, ".U16": 2, ".S16": 2, ".U8": 1, ".S8": 1}


@dataclass(frozen=True)
class Instruction:
    """One SASS instruction of a listing.

    It holds its address, whether a predicate guards it, its full opcode, its operands and a branch's target."""

    address: int
    predicated: bool
    opcode: str
    operands: str
    target: int | None

    @property
    def base(self) -> str:
        """The opcode before its first dot."""
        return self.opcode.split(".")[0]

    @property
    def ends_block(self) -> bool:
        """Whether control may leave the instruction other than to the next one."""
        return self.base in ("BRA", "BRX", "JMP", "JMX", "EXIT", "RET")

    @property
    def falls_through(self) -> bool:
        """Whether control may go on to the next instruction.

        Anything does but an unguarded exit or return, or a branch whose only operand is its target."""
        if self.base in ("EXIT", "RET", "BRX", "JMX"):
            return self.predicated
        if self.base in ("BRA", "JMP"):
            return self.predicated or not ONLY_TARGET.fullmatch(self.operands)
        return True

    @property
    def kind(self) -> str:
        """The instruction's class in `OPCODES`, or "other"."""
        return next((label for label, pattern in CLASSES.items() if pattern.match(self.base)), "other")

    @property
    def width(self) -> int:
        """The bytes a memory instruction moves a thread, 4 where its opcode names no width."""
        return next((size for flag, size in WIDTH.items() if flag in self.opcode), 4)


def instructions(sass: str) -> list[Instruction]:
    """Every instruction of a listing's kernel but its NOPs, in address order.

    A listing of a whole cubin also holds the subroutines it calls, each from address 0, so only the sections that
    declare a `.global` symbol are read."""
    lines = _kernel_lines(sass.splitlines())
    labels = _labels(lines)
    found = []
    for line in lines:
        if not (match := INSTRUCTION.search(line)) or match.group(3) == "NOP":
            continue
        address, predicate, opcode, operands = match.groups()
        target = TARGET.search(operands) if opcode.split(".")[0] in ("BRA", "JMP", "CALL") else None
        where = target and (int(target.group(1), 16) if target.group(1) else labels.get(target.group(2)))
        found.append(Instruction(int(address, 16), predicate is not None, opcode, operands, where))
    return found


def _labels(lines: list[str]) -> dict[str, int]:
    """Each label's address: that of the instruction that follows it."""
    labels: dict[str, int] = {}
    pending: list[str] = []
    for line in lines:
        if label := LABEL.match(line):
            pending.append(label.group(1))
        elif match := INSTRUCTION.search(line):
            labels |= dict.fromkeys(pending, int(match.group(1), 16))
            pending = []
    return labels


def _kernel_lines(lines: list[str]) -> list[str]:
    """The lines of the sections that declare a `.global` symbol, or every line where none does."""
    sections: list[list[str]] = [[]]
    for line in lines:
        if SECTION.match(line):
            sections.append([])
        sections[-1].append(line)
    kernels = [section for section in sections[1:] if any(".global" in line for line in section)]
    return [line for section in kernels for line in section] if kernels else lines


def counted(sass: str) -> tuple[Counter[str], Counter[str]]:
    """Each instruction's class, and each memory instruction's full opcode with its width and cache flags."""
    listing = instructions(sass)
    memory = Counter(each.opcode for each in listing if each.kind in MEMORY_CLASSES)
    return Counter(each.kind for each in listing), memory


def mean_width(memory: Counter[str], prefix: str) -> float | None:
    """The mean bytes a static instruction of `prefix` moves a thread, 4 where its opcode names no width."""
    widths = [
        (next((size for flag, size in WIDTH.items() if flag in op), 4), count)
        for op, count in memory.items()
        if op.startswith(prefix)
    ]
    total = sum(count for _, count in widths)
    return round(sum(size * count for size, count in widths) / total, 2) if total else None
