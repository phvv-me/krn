"""The registers and predicates each SASS instruction reads and writes, for the liveness pass of `sass_pressure.py`.

Widths come from the opcode (`.128` four registers, `.64`, `.WIDE`, `CS2R` and fp64 two, `LDSM` its count) and from an
operand's `.64`; a matrix instruction's registers count one each. A predicate saved in a register (`P2R`) is a value
like any other, so masks kept across a fold show by that opcode. A guarded write also reads its register, since the
old value survives where the guard is false."""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from sass_table import Instruction

REGISTER = re.compile(r"(?<![A-Za-z0-9_.])!?(UR|UP|R|P)(\d+)(\.64)?")
PREDICATE = re.compile(r"^!?U?P[T0-6]$")
WRITTEN = re.compile(r"^(U?R[Z0-9]|PR\b)")
WRITES_NONE = frozenset(
    {
        "ST",
        "STG",
        "STS",
        "STL",
        "STSM",
        "RED",
        "REDG",
        "LDGSTS",
        "LDGDEPBAR",
        "UTMASTG",
        "UTMAPF",
        "UBLKCP",
        "UBLKRED",
        "BRA",
        "BRX",
        "JMP",
        "JMX",
        "EXIT",
        "RET",
        "CALL",
        "BSSY",
        "BSYNC",
        "BAR",
        "WARPSYNC",
        "MEMBAR",
        "ERRBAR",
        "CCTL",
        "DEPBAR",
        "FENCE",
        "YIELD",
        "BPT",
        "NOP",
        "BREAK",
        "KILL",
    }
)
WRITES_TWO = frozenset(
    {"ISETP", "FSETP", "DSETP", "HSETP2", "PSETP", "PLOP3", "UISETP", "UPLOP3", "SHFL", "VOTE", "ATOM", "ATOMG"}
)
WRITES_ONE = frozenset({"FCHK"})
FP64 = frozenset({"DADD", "DFMA", "DMUL", "DMNMX", "DSETP"})
STORES = frozenset({"ST", "STG", "STS", "STL", "RED", "REDG", "ATOM", "ATOMG", "ATOMS"})


def _width(opcode: str) -> int:
    """The registers a value of `opcode` takes, written or stored."""
    base = opcode.split(".")[0]
    if base == "LDSM":
        count = opcode.rsplit(".", 1)[-1]
        return int(count) if count in ("2", "4") else 1
    if ".128" in opcode:
        return 4
    if ".64" in opcode or ".WIDE" in opcode or base in FP64 or (base == "CS2R" and ".32" not in opcode):
        return 2
    return 1


def _names(operand: str, width: int) -> set[str]:
    """The registers and predicates `operand` names, each register `width` wide unless it says `.64`."""
    found = set()
    for kind, number, wide in REGISTER.findall(operand):
        count = 2 if wide else width if kind in ("R", "UR") else 1
        found |= {f"{kind}{int(number) + offset}" for offset in range(count)}
    return found


@dataclass(frozen=True)
class Access:
    """The registers and predicates one instruction reads and writes."""

    reads: frozenset[str]
    writes: frozenset[str]

    @classmethod
    def of(cls, each: Instruction, guard: str) -> Access:
        """The access of `each`, whose guard (`@P0`, `@!UP1`) is `guard`, empty for none."""
        operands = [operand.strip() for operand in each.operands.split(",") if operand.strip()]
        base, width = each.base, _width(each.opcode)
        fixed = 0 if base in WRITES_NONE else 2 if base in WRITES_TWO else 1 if base in WRITES_ONE else None
        count = cls._led(operands) if fixed is None else fixed
        written, read = operands[:count], operands[count:]
        writes = set().union(*(_names(operand, width) for operand in written))
        reads = set().union(
            *(
                _names(operand, cls._read_width(each, operand, last=index == len(read) - 1))
                for index, operand in enumerate(read)
            )
        )
        if base in ("P2R", "R2P"):
            mask = int(operands[-1], 16)
            predicates = {f"P{bit}" for bit in range(7) if mask >> bit & 1}
            (reads if base == "P2R" else writes).update(predicates)
        if guard:
            reads |= _names(guard, 1) | writes
        return cls(frozenset(reads), frozenset(writes))

    @staticmethod
    def _led(operands: Sequence[str]) -> int:
        """How many leading operands an instruction writes.

        Those are its leading predicates, one register, then the predicates (the carries) that follow it."""
        index = 0
        while index < len(operands) and PREDICATE.match(operands[index]):
            index += 1
        if index < len(operands) and WRITTEN.match(operands[index]):
            index += 1
            while index < len(operands) and PREDICATE.match(operands[index]):
                index += 1
        return index

    @staticmethod
    def _read_width(each: Instruction, operand: str, *, last: bool) -> int:
        """The width of an operand an instruction reads.

        A store's data takes the opcode's width, as do an fp64 operation's operands and a wide multiply's addend (its
        `last`); an address in brackets says `.64` itself."""
        if "[" in operand:
            return 1
        if each.base in STORES or each.base in FP64:
            return _width(each.opcode)
        return 2 if ".WIDE" in each.opcode and last else 1
