"""The registers live at each instruction of a kernel's SASS, and what holds them where most are live (anatomy.md,
tool 12). ptxas reports only how many registers a kernel takes; this names the values that fill them, by the opcode
and the Python line of the instruction that wrote each, so a kernel that keeps a line, its masks or its addresses
across a fold reads as such, in any language's listing:

    mb run --env krn python roadmap/05-profiling/anatomy/sass_pressure.py <file.sass>...

A register is live from a write to its last read along some path, by a backward pass over the listing to a fixed
point, with each instruction's reads and writes from `sass_access.py`. Uniform registers and predicates are counted
apart."""

import json
import logging
import re
from collections import Counter, deque
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property
from math import prod
from pathlib import Path

from cyclopts import App
from sass_access import Access
from sass_table import INSTRUCTION, Instruction, instructions

LINE = re.compile(r'//## File "([^"]+)", line (\d+)')
SHOWN = 8
# The registers a kernel takes beyond its highest live one, which ptxas keeps for itself.
RESERVED = 2
# A GH200 multiprocessor: 65,536 registers given out 256 a warp, 64 warps, 32 blocks, and 228 KiB of shared memory
# with 1 KiB more a block.
REGISTER_FILE = 65536
REGISTER_UNIT = 256
WARPS = 64
BLOCKS = 32
SHARED_MEMORY = 233472
SHARED_RESERVED = 1024
NS_PER_US = 1000
HEADER = "| language | folder | kernel | case | registers | live | threads | blocks | blocks at live | us | held most |"

app = App(help="The live registers of a kernel's SASS, and what holds them at the peak.")
logging.basicConfig(level=logging.INFO, format="%(message)s")


@dataclass(frozen=True)
class Pressure:
    """A kernel's SASS with each instruction's registers live after it, and its source line and guard."""

    body: tuple[Instruction, ...]
    lines: dict[int, str]
    guards: dict[int, str]

    @cached_property
    def accesses(self) -> tuple[Access, ...]:
        return tuple(Access.of(each, self.guards.get(each.address, "")) for each in self.body)

    @cached_property
    def live(self) -> tuple[frozenset[str], ...]:
        """The registers and predicates live after each instruction, by a backward pass to a fixed point."""
        after: list[frozenset[str]] = [frozenset()] * len(self.body)
        before: list[frozenset[str]] = [frozenset()] * len(self.body)
        changed = True
        while changed:
            changed = False
            for position in reversed(range(len(self.body))):
                out = frozenset().union(*(before[each] for each in self.successors[position]))
                access = self.accesses[position]
                entry = access.reads | (out - access.writes)
                if out != after[position] or entry != before[position]:
                    after[position], before[position], changed = out, entry, True
        return tuple(after)

    @cached_property
    def peak(self) -> int:
        return max(range(len(self.body)), key=self.pressure)

    @cached_property
    def predecessors(self) -> tuple[tuple[int, ...], ...]:
        found: list[set[int]] = [set() for _ in self.body]
        for source, targets in enumerate(self.successors):
            for target in targets:
                found[target].add(source)
        return tuple(tuple(sorted(each, reverse=True)) for each in found)

    @cached_property
    def successors(self) -> tuple[tuple[int, ...], ...]:
        index = {each.address: position for position, each in enumerate(self.body)}
        found = []
        for position, each in enumerate(self.body):
            following = [position + 1] if each.falls_through and position + 1 < len(self.body) else []
            target = [index[each.target]] if each.target in index and each.base in ("BRA", "JMP") else []
            found.append(tuple(following + target))
        return tuple(found)

    @classmethod
    def read(cls, text: str) -> Pressure:
        lines, guards, current = {}, {}, "?"
        for line in text.splitlines():
            if found := LINE.search(line):
                current = f"{Path(found[1]).name}:{found[2]}"
            elif match := INSTRUCTION.search(line):
                lines.setdefault(int(match.group(1), 16), current)
                guards.setdefault(int(match.group(1), 16), (match.group(2) or "").strip(" @"))
        return cls(tuple(instructions(text)), lines, guards)

    def _label(self, position: int) -> str:
        each = self.body[position]
        return f"{each.base} {self.lines.get(each.address, '?')}"

    def by_line(self) -> Counter[str]:
        """The most registers in use at any instruction of each source line."""
        most: Counter[str] = Counter()
        for position, each in enumerate(self.body):
            where = self.lines.get(each.address, "?")
            most[where] = max(most[where], self.pressure(position))
        return most

    def holders(self) -> Counter[str]:
        """The general registers live at the peak, counted by the opcode and line of their nearest write.

        A register no write reaches was live on entry."""
        held: Counter[str] = Counter()
        for name in sorted(self.live[self.peak]):
            if name[0] == "R":
                writer = next(self.writers(name, self.peak), None)
                held[self._label(writer) if writer is not None else "entry"] += 1
        return held

    def pressure(self, position: int) -> int:
        """The general registers in use at an instruction: those live after it and those it writes."""
        return sum(name[0] == "R" for name in self.live[position] | self.accesses[position].writes)

    def writers(self, name: str, position: int) -> Iterator[int]:
        """The instructions whose write of `name` reaches `position`, nearest first.

        The walk goes back over predecessors, and on past a guarded write, which may leave the old value in place."""
        seen, frontier = set(), deque([position])
        while frontier:
            fresh = [previous for previous in self.predecessors[frontier.popleft()] if previous not in seen]
            seen.update(fresh)
            yield from (previous for previous in fresh if name in self.accesses[previous].writes)
            frontier.extend(
                previous
                for previous in fresh
                if self.body[previous].predicated or name not in self.accesses[previous].writes
            )


def _blocks(registers: int, threads: int, shared: int) -> int:
    """The blocks of `threads` a GH200 multiprocessor holds at once.

    Each takes `registers` a thread and `shared` bytes."""
    warps = -(-threads // 32)
    by_registers = REGISTER_FILE // (-(-registers * 32 // REGISTER_UNIT) * REGISTER_UNIT * warps)
    return min(by_registers, WARPS // warps, BLOCKS, SHARED_MEMORY // (shared + SHARED_RESERVED))


@app.command
def census(*folders: Path, out: Path) -> None:
    """Write a markdown table of each kept kernel whose registers cost it GH200 blocks.

    A row gives the registers ptxas gave the kernel, the most live at once (plus the two it reserves), and the blocks
    each allows.

    folders: anatomy folders, each holding `kernels.jsonl` and `sass/`.
    out: the markdown file.
    """
    tables = (records for folder in folders for records in sorted(folder.glob("**/kernels.jsonl")))
    kept = (
        (records.parent, record)
        for records in tables
        for record in map(json.loads, records.read_text().splitlines())
        if record.get("sass")
    )
    rows: list[tuple[float, str]] = []
    for parent, record in kept:
        kernel = Pressure.read((parent / "sass" / record["sass"]).read_text())
        threads = prod(int(extent) for extent in record["block"].split("x"))
        shared = record["static_shared"] + record["dynamic_shared"]
        live = kernel.pressure(kernel.peak) + RESERVED
        given, needed = _blocks(record["registers"], threads, shared), _blocks(live, threads, shared)
        if needed > given:
            held = ", ".join(f"{label} {count}" for label, count in kernel.holders().most_common(3))
            fields = (
                record["language"],
                parent.name,
                record["kernel"],
                record["nodeid"].split("::")[-1],
                record["registers"],
                live,
                threads,
                given,
                needed,
                f"{record['min_ns'] / NS_PER_US:.1f}",
                held,
            )
            rows.append((record["min_ns"], "| " + " | ".join(map(str, fields)) + " |"))
    lines = [HEADER, "|" + " --- |" * (HEADER.count("|") - 1), *(line for _, line in sorted(rows, reverse=True))]
    out.write_text("\n".join(lines) + "\n")
    logging.info("%d kernels lose blocks to their registers; table at %s", len(rows), out)


@app.default
def show(*listings: Path) -> None:
    """Log each listing's peak of live registers, the writes that hold them there, and each line's most.

    listings: `.sass` files an anatomy session or `debug.keep` with `sass` kept.
    """
    for listing in listings:
        kernel = Pressure.read(listing.read_text())
        peak = kernel.peak
        live = kernel.live[peak]
        logging.info(
            "%s: %d registers live at %#06x (%s %s), %d uniform, %d predicates; %d of %d instructions within 10%%",
            listing.name, kernel.pressure(peak), kernel.body[peak].address, kernel.body[peak].base,
            kernel.lines.get(kernel.body[peak].address, "?"), sum(name.startswith("UR") for name in live),
            sum(name[0] == "P" for name in live),
            sum(kernel.pressure(each) >= 0.9 * kernel.pressure(peak) for each in range(len(kernel.body))),
            len(kernel.body),
        )  # fmt: skip
        logging.info("  held at the peak: %s", ", ".join(f"{label} {n}" for label, n in kernel.holders().most_common()))
        logging.info("  most by line: %s", ", ".join(f"{line} {n}" for line, n in kernel.by_line().most_common(SHOWN)))


if __name__ == "__main__":
    app()
