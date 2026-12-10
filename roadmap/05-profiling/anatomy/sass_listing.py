"""A kernel's SASS as basic blocks, its loops as backward branches, and the heaviest trip through each."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from sass_table import Instruction
from sass_trip import Trip, Weight, weight

# A loop as the address of its first instruction and of its backward branch.
type Loop = tuple[int, int]
type Block = tuple[Instruction, ...]


def _is_inside(inner: Loop, outer: Loop) -> bool:
    """Whether the loop `inner` is another loop inside `outer`."""
    return inner != outer and outer[0] <= inner[0] and inner[1] <= outer[1]


@dataclass(frozen=True)
class Listing:
    """A kernel's instructions, in address order."""

    body: tuple[Instruction, ...]

    @staticmethod
    def _hottest(trips: Mapping[Loop, Trip], kind: str | None) -> tuple[Loop, Trip] | None:
        """The innermost loop that moves `kind` (any loop when None) whose trip weighs most, with that trip."""
        moving = [loop for loop, trip in trips.items() if kind is None or trip.moved(kind)]
        innermost = [loop for loop in moving if not any(_is_inside(other, loop) for other in moving)]
        return max(((loop, trips[loop]) for loop in innermost), key=lambda found: found[1].weight, default=None)

    @staticmethod
    def _successors(blocks: Sequence[Block], starts: Mapping[int, int], index: int) -> list[int]:
        """The blocks control reaches going forward from block `index`: the next one, a forward target's."""
        tail = blocks[index][-1]
        following = [index + 1] if tail.falls_through and index + 1 < len(blocks) else []
        forward = tail.base in ("BRA", "JMP") and tail.target is not None and tail.target > tail.address
        return following + ([starts[tail.target]] if forward and tail.target in starts else [])

    def _blocks(self) -> list[Block]:
        """The basic blocks: runs of instructions entered only at their first and left only at their last."""
        targets = {each.target for each in self.body if each.target is not None}
        blocks: list[list[Instruction]] = []
        for index, each in enumerate(self.body):
            if not blocks or each.address in targets or self.body[index - 1].ends_block:
                blocks.append([])
            blocks[-1].append(each)
        return [tuple(block) for block in blocks]

    def loops(self) -> list[Loop]:
        """Each backward branch's loop, the branches to one target merged into the widest."""
        ends: dict[int, int] = {}
        for each in self.body:
            if each.base in ("BRA", "JMP") and each.target is not None and each.target < each.address:
                ends[each.target] = max(ends.get(each.target, 0), each.address)
        return list(ends.items())

    def phases(self) -> tuple[Trip, ...]:
        """The heaviest trips of the innermost loops that load global memory and of those that store it.

        One trip where one loop does both or the storing loop holds the loading one (a row's single store), two
        where a staged kernel loads in one loop and stores in another. Without such loops, the heaviest trip of
        the innermost loops, else the kernel's heaviest path from its entry to an exit."""
        trips = {loop: self.trip(*loop) for loop in self.loops()}
        hottest = [found for kind in ("global load", "global store") if (found := self._hottest(trips, kind))]
        if len(hottest) == 2 and (hottest[0][0] == hottest[1][0] or _is_inside(hottest[0][0], hottest[1][0])):
            hottest.pop()
        if hottest:
            return tuple(trip for _, trip in hottest)
        found = self._hottest(trips, None)
        return (found[1] if found else self.trip(self.body[0].address, self.body[-1].address, closed=False),)

    def trip(self, first: int, last: int, *, closed: bool = True) -> Trip:
        """The heaviest path through the blocks from `first` to `last` along forward edges.

        A loop's trip (`closed`) ends at the block holding `last`; a kernel's path ends at any block it cannot
        leave going forward."""
        blocks = [block for block in self._blocks() if first <= block[0].address <= last]
        starts = {block[0].address: index for index, block in enumerate(blocks)}
        best: list[tuple[Weight, tuple[int, ...]] | None] = [None] * len(blocks)
        for index in reversed(range(len(blocks))):
            successors = self._successors(blocks, starts, index)
            reachable = [found for each in successors if (found := best[each]) is not None]
            if reachable or (blocks[index][-1].address == last if closed else not successors):
                after, path = max(reachable, key=lambda found: found[0], default=((0, 0, 0, 0), ()))
                own = weight(blocks[index])
                summed = (own[0] + after[0], own[1] + after[1], own[2] + after[2], own[3] + after[3])
                best[index] = summed, (index, *path)
        path = found[1] if best and (found := best[0]) is not None else ()
        return Trip(tuple(each for index in path for each in blocks[index]), closed)
