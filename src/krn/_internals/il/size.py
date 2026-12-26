"""Where the rows of a launch run: on a thread, a group of lanes, a block, or cut into chunks over several blocks."""

from enum import StrEnum, auto

from ...facts.targets import Target
from .constants import UNIT_ROWS

LANE_ELEMENTS = 8
MAX_REGISTERS = 32
SERIAL_ELEMENTS = 8


class SizeClass(StrEnum):
    THREAD = auto()
    GROUP = auto()
    BLOCK = auto()


def size_class(elements: int, threads: int, target: Target) -> SizeClass:
    """What holds `elements` of one row in a block of `threads`: a thread, a group of lanes, or the block.

    A block of a place without groups is one thread of a team."""
    if elements <= SERIAL_ELEMENTS or target.group_width == 1:
        return SizeClass.THREAD
    return SizeClass.GROUP if elements <= group_lanes(target, threads) * LANE_ELEMENTS else SizeClass.BLOCK


def outgrows_group(elements: int, target: Target) -> bool:
    """Whether a row of `elements` is more than a group of lanes holds, or a thread without groups."""
    return elements > target.group_width * LANE_ELEMENTS


def group_lanes(target: Target, threads: int) -> int:
    """The lanes that share a GROUP class region: a group, or the whole of a narrower block."""
    return min(target.group_width, threads)


def crowding(rows: int, target: Target) -> int:
    """How `rows` rows fill a device.

    0 where its units have fewer than `UNIT_ROWS` each, 2 where a group of lanes for each fills it, 1 between them."""
    return (rows >= UNIT_ROWS * target.units) + (rows >= target.held(target.group_width))


def row_bucket(rows: int, target: Target) -> int:
    """The power-of-two bucket of a runtime row count, named by its lower bound: 1, 2, 4 ...

    The units of `target` split theirs, since rows that fill them are cut another way (`RowWalk.shortened`)."""
    low = 1 << max(rows, 1).bit_length() - 1
    return target.units if low < target.units <= rows else low
