from enum import StrEnum, auto

SERIAL_ELEMENTS = 8
LANE_ELEMENTS = 8
MAX_REGISTERS = 32
PER_THREAD = 4
PER_CORE = 16384


class SizeClass(StrEnum):
    THREAD = auto()
    GROUP = auto()
    BLOCK = auto()
    GRID = auto()


def chunk_count(elements: int, group_width: int, threads: int, rows: int, resident: int) -> int:
    """The chunks a row of `elements` is cut into over `rows` rows, 1 where it stays one block.

    As many as the `resident` blocks hold beside the rows, each keeping `PER_THREAD` elements for every one of the
    block's `threads`, or `PER_CORE` where a block is one thread of a team (a place without groups)."""
    least = PER_CORE if group_width == 1 else PER_THREAD * threads
    return max(1, min(resident // max(rows, 1), elements // least))


def group_lanes(group_width: int, threads: int) -> int:
    """The lanes that share a GROUP class region: a group, or the whole block when it is narrower than one."""
    return min(group_width, threads)


def size_class(elements: int, group_width: int, threads: int, rows: int, resident: int) -> SizeClass:
    """The class of a region over `elements` of one row, with `rows` blocks of `threads` and `resident` blocks a
    launch."""
    if elements <= SERIAL_ELEMENTS:
        return SizeClass.THREAD
    if group_width == 1:
        cut = chunk_count(elements, group_width, threads, rows, resident) >= 2
        return SizeClass.GRID if cut else SizeClass.THREAD
    if elements <= group_lanes(group_width, threads) * LANE_ELEMENTS:
        return SizeClass.GROUP
    if elements <= threads * MAX_REGISTERS or chunk_count(elements, group_width, threads, rows, resident) < 2:
        return SizeClass.BLOCK
    return SizeClass.GRID


def row_bucket(rows: int) -> int:
    """The power-of-two bucket of a runtime row count, named by its lower bound: 1, 2, 4 ..."""
    return 1 << max(rows, 1).bit_length() - 1
