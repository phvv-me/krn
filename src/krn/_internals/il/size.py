from enum import StrEnum, auto

SERIAL_ELEMENTS = 8
LANE_ELEMENTS = 8
MAX_REGISTERS = 32
PER_THREAD = 4


class SizeClass(StrEnum):
    THREAD = auto()
    GROUP = auto()
    BLOCK = auto()
    GRID = auto()


def chunk_count(elements: int, threads: int, rows: int, resident: int) -> int:
    """The chunks a row of `elements` is cut into over `rows` rows: as many as the `resident` blocks hold beside the
    rows, each keeping `PER_THREAD` elements for every one of the block's `threads`. 1 means the row stays one block."""
    return max(1, min(resident // max(rows, 1), elements // (PER_THREAD * threads)))


def group_lanes(group_width: int, threads: int) -> int:
    """The lanes that share a GROUP class region: a group, or the whole block when it is narrower than one."""
    return min(group_width, threads)


def size_class(elements: int, group_width: int, threads: int, rows: int, resident: int) -> SizeClass:
    """The class of a region over `elements` of one row, with `rows` blocks of `threads` and `resident` blocks a launch.

    A target whose group is one lane has nothing to combine across lanes, so every row there is one thread's work. More
    than a block holds is the grid's only where the launch has room for the chunks; else the block loops over it."""
    if group_width == 1 or elements <= SERIAL_ELEMENTS:
        return SizeClass.THREAD
    if elements <= group_lanes(group_width, threads) * LANE_ELEMENTS:
        return SizeClass.GROUP
    if elements <= threads * MAX_REGISTERS or chunk_count(elements, threads, rows, resident) < 2:
        return SizeClass.BLOCK
    return SizeClass.GRID


def row_bucket(rows: int) -> int:
    """The power-of-two bucket of a runtime row count, named by its lower bound: 1, 2, 4 ... The four size classes
    decide the level a row runs at; the bucket only sizes the chunk count, which is then at most 2x off the exact one
    (`resident // bucket` against `resident // rows`), and a plan cache keyed by it grows by about 20 entries, one a
    doubling of the batch (SPEC ruling 11: a plan is keyed by the class of the extent, never by its size)."""
    return 1 << max(rows, 1).bit_length() - 1
