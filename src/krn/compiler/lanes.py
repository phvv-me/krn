"""Lane ownership of a tile: which lane and register of its group hold each element, and the checks that a mapping
keeps every element once, banks free and ordered by a barrier wherever a value changes lane.

A blocked layout gives each lane a run of consecutive registers (position = lane * registers + register), so a lane
reads a contiguous slice. A cyclic layout deals the elements out round-robin (position = register * lanes + lane), so
neighbouring elements sit in neighbouring lanes. Every lane takes ceil(n / lanes) registers, so when the lanes do not
divide the n elements, some slots hold no element: their position is past the last element, and a layout with such
slots is padded. `lane_map` is the one place an element is assigned a lane and a register, and the printer reads it. An
element that changes lane between two layouts of one tile must be ordered by a barrier or a shuffle, which
`moves_between_lanes` reports.

A register access, a read or a store, is a phase in which every lane touches its own element at once. The tile lives in
shared memory under one layout, so the stores and the reads of every phase must be bank free: `ThreadMap` checks that
for a two-dimensional tile, and `as_thread_map` gives it only to a layout without padding. The barrier that orders an
exchange is the printer's, which always places one between the stores and the loads.
"""

from collections.abc import Callable, Sequence
from enum import StrEnum, auto
from functools import cached_property
from math import prod

from krn._internals.dataclass import value

from .layout import WARP_LANES, WINDOW_BYTES, Segment, Shape, SharedLayout


class OwnershipError(ValueError):
    """A lane mapping that breaks bijection, bank freedom or a barrier, named with the rule and the fix."""


class LayoutKind(StrEnum):
    """How the lanes of a group are dealt the elements of a tile: a blocked lane holds a run of consecutive elements, a
    cyclic lane every lanes-th element."""

    BLOCKED = auto()
    CYCLIC = auto()


@value
class Layout:
    """The lane and register of each element of a tile of `shape` in a group of `lanes` lanes with `registers` each,
    where each lane takes ceil(elements / lanes) registers."""

    shape: tuple[int, ...]
    lanes: int
    registers: int
    kind: LayoutKind

    def __post_init__(self) -> None:
        if self.lanes < 1:
            raise OwnershipError(f"a layout needs at least one lane, got {self.lanes}")
        if self.registers != -(-self.elements // self.lanes):
            raise OwnershipError(
                f"{self.lanes} lanes with {self.registers} registers each hold {self.lanes * self.registers} slots, "
                f"but the tile {self.shape} has {self.elements} elements: each lane takes ceil({self.elements} / "
                f"{self.lanes}) registers and no more"
            )

    @property
    def elements(self) -> int:
        return prod(self.shape)

    @property
    def padded(self) -> bool:
        """Whether some slots hold no element, because the lanes do not divide the elements."""
        return self.lanes * self.registers != self.elements

    @property
    def lane_stride(self) -> int:
        """The position step from one lane to the next in the same register."""
        return self.registers if self.kind is LayoutKind.BLOCKED else 1

    @property
    def register_stride(self) -> int:
        """The position step from one register to the next in the same lane."""
        return 1 if self.kind is LayoutKind.BLOCKED else self.lanes

    def owner(self, element: int) -> tuple[int, int]:
        """The (lane, register) that holds the row-major element at `element`."""
        if self.kind is LayoutKind.BLOCKED:
            lane, register = divmod(element, self.registers)
        else:
            register, lane = divmod(element, self.lanes)
        return lane, register

    def position(self, lane: int, register: int) -> int:
        """The row-major position that (lane, register) holds, past the last element for a padding slot."""
        return lane * self.lane_stride + register * self.register_stride

    def full(self, register: int) -> bool:
        """Whether every lane holds an element in `register`: the last lane has the largest position in a register."""
        return self.position(self.lanes - 1, register) < self.elements

    def fragment(self, lane: int) -> tuple[int, ...]:
        """The positions that `lane` holds, in register order, padding slots included."""
        return tuple(self.position(lane, register) for register in range(self.registers))

    def moves_between_lanes(self, other: Layout) -> bool:
        """Whether any element of the tile changes lane when it is relaid out from this layout to `other`."""
        if self.shape != other.shape or self.lanes != other.lanes:
            raise OwnershipError(
                f"a relayout keeps the tile and its lanes, but {self.shape} on {self.lanes} lanes becomes "
                f"{other.shape} on {other.lanes} lanes"
            )
        return any(self.owner(element)[0] != other.owner(element)[0] for element in range(self.elements))

    def as_thread_map(self, elem_bytes: int) -> ThreadMap:
        """The ownership of a two-dimensional tile as a ThreadMap, which checks bijection, banks and exchanges."""
        if len(self.shape) != 2:
            raise OwnershipError(f"a thread map covers a two-dimensional tile, but this one is {self.shape}")
        if self.padded:
            raise OwnershipError(
                f"{self.lanes} lanes hold {self.lanes * self.registers} slots for the {self.elements} elements of "
                f"{self.shape}, so some slots hold no element and the layout has no thread map: keep the lanes to a "
                "divisor of the elements"
            )
        rows, cols = self.shape
        return ThreadMap(
            shape=Shape(rows=rows, cols=cols, elem_bytes=elem_bytes),
            lanes=self.lanes,
            registers=self.registers,
            owner=lambda lane, register: divmod(self.position(lane, register), cols),
        )

    def verify_exchange(self, written: Layout, layout: SharedLayout) -> None:
        """Raise unless a tile written under `written` and read under this layout is exchanged through shared memory
        under `layout` with bank-free stores and loads."""
        elem_bytes = layout.shape.elem_bytes
        self.as_thread_map(elem_bytes).verify_exchange(written.as_thread_map(elem_bytes), layout)


def lane_map(kind: LayoutKind, shape: tuple[int, ...], lanes: int) -> Layout:
    """The layout that deals the elements of `shape` to `lanes` lanes in `kind` order, each lane taking the registers
    that cover the elements. It is the only place an element is given a lane and a register."""
    if lanes < 1:
        raise OwnershipError(f"a layout needs at least one lane, got {lanes}")
    return Layout(shape=shape, lanes=lanes, registers=-(-prod(shape) // lanes), kind=kind)


def keepdims_broadcast(part: tuple[int, ...], whole: tuple[int, ...]) -> bool:
    """Whether a tile of shape `part` is spread over the shape `whole` of an elementwise expression, as a keepdims
    reduction is: the same rank, unequal shapes, and each axis of `part` equal to `whole`'s or of extent 1."""
    return len(part) == len(whole) and part != whole and all(p in (1, w) for p, w in zip(part, whole, strict=True))


Coordinate = tuple[int, int]


@value
class ThreadMap:
    """The element (row, col) of `shape` that `owner(lane, register)` holds, for every lane and register."""

    shape: Shape
    lanes: int
    registers: int
    owner: Callable[[int, int], Coordinate]

    def __post_init__(self) -> None:
        if self.lanes < 1 or self.registers < 1:
            raise OwnershipError(
                f"a lane map needs at least one lane and one register, got {self.lanes} lanes and "
                f"{self.registers} registers"
            )
        slots, elements = self.lanes * self.registers, self.shape.rows * self.shape.cols
        if slots != elements:
            raise OwnershipError(
                f"{self.lanes} lanes times {self.registers} registers hold {slots} slots, but the "
                f"{self.shape.rows}x{self.shape.cols} tile has {elements} elements: "
                "every element needs exactly one slot"
            )

    @cached_property
    def cells(self) -> tuple[tuple[Coordinate, ...], ...]:
        """The coordinate that each lane holds in each register, lane-major."""
        return tuple(
            tuple(self.owner(lane, register) for register in range(self.registers)) for lane in range(self.lanes)
        )

    def verify_bijection(self) -> None:
        """Raise unless every element of the tile is held by exactly one (lane, register)."""
        holders: dict[Coordinate, tuple[int, int]] = {}
        for lane, held in enumerate(self.cells):
            for register, (row, col) in enumerate(held):
                if not (0 <= row < self.shape.rows and 0 <= col < self.shape.cols):
                    raise OwnershipError(
                        f"lane {lane} holds ({row}, {col}), outside the {self.shape.rows}x{self.shape.cols} tile"
                    )
                if (row, col) in holders:
                    first_lane, first_register = holders[row, col]
                    raise OwnershipError(
                        f"element ({row}, {col}) is held by lane {first_lane} register {first_register} and by lane "
                        f"{lane} register {register}: each element needs one owner"
                    )
                holders[row, col] = lane, register

    def wavefronts(self, register: int) -> tuple[tuple[Segment, ...], ...]:
        """The access to one register, split into the wavefronts the hardware serves at once: the lanes of each warp,
        in groups of one 128-byte window of elements, so 16 lanes of 8-byte elements or 32 lanes of 4-byte ones. Each
        wavefront is one phase of the bank check."""
        width = min(WARP_LANES, WINDOW_BYTES // self.shape.elem_bytes)
        return tuple(
            tuple(
                Segment(row=row, byte_col=col * self.shape.elem_bytes, nbytes=self.shape.elem_bytes)
                for row, col in (self.cells[lane][register] for lane in range(start, min(start + width, self.lanes)))
            )
            for start in range(0, self.lanes, width)
        )

    def verify_banks(self, layout: SharedLayout) -> None:
        """Raise unless every wavefront of every register is conflict free under `layout`'s row stride."""
        if layout.shape != self.shape:
            raise OwnershipError(f"the layout tiles {layout.shape}, but this map covers {self.shape}: check one tile")
        for register in range(self.registers):
            for wavefront in self.wavefronts(register):
                degree = layout.degree(wavefront)
                if degree != 1:
                    raise OwnershipError(
                        f"register {register}, accessed by a wavefront of {len(wavefront)} lanes at once, is a "
                        f"{degree}-way bank conflict at row stride {layout.swizzle.row_stride} bytes: let "
                        "SharedLayout.infer pad or swizzle the rows, or choose another map"
                    )

    def verify_exchange(self, written: ThreadMap, layout: SharedLayout) -> None:
        """Raise unless both maps are bijections over one tile whose stores and loads are bank free under `layout`."""
        written.verify_bijection()
        self.verify_bijection()
        if written.shape != self.shape:
            raise OwnershipError(
                f"the written map covers {written.shape}, but this map covers {self.shape}: check one tile"
            )
        written.verify_banks(layout)
        self.verify_banks(layout)


def choose(candidates: Sequence[ThreadMap], layout: SharedLayout, *, written: ThreadMap) -> ThreadMap:
    """The first candidate that verifies its bijection, its bank freedom under `layout` and its exchange from `written`.
    The caller's order is the preference, and a candidate that fails any check is never chosen."""
    failures: list[str] = []
    for candidate in candidates:
        try:
            candidate.verify_bijection()
            candidate.verify_banks(layout)
            candidate.verify_exchange(written, layout)
        except OwnershipError as error:
            failures.append(str(error))
            continue
        return candidate
    raise OwnershipError("no candidate mapping verifies: " + "; ".join(failures))


def exchange_layout(source: Layout, target: Layout, elem_bytes: int) -> SharedLayout:
    """The shared layout an exchange from `source` to `target` is printed under: the one whose stores and loads, in
    every register, are bank free. `check_exchange` verifies it at capture, and the printer stores through it."""
    written, read = source.as_thread_map(elem_bytes), target.as_thread_map(elem_bytes)
    phases = [
        wavefront
        for held in (written, read)
        for register in range(source.registers)
        for wavefront in held.wavefronts(register)
    ]
    return SharedLayout.infer(written.shape, phases)


def transposed_layout(
    shape: tuple[int, ...], elem_bytes: int, lanes: int, store: LayoutKind, load: LayoutKind
) -> SharedLayout | None:
    """The shared layout of an operand that a transpose reads at swapped coordinates: its stores follow the operand's
    own lane map `store`, and its loads follow the transposed lane map `load`, read back at (col, row). The row stride
    is
    padded until both are bank free. None when the lanes do not divide the elements, since no thread map exists and the
    packed plane serves."""
    if len(shape) != 2 or prod(shape) % lanes:
        return None
    rows, cols = shape
    written = lane_map(store, shape, lanes).as_thread_map(elem_bytes)
    transposed = lane_map(load, (cols, rows), lanes).as_thread_map(elem_bytes)
    read = ThreadMap(
        shape=Shape(rows=rows, cols=cols, elem_bytes=elem_bytes),
        lanes=lanes,
        registers=transposed.registers,
        owner=lambda lane, register: transposed.owner(lane, register)[::-1],
    )
    phases = [
        wavefront
        for held in (written, read)
        for register in range(held.registers)
        for wavefront in held.wavefronts(register)
    ]
    return SharedLayout.infer(written.shape, phases)
