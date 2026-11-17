"""Sub-byte storage: logical elements packed into fixed-width storage units, never fractional-byte strides.

A storage unit of `unit_bits` holds `unit_bits // bits` lanes of `bits` each. Element k sits in lane `lane_offset + k`,
counted across units. `LOW_FIRST` puts lane 0 in the low bits of its unit and `HIGH_FIRST` in the high bits. Elements
never straddle a unit, so a 6-bit element takes a 24-bit unit of four lanes. Bits no lane covers are unused: above the
last lane for `LOW_FIRST`, below it for `HIGH_FIRST`.
"""

from collections.abc import Iterable, Mapping, Sequence
from enum import StrEnum, auto
from functools import cached_property
from math import prod

from krn._internals.dataclass import value

from .view import LayoutError


class PackOrder(StrEnum):
    LOW_FIRST = auto()
    HIGH_FIRST = auto()


class Support(StrEnum):
    ADMITTED = auto()
    PENDING = auto()  # the contract for this operation is not defined yet


@value
class PackedAdmission:
    """What a validated packed buffer may do. Each operation keeps its own answer; admitted storage admits no more."""

    storage: Support
    conversion: Support
    arithmetic: Support
    matrix: Support


@value
class PackedDescriptor:
    """Logical shape over packed storage. `padding` counts unused lanes after the last element, and `lane_offset` the
    lanes skipped in the first unit."""

    shape: tuple[int, ...]
    bits: int
    unit_bits: int
    order: PackOrder = PackOrder.LOW_FIRST
    lane_offset: int = 0
    padding: int = 0

    def __post_init__(self) -> None:
        if self.unit_bits % 8 or not 8 <= self.unit_bits <= 64:
            raise LayoutError(f"storage unit of {self.unit_bits} bits: units are whole bytes from 8 to 64 bits")
        if not 1 <= self.bits <= self.unit_bits:
            raise LayoutError(
                f"{self.bits}-bit elements do not fit a {self.unit_bits}-bit storage unit: use a wider unit"
            )
        if not 0 <= self.lane_offset < self.lanes:
            raise LayoutError(
                f"lane offset {self.lane_offset} is outside the {self.lanes} lanes of a unit: offsets count lanes"
            )
        if self.padding < 0 or any(extent < 0 for extent in self.shape):
            raise LayoutError(f"shape {self.shape} and padding {self.padding} must not be negative")

    @cached_property
    def lanes(self) -> int:
        return self.unit_bits // self.bits

    @cached_property
    def elements(self) -> int:
        return prod(self.shape)

    @cached_property
    def units(self) -> int:
        """Storage units that hold the lane offset, every element and the tail padding."""
        return -(-(self.lane_offset + self.elements + self.padding) // self.lanes)

    @property
    def nbytes(self) -> int:
        return self.units * self.unit_bits // 8

    def locate(self, index: int) -> tuple[int, int]:
        """The storage unit and the bit shift inside it of the element at linear index `index`."""
        if not 0 <= index < self.elements:
            raise LayoutError(f"element {index} is outside the {self.elements} elements of shape {self.shape}")
        unit, lane = divmod(self.lane_offset + index, self.lanes)
        if self.order is PackOrder.LOW_FIRST:
            return unit, lane * self.bits
        return unit, self.unit_bits - (lane + 1) * self.bits

    def pack(self, values: Sequence[int]) -> bytes:
        """The storage bytes of the element codes in linear order: little-endian units, unused lanes zero."""
        if len(values) != self.elements:
            raise LayoutError(f"got {len(values)} values for {self.elements} elements of shape {self.shape}")
        words = [0] * self.units
        for index, item in enumerate(values):
            if not 0 <= item < 1 << self.bits:
                raise LayoutError(f"value {item} at element {index} does not fit {self.bits} bits")
            unit, shift = self.locate(index)
            words[unit] |= item << shift
        return b"".join(word.to_bytes(self.unit_bits // 8, "little") for word in words)

    def unpack(self, buffer: bytes) -> list[int]:
        """The element codes in linear order, read from the storage bytes that `pack` writes."""
        if len(buffer) < self.nbytes:
            raise LayoutError(f"buffer holds {len(buffer)} bytes but this layout needs {self.nbytes}")
        size, mask = self.unit_bits // 8, (1 << self.bits) - 1
        words = [int.from_bytes(buffer[u * size : (u + 1) * size], "little") for u in range(self.units)]
        return [(words[unit] >> shift) & mask for unit, shift in map(self.locate, range(self.elements))]

    def admit(self, *, nbytes: int, order: PackOrder, contiguous: bool) -> PackedAdmission:
        """Admit a contiguous packed buffer of `nbytes` bytes packed in `order`. Strided packed views are refused."""
        if not contiguous:
            raise LayoutError(
                "packed view is strided: sub-byte elements cannot be addressed by byte strides; admit a contiguous "
                "packed buffer or unpack the view first"
            )
        if order is not self.order:
            raise LayoutError(
                f"buffer packs {order} but the descriptor packs {self.order}: the same bytes decode to different "
                "values; repack the buffer or change the descriptor"
            )
        if self.lane_offset:
            raise LayoutError(
                f"lane offset {self.lane_offset} is unsupported: the first element must start a storage unit; "
                "re-base the buffer on a unit boundary"
            )
        if nbytes < self.nbytes:
            raise LayoutError(
                f"buffer holds {nbytes} bytes but {self.elements} elements and {self.padding} padding lanes need "
                f"{self.nbytes}: the tail padding counts toward storage"
            )
        return PackedAdmission(
            storage=Support.ADMITTED,
            conversion=Support.PENDING,
            arithmetic=Support.PENDING,
            matrix=Support.PENDING,
        )

    def assign_writers(self, writes: Mapping[int, Iterable[int]]) -> dict[int, int]:
        """Give each storage unit to the one writer that stores into it, and refuse any element stored twice.

        writes: writer id to the logical element indices it stores. Returns storage unit to writer id.
        """
        owner: dict[int, int] = {}
        stored: set[int] = set()
        for writer, indices in writes.items():
            for index in indices:
                if index in stored:
                    raise LayoutError(
                        f"element {index} is stored twice: overlapping stores race, so give each element one store"
                    )
                stored.add(index)
                unit, _ = self.locate(index)
                if owner.setdefault(unit, writer) != writer:
                    raise LayoutError(
                        f"writers {owner[unit]} and {writer} both store into storage unit {unit}: their "
                        "read-modify-write races even though their elements differ; give the unit to one writer"
                    )
        return owner
