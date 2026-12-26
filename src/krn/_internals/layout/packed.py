from collections.abc import Sequence
from functools import cached_property
from math import prod

from ..dataclass import value
from .view import LayoutError


@value
class PackedDescriptor:
    """Logical shape over storage units that hold their elements low lane first."""

    shape: tuple[int, ...]
    bits: int
    unit_bits: int

    def __post_init__(self) -> None:
        if self.unit_bits % 8 or not 8 <= self.unit_bits <= 64:
            raise LayoutError(f"storage unit of {self.unit_bits} bits: units are whole bytes from 8 to 64 bits")
        if not 1 <= self.bits <= self.unit_bits:
            raise LayoutError(
                f"{self.bits}-bit elements do not fit a {self.unit_bits}-bit storage unit: use a wider unit"
            )
        if any(extent < 0 for extent in self.shape):
            raise LayoutError(f"shape {self.shape} must not be negative")

    @cached_property
    def lanes(self) -> int:
        return self.unit_bits // self.bits

    @cached_property
    def elements(self) -> int:
        return prod(self.shape)

    @cached_property
    def units(self) -> int:
        """Storage units that hold every element."""
        return -(-self.elements // self.lanes)

    @property
    def nbytes(self) -> int:
        return self.units * self.unit_bits // 8

    def pack(self, values: Sequence[int]) -> bytes:
        """The storage bytes of the element codes in linear order: little-endian units, unused lanes zero."""
        if len(values) != self.elements:
            raise LayoutError(f"got {len(values)} values for {self.elements} elements of shape {self.shape}")
        words = [0] * self.units
        for index, item in enumerate(values):
            if not 0 <= item < 1 << self.bits:
                raise LayoutError(f"value {item} at element {index} does not fit {self.bits} bits")
            unit, lane = divmod(index, self.lanes)
            words[unit] |= item << lane * self.bits
        return b"".join(word.to_bytes(self.unit_bits // 8, "little") for word in words)
