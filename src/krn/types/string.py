"""The text types of a kernel: `Strings` holds UTF-8 rows as flat buffers, `Documents` adds a document column over
them, and `OtherStrings` is the second column of a binary operation.

Three layers, stated once: storage is UTF-8 code units (bytes) in `chars`, `offsets` are byte positions, and the
default unit of every position and length is the code point. A grapheme cluster is a sequence of code points, so it is
not one of these units: `graphemes` is refused at capture until the boundary tables of #text-graphemes exist.
"""

from collections.abc import Iterator

from krn import Vector, static_assert, struct
from krn.frontend.declarations import intercepted_by_capture
from krn.types import i32, u1, u8, u32


@struct
class Strings:
    """UTF-8 rows: `chars` holds the code units, `offsets` the byte range of each row, `valid` one bit per row."""

    chars: Vector[u8]
    offsets: Vector[i32]
    valid: Vector[u32]
    rows: u32

    def is_valid(self, row: u32) -> u1:
        """Allocated validity gives one specialization and kernel signature; no empty buffer reaches a launch."""
        word = self.valid[row // 32]
        bit = row % 32
        for step in (16, 8, 4, 2, 1):
            if bit >= step:
                word >>= step
                bit -= step
        return u1((word & 1) != 0)

    def begin(self, row: u32) -> u32:
        return u32(self.offsets[row])

    def end(self, row: u32) -> u32:
        return u32(self.offsets[row + 1])

    def width(self, at: u32) -> u32:
        lead = self.chars[at]
        result = u32(1)
        if lead >= 0xF0:
            result = 4
        elif lead >= 0xE0:
            result = 3
        elif lead >= 0xC0:
            result = 2
        return u32(result)

    def codepoint(self, at: u32) -> u32:
        lead = u32(self.chars[at])
        result = lead
        if lead >= 0xF0:
            result = ((lead & 7) << 18) | ((u32(self.chars[at + 1]) & 63) << 12)
            result |= ((u32(self.chars[at + 2]) & 63) << 6) | (u32(self.chars[at + 3]) & 63)
        elif lead >= 0xE0:
            result = ((lead & 15) << 12) | ((u32(self.chars[at + 1]) & 63) << 6)
            result |= u32(self.chars[at + 2]) & 63
        elif lead >= 0xC0:
            result = ((lead & 31) << 6) | (u32(self.chars[at + 1]) & 63)
        return result

    def codepoints(self, row: u32) -> Iterator[tuple[u32, u32]]:
        """Yield the scalar and its absolute byte position."""
        at = self.begin(row)
        end = self.end(row)
        for _ in range(end - at):  # a code point spans at least one byte, so the row ends within this many passes
            if at < end:
                yield self.codepoint(at), at
                at += self.width(at)

    def previous(self, at: u32, floor: u32) -> u32:
        result = at
        if result > floor:
            result -= 1
            while result > floor and (self.chars[result] & 0xC0) == 0x80:
                result -= 1
        return result

    def graphemes(self, row: u32) -> u32:
        """Grapheme clusters are refused at capture until the Unicode boundary tables exist."""
        static_assert(False, "grapheme clusters need the Unicode boundary tables of #text-graphemes")
        intercepted_by_capture("Strings.graphemes")


@struct
class Documents(Strings):
    documents: Vector[i32]
    count: u32


@struct
class OtherStrings(Strings):
    """The second column keeps its own struct declaration; the printer does not deduplicate struct declarations yet."""
