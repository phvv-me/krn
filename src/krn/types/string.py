from .. import Vector, struct
from . import i32, u8, u32


@struct
class Strings:
    """UTF-8 rows: `chars` holds the code units, `offsets` the byte range of each row, `valid` one bit per row."""

    chars: Vector[u8]
    offsets: Vector[i32]
    valid: Vector[u32]
    rows: u32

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
