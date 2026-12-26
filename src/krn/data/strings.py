from .. import Vector, items, kernel
from ..types import u8, u32
from ..types.string import Strings as Strings


@kernel
def count_characters(s: Strings, out: Vector[u32]) -> None:
    for item in items(s.rows):
        i = item.to(u32)
        at, end = s.begin(i), s.end(i)
        count = u32(0)
        for _ in range(end - at):
            if at < end:
                count += 1
                at += s.width(at)
        out[i] = count


@kernel
def invalid_byte(s: Strings, row: u32) -> u32:
    """Unicode Table 3-7; a bad sequence is reported at its opening byte, including truncation."""
    at = s.begin(row)
    end = s.end(row)
    size = end - at
    bad = u32(0xFFFFFFFF)
    k = u32(0)
    while at < end and bad == 0xFFFFFFFF and k < size:
        lead = u32(s.chars[at])
        width = u32(1)
        lo = u32(0x80)
        hi = u32(0xBF)
        good = True
        if lead < 0x80:
            width = 1
        elif lead >= 0xC2 and lead <= 0xDF:
            width = 2
        elif lead >= 0xE0 and lead <= 0xEF:
            width = 3
            if lead == 0xE0:
                lo = 0xA0
            if lead == 0xED:
                hi = 0x9F
        elif lead >= 0xF0 and lead <= 0xF4:
            width = 4
            if lead == 0xF0:
                lo = 0x90
            if lead == 0xF4:
                hi = 0x8F
        else:
            good = False
        if width > end - at:
            good = False
        if good and width > 1:
            second = u32(s.chars[at + 1])
            good = second >= lo and second <= hi
            j = u32(2)
            while j < width and good:
                byte = s.chars[at + j]
                good = byte >= 0x80 and byte <= 0xBF
                j += 1
        if not good:
            bad = at - s.begin(row)
        at += width
        k += 1
    return bad


@kernel
def first_invalid_byte(s: Strings, out: Vector[u32]) -> None:
    for item in items(s.rows):
        i = item.to(u32)
        out[i] = invalid_byte(s, i)


@kernel
def is_valid_utf8(s: Strings, out: Vector[u8]) -> None:
    for item in items(s.rows):
        i = item.to(u32)
        out[i] = u8(invalid_byte(s, i) == 0xFFFFFFFF)
