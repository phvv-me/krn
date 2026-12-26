from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from dataclasses import fields
from enum import IntEnum, auto

import numpy as np

from .. import Kernel, Vector, items, kernel, struct, tensor
from ..cache import Resident
from ..hashlib import xxh_bytes
from ..runtime.api import Device
from ..types import i32, i64, u1, u8, u16, u32, u64
from ..types.string import Documents, Strings
from .columns import empty, offsets_array, padded, validity_bits, validity_words
from .unicode_tables import unicode_arrays


@struct
class Unicode:
    class_index: Vector[u16]
    class_pages: Vector[u8]
    upper_index: Vector[u16]
    upper_pages: Vector[u32]
    lower_index: Vector[u16]
    lower_pages: Vector[u32]
    fold_index: Vector[u16]
    fold_pages: Vector[u32]
    case_pool: Vector[u32]

    def character_type(self, cp: u32) -> u32:
        return u32(self.class_pages[(u32(self.class_index[cp >> 8]) << 8) | (cp & 255)])


def _unicode(device: Device) -> Unicode:
    tables: dict[str, Vector] = {name: tensor(array, device=device) for name, array in unicode_arrays().items()}
    return Unicode(**tables)


UNICODE = Resident(_unicode)


@kernel
def utf8(cp: u32) -> Iterator[u8]:
    if cp < 0x80:
        yield u8(cp)
    else:
        if cp < 0x800:
            yield u8(u32(0xC0) | (cp >> 6))
        else:
            if cp < 0x10000:
                yield u8(u32(0xE0) | (cp >> 12))
            else:
                yield u8(u32(0xF0) | (cp >> 18))
                yield u8(u32(0x80) | ((cp >> 12) & 63))
            yield u8(u32(0x80) | ((cp >> 6) & 63))
        yield u8(u32(0x80) | (cp & 63))


@kernel
def slice_bound(index: i32, length: u32) -> u32:
    """Widen before adding so negative bounds also work on buffers larger than INT32_MAX."""
    bound = i64(index)
    if bound < 0:
        bound += i64(length)
    return u32(max(i64(0), min(bound, i64(length))))


@kernel
def matches(s: Strings, at: u32, end: u32, pattern: Vector[u8]) -> u1:
    """Bounds belong here so callers never speculate a read past a row."""
    length = u32(pattern.shape[0])
    same = u1(length <= end - at)
    j = u32(0)
    while j < length and same:
        same = u1(s.chars[at + j] == pattern[j])
        j += 1
    return same


@kernel
def count_bytes(s: Strings, out: Vector[u32]) -> None:
    for item in items(s.rows):
        i = item.to(u32)
        out[i] = s.end(i) - s.begin(i)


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


@kernel
def reverse(s: Strings, chars: Vector[u8]) -> None:
    for item in items(s.rows):
        i = item.to(u32)
        if s.is_valid(i):
            dest = s.end(i)
            for _, at in s.codepoints(i):
                width = s.width(at)
                dest -= width
                for j in range(width):
                    chars[dest + j] = s.chars[at + j]


@kernel
def search(s: Strings, row: u32, pattern: Vector[u8], last: u1) -> i32:
    at = s.begin(row)
    end = s.end(row)
    position = i32(0)
    found = i32(-1)
    while at < end + 1 and (last or found < 0):
        if matches(s, at, end, pattern):
            found = position
        if at < end and (s.chars[at] & 0xC0) != 0x80:
            position += 1
        at += 1
    return found


@kernel
def starts_with(s: Strings, pattern: Vector[u8], out: Vector[u8]) -> None:
    for item in items(s.rows):
        i = item.to(u32)
        out[i] = u8(matches(s, s.begin(i), s.end(i), pattern))


@kernel
def ends_with(s: Strings, pattern: Vector[u8], out: Vector[u8]) -> None:
    for item in items(s.rows):
        i = item.to(u32)
        end = s.end(i)
        fits = u32(pattern.shape[0]) <= end - s.begin(i)
        result = False
        if fits:
            result = matches(s, end - u32(pattern.shape[0]), end, pattern)
        out[i] = u8(result)


@kernel
def contains(s: Strings, pattern: Vector[u8], out: Vector[u8]) -> None:
    for item in items(s.rows):
        i = item.to(u32)
        out[i] = u8(search(s, i, pattern, u1(False)) >= 0)


@kernel
def find(s: Strings, pattern: Vector[u8], out: Vector[i32]) -> None:
    for item in items(s.rows):
        i = item.to(u32)
        out[i] = search(s, i, pattern, u1(False))


@kernel
def rfind(s: Strings, pattern: Vector[u8], out: Vector[i32]) -> None:
    for item in items(s.rows):
        i = item.to(u32)
        out[i] = search(s, i, pattern, u1(True))


@kernel
def ordering(a: Strings, b: Strings, row: u32) -> i32:
    first = a.begin(row)
    second = b.begin(row)
    an = a.end(row) - first
    bn = b.end(row) - second
    shorter = min(an, bn)
    k = u32(0)
    result = i32(0)
    while k < shorter and result == 0:
        if a.chars[first + k] < b.chars[second + k]:
            result = -1
        elif a.chars[first + k] > b.chars[second + k]:
            result = 1
        k += 1
    if result == 0:
        if an < bn:
            result = -1
        elif an > bn:
            result = 1
    return i32(result)


@kernel
def equal(a: Strings, b: Strings, out: Vector[u8]) -> None:
    for item in items(a.rows):
        i = item.to(u32)
        out[i] = u8(ordering(a, b, i) == 0)


@kernel
def compare(a: Strings, b: Strings, out: Vector[i32]) -> None:
    for item in items(a.rows):
        i = item.to(u32)
        out[i] = ordering(a, b, i)


@kernel
def hash_strings(s: Strings, out: Vector[u64]) -> None:
    """The XXH64 of each row's bytes with seed zero; a null row has the empty input's hash."""
    for item in items(s.rows):
        i = item.to(u32)
        out[i] = xxh_bytes(s.chars, s.begin(i), s.end(i), u64(0))


@kernel
def parsed_integer(s: Strings, row: u32) -> Iterator[i64]:
    """Yield once on success; unsigned magnitude admits INT64_MIN without signed division or overflow."""
    at = s.begin(row)
    end = s.end(row)
    negative = False
    if at < end and (s.chars[at] == 43 or s.chars[at] == 45):
        negative = s.chars[at] == 45
        at += 1
    good = at < end
    magnitude = u64(0)
    limit = u64(9223372036854775807)
    if negative:
        limit += 1
    while at < end and good:
        byte = u64(s.chars[at])
        if byte < 48 or byte > 57:
            good = False
        else:
            digit = byte - 48
            if magnitude > limit // 10 or (magnitude == limit // 10 and digit > limit % 10):
                good = False
            else:
                magnitude = magnitude * 10 + digit
        at += 1
    if good:
        if negative:
            magnitude = u64(0) - magnitude
        yield i64(magnitude)


@kernel
def is_integer(s: Strings, out: Vector[u8]) -> None:
    for item in items(s.rows):
        i = item.to(u32)
        out[i] = u8(sum(1 for _ in parsed_integer(s, i)))


@kernel
def to_integers(s: Strings, out: Vector[i64]) -> None:
    for item in items(s.rows):
        i = item.to(u32)
        out[i] = 0
        for value in parsed_integer(s, i):
            out[i] = value


@kernel
def final_sigma(s: Strings, row: u32, at: u32, u: Unicode) -> u1:
    """Ignore bit 64 while finding the nearest neighbors; bit 32 means cased and not ignorable."""
    start = s.begin(row)
    end = s.end(row)
    before = False
    after = False
    cursor = at
    done = False
    k = u32(0)
    while cursor > start and not done and k < at - start:
        cursor = s.previous(cursor, start)
        kind = u.character_type(s.codepoint(cursor))
        if (kind & 64) == 0:
            before = (kind & 32) != 0
            done = True
        k += 1
    cursor = at + s.width(at)
    done = False
    k = u32(0)
    while cursor < end and not done and k < end - at:
        kind = u.character_type(s.codepoint(cursor))
        if (kind & 64) == 0:
            after = (kind & 32) != 0
            done = True
        cursor += s.width(cursor)
        k += 1
    return u1(before and not after)


@kernel
def mapped_bytes(s: Strings, row: u32, u: Unicode, index: Vector[u16], pages: Vector[u32], lower: u1) -> Iterator[u8]:
    """Bit 31 marks a full mapping: bits 24..30 hold its length, bits 0..23 its pool offset."""
    for cp, at in s.codepoints(row):
        mapping = pages[(u32(index[cp >> 8]) << 8) | (cp & 255)]
        is_final = False
        if lower and cp == 0x03A3:
            is_final = final_sigma(s, row, at, u)
        if is_final:
            mapping = u32(0x03C2)
        length = u32(1)
        if (mapping & 0x80000000) != 0:
            length = (mapping >> 24) & 127
        for j in range(length):
            replacement = cp
            if (mapping & 0x80000000) != 0:
                replacement = u.case_pool[(mapping & 0xFFFFFF) + j]
            elif mapping != 0:
                replacement = mapping
            for byte in utf8(replacement):
                yield u8(byte)


@kernel
def all_characters_of_type(s: Strings, u: Unicode, types: u32, out: Vector[u8]) -> None:
    for item in items(s.rows):
        i = item.to(u32)
        good = s.begin(i) < s.end(i)
        for cp, _ in s.codepoints(i):
            if (u.character_type(cp) & types) == 0:
                good = False
        out[i] = u8(good)


@struct
class Rewrite(ABC):
    """New rows of text, with what they are made from as fields."""

    @abstractmethod
    def row_count(self) -> u32:
        """How many rows it makes."""

    @abstractmethod
    def row_bytes(self, row: u32) -> Iterator[u8]:
        """The bytes of one new row, none where a string it reads is null."""


@kernel
def count_rewritten(rewrite: Rewrite, rows: u32, lengths: Vector[u32]) -> None:
    for item in items(rows):
        i = item.to(u32)
        lengths[i] = u32(sum(1 for _ in rewrite.row_bytes(i)))


@kernel
def fill_rewritten(rewrite: Rewrite, rows: u32, offsets: Vector[i32], chars: Vector[u8]) -> None:
    for item in items(rows):
        i = item.to(u32)
        at = u32(offsets[i])
        for byte in rewrite.row_bytes(i):
            chars[at] = byte
            at += 1


@struct
class Edit(Rewrite):
    """A rewrite of each row of one column."""

    s: Strings

    def row_count(self) -> u32:
        return self.s.rows


@struct
class SliceCharacters(Edit):
    """The code points from `start` to `stop`, as a Python slice of the row takes them."""

    start: i32
    stop: i32

    def row_bytes(self, row: u32) -> Iterator[u8]:
        if self.s.is_valid(row):
            length = u32(sum(1 for _ in self.s.codepoints(row)))
            first = slice_bound(self.start, length)
            last = slice_bound(self.stop, length)
            if self.stop == 0x7FFFFFFF:
                last = length
            for k, (_, at) in enumerate(self.s.codepoints(row)):
                if k >= i64(first) and k < i64(last):
                    for j in range(self.s.width(at)):
                        yield self.s.chars[at + j]


@struct
class SliceBytes(Edit):
    """The bytes from `start` to `stop`, as a Python slice of the row takes them."""

    start: i32
    stop: i32

    def row_bytes(self, row: u32) -> Iterator[u8]:
        if self.s.is_valid(row):
            base = self.s.begin(row)
            length = self.s.end(row) - base
            last = slice_bound(self.stop, length)
            if self.stop == 0x7FFFFFFF:
                last = length
            for at in range(base + slice_bound(self.start, length), base + last):
                yield self.s.chars[at]


@struct
class Concatenate(Edit):
    """The row, `separator`, then the row of a second column."""

    second: Strings
    separator: Vector[u8]

    def row_bytes(self, row: u32) -> Iterator[u8]:
        if self.s.is_valid(row) and self.second.is_valid(row):
            for at in range(self.s.begin(row), self.s.end(row)):
                yield self.s.chars[at]
            for at in range(self.separator.shape[0]):
                yield self.separator[at]
            for at in range(self.second.begin(row), self.second.end(row)):
                yield self.second.chars[at]


@struct
class Repeat(Edit):
    """The row `times` times."""

    times: u32

    def row_bytes(self, row: u32) -> Iterator[u8]:
        if self.s.is_valid(row):
            for _ in range(self.times):
                for at in range(self.s.begin(row), self.s.end(row)):
                    yield self.s.chars[at]


@struct
class Pad(Edit):
    """The row with `fill` code points before it (`side` 0) or after it (1) up to `width`."""

    width: u32
    fill: u32
    side: u32

    def row_bytes(self, row: u32) -> Iterator[u8]:
        if self.s.is_valid(row):
            length = u32(sum(1 for _ in self.s.codepoints(row)))
            extra = u32(0)
            if self.width > length:
                extra = self.width - length
            if self.side == 0:
                for _ in range(extra):
                    for byte in utf8(self.fill):
                        yield byte
            for at in range(self.s.begin(row), self.s.end(row)):
                yield self.s.chars[at]
            if self.side == 1:
                for _ in range(extra):
                    for byte in utf8(self.fill):
                        yield byte


@struct
class ZeroFill(Edit):
    """The row with zeros after its sign up to `width`."""

    width: u32

    def row_bytes(self, row: u32) -> Iterator[u8]:
        if self.s.is_valid(row):
            length = u32(sum(1 for _ in self.s.codepoints(row)))
            first = self.s.begin(row)
            end = self.s.end(row)
            if first < end and (self.s.chars[first] == 43 or self.s.chars[first] == 45):
                yield self.s.chars[first]
                first += 1
            if self.width > length:
                for _ in range(self.width - length):
                    yield u8(48)
            for at in range(first, end):
                yield self.s.chars[at]


@struct
class Replace(Edit):
    """The row with `replacement` in place of the first `maxrepl` matches of `target`."""

    target: Vector[u8]
    replacement: Vector[u8]
    maxrepl: u32

    def __post_init__(self) -> None:
        _require_literal(self.target)

    def row_bytes(self, row: u32) -> Iterator[u8]:
        if self.s.is_valid(row):
            at = self.s.begin(row)
            end = self.s.end(row)
            resume = at
            replaced = u32(0)
            while at < end:
                if at >= resume and replaced < self.maxrepl and matches(self.s, at, end, self.target):
                    for j in range(self.replacement.shape[0]):
                        yield self.replacement[j]
                    resume = at + u32(self.target.shape[0])
                    replaced += 1
                elif at >= resume:
                    yield self.s.chars[at]
                at += 1


@struct
class Strip(Edit):
    """The row without the white space at its `side`, which has bit 16 in Python's character classes."""

    u: Unicode
    side: u32

    def row_bytes(self, row: u32) -> Iterator[u8]:
        if self.s.is_valid(row):
            first = self.s.begin(row)
            last = self.s.end(row)
            size = last - first
            done = self.side == 1
            k = u32(0)
            while first < last and not done and k < size:
                if (self.u.character_type(self.s.codepoint(first)) & 16) != 0:
                    first += self.s.width(first)
                else:
                    done = True
                k += 1
            done = self.side == 0
            k = u32(0)
            while last > first and not done and k < size:
                previous = self.s.previous(last, first)
                if (self.u.character_type(self.s.codepoint(previous)) & 16) != 0:
                    last = previous
                else:
                    done = True
                k += 1
            for at in range(first, last):
                yield self.s.chars[at]


@struct
class Upper(Edit):
    """The row in upper case, by Python's full mapping."""

    u: Unicode

    def row_bytes(self, row: u32) -> Iterator[u8]:
        if self.s.is_valid(row):
            for byte in mapped_bytes(self.s, row, self.u, self.u.upper_index, self.u.upper_pages, u1(False)):
                yield u8(byte)


@struct
class Lower(Edit):
    """The row in lower case, by Python's full mapping."""

    u: Unicode

    def row_bytes(self, row: u32) -> Iterator[u8]:
        if self.s.is_valid(row):
            for byte in mapped_bytes(self.s, row, self.u, self.u.lower_index, self.u.lower_pages, u1(True)):
                yield u8(byte)


@struct
class CaseFold(Edit):
    """The row folded for a comparison without case."""

    u: Unicode

    def row_bytes(self, row: u32) -> Iterator[u8]:
        if self.s.is_valid(row):
            for byte in mapped_bytes(self.s, row, self.u, self.u.fold_index, self.u.fold_pages, u1(False)):
                yield u8(byte)


@struct
class Join(Rewrite):
    """The strings of a document that are not null, with `separator` between them."""

    documents: Documents
    separator: Vector[u8]

    def row_count(self) -> u32:
        return self.documents.count

    def row_bytes(self, row: u32) -> Iterator[u8]:
        seen = False
        for i in range(u32(self.documents.documents[row]), u32(self.documents.documents[row + 1])):
            piece = u32(i)
            if self.documents.is_valid(piece):
                if seen:
                    for at in range(self.separator.shape[0]):
                        yield self.separator[at]
                for at in range(self.documents.begin(piece), self.documents.end(piece)):
                    yield self.documents.chars[at]
                seen = True


@struct
class Decimal(Rewrite):
    """Each integer in decimal, with its sign where it is negative."""

    values: Vector[i64]

    def row_count(self) -> u32:
        return u32(self.values.shape[0])

    def row_bytes(self, row: u32) -> Iterator[u8]:
        value = self.values[row]
        if value < 0:
            yield u8(45)
            magnitude = u64(0) - u64(value)
        else:
            magnitude = u64(value)
        power = u64(1)
        for _ in range(19):
            if magnitude // power >= 10:
                power *= 10
        while power > 0:
            yield u8(48 + magnitude // power % 10)
            power //= 10


class Side(IntEnum):
    LEFT = 0
    RIGHT = auto()
    BOTH = auto()


NOT_FOUND = 0xFFFFFFFF


def strings_arrays(values: Sequence[str | bytes | None]) -> Strings:
    encoded = [value.encode("utf-8") if isinstance(value, str) else value or b"" for value in values]
    offsets = offsets_array(np.asarray([len(value) for value in encoded], np.uint64))
    return Strings(
        tensor(padded(np.frombuffer(b"".join(encoded), np.uint8))),
        tensor(offsets),
        tensor(validity_words(np.array([v is not None for v in values], bool))),
        u32(len(values)),
    )


def strings_values(arrays: Strings) -> list[bytes | None]:
    rows = int(arrays.rows)
    valid = validity_bits(arrays.valid.numpy(), rows)
    chars, offsets = arrays.chars.numpy(), arrays.offsets.numpy()
    return [bytes(chars[offsets[i] : offsets[i + 1]]) if valid[i] else None for i in range(rows)]


def _require_literal(pattern: Vector) -> None:
    if not pattern.shape[0]:
        raise ValueError("the literal target or delimiter must not be empty")


def rewritten(rewrite: Rewrite) -> Strings:
    """The rows `rewrite` makes: count, exclusive scan, allocate, fill. A row is null where a row it reads is."""
    rows = int(rewrite.row_count())
    lengths = empty(rows, np.uint32)
    count_rewritten(rewrite, u32(rows), lengths)
    offsets = offsets_array(lengths[:rows])
    chars = empty(int(offsets[rows]), np.uint8)
    fill_rewritten(rewrite, u32(rows), offsets, chars)
    valid = np.ones(rows, bool)
    for source in (getattr(rewrite, field.name) for field in fields(rewrite)):
        if isinstance(source, Strings) and not isinstance(source, Documents):
            valid &= validity_bits(source.valid.numpy(), rows)
    return Strings(tensor(chars), tensor(offsets), tensor(validity_words(valid)), u32(rows))


def column(launched: Kernel, rows: u32 | int, dtype: np.typing.DTypeLike, *arguments: Strings | Vector) -> np.ndarray:
    """What `launched` writes for each row of `arguments`, on the host."""
    out = empty(int(rows), dtype)
    launched(*arguments, out)
    return out[: int(rows)]


def head(s: Strings, count: int) -> Strings:
    return rewritten(SliceCharacters(s, i32(0), i32(count)))


def tail(s: Strings, count: int) -> Strings:
    return rewritten(SliceCharacters(s, i32(-count), i32(0 if count == 0 else 0x7FFFFFFF)))
