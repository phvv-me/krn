"""What a device writes when a kernel raises: a record of one fixed layout, the kind of each value in it, and on the
host the sites and the messages the record names."""

import ast
import struct
from collections.abc import Sequence
from dataclasses import replace
from enum import IntEnum, StrEnum, auto
from functools import lru_cache
from typing import Self

import numpy as np

from ..constants import SPECIALIZATIONS
from .dataclass import value

VERSION = 2
HAS_CLASS = 1
SUPPRESS_CONTEXT = 8
UNASSIGNED = -1
MAX_SITE_ID = 0xFFFF
NO_ITEM = -1

type Scalar = int | float | bool


class RecordKind(IntEnum):
    """Which call wrote a record."""

    LOG = auto()
    ERROR = auto()


class RecordFormatError(ValueError):
    """The bytes are not a record this krn reads."""


@lru_cache(maxsize=SPECIALIZATIONS)
def envelope_dtype(slots: int) -> np.dtype:
    """The aligned layout of one record with `slots` 64-bit argument words."""
    return np.dtype(
        [
            ("version", "u1"),
            ("kind", "u1"),
            ("flags", "u1"),
            ("class", "<u2"),
            ("site", "<u2"),
            ("cause_class", "<u2"),
            ("cause_site", "<u2"),
            ("seq", "<u4"),
            ("block", "<u4"),
            ("thread", "<u4"),
            ("item", "<i8"),
            ("args", "<u8", (slots,)),
        ],
        align=True,
    )


def envelope_size(slots: int) -> int:
    """The bytes of every record with this many slots, whatever it holds."""
    return envelope_dtype(slots).itemsize


@value
class Envelope:
    """What one record says: the site that raised, the coordinates of the lane, and the words of its values."""

    site: int
    block: int
    thread: int
    item: int | None
    words: tuple[int, ...]

    @classmethod
    def from_row(cls, row: np.void) -> Self:
        if (version := int(row["version"])) != VERSION:
            raise RecordFormatError(f"record version {version} is not {VERSION}: another krn wrote the record")
        item = int(row["item"])
        return cls(
            site=int(row["site"]),
            block=int(row["block"]),
            thread=int(row["thread"]),
            item=None if item == NO_ITEM else item,
            words=tuple(map(int, row["args"])),
        )


class Tag(StrEnum):
    """What the 64-bit slot of a record holds, as `struct` packs it."""

    INT = auto()
    UINT = auto()
    FLOAT32 = auto()
    FLOAT64 = auto()
    BOOL = auto()


_PACKED = {Tag.INT: "<q", Tag.UINT: "<Q", Tag.FLOAT32: "<f4x", Tag.FLOAT64: "<d", Tag.BOOL: "<?7x"}


def slot_value(tag: Tag, word: int) -> Scalar:
    """The value a slot's word holds as `tag`."""
    return struct.unpack(_PACKED[tag], word.to_bytes(8, "little"))[0]


class MessageFormatError(Exception):
    """An f-string of a `raise` that no value of its type can fill."""


@value
class Message:
    """The text of an error a kernel raises: `format` as `str.format` reads it, with one hole for each of `kinds`."""

    format: str
    kinds: tuple[Tag, ...] = ()

    @classmethod
    def of(cls, source: ast.JoinedStr | str, kinds: Sequence[Tag]) -> Self:
        """The message of an f-string, or of a text with `{}` holes, over scalars of `kinds` in order."""
        text = source if isinstance(source, str) else "".join(map(_format_text, source.values))
        message = cls(format=text, kinds=tuple(kinds))
        try:
            message.render([slot_value(kind, 0) for kind in kinds])
        except ValueError as error:
            raise MessageFormatError(str(error)) from error
        return message

    @classmethod
    def constant(cls, text: str) -> Self:
        """A message that is only `text`, whatever braces it holds."""
        return cls(format=_escaped(text))

    def render(self, values: Sequence[Scalar]) -> str:
        return self.format.format(*values)


def _format_text(part: ast.expr) -> str:
    """One part of an f-string as `str.format` spells it: a text with its braces doubled, or a hole."""
    if not isinstance(part, ast.FormattedValue):
        return _escaped(str(ast.literal_eval(part)))
    conversion = "" if part.conversion < 0 else f"!{chr(part.conversion)}"
    pieces = part.format_spec.values if isinstance(part.format_spec, ast.JoinedStr) else []
    if any(isinstance(piece, ast.FormattedValue) for piece in pieces):
        raise MessageFormatError("a format spec cannot hold another value: write its width or precision as a number")
    spec = "".join(str(ast.literal_eval(piece)) for piece in pieces)
    return f"{{{conversion}{':' if spec else ''}{spec}}}"


def _escaped(text: str) -> str:
    return text.replace("{", "{{").replace("}", "}}")


@value
class Site:
    """Where a raise is: its kernel, file, line and column (0 when unknown), and its id once interned."""

    id: int = UNASSIGNED
    kernel: str
    file: str
    line: int
    column: int = 0


class SiteTable[S: Site]:
    """The sites of a program, numbered 0, 1, 2 in the order they were interned."""

    def __init__(self) -> None:
        self._sites: list[S] = []
        self._ids: dict[S, int] = {}

    def __getitem__(self, identifier: int) -> S:
        return self._sites[identifier]

    def __len__(self) -> int:
        return len(self._sites)

    def intern(self, site: S) -> S:
        """The stored site equal to `site` in every field but the id, stored under the next id when it is new."""
        key = replace(site, id=UNASSIGNED)
        if (identifier := self._ids.get(key)) is None:
            identifier = len(self._sites)
            if identifier > MAX_SITE_ID:
                raise OverflowError(f"a kernel raises at more than {MAX_SITE_ID + 1} sites: split the kernel")
            self._sites.append(replace(key, id=identifier))
            self._ids[key] = identifier
        return self._sites[identifier]

    def dumps(self) -> str:
        """The sites as text in id order, for a digest that names the table."""
        return repr(self._sites)
