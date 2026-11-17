"""The record a kernel writes for each log call or raised error: a versioned header, then 64-bit slots.

The header is little-endian and naturally aligned: `version`, `kind`, `flags`, then `class` at byte 4, `site`,
`cause_class`, `cause_site`, `seq`, `block`, `thread` and `item`, then `slots` words. `item` is a signed 64-bit logical
index of an error record, -1 when it has none; a log record leaves it zero and reads back no item. The flags byte holds
HAS_CLASS, HAS_CAUSE and the chain bits.
A cause's words follow its exception's. A record of another version or kind is refused rather than read.
"""

from enum import IntEnum, auto
from functools import cache
from typing import Self

import numpy as np

from krn._internals.dataclass import value

VERSION = 2
HAS_CLASS = 1
HAS_CAUSE = 2
EXPLICIT_CAUSE = 4  # `raise ... from cause`
SUPPRESS_CONTEXT = 8  # `raise ... from None`
CAUSE_TRUNCATED = 16  # the cause had a cause of its own, which the record does not hold
CHAIN_FLAGS = EXPLICIT_CAUSE | SUPPRESS_CONTEXT | CAUSE_TRUNCATED
_NO_ITEM = -1


class RecordKind(IntEnum):
    """Which call wrote a record: a log call, or a raise."""

    LOG = auto()
    ERROR = auto()


class RecordFormatError(ValueError):
    """The bytes are not a record this krn reads: another version, an unknown kind, or the wrong kind for the reader."""


@cache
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
    """One record's header fields and the slot words it holds: the exception's words, then its cause's.

    flags holds the chain bits only; HAS_CLASS and HAS_CAUSE follow from class_id and cause_class. Slots after `words`
    are zero.
    """

    kind: RecordKind
    site: int
    class_id: int | None = None
    flags: int = 0
    cause_class: int | None = None
    cause_site: int = 0
    seq: int = 0
    block: int = 0
    thread: int = 0
    item: int | None = None
    words: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.flags & ~CHAIN_FLAGS:
            raise ValueError(f"record flags {self.flags:#x} hold a bit outside the chain flags {CHAIN_FLAGS:#x}")

    def to_row(self, slots: int) -> np.ndarray:
        """A one-record array of the record, with `slots` argument words; more words than slots are refused."""
        if len(self.words) > slots:
            raise ValueError(f"{len(self.words)} argument words do not fit a record with {slots} slots")
        row = np.zeros(1, dtype=envelope_dtype(slots))
        row["version"] = VERSION
        row["kind"] = self.kind
        row["flags"] = (
            self.flags | (0 if self.class_id is None else HAS_CLASS) | (0 if self.cause_class is None else HAS_CAUSE)
        )
        row["class"] = 0 if self.class_id is None else self.class_id
        row["site"] = self.site
        row["cause_class"] = 0 if self.cause_class is None else self.cause_class
        row["cause_site"] = self.cause_site
        row["seq"] = self.seq
        row["block"] = self.block
        row["thread"] = self.thread
        if self.kind is RecordKind.LOG and self.item is not None:
            raise ValueError("a log record has no item: its item word stays zero")
        if self.kind is RecordKind.ERROR:
            row["item"] = _NO_ITEM if self.item is None else self.item
        row["args"][0, : len(self.words)] = self.words
        return row

    @classmethod
    def from_row(cls, row: np.void) -> Self:
        """The header and words of one record; another version or an unknown kind is refused."""
        version = int(row["version"])
        if version != VERSION:
            raise RecordFormatError(
                f"record version {version} is not version {VERSION}, the only version this krn reads; "
                "the record was written by another krn"
            )
        try:
            kind = RecordKind(int(row["kind"]))
        except ValueError as error:
            raise RecordFormatError(f"record kind {int(row['kind'])} is neither a log nor an error record") from error
        flags = int(row["flags"])
        item = int(row["item"])
        return cls(
            kind=kind,
            site=int(row["site"]),
            class_id=int(row["class"]) if flags & HAS_CLASS else None,
            flags=flags & CHAIN_FLAGS,
            cause_class=int(row["cause_class"]) if flags & HAS_CAUSE else None,
            cause_site=int(row["cause_site"]),
            seq=int(row["seq"]),
            block=int(row["block"]),
            thread=int(row["thread"]),
            item=None if kind is RecordKind.LOG or item == _NO_ITEM else item,
            words=tuple(int(word) for word in row["args"]),
        )
