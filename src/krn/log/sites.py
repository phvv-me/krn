"""Log sites: one per log call in a kernel, interned on every field and numbered in a table a cached program reloads."""

from typing import Self

from krn._internals.dataclass import value

from .._internals.records import JSON, Message, Site
from .._internals.records import SiteTable as RecordSiteTable
from .._internals.records.jsonio import json_int, json_list, json_object, json_text


def _index(value: JSON) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"a contents index must be an integer, not {value!r}")
    return value


@value
class LogSite(Site):
    """A log call: the logger it names, the level it logs at, its message, and the scalar indexes of its input contents.

    contents: the indexes of the message's scalars that hold input tensor contents or tokens; a record hides them unless
    its drain runs in the debug context.
    """

    logger: str
    level: int
    message: Message
    contents: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if any(not 0 <= index < len(self.message.scalars) for index in self.contents):
            raise ValueError(f"contents {self.contents} name no scalar of the message at {self.file}:{self.line}")

    def to_dict(self) -> dict[str, JSON]:
        return {
            **super().to_dict(),
            "logger": self.logger,
            "level": self.level,
            "message": self.message.to_dict(),
            "contents": list(self.contents),
        }

    @classmethod
    def from_dict(cls, item: dict[str, JSON]) -> Self:
        return cls(
            kernel=json_text(item, "kernel"),
            file=json_text(item, "file"),
            line=json_int(item, "line"),
            column=json_int(item, "column"),
            logger=json_text(item, "logger"),
            level=json_int(item, "level"),
            message=Message.from_dict(json_object(item["message"])),
            contents=tuple(_index(value) for value in json_list(item, "contents")),
        )


class SiteTable(RecordSiteTable[LogSite]):
    """The log sites of a program: a call with the same logger, level, kernel, position and message keeps its id."""

    def add(
        self,
        *,
        logger: str,
        level: int,
        file: str,
        line: int,
        kernel: str,
        message: Message,
        column: int = 0,
        contents: tuple[int, ...] = (),
    ) -> LogSite:
        return self.intern(
            LogSite(
                kernel=kernel,
                file=file,
                line=line,
                column=column,
                logger=logger,
                level=level,
                message=message,
                contents=contents,
            )
        )
