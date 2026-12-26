"""Compiler choices shared by live and offline inspection."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..errors import Span

if TYPE_CHECKING:
    from ..debug import Json


@dataclass(frozen=True, slots=True)
class CompilerChoice:
    """One decision in the IL plan used for a build."""

    pass_name: str
    what: str
    why: str
    value: str
    span: Span | None

    def to_json(self) -> dict[str, Json]:
        return {
            "pass_name": self.pass_name,
            "what": self.what,
            "why": self.why,
            "value": self.value,
            "span": {"file": self.span.file, "line": self.span.line, "col": self.span.col} if self.span else None,
        }
