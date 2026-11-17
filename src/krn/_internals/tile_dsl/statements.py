"""The statement printer's shared skeleton: a block prints its statements one indented line each, an empty block prints
`pass`, and a statement no translator admits is refused by name, as a thread-level one or an open one.

A translator subclasses `Statements`, names its refusal class and its thread-level statement types, and implements
`_statement` for the statements it prints."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import ClassVar

from krn.compiler.ir import Stmt
from krn.errors import TargetError

from .refusal import TileRefusal

INDENT = "    "


class Statements(ABC):
    """Prints statements at a depth. A subclass keeps the state its statements read, such as the loops in scope."""

    refusal: ClassVar[type[TileRefusal]]
    thread_level_statements: ClassVar[tuple[type[Stmt], ...]]

    def block(self, body: Sequence[Stmt], depth: int) -> list[str]:
        """The lines of `body` at `depth`; an empty body prints `pass`, which Python needs."""
        lines = [line for stmt in body for line in self._statement(stmt, depth)]
        return lines or [INDENT * depth + "pass"]

    @abstractmethod
    def _statement(self, stmt: Stmt, depth: int) -> list[str]: ...

    def refuse(self, stmt: Stmt) -> TargetError:
        """The refusal of a statement that no case of `_statement` prints."""
        if isinstance(stmt, self.thread_level_statements):
            return self.refusal.thread_level(stmt)
        return self.refusal.open(stmt)
