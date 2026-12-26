from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import cached_property

from .._internals.dataclass import value
from .._internals.records import Message, Scalar, Site, SiteTable, Tag

type ArgTag = Tag | Message


@value
class RaiseSite(Site):
    """One `raise` in a kernel: its class id and its constructor arguments, one tag per argument, in order."""

    class_id: int
    arg_tags: tuple[ArgTag, ...]

    @cached_property
    def kinds(self) -> tuple[Tag, ...]:
        """The scalar tags, in order: the ones the record stores, one slot each."""
        return tuple(tag for argument in self.arg_tags for tag in _scalars(argument))

    def arguments(self, values: Sequence[Scalar]) -> tuple[Scalar | str, ...]:
        """The constructor arguments: runtime values in place, and each message rendered from its scalars."""
        runtime = iter(values)
        return tuple(_argument(argument, runtime) for argument in self.arg_tags)


@dataclass(eq=True, init=False, repr=False)
class ErrorSiteTable(SiteTable[RaiseSite]):
    """The raise sites of a program: a raise with the same kernel, position, class and arguments keeps its id.
    Equality compares the sites in id order, under the same ids."""

    _sites: list[RaiseSite]

    def __hash__(self) -> int:
        """Hashed by its sites: an interned site changes the value, so hash a table once its kernel is captured."""
        return hash(tuple(self._sites))

    def add(
        self,
        *,
        kernel: str,
        file: str,
        line: int,
        class_id: int,
        arg_tags: tuple[ArgTag, ...],
        column: int = 0,
    ) -> RaiseSite:
        return self.intern(
            RaiseSite(kernel=kernel, file=file, line=line, column=column, class_id=class_id, arg_tags=arg_tags)
        )


def _scalars(argument: ArgTag) -> tuple[Tag, ...]:
    return (argument,) if isinstance(argument, Tag) else argument.kinds


def _argument(argument: ArgTag, runtime: Iterator[Scalar]) -> Scalar | str:
    if isinstance(argument, Tag):
        return next(runtime)
    return argument.render([next(runtime) for _ in argument.kinds])
