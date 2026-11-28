import re
from abc import ABC, abstractmethod
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar

from ._internals.dataclass import Record

type Join[V] = Callable[[V, V], V]
type Pins = tuple[tuple[str, str, Tree], ...]
TOKEN = re.compile(r"\s*([a-z]+|\d+|[(),])")


class Tree(Record, ABC):
    """The order a reduction combines its leaves in, in closed form. A leaf a tree has no value for is the operation's
    identity, which changes no bit of what it is combined with."""

    @property
    @abstractmethod
    def leaves(self) -> int:
        """How many leaves the tree combines."""

    @abstractmethod
    def fold[V](self, values: Sequence[V], join: Join[V], identity: V) -> V:
        """`values` combined in this order by `join`."""

    @staticmethod
    def parse(text: str) -> Tree:
        """The tree that `str(tree)` wrote."""
        tokens = TOKEN.findall(text)
        tree, rest = _parsed(tokens)
        if rest or "".join(tokens) != "".join(text.split()):
            raise ValueError(f"`{text}` is not a reduction tree")
        return tree


class Chain(Tree):
    """Leaf 0 combined with leaf 1, the result with leaf 2, and so on in index order."""

    count: int

    @property
    def leaves(self) -> int:
        return self.count

    def fold[V](self, values: Sequence[V], join: Join[V], identity: V) -> V:
        total = identity
        for held in values:
            total = join(total, held)
        return total

    def __str__(self) -> str:
        return f"chain({self.count})"


class Halving(Tree):
    """A balanced tree that combines leaf i with leaf i + n/2 first, n the leaves rounded up to a power of two: the
    lane tree of a group of threads."""

    count: int

    @property
    def leaves(self) -> int:
        return self.count

    def fold[V](self, values: Sequence[V], join: Join[V], identity: V) -> V:
        held = [*values, *[identity] * (self.count - len(values))]
        size = 1 << max(self.count - 1, 0).bit_length()
        while size > 1:
            size //= 2
            held = [join(held[i], held[i + size]) if i + size < len(held) else held[i] for i in range(size)]
        return held[0] if held else identity

    def __str__(self) -> str:
        return f"halving({self.count})"


class Blocks(Tree):
    """Consecutive blocks of `size` leaves, each combined by `inner`, and the blocks' totals by `outer`."""

    size: int
    inner: Tree
    outer: Tree

    @property
    def leaves(self) -> int:
        return self.size * self.outer.leaves

    def fold[V](self, values: Sequence[V], join: Join[V], identity: V) -> V:
        totals = [
            self.inner.fold(values[start : start + self.size], join, identity)
            for start in range(0, self.leaves, self.size)
        ]
        return self.outer.fold(totals, join, identity)

    def __str__(self) -> str:
        return f"blocks({self.size}, {self.inner}, {self.outer})"


class Strides(Tree):
    """Leaf i goes to lane i % `lanes`: each lane's leaves are combined by `inner`, and the lanes' totals by `outer`."""

    lanes: int
    inner: Tree
    outer: Tree

    @property
    def leaves(self) -> int:
        return self.lanes * self.inner.leaves

    def fold[V](self, values: Sequence[V], join: Join[V], identity: V) -> V:
        totals = [self.inner.fold(values[lane :: self.lanes], join, identity) for lane in range(self.lanes)]
        return self.outer.fold(totals, join, identity)

    def __str__(self) -> str:
        return f"strides({self.lanes}, {self.inner}, {self.outer})"


_pinned: ContextVar[Pins] = ContextVar("krn_pinned_trees", default=())


def pinned() -> Pins:
    """The trees the launches of this context fold their reductions in, each as (the reduction, where it is written,
    its tree): what a replay on another device sets, and nothing outside one."""
    return _pinned.get()


@contextmanager
def pinning(trees: Pins) -> Generator[None]:
    """While the block runs, a kernel is built to fold each reduction `trees` names in its tree, on one thread."""
    token = _pinned.set(trees)
    try:
        yield
    finally:
        _pinned.reset(token)


def _parsed(tokens: list[str]) -> tuple[Tree, list[str]]:
    """The tree the tokens open with, and the tokens after it."""
    match tokens:
        case ["chain" | "halving" as name, "(", count, ")", *rest] if count.isdigit():
            return (Chain if name == "chain" else Halving)(count=int(count)), rest
        case ["blocks" | "strides" as name, "(", size, ",", *rest] if size.isdigit():
            inner, rest = _parsed(rest)
            if rest[:1] == [","]:
                outer, rest = _parsed(rest[1:])
                if rest[:1] == [")"]:
                    made = (
                        Blocks(size=int(size), inner=inner, outer=outer)
                        if name == "blocks"
                        else Strides(lanes=int(size), inner=inner, outer=outer)
                    )
                    return made, rest[1:]
    raise ValueError(f"`{' '.join(tokens)}` is not a reduction tree")
