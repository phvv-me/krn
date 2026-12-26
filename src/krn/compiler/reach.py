from collections.abc import Collection, Iterator, Sequence
from dataclasses import replace

import numpy as np

from .._internals.dataclass import value
from .flow import Access
from .ir import SliceExpr, Store

ROWS, SPREAD, WINDOW = 20_000, -7_046_029_254_386_353_131, 32

type Conflict = tuple[int, int, str]
type Numbers = tuple[np.ndarray, bool]
type Places = Sequence[Numbers | None]


@value
class Rows:
    """The rows of a trial, each a pass of the loop over items or a part of one.

    may: whether the tests around may hold in each row.
    passes: the pass that each row is of.
    sure: whether the tests hold in the trial."""

    may: np.ndarray
    passes: np.ndarray
    sure: np.ndarray

    @classmethod
    def of(cls, passes: int) -> Rows:
        """One row for each of so many passes."""
        holds = np.ones(passes, bool)
        return cls(may=holds, passes=np.arange(passes), sure=holds)

    def filled(self, found: np.ndarray) -> np.ndarray:
        """`found`, one number for all rows or one for each, in the shape of the rows and its own dtype."""
        return np.broadcast_to(found, self.passes.shape)

    def taken(self, take: np.ndarray) -> Rows:
        """The rows that `take` numbers, in its order and shape."""
        return Rows(may=self.may[take], passes=self.passes[take], sure=self.sure[take])

    def where(self, test: Numbers, *, holds: bool) -> Rows:
        """These rows with one more test around them, which is to hold or to fail."""
        found = test[0].astype(bool) == holds
        return Rows(may=self.may & found if test[1] else self.may, passes=self.passes, sure=self.sure & found)


@value
class Reach:
    """The elements of a tensor that one access takes in a trial, a row for each time that it runs.

    axes: the place along each axis and whether it is the real one, None where the access takes the whole axis.
    held: the numbers that a store writes.
    how: a read, a store, or the operation of an update.
    owner: the store that changes its element by one term, where this access reads the element for it."""

    axes: Places
    held: np.ndarray
    how: str
    node: Access
    owner: Store | None = None
    rows: Rows

    def element(self, row: int) -> str:
        """The element that the access takes in `row`, as a program names it."""
        axes = [":" if at is None else str(at[0][row]) if at[1] else "?" for at in self.axes]
        return f"{'.'.join(self.node.tensor.path)}[{', '.join(axes)}]"

    def meets(self, other: Reach) -> Conflict | None:
        """Two passes that may take one element, one by this access and one by `other`, and the element."""
        if (found := clash(self.axes, self.rows, other.axes, other.rows)) is None:
            return None
        return int(self.rows.passes[found[0]]), int(other.rows.passes[found[1]]), other.element(found[1])


def clash(ones: Places, rows: Rows, others: Places, those: Rows) -> tuple[int, int] | None:
    """A row of one access and one of another in which two passes may take one element, if there are."""
    axes = [(one[0], two[0]) for one, two in zip(ones, others, strict=True) if one and two and one[1] and two[1]]
    mine, theirs = np.flatnonzero(rows.may), np.flatnonzero(those.may)
    if not mine.size:
        return None
    spots, sought = _spots([one for one, _ in axes], mine), _spots([two for _, two in axes], theirs)
    order = np.lexsort((rows.passes[mine], spots))
    first, last = (np.searchsorted(spots[order], sought, side) for side in ("left", "right"))
    ends = mine[order][np.stack([np.minimum(first, mine.size - 1), last - 1])]
    differs = (last > first) & (rows.passes[ends] != those.passes[theirs])
    here = next(iter(np.flatnonzero(differs.any(0))), None)
    return None if here is None else (int(ends[int(differs[1, here]), here]), int(theirs[here]))


def gathered(reached: Collection[Reach]) -> Iterator[Reach]:
    """The rows of each access that ran several times as those of one."""
    kept: dict[int, list[Reach]] = {}
    for each in reached:
        kept.setdefault(id(each.node), []).append(each)
    return map(_stacked, kept.values())


def laned(slices: Sequence[SliceExpr], starts: Sequence[Numbers]) -> tuple[np.ndarray, Places]:
    """The row that each lane of a tile is in, and its place along each axis, None along a long one."""
    take = np.arange(starts[0][0].size)
    axes: list[Numbers | None] = []
    for each, (start, known) in zip(slices, starts, strict=True):
        if not each.squeeze and (each.inside or each.extent > WINDOW):
            axes.append(None)
            continue
        lanes, step = repeated(np.full(take.size, 1 if each.squeeze else each.extent))
        take, axes = take[lanes], [at and (at[0][lanes], at[1]) for at in axes]
        axes.append((start[take] + step, known))
    return take, axes


def overwritten(stores: Sequence[Reach]) -> Conflict | None:
    """Two passes that surely store other numbers into one element, and the element."""
    every = _stacked(stores)
    axes = [at[0] for at in every.axes if at is not None]
    rows = np.flatnonzero(every.rows.sure)
    rows = rows[np.lexsort((every.rows.passes[rows], _spots(axes, rows)))]
    writes = np.stack([_spots(axes, rows), every.rows.passes[rows]])
    is_last = np.append((writes[:, 1:] != writes[:, :-1]).any(0), True)[: rows.size]
    rows, spots, passes, held = rows[is_last], *writes[:, is_last], every.held[rows[is_last]]
    here = next(iter(np.flatnonzero((spots[1:] == spots[:-1]) & (held[1:] != held[:-1]))), None)
    if here is None:
        return None
    ends = np.cumsum([each.rows.passes.size for each in stores])
    which = int(np.searchsorted(ends, rows[here], "right"))
    return int(passes[here]), int(passes[here + 1]), stores[which].element(rows[here] - ends[which])


def ends(trips: np.ndarray, salt: int) -> tuple[np.ndarray, np.ndarray]:
    """The first or the last repeat of each row that `trips` gives any, as `repeated` does.

    Each `salt` picks others."""
    take = np.flatnonzero(trips)
    return take, np.random.default_rng(salt).integers(2, size=take.size) * (trips[take] - 1)


def repeated(trips: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Repeat each row as `trips` says: the row that each new one comes from, and which repeat it is.

    Where that is too many rows, only the first and the last repeats are there."""
    limit = max(4, ROWS // max(1, trips.size))
    kept = np.minimum(trips, limit)
    take = np.repeat(np.arange(trips.size), kept)
    step = np.arange(take.size) - np.repeat(np.cumsum(kept) - kept, kept)
    return take, np.where((trips[take] > limit) & (step >= limit // 2), trips[take] - limit + step, step)


def _spots(axes: Sequence[np.ndarray], rows: np.ndarray) -> np.ndarray:
    """One number for the place along `axes` in each of `rows`."""
    found = np.zeros(rows.size, np.int64)
    for axis in axes:
        found = found * SPREAD + axis[rows]
    return found


def _stacked(turns: Sequence[Reach]) -> Reach:
    """One access whose rows are those of all `turns` in order, an axis whole where it is in one of them."""
    axes: list[Numbers | None] = []
    for places in zip(*(each.axes for each in turns), strict=True):
        found = [at for at in places if at is not None]
        is_whole = len(found) < len(places)
        axes.append(None if is_whole else (np.concatenate([at[0] for at in found]), all(at[1] for at in found)))
    rows = Rows(
        may=np.concatenate([each.rows.may for each in turns]),
        passes=np.concatenate([each.rows.passes for each in turns]),
        sure=np.concatenate([each.rows.sure for each in turns]),
    )
    return replace(turns[0], axes=axes, held=np.concatenate([each.held for each in turns]), rows=rows)
