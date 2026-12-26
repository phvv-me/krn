"""Whether the passes of a loop over items stand in each other's way, found by trying them at small lengths."""

from collections import defaultdict
from collections.abc import Collection, Iterator, Mapping, Sequence
from itertools import combinations_with_replacement, product

import numpy as np

from ..errors import CaptureError, Span
from .exceptions import NeedsConstant
from .flow import READ, STORE, Access, ItemLoop, accessed, flows, rewritten, written
from .ir import Atomic, Expr, Space, Stmt, Store, TileLoad, TileStore, While
from .reach import Conflict, Reach, overwritten
from .trial import Trial, marked, trials
from .updates import alike, bare, changed, joined
from .validity import children, walk

CHANGED = "which they change in two ways", "give each change a loop of its own"
LOW = 0, -1
STORED = (
    "where each stores another value",
    "store into another element in each pass, or fold with `+=`, `max` or `min`",
)
TAKEN = (
    "which one changes and the other reads",
    "read what the loop does not change, or change it in a loop of its own",
)


def settled(body: tuple[Stmt, ...], loops: Mapping[Expr, ItemLoop], updates: Collection[Span]) -> tuple[Stmt, ...]:
    """`body` with each update that several passes may make at once as one step of the device.

    The passes run in any order, so a loop is refused where the order would show: where a pass reads an element that
    another changes, where two store other numbers into one, or change one in two ways. Where it shows only once an
    argument is 0 or below, the kernel is captured again for the number that the launch gives.

    updates: where the kernel updates an element with an operator. The order of `atomic.add` is its author's."""
    whiles = {each.items: each for each in walk(body) if isinstance(each, While) and each.items is not None}
    met = [index for index, loop in whiles.items() if index in loops and not _is_apart(loop, loops[index])]
    if not met:
        return body
    hands, marks = flows(body), marked(given for statement in walk(body) for given in children(statement))

    def run(turned: Mapping[str, int]) -> Trial:
        trial = Trial(loops, marks, turned, flows=hands)
        trial.run(body)
        return trial

    known = [*trials(run)]
    names = [name for name, is_length in known[0].symbols.items() if not is_length]
    runs = [(trial, "") for trial in known] + [(run({name: at}), name) for name in names for at in LOW]
    tried = [(trial, index, name) for trial, name in runs for index in met if index in trial.reached]
    shared = {store for trial, index, _ in tried for store in _shared(trial.reached[index])}
    for trial, index, name in tried:
        kept = [each for each in trial.reached[index] if each.owner not in shared]
        kept = [each for each in kept if not isinstance(each.node, Atomic) or each.node.span in updates]
        if (found := next(_conflicts(kept, shared, is_first=not trial.turned), None)) is not None:
            refusal = _refusal(trial.places[index], *found)
            raise NeedsConstant(refusal, (name,)) if name else refusal
    return rewritten(body, lambda each: (joined(each),) if isinstance(each, Store) and each in shared else None)


def _conflicts(
    reached: Sequence[Reach], shared: Collection[Store], *, is_first: bool
) -> Iterator[tuple[Access, Conflict, tuple[str, str]]]:
    """The accesses that are in the way of another pass, how, and what to write instead.

    is_first: whether this is the trial of lengths that are all alike, the one in which other numbers are told apart."""
    for path in dict.fromkeys(each.node.tensor.path for each in reached):
        here = [each for each in reached if each.node.tensor.path == path]
        writes = [each for each in here if each.how != READ]
        for write, other in product(writes, here):
            if _kind(write, shared) != _kind(other, shared) and (found := write.meets(other)) is not None:
                yield write.node, found, TAKEN if other.how == READ else CHANGED
        stores = [each for each in writes if _kind(each, shared) == STORE]
        if is_first and stores and (found := overwritten(stores)) is not None:
            yield stores[0].node, found, STORED


def _is_apart(loop: While, shared: ItemLoop) -> bool:
    """Whether each pass plainly takes elements of its own in every tensor that the loop changes.

    It does where every access of the tensor names the indexes of the pass along the same axes."""
    changes = written(loop.body)
    spots: defaultdict[tuple[str, ...], set[frozenset[tuple[int, Expr]]]] = defaultdict(set)
    for each in accessed(loop.body):
        if each.tensor.path in changes and each.tensor.space is Space.GLOBAL:
            tiled = isinstance(each, TileLoad | TileStore)
            index = [bare(at.start if at.squeeze else at) for at in each.slices] if tiled else map(bare, each.index)
            named = frozenset((axis, at) for axis, at in enumerate(index) if at in shared.indexes)
            spots[each.tensor.path].add(named)
    return all(len(found) == 1 and {at for _, at in found.pop()} >= {*shared.indexes} for found in spots.values())


def _kind(reach: Reach, shared: Collection[Store]) -> str:
    """How an access changes its element, once each of the `shared` stores is an update."""
    if isinstance(reach.node, Store) and reach.node in shared and (found := changed(reach.node)) is not None:
        return alike(found[0])
    return reach.how


def _refusal(places: np.ndarray, node: Access, found: Conflict, advice: tuple[str, str]) -> CaptureError:
    """What a user reads of two passes that meet in a trial.

    places: the passes of the trial, a row for each axis of the loop."""
    one, other = (tuple(each) if len(each) > 1 else each[0] for each in places[:, [*found[:2]]].T.tolist())
    does, instead = advice
    return CaptureError(
        node.span,
        f"passes {one} and {other} of a loop over `items` both reach `{found[2]}`, {does}, and the passes run at the "
        f"same time, so the order would decide the result. Instead: {instead}, or loop with `range`, which keeps the "
        "order",
    )


def _shared(reached: Sequence[Reach]) -> Iterator[Store]:
    """The stores that change an element which another pass may change at once in the same way."""
    changes = [each for each in reached if each.how != READ]
    for one, other in combinations_with_replacement(changes, 2):
        stores = [each.node for each in (one, other) if isinstance(each.node, Store)]
        same = one.node.tensor.path == other.node.tensor.path
        if same and stores and _kind(one, stores) == _kind(other, stores) != STORE and one.meets(other):
            yield from stores
