from collections.abc import Collection, Mapping, Sequence

from .._internals.dataclass import value
from .ir import Dim, Expr, Var
from .reach import ROWS, Numbers, clash
from .space import nested
from .trial import Trial, length_of, marked, trials
from .trial_arithmetic import whole
from .updates import bare

FAR = 1 << 40


class Meanings(dict[str, Expr]):
    """What the names that are assigned once hold, and the `marked` distances of them all, found as each is set."""

    def __init__(self) -> None:
        super().__init__()
        self.marks: set[int] = set()

    def __setitem__(self, name: str, meaning: Expr) -> None:
        super().__setitem__(name, meaning)
        self.marks.update(marked([meaning]))


@value
class Around:
    """What stands around a place while its kernel is captured, to try it before the kernel is whole.

    above: the arguments that are at least 1 at each launch of this capture. fixed: all of them.
    items: the indexes of the loop over items around it, each with its count, none outside of one.
    meanings: what the names that are assigned once hold.
    ranges: the start, the end and the step of each `range` loop by its index.
    tests: what holds there."""

    above: Collection[str]
    fixed: Collection[str]
    items: tuple[tuple[Var, Expr], ...]
    meanings: Meanings
    ranges: Mapping[str, tuple[Expr, Expr, int]]
    tests: tuple[Expr, ...]

    def _bind(self, trial: Trial, node: Expr) -> None:
        """Give `trial` what the names of `node` hold."""
        for each in nested(node):
            if isinstance(each, Var) and each.name not in trial.names and each.name not in self.fixed:
                trial.names[each.name] = self._held(trial, each.name)

    def _held(self, trial: Trial, name: str) -> Numbers:
        """What a name holds, the index of a `range` loop another number in as many rows as it has passes.

        A name whose value reads the name is one that a loop carries, which no single value stands for."""
        if name in self.ranges:
            low, high, step = self.ranges[name]
            self._bind(trial, low)
            self._bind(trial, high)
            return trial.along(low, high, step)
        meaning = self.meanings.get(name)
        if meaning is not None and not any(isinstance(each, Var) and each.name == name for each in nested(meaning)):
            self._bind(trial, meaning)
            return trial.number(meaning)
        return trial.unknown(name)

    def _read(self, places: Sequence[Expr]) -> set[str]:
        """The names that `places` read, and those that what they hold and count to reads."""
        pending, found = [*places], set[str]()
        while pending:
            for name in {each.name for each in nested(pending.pop()) if isinstance(each, Var)} - found:
                found.add(name)
                pending += self.ranges.get(name, ())[:2]
                pending += [self.meanings[name]] if name in self.meanings else []
        return found

    def _tried(
        self,
        places: Sequence[Expr],
        turned: Mapping[str, int],
        *,
        begins: bool = False,
        most: int | None = None,
        scale: int = 1,
    ) -> Trial:
        """A trial of the loops around `places` with their names bound.

        Where it is one of about `most` rows, the passes differ in what `places` and the tests read."""
        marks = sorted({*marked((*places, *self.tests)), *self.meanings.marks})
        trial = Trial({}, [scale * each for each in marks], turned, begins=begins, most=most)
        if self.items:
            for _, count in self.items:
                self._bind(trial, count)
            read = None if most is None else self._read((*places, *self.tests))
            trial.enter([count for _, count in self.items], [var for var, _ in self.items], read)
        for each in (*self.tests, *places):
            self._bind(trial, each)
        for each in self.tests:
            trial.rows = trial.rows.where(trial.number(each), holds=True)
        return trial

    def below(self, place: Expr, turned: Mapping[str, int], scale: int) -> set[bool]:
        """Whether `place` is below 0 in the passes that reach it, at the arguments `turned` and one length."""
        numbers, is_known = _reached(self._tried([place], turned, begins=True, most=ROWS, scale=scale), place)
        return {*(numbers < 0).tolist()} if is_known else {False, True}

    def leaves(self, place: Expr, extent: Expr) -> bool:
        """Whether the last passes surely reach a place past a length, however long that and others are."""
        if not isinstance(length := bare(extent), Dim):
            return False
        if self.symbols(place) is None:
            return False
        far, others = {length_of(length.tensor, length.axis): FAR}, dict[str, int]()
        for _ in range(2):
            trial = self._tried([place], others | far, most=ROWS)
            is_known = all(trial.number(each)[1] for each in self.tests)
            numbers, is_sure = _reached(trial, place)
            if not (is_known and is_sure and numbers.size and numbers.max() >= FAR):
                return False
            others = {name: int(is_length or name in self.above) for name, is_length in trial.symbols.items()}
        return True

    def symbols(self, place: Expr) -> Mapping[str, bool] | None:
        """The lengths and the arguments that `place` depends on, and whether each is a length.

        None where it depends on something else that only a launch can tell."""
        trial = self._tried([place], {}, begins=True, most=1)
        return trial.symbols if trial.number(place)[1] else None

    def tells_apart(self, places: Sequence[Expr]) -> bool:
        """Whether each pass of the loop over items reaches another element at any lengths and arguments."""
        if {var for var, _ in self.items} <= {bare(each) for each in places}:
            return True
        for trial in trials(lambda turned: self._tried(places, turned), nothing=True):
            numbers = [trial.number(each) for each in places]
            axes = [(trial.rows.filled(whole(found)), known) for found, known in numbers]
            if clash(axes, trial.rows, axes, trial.rows) is not None:
                return False
        return True


def _reached(trial: Trial, place: Expr) -> Numbers:
    """What `place` is in the rows that may reach it, and whether it is so in a launch."""
    numbers, known = trial.number(place)
    return trial.rows.filled(numbers)[trial.rows.may], known
