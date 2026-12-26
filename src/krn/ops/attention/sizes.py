from ..._internals.arithmetic import ceildiv
from ..._internals.dataclass import value
from ...facts.targets import NV
from ...frontend.memory import Tensor
from ...runtime.words import word_access
from ..row_schedule import RowWork


@value
class Sizes:
    """What the price of a call reads of it: `stacks` of `rows` by `keys` scores, and what a key holds.

    slots: the keys that a query row of the busiest unit attends, and `longest` the most that one does.
    listed: whether a mask lists them.
    words: whether K and V can be read by 8 bytes."""

    stacks: int
    rows: int
    keys: int
    features: int
    values: int
    itemsize: int
    slots: int
    longest: int
    causal: bool = False
    listed: bool = False
    words: bool = False

    @property
    def blocks(self) -> int:
        """The query rows of all stacks."""
        return self.stacks * self.rows

    @property
    def held(self) -> int:
        """The bytes of K and V of a stack."""
        return self.keys * self.key_bytes

    @property
    def key_bytes(self) -> int:
        return (self.features + self.values) * self.itemsize

    @classmethod
    def of(cls, q: Tensor, k: Tensor, v: Tensor, *, causal: bool = False, work: RowWork | None = None) -> Sizes:
        """The sizes of a call, whose rows attend the keys that `work` counts, else all.

        Rows and keys are rounded up to 1/8 of the power of two below. A decoder adds a key a call, and those calls then
        share a price and mostly a schedule."""
        batch, heads, rows, features = q.shape
        keys = min(rows, k.shape[2]) if causal else k.shape[2]
        slots, longest = (ceildiv(work.slots, max(work.rows, 1)), work.extent) if work else (keys, keys)
        words = isinstance(q.device.target, NV) and all(word_access(x) == "aligned" for x in (k, v))
        return cls(
            stacks=batch * heads,
            rows=_rounded(rows),
            keys=_rounded(keys),
            features=features,
            values=v.shape[3],
            itemsize=k.view.itemsize,
            slots=ceildiv(3 * _rounded(slots), 4) if causal else _rounded(slots),
            longest=_rounded(longest),
            causal=causal,
            listed=work is not None,
            words=words,
        )

    def workspace(self, parts: int) -> int:
        """The bytes that hold the sums, the largest score and the mass of `parts` key ranges of every row."""
        return 4 * self.blocks * parts * (self.values + 2)


def _rounded(count: int) -> int:
    step = 1 << max(count.bit_length() - 4, 0)
    return ceildiv(count, step) * step
