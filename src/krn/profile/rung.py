from .._internals.dataclass import value
from .benchmark import BenchSample


@value
class Rung:
    """One layer of a call: the call cut at that layer, timed as a steady series, and what the layer does.

    within: the rungs whose work this one runs inside it, so that its own cost is its time less theirs."""

    name: str
    does: str
    sample: BenchSample
    within: tuple[str, ...] = ()
