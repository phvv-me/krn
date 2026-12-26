from collections.abc import Callable, Mapping
from functools import partial

from ... import Tile, math
from ... import types as T
from .constants import AT_HIGHEST, AT_LOWEST, AT_MEAN, AT_ZERO, Center
from .defaults import origin, unit
from .kinds import Scale
from .norm import Norm
from .range import Range
from .unit import Unit
from .vector_norm import norm

CENTERS: Mapping[Statistic, Center] = {origin: AT_ZERO, math.mean: AT_MEAN, math.amin: AT_LOWEST, math.amax: AT_HIGHEST}
SCALES: Mapping[Statistic, Callable[..., Scale]] = {
    unit: Unit,
    math.rms: partial(Norm, mean=True),
    norm: Norm,
    math.mean_abs: partial(Norm, ord=1.0, mean=True),
    math.ptp: Range,
}

type Statistic = Callable[..., Tile | T.Scalar]


def chunk_forms(center: Statistic, scale: Statistic) -> tuple[Center, Scale]:
    """The code of a center and the chunk form of a scale."""
    middle = _listed(center, CENTERS)
    base, keywords = _keywords(scale)
    spread = _listed(base, SCALES)(**keywords)
    if middle == AT_MEAN and isinstance(spread, Norm) and spread.ord == 1:
        raise ValueError(
            "on a long line, the magnitudes about the mean need the mean before a second read, not built yet"
        )
    return middle, spread


def _keywords(function: Statistic) -> tuple[Statistic, dict[str, float]]:
    """A function and the keywords a partial of it binds, such as `eps`."""
    return (function.func, function.keywords) if isinstance(function, partial) else (function, {})


def _listed[F](function: Statistic, table: Mapping[Statistic, F]) -> F:
    """What the table holds for a listed function, refusing another by name."""
    base, _ = _keywords(function)
    try:
        return table[base]
    except KeyError:
        listed = ", ".join(map(_name, table))
        raise ValueError(
            f"`{_name(base)}` has no chunk form: a line too long for a register tile takes one of "
            f"{listed}, and a shorter line any reduction"
        ) from None


def _name(function: Statistic) -> str:
    """The name a kernel or a function is written with."""
    return getattr(function, "name", None) or getattr(function, "__name__", repr(function))
