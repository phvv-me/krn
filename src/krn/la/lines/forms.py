"""The reductions `normalize` takes by default, and the chunk form that a long line runs for each listed reduction."""

from collections.abc import Callable, Mapping
from functools import partial

from ... import Tile, math
from ... import types as T
from .constants import AT_HIGHEST, AT_LOWEST, AT_MEAN, AT_ZERO
from .defaults import origin, unit
from .kinds import Scale
from .mean_abs import MeanAbs
from .norm import Norm
from .range import Range
from .rms import Rms
from .unit import Unit
from .vector_norm import norm

CENTERS: Mapping[Statistic, int] = {origin: AT_ZERO, math.mean: AT_MEAN, math.amin: AT_LOWEST, math.amax: AT_HIGHEST}
SCALES: Mapping[Statistic, type[Scale]] = {
    unit: Unit,
    math.rms: Rms,
    norm: Norm,
    math.mean_abs: MeanAbs,
    math.ptp: Range,
}

type Statistic = Callable[..., Tile | T.Scalar]  # a reduction of a tile line, f(x, axis, keepdims), or its partial


def chunk_forms(center: Statistic, scale: Statistic) -> tuple[int, Scale]:
    """The code of a center and the chunk form of a scale.

    The pair that one read of a line cannot give is refused."""
    middle = _listed(center, CENTERS)
    base, keywords = _keywords(scale)
    spread = _listed(base, SCALES)(**keywords)
    if middle == AT_MEAN and (isinstance(spread, MeanAbs) or (isinstance(spread, Norm) and spread.ord == 1)):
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
