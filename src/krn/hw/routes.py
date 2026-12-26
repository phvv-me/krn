from collections.abc import Mapping
from functools import cache
from types import MappingProxyType

from .._internals.dataclass import value
from .route_table import MEASURED

type Table = Mapping[str, Mapping[tuple[str, str], Mapping[str, tuple[float, float]]]]


@value
class Route:
    """What one body of a library function costs on a family of devices, measured once: `floor` seconds a call takes
    whatever its size (the launch, the vendor's setup, the wait for the device) and the `share` of the device's peak
    rate the body reaches on a large problem (above 1 where a call repeated on the same operands reads them from the
    device's cache, which the tabulated memory rate leaves out). A small problem is its floor and a large one its
    share, so the two numbers order the bodies of a function for any size without a timing."""

    floor: float
    share: float

    def seconds(self, least: float) -> float:
        """The body's seconds on a problem the device takes `least` seconds for at its peak rates."""
        return self.floor + least / self.share


def rows(table: Table, arch: str, function: str, dtype: str) -> Mapping[str, tuple[float, float]]:
    """The (floor, share) of each body of `function` for `dtype` on `arch` in `table`.

    The architecture's own rows, and its family's (`sm`, `apple`: the cards measured so far taken together) for an
    architecture nobody measured and for a body its sweep did not run (a library its environment lacked)."""
    family, own = table.get(arch.partition("_")[0], {}), table.get(arch, {})
    return {**family.get((function, dtype), {}), **own.get((function, dtype), {})}


@cache
def measured(arch: str, function: str, dtype: str) -> Mapping[str, Route]:
    """The routes of `function`'s bodies for `dtype` on `arch`, by label.

    They are `rows` of the shipped table, as `tests/hardware/heuristics/routes.py` timed them and `fit.py` fitted
    them, and none where neither the architecture nor its family was measured. A plan's rows are under the function's
    name with `_plan`."""
    return MappingProxyType(
        {
            label: Route(floor=floor, share=share)
            for label, (floor, share) in rows(MEASURED, arch, function, dtype).items()
        }
    )
