import tomllib
from collections.abc import Mapping, Sequence
from functools import cache
from pathlib import Path
from types import MappingProxyType

from .._internals.dataclass import value

TABLE = Path(__file__).with_suffix(".toml")

type Bodies = Mapping[str, Sequence[float]]
type Table = Mapping[str, Mapping[str, Mapping[str, Bodies]]]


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


def rows(table: Table, arch: str, function: str, dtype: str) -> Bodies:
    """The [floor, share] of each body of `function` for `dtype` on `arch` in `table`.

    The architecture's own rows, and its family's (`sm`, `apple`: the cards measured so far taken together) for an
    architecture nobody measured and for a body its sweep did not run (a library its environment lacked)."""
    family, own = (table.get(key, {}).get(function, {}).get(dtype, {}) for key in (arch.partition("_")[0], arch))
    return {**family, **own}


@cache
def _shipped() -> Table:
    return tomllib.loads(TABLE.read_text())


@cache
def measured(arch: str, function: str, dtype: str) -> Mapping[str, Route]:
    """The routes of `function`'s bodies for `dtype` on `arch`, by label, as `tests/hardware/heuristics` fitted them.

    There are none where neither the architecture nor its family was measured. A plan's rows are under the function's
    name with `_plan`."""
    found = rows(_shipped(), arch, function, dtype)
    return MappingProxyType({label: Route(floor=floor, share=share) for label, (floor, share) in found.items()})
