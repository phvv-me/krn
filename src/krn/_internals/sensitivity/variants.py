"""The one-factor-at-a-time variants of a baseline execution."""

from collections.abc import Mapping, Sequence

from krn._internals.dataclass import value
from krn._internals.sensitivity.factors import Factor

type Level = int | str


@value
class Variant:
    """A baseline execution with exactly one factor moved to another level: `changed` names the factor, `baseline`
    holds the reference levels, and `settings` holds every factor's level, the moved one included."""

    changed: Factor
    baseline: Mapping[Factor, Level]
    settings: Mapping[Factor, Level]

    def __post_init__(self) -> None:
        moved = [factor for factor in self.baseline if self.settings[factor] != self.baseline[factor]]
        if moved != [self.changed]:
            raise ValueError(f"a variant moves exactly its own factor, {self.changed}, not {moved}")


def one_factor_variants(baseline: Mapping[Factor, Level], levels: Mapping[Factor, Sequence[Level]]) -> list[Variant]:
    """Each variant that moves one factor of `levels` to a non-baseline level, holding the rest at baseline."""
    return [
        Variant(changed=factor, baseline=baseline, settings={**baseline, factor: level})
        for factor, options in levels.items()
        for level in options
        if level != baseline[factor]
    ]
