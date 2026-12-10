from ..._internals.dataclass import value
from ..enums import Group, Source

type Answer = bool | int | str | None


@value
class Capability:
    """One row of a device's table: an answer, None where nothing answers, its source, and the other source's answer
    where the two differ."""

    group: Group
    name: str
    answer: Answer
    source: Source
    disagreement: str = ""

    @classmethod
    def each(cls, group: Group, source: Source, *pairs: tuple[str, Answer]) -> tuple[Capability, ...]:
        """One row a (name, answer) pair, all of `group` and from `source`."""
        return tuple(cls(group=group, name=name, answer=answer, source=source) for name, answer in pairs)

    @classmethod
    def either(cls, group: Group, name: str, driver: Answer, table: Answer, probe: Answer = None) -> Capability:
        """The row of a fact the driver and the table may both answer, keeping the driver's answer.

        probe: a probe compile's answer, named where it differs from the one kept."""
        answer, source, other = (table, Source.TABLE, None) if driver is None else (driver, Source.DRIVER, table)
        notes = [f"the table says {other}"] if other is not None and other != answer else []
        notes += [f"the probe says {probe}"] if probe is not None and probe != answer else []
        return cls(group=group, name=name, answer=answer, source=source, disagreement="; ".join(notes))

    @property
    def shown(self) -> str:
        """The answer as the table prints it."""
        match self.answer:
            case None:
                return "unknown"
            case bool():
                return "yes" if self.answer else "no"
            case int():
                return f"{self.answer:,}"
            case _:
                return self.answer
