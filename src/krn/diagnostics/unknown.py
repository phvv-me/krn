from krn._internals.dataclass import value


@value
class Unknown:
    """A rule that could not be judged because a fact it reads was not measured for this kernel."""

    rule: str
    missing: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.missing:
            raise ValueError(f"{self.rule}: an unknown verdict names the facts it lacks")

    @property
    def message(self) -> str:
        return f"{self.rule} is unknown: no {', '.join(self.missing)} measured for this kernel"
