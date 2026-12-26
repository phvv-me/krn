from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Timed:
    """One body's steady seconds on one cell; `work` is the cell's seconds at peak rates as that body pays them."""

    arch: str
    function: str
    dtype: str
    label: str
    shape: tuple[int, ...]
    work: float
    seconds: float

    @property
    def cell(self) -> tuple[str, str, str, tuple[int, ...]]:
        return self.arch, self.function, self.dtype, self.shape

    @property
    def family(self) -> str:
        return self.arch.partition("_")[0]
