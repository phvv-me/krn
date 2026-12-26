from dataclasses import fields

from .._internals.dataclass import value
from .contract import Contraction, ReductionOrder
from .enums import Family, Format


@value
class ArithmeticSpec:
    """A request or an effective record; `None` means unspecified in a request and unknown in a record."""

    family: Family
    storage: Format | None = None
    product_input: Format | None = None
    accumulate: Format | None = None
    contraction: Contraction | None = None
    reduction_order: ReductionOrder | None = None
    partial_storage: Format | None = None
    fast_accumulation: bool | None = None
    scaling: Format | None = None
    output: Format | None = None
    algorithm: str | None = None
    workspace_bytes: int | None = None
    environment: tuple[tuple[str, str], ...] | None = None

    def violated_by(self, effective: ArithmeticSpec) -> tuple[str, ...]:
        """The fields this request sets that `effective` does not confirm: a different value, or an unknown one."""
        return tuple(
            field.name
            for field in fields(self)
            if (wanted := getattr(self, field.name)) is not None and getattr(effective, field.name) != wanted
        )

    def describe(self) -> str:
        """One decision line: the family, then the input, accumulator, output, order and contraction the record sets."""
        recorded = [
            ("input", self.storage or self.product_input),
            ("accumulate", self.accumulate),
            ("output", self.output),
            ("order", self.reduction_order),
            ("contraction", self.contraction),
        ]
        return f"{self.family}: " + ", ".join(f"{label} {value}" for label, value in recorded if value is not None)
