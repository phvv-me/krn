from functools import cached_property, lru_cache

from .._internals.dataclass import value
from ..errors import SettingError
from ..structure import Decision
from .arithmetic_spec import ArithmeticSpec
from .contract import NumericContract, Reproducibility


@value
class OperationRequirement:
    """What one operation asks for beyond its scope. An unset reproducibility takes the scope's value."""

    reproducibility: Reproducibility | None = None
    arithmetic: ArithmeticSpec | None = None


@value
class Realized:
    """What a launch runs and the guarantees its bits meet. `resolve` leaves `operation` and `algorithm` empty, since
    only the dispatcher knows the candidate that runs."""

    operation: str = ""
    algorithm: str = ""
    guarantee: Reproducibility
    effective: ArithmeticSpec | None = None
    decision: Decision | None = None

    @cached_property
    def contract(self) -> NumericContract:
        """`resolve` keeps its realized values, so a dispatch reads each contract built once."""
        return NumericContract(reproducibility=self.guarantee)


@lru_cache(maxsize=256)
def resolve(scope: NumericContract, operation: OperationRequirement | None) -> Realized:
    """The guarantee of an operation under a scope: the request's reproducibility when it is at least the scope's."""
    request = operation or OperationRequirement()
    asked = request.reproducibility or scope.reproducibility
    if asked.rank < scope.reproducibility.rank:
        raise SettingError("operation reproducibility", asked, f"at least the scope's {scope.reproducibility}")
    return Realized(guarantee=asked)
