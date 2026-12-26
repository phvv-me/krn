import json
from dataclasses import asdict, field, replace
from functools import cached_property, lru_cache

from .._internals.dataclass import value
from ..errors import SettingError
from ..runtime.settings import Numerics
from ..structure import Decision
from .arithmetic_spec import ArithmeticSpec
from .contract import Invariance, NumericContract, Reproducibility
from .envelope import Envelope


@value
class OperationRequirement:
    """What one operation asks for beyond its scope. An unset reproducibility takes the scope's value."""

    reproducibility: Reproducibility | None = None
    invariance: Invariance = field(default=Invariance(0))
    arithmetic: ArithmeticSpec | None = None


@value
class Realized:
    """What a launch runs and the guarantees its bits meet. `resolve` leaves `operation` and `algorithm` empty, since
    only the dispatcher knows the candidate that runs."""

    operation: str = ""
    algorithm: str = ""
    guarantee: Reproducibility
    invariance: Invariance = field(default=Invariance(0))
    envelope: Envelope | None = None
    effective: ArithmeticSpec | None = None
    decision: Decision | None = None

    @cached_property
    def contract(self) -> NumericContract:
        """The contract the guarantee and invariance name, with the reduction order that keeps them; `resolve` keeps
        its realized values, so a dispatch reads each contract built once."""
        return NumericContract.of(Numerics(reproducibility=self.guarantee, invariance=self.invariance))

    def to_json(self) -> str:
        return json.dumps(
            {
                **(
                    {"decision": asdict(self.decision), "schedule_id": self.decision.schedule_id}
                    if self.decision
                    else {}
                ),
                "operation": self.operation,
                "algorithm": self.algorithm,
                "guarantee": self.guarantee,
                "invariance": [
                    name.lower() for name, flag in Invariance.__members__.items() if flag in self.invariance
                ],
                "envelope": asdict(self.envelope) if self.envelope else None,
                "effective": asdict(self.effective) if self.effective else None,
            },
            sort_keys=True,
        )


@lru_cache(maxsize=256)
def resolve(scope: NumericContract, operation: OperationRequirement | None) -> Realized:
    """The guarantee of an operation under a scope: the request's reproducibility when it is at least the scope's, the
    union of both invariances, and a refusal naming both when the request is weaker or the contract is invalid."""
    request = operation or OperationRequirement()
    if request.reproducibility is not None and request.reproducibility.rank < scope.reproducibility.rank:
        raise SettingError(
            "operation reproducibility",
            str(request.reproducibility),
            f"at least scope reproducibility={scope.reproducibility}",
        )
    reproducibility = request.reproducibility or scope.reproducibility
    invariance = scope.invariance | request.invariance
    contract = replace(
        NumericContract.of(Numerics(reproducibility=reproducibility, invariance=invariance)),
        contraction=scope.contraction,
    )
    contract.validate()
    return Realized(guarantee=reproducibility, invariance=invariance)
