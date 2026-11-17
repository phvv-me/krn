"""The gate between a timed call and its timing: a call off its workload contract has no accepted timing."""

from krn.profile.benchmark import BenchSample
from krn.profile.enums import Refusal
from krn.profile.exceptions import AdmissionError

from .observation import Observation
from .workload import Workload


def refusals(workload: Workload, observation: Observation) -> tuple[Refusal, ...]:
    """Each way the observed call leaves the workload contract, in `Refusal` order; empty when it is admissible."""
    refused = {
        Refusal.PRECISION: observation.arithmetic != workload.arithmetic,
        Refusal.OVERFLOW: observation.overflowed,
        Refusal.ALLOCATION: observation.allocation is not workload.allocation,
        Refusal.LAYOUT: bool(observation.layout_conversions),
        Refusal.ACCEPTANCE: observation.excess > 1,
    }
    return tuple(each for each, found in refused.items() if found)


def accept(workload: Workload, observation: Observation, sample: BenchSample) -> BenchSample:
    """The timing, once its call passes every check; a refused call raises `AdmissionError` naming each refusal."""
    if found := refusals(workload, observation):
        raise AdmissionError(f"{observation.candidate} refused: {', '.join(found)}")
    return sample
