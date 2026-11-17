from ..errors import TargetError


class SampleError(RuntimeError):
    """A GPU timing sample the device could not have produced: unwritten, or ending before it starts."""


class AdmissionError(RuntimeError):
    """A timing whose call did not match its workload contract, so the timing is not accepted."""


class PermissionRefusal(TargetError):
    """A refusal whose cause is a permission the user lacks, such as a driver limiting profiling to administrators."""


class FeatureUnavailable(UserWarning):
    """A profiling feature this machine refuses to a session that would collect it; the session runs without it.

    feature: the feature's name. reason: why the machine refuses it. remedy: what the user can do about it.
    """

    def __init__(self, feature: str, reason: str, remedy: str) -> None:
        super().__init__(feature, reason, remedy)
        self.feature, self.reason, self.remedy = feature, reason, remedy

    def __str__(self) -> str:
        return f"{self.feature} unavailable: {self.reason}; {self.remedy}"


class MissingPermission(FeatureUnavailable):
    """A FeatureUnavailable whose cause is a permission the user lacks, so the remedy is to grant it."""
