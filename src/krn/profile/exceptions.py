from ..errors import TargetError


class PermissionRefusal(TargetError):
    """A refusal whose cause is a permission the user lacks, such as a driver limiting profiling to administrators."""


class FeatureUnavailable(UserWarning):
    """A profiling feature this machine refuses to a session that would collect it; the session runs without it."""

    def __init__(self, feature: str, reason: str, remedy: str) -> None:
        super().__init__(feature, reason, remedy)
        self.feature, self.reason, self.remedy = feature, reason, remedy

    def __str__(self) -> str:
        return f"{self.feature} unavailable: {self.reason}; {self.remedy}"


class MissingPermission(FeatureUnavailable):
    """A FeatureUnavailable whose cause is a permission the user lacks, so the remedy is to grant it."""
