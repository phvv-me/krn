from enum import StrEnum, auto


class InstallKind(StrEnum):
    """Which product an installation is: the runtime a user deploys, or the full developer environment."""

    MINIMAL_RUNTIME = auto()
    FULL_DEVELOPER = auto()
