"""What made a row besides its version file, so that rows of two campaigns compare by revision."""

import hashlib
import platform
import sys
from functools import cache
from pathlib import Path

from ._values import value


@cache
def lock_digest() -> str | None:
    """The SHA-256 of the lock this environment was installed from, None where none stands above it."""
    locks = (folder / "pixi.lock" for folder in Path(sys.prefix).parents)
    found = next((lock for lock in locks if lock.is_file()), None)
    return None if found is None else hashlib.sha256(found.read_bytes()).hexdigest()


@value
class Build:
    """The revision of what a version ran on.

    driver: the device's driver, as the session's conftest reads it.
    lock_sha256: the lock of the environment.
    package_sha256: the source of the version's own language where the session runs it from a tree, as krn's is.
    system: the operating system and its release."""

    driver: str | None
    lock_sha256: str | None
    package_sha256: str | None
    system: str

    @classmethod
    def of(cls, *, package_sha256: str | None = None, driver: str | None = None) -> Build:
        """The build of this process: its lock and system beside what the caller knows."""
        return cls(
            driver=driver,
            lock_sha256=lock_digest(),
            package_sha256=package_sha256,
            system=f"{platform.system()} {platform.release()}",
        )
