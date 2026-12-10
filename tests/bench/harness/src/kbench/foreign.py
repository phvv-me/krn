"""The run of a version written in a language other than Python, which the plugin checks and times. Its inputs wait in
a `Work` folder and its driver runs as a `Child`, one for each input set. A version file in another language is one
test per size class, like a Python version, so its host returns the same kind of callee that the protocol times. Each
host registers its run by file suffix in `host.FOREIGN`."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING

from .child import Child
from .data import Data
from .placement import UNPLACED
from .work import Work

if TYPE_CHECKING:
    from .host import Host


class Run(ABC):
    """One version opened on one size class, its driver a child process that holds the version's job from its start.
    `execute` runs the version once and `callee` is what the protocol times, on the child's own clock. `placement` is
    what the driver reported, UNPLACED until `execute` has run the version."""

    @classmethod
    @abstractmethod
    def build(cls, version: Path) -> None:
        """Build what the version needs before its inputs are staged.

        The compile bound covers this build and the first call, never the staging between them."""

    @classmethod
    @abstractmethod
    def open(cls, version: Path, data: Data, host: Host) -> Run:
        """Open the version on `host` for one size class of `data`, building or starting what it needs."""

    @classmethod
    def missing(cls) -> str | None:
        """Why this language cannot run in this environment, None when it can."""
        return None

    @property
    def callee(self) -> Child:
        return self._child

    def __init__(self, work: Work, child: Child) -> None:
        self.work = work
        self.placement = UNPLACED
        self._child = child

    def close(self) -> None:
        self._child.close()
        self.work.close()

    def execute(self) -> None:
        """Run the version once, its first call, leaving its outputs in the work folder."""
        self._child.call(device=False)
        self.placement = self._child.placement()

    def verify(self, data: Data) -> None:
        """Have the child write the outputs of its last call, read them back and check them. Raises AssertionError when
        they are wrong."""
        self._child.outputs()
        data.check(self.work.outputs(data.expected))
