"""The child process that runs a version written in a language other than Python."""

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from .callee import Pipe
from .placement import Placement, RanOn
from .protocol import Flush

if TYPE_CHECKING:
    from .host import Host


class Child(Pipe):
    """The child process of one version on one size class, which holds the version's job from its start. The host
    flushes the caches with its own timer, as for every other callee on the machine, so the child never flushes."""

    @property
    def flush_kind(self) -> Flush:
        return self._timer.flush_kind

    def __init__(self, command: Sequence[str], host: Host, *, cwd: Path | None = None) -> None:
        super().__init__(command, {}, host.guard, cwd=cwd)
        self._timer = host.timer

    def flush(self) -> None:
        self._timer.flush()

    def placement(self) -> Placement:
        """Where the child's last call ran, as its `outputs` reply names it."""
        match reply := self.outputs():
            case {"ran_on": str(ran_on), "device": str(device)}:
                return Placement(device=device, ran_on=RanOn.of_kind(ran_on))
        raise RuntimeError(f"the child reported no placement: {reply!r}")
