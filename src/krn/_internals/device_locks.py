import fcntl
import os
import re
from contextlib import ExitStack
from pathlib import Path
from types import TracebackType
from typing import Self

from ..errors import HardwareError

LOCK_DIR = Path.home() / ".cache" / "krn" / "locks"
DEVICE = re.compile(r"[A-Za-z0-9._-]+(?::\d+)?")


class DeviceLocked(HardwareError):
    """Another live run holds the device or its host, so this run may not share it."""


class DeviceLock:
    """Holds one card or one whole host for a `with` block; a run that finds it held is refused at once."""

    def __init__(self, device: str, *, directory: Path = LOCK_DIR) -> None:
        if DEVICE.fullmatch(device) is None:
            raise ValueError(f"device {device!r} is not host or host:card")
        host, _, card = device.partition(":")
        self._host_file = directory / f"{host}.host"
        self._card_file = directory / f"{host}.card{int(card)}" if card else None
        self._fds: list[int] = []

    def __enter__(self) -> Self:
        self._host_file.parent.mkdir(parents=True, exist_ok=True)
        with ExitStack() as stack:
            stack.callback(self._release)
            if self._card_file is None:
                self._take(self._host_file, fcntl.LOCK_EX)
            else:
                self._take(self._host_file, fcntl.LOCK_SH)
                self._take(self._card_file, fcntl.LOCK_EX)
            stack.pop_all()
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None
    ) -> None:
        self._release()

    def _take(self, path: Path, mode: int) -> None:
        """Lock `path` without waiting; an exclusive holder records its process id, which a refusal names."""
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, mode | fcntl.LOCK_NB)
        except BlockingIOError as busy:
            holder = os.pread(fd, 32, 0).decode().strip()
            os.close(fd)
            who = f"process {holder}" if holder else "another run"
            raise DeviceLocked(
                f"{path.name} is held by {who}", "Wait for that run to exit; a crashed run releases its lock on exit"
            ) from busy
        if mode == fcntl.LOCK_EX:
            os.ftruncate(fd, 0)
            os.write(fd, f"{os.getpid()}\n".encode())
        self._fds.append(fd)

    def _release(self) -> None:
        """Close the descriptors newest first, which drops their locks."""
        for fd in reversed(self._fds):
            os.close(fd)
        self._fds.clear()
