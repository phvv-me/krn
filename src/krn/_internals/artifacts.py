import fcntl
import hashlib
import logging
import os
import threading
import time
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

log = logging.getLogger(__name__)
ARTIFACTS = 512
ARTIFACT_GRACE = 60.0


def digest_of(*parts: str) -> str:
    """The name of an artifact built from `parts`: the toolchain, the target, the options and the source."""
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()


class ArtifactStore:
    """Payloads of one kind in one directory, each in the file `<digest><suffix>`, which is replaced atomically."""

    def __init__(self, root: Path, *, suffix: str, max_bytes: int | None = None) -> None:
        self.root, self.suffix, self.max_bytes = root, suffix, max_bytes

    def load(self, digest: str) -> bytes | None:
        """The payload stored under `digest`, or None when there is none."""
        if not self.root.is_dir():
            return None
        with self._locked():
            try:
                payload = (path := self.root / f"{digest}{self.suffix}").read_bytes()
            except FileNotFoundError:
                return None
            path.touch()
        return payload

    def save(self, digest: str, payload: bytes) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        with self._locked():
            _write_atomically(self.root / f"{digest}{self.suffix}", payload)
            self._evict()

    @contextmanager
    def _locked(self) -> Generator[None]:
        """The directory's exclusive lock, held across processes by `flock` and across threads by the separate file
        descriptions each thread opens."""
        with (self.root / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def _evict(self) -> None:
        """Remove the least recently used payloads past the bounds."""
        found = [(each, each.stat()) for each in os.scandir(self.root) if each.name.endswith(self.suffix)]
        payloads = sorted(found, key=lambda entry: entry[1].st_mtime)
        count, held = len(payloads), sum(status.st_size for _, status in payloads)
        for payload, status in payloads:
            if count <= ARTIFACTS and (self.max_bytes is None or held <= self.max_bytes):
                return
            if time.time() - status.st_mtime < ARTIFACT_GRACE:
                return
            log.debug("%s is past its bound of payloads or bytes: evicting %s", self.root, payload.name)
            os.unlink(payload)
            count, held = count - 1, held - status.st_size


def _write_atomically(path: Path, data: bytes) -> None:
    """Write under a name unique to this process and thread, then rename over `path`: readers see all of it or none."""
    scratch = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    scratch.write_bytes(data)
    scratch.replace(path)
