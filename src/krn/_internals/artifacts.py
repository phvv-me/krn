"""The identity a compiled artifact is cached under, and the sidecar record a stored artifact must match to load.

An artifact is the output of one route, which names its frontend, lowering compiler, native compiler, bridge, runtime
and target, for one source under one flag set and semantic snapshot. Its identity names all of them, so a change to any
one is another artifact. A stored artifact is reused only when its sidecar record equals the identity it would be built
under now; a record that is missing or differs is rejected with a warning and rebuilt, never loaded.
"""

import fcntl
import hashlib
import json
import logging
import os
import threading
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from functools import cached_property
from pathlib import Path

from krn._internals.dataclass import value

from . import budget
from .budget import BoundedMap, Stripes
from .route import RouteIdentity

log = logging.getLogger(__name__)
type JsonValue = bool | int | float | str | Sequence[JsonValue] | Mapping[str, JsonValue] | None  # covariant containers


@value
class ArtifactIdentity:
    """The route that wrote an artifact and what it was built from. `source_digest` is `digest_of` the source text, so
    the identity stays small however large the source is."""

    route: RouteIdentity
    flags: tuple[str, ...]
    semantic: str
    source_digest: str

    @staticmethod
    def digest_of(source: str) -> str:
        return hashlib.sha256(source.encode()).hexdigest()

    @cached_property
    def record(self) -> dict[str, JsonValue]:
        """The identity as JSON values: the form the sidecar stores and a load compares."""
        return {
            "route": self.route.record,
            "flags": list(self.flags),
            "semantic": self.semantic,
            "source": self.source_digest,
        }

    @cached_property
    def digest(self) -> str:
        return hashlib.sha256(json.dumps(self.record, sort_keys=True).encode()).hexdigest()


@value
class Stored:
    """A payload whose record matched the identity it was loaded under: its path, its bytes as read under the lock, and
    the facts saved beside it."""

    path: Path
    payload: bytes
    facts: Mapping[str, int | None]


class ArtifactStore:
    """Payloads of one kind in one directory: `<digest><suffix>` beside `<digest>.json`, which holds the identity record
    and the facts. Each file is replaced atomically, and the record lands before its payload.

    The directory keeps at most `budget.ARTIFACTS` payloads. A load touches its payload, and a save evicts the least
    recently used past the bound, with their records. Every process and thread takes the directory's lock for a load
    or a save, so an eviction never runs between a load's check and its touch. A payload used within
    `budget.ARTIFACT_GRACE` seconds is never evicted, so the caller that loaded it can still open it, and a flood of
    fresh payloads may hold the directory above the bound until they age.
    """

    def __init__(self, root: Path, *, suffix: str, max_bytes: int | None = None) -> None:
        self.root, self.suffix, self.max_bytes = root, suffix, max_bytes

    def path(self, identity: ArtifactIdentity) -> Path:
        return self.root / f"{identity.digest}{self.suffix}"

    def load(self, identity: ArtifactIdentity) -> Stored | None:
        """The stored payload of `identity`, or None when there is none. A payload whose record is missing or differs is
        rejected with a warning, so the caller builds it again. The bytes are read under the lock, so no eviction can
        remove the payload between the check and the read; a payload that cannot be read raises OSError."""
        if not self.root.is_dir():
            return None
        with self._locked():
            payload = self.path(identity)
            if not payload.exists():
                return None
            try:
                sidecar = json.loads((self.root / f"{identity.digest}.json").read_text())
            except FileNotFoundError, ValueError:
                sidecar = {}
            if sidecar.get("identity") != identity.record:
                log.warning("rejected cached %s: its identity record is missing or differs; rebuilding", payload)
                return None
            data = payload.read_bytes()
            payload.touch()
        return Stored(path=payload, payload=data, facts=sidecar["facts"])

    def save(self, identity: ArtifactIdentity, payload: bytes, facts: Mapping[str, int | None]) -> Stored:
        self.root.mkdir(parents=True, exist_ok=True)
        target, saved = self.path(identity), dict(facts)
        record = {"identity": identity.record, "facts": saved}
        with self._locked():
            _write_atomically(self.root / f"{identity.digest}.json", json.dumps(record, indent=1).encode())
            _write_atomically(target, payload)
            self._evict()
        return Stored(path=target, payload=payload, facts=saved)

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
        """Remove the least recently used payloads past the bounds, with their records.

        The bounds are `budget.ARTIFACTS` payloads and, when set, `max_bytes` of payloads. It stops at the first
        payload within the grace period. The caller holds the lock."""
        found = [(path, path.stat()) for path in self.root.glob(f"*{self.suffix}")]
        payloads = sorted(found, key=lambda entry: entry[1].st_mtime)
        count, held = len(payloads), sum(status.st_size for _, status in payloads)
        for payload, status in payloads:
            if count <= budget.ARTIFACTS and (self.max_bytes is None or held <= self.max_bytes):
                return
            if time.time() - status.st_mtime < budget.ARTIFACT_GRACE:
                return
            log.info("%s is past its bound of payloads or bytes: evicting %s", self.root, payload.name)
            payload.unlink()
            (self.root / f"{payload.stem}.json").unlink(missing_ok=True)
            count, held = count - 1, held - status.st_size


class SharedArtifacts[V]:
    """The compiled payloads of this process by identity digest: one build per identity, shared by every device whose
    identity matches. A payload holds code and facts only, so each device still loads its own module from it."""

    def __init__(self) -> None:
        self._items: BoundedMap[str, V] = BoundedMap()
        self._builds = Stripes()

    def get(self, identity: ArtifactIdentity, build: Callable[[], V]) -> V:
        """The payload of `identity`, built by `build` at most once at a time, then found in the map."""
        digest = identity.digest
        try:
            return self._items[digest]
        except KeyError:
            pass
        with self._builds(digest):
            try:
                return self._items[digest]
            except KeyError:
                return self._items.setdefault(digest, build())


def _write_atomically(path: Path, data: bytes) -> None:
    """Write under a name unique to this process and thread, then rename over `path`: readers see all of it or none."""
    scratch = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    scratch.write_bytes(data)
    scratch.replace(path)
