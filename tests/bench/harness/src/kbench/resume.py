"""Identity and on-disk results used to restart a pytest leaderboard sweep."""

import fcntl
import hashlib
import json
import math
import os
import platform
import sys
from collections.abc import Iterable
from dataclasses import asdict
from datetime import UTC, datetime
from functools import cache
from importlib.metadata import distributions
from pathlib import Path
from uuid import uuid4

from ._values import value
from .light import IMPOSSIBLE
from .records import Session, publish, verified_empty


def digest(*fields: object) -> str:
    return hashlib.sha256(json.dumps(fields, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@cache
def environment(suite: Path, *packages: Path) -> str:
    """Pin the harness, suite settings, installed versions and the source of `packages` once per process."""
    hasher = hashlib.sha256()
    for root in (*packages, Path(__file__).parent):
        for path in sorted(root.rglob("*")):
            if path.suffix in {".py", ".toml", ".json", ".lark", ".jl", ".mojo"} and path.is_file():
                hasher.update(
                    path.relative_to(root).as_posix().encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest()
                )
    for name in ("conftest.py", "leaderboard.toml"):
        hasher.update((suite / name).read_bytes())
    versions = sorted((dist.metadata.get("Name", ""), dist.version) for dist in distributions())
    return digest(hasher.hexdigest(), sys.version, platform.system(), platform.release(), versions)


def output_folder(named: str) -> Path:
    target = Path(named)
    if target.is_dir() or named.endswith(os.sep) or target.suffix != ".json":
        return target
    return target.parent


class Checkpoint:
    """Mainboard gives attempts of a named job the same directory, even when their source trees differ."""

    def __init__(self, root: Path, folder: Path) -> None:
        folder = folder.resolve()
        cwd = Path.cwd().resolve()
        destination = folder.relative_to(cwd) if folder.is_relative_to(cwd) else folder
        self.directory = root / "kbench" / digest(str(destination))
        self.session = self.directory / uuid4().hex

    def files(self) -> Iterable[Path]:
        return self.directory.glob("*/*.json")

    def output(self, name: str) -> Path:
        self.session.mkdir(parents=True, exist_ok=True)
        return self.session / name

    def restore(self, folder: Path) -> None:
        """Restore interrupted receipts and preserve independent runs that requested the same filename."""
        files = sorted(self.files())
        if not files:
            return
        folder.mkdir(parents=True, exist_ok=True)
        directory = os.open(folder, os.O_RDONLY)
        try:
            fcntl.flock(directory, fcntl.LOCK_EX)
            for source in files:
                content = source.read_bytes()
                for name in (source.name, f"{source.parent.name}-{source.name}"):
                    if self._restore_snapshot(content, folder / name):
                        break
                else:
                    raise ValueError(f"divergent receipts for checkpoint {source}")
        finally:
            os.close(directory)

    @staticmethod
    def _restore_snapshot(content: bytes, target: Path) -> bool:
        try:
            before = target.read_bytes()
        except FileNotFoundError:
            publish(content, target)
            return True
        if before == content:
            return True
        old, new = json.loads(before), json.loads(content)
        if not isinstance(old, list) or not isinstance(new, list):
            return False
        common = min(len(old), len(new))
        if old[:common] != new[:common]:
            return False
        if len(old) < len(new):
            publish(content, target)
        return True


@value
class History:
    cells: dict[str, tuple[datetime, bool]]
    cases: dict[tuple[str, str], datetime]

    def last_run(self, folder: str, example: str) -> datetime:
        return self.cases.get((folder, example), datetime.min.replace(tzinfo=UTC))


def history(
    folder: Path, *, archived: Iterable[Path] = (), session: Session | None = None, seed: int | None = None
) -> History:
    """Latest outcome per exact cell and latest activity per case in the requested campaign session. Under a named
    `seed` (`--bench-seed`) a row drawn with another seed is not done."""
    latest: dict[str, tuple[datetime, bool]] = {}
    cases: dict[tuple[str, str], datetime] = {}
    campaign = asdict(session) if session is not None else None
    snapshots = list(folder.glob(".conflicts/*/*.json"))
    conflicts = {path.name for path in snapshots}
    for path in [*folder.glob("*.json"), *snapshots, *archived]:
        rows = json.loads(path.read_bytes())
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict) or not isinstance(key := row.get("resume_sha256"), str):
                continue
            if not isinstance(timestamp := row.get("measured_at"), str):
                raise ValueError(f"{path}: receipt has no measurement time")
            stamp = datetime.fromisoformat(timestamp)
            if stamp.utcoffset() is None:
                raise ValueError(f"{path}: measurement time has no UTC offset")
            family, example = row.get("folder"), row.get("example")
            if row.get("session") == campaign and isinstance(family, str) and isinstance(example, str):
                case = (family, example)
                cases[case] = max(cases.get(case, stamp), stamp)
            median = row.get("median_ns")
            measurement = (
                row.get("status") in {"correct", IMPOSSIBLE}
                and row.get("ran_on") == row.get("requested_kind")
                and row.get("rejected") is False
                and (row.get("conditions") or {}).get("thermal_ok") is not False
                and bool(row.get("harness_sha"))
                and isinstance(median, (int, float))
                and not isinstance(median, bool)
                and math.isfinite(median)
                and median > 0
            )
            valid = (
                path.name not in conflicts
                and row.get("requested_kind") in {"gpu", "cpu"}
                and row.get("native_precision") is not False
                and row.get("source_changed") is False
                and bool(row.get("workload_sha256"))
                and (seed is None or row.get("seed") == seed)
                and (measurement or verified_empty(row))
            )
            previous = latest.get(key)
            if previous is None or stamp > previous[0] or (stamp == previous[0] and not valid):
                latest[key] = stamp, valid
    return History(cells=latest, cases=cases)


def completed(folder: Path, *, archived: Iterable[Path] = ()) -> set[str]:
    """The exact cells whose latest attempt passed verification. A failure wins a timestamp tie."""
    return {key for key, (_, valid) in history(folder, archived=archived).cells.items() if valid}
