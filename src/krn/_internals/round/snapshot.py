"""Digest-named copies of the working tree: each worker edits its own copy, and the manager applies the result back."""

import hashlib
import json
import logging
import shutil
import subprocess
import sys
from collections.abc import Iterable, Sequence
from functools import cached_property
from pathlib import Path
from typing import Annotated

import cyclopts

from krn._internals.dataclass import value

LOG = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[4]
SNAPSHOT_FILE = "snapshot.json"
TIMEOUT_SECONDS = 600


class SnapshotError(RuntimeError):
    """A snapshot step that cannot keep what its digest promises: a file changed under it, or git or patch refused."""


def _git(root: Path, *args: str, stdin: str = "") -> str:
    """Run git in `root` and return its standard output."""
    return subprocess.run(
        ["git", "-C", str(root), *args], input=stdin, capture_output=True, text=True, check=True
    ).stdout


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _sha256_or_none(path: Path) -> str | None:
    return _sha256(path) if path.is_file() else None


def _dirty(root: Path, paths: Sequence[str]) -> tuple[str, ...]:
    """The paths whose blob hash differs from HEAD's tree; an untracked path has no blob there, so it is dirty."""
    records = _git(root, "ls-tree", "-r", "-z", "HEAD").split("\0")
    tree = {record.split("\t", 1)[1]: record.split()[2] for record in records if record}
    blobs = _git(root, "hash-object", "--stdin-paths", stdin="".join(f"{path}\n" for path in paths)).split()
    return tuple(sorted(path for path, blob in zip(paths, blobs, strict=True) if tree.get(path) != blob))


def listed(root: Path) -> list[str]:
    """The files git lists in `root` (tracked or not, ignored excluded) that still exist, relative to `root`."""
    names = _git(root, "ls-files", "-co", "--exclude-standard", "-z").split("\0")
    return [name for name in names if name and (root / name).is_file()]


def _patch(root: Path, text: str, *flags: str) -> None:
    """Run `patch -p1` with `flags` in `root` on `text`, failing with its output."""
    completed = subprocess.run(
        ["patch", "-p1", *flags], input=text, cwd=root, capture_output=True, text=True, check=False
    )
    if completed.returncode:
        raise SnapshotError(f"patch refused the diff: {completed.stdout}{completed.stderr}".strip())


@value
class Snapshot:
    """The tree of `root` at one moment: its HEAD, the sha256 of each listed file, and the paths differing from HEAD.

    Copies and conflict checks read the same hashes, so neither trusts a file that changed since the snapshot.
    """

    root: Path
    head: str
    files: dict[str, str]
    dirty: tuple[str, ...]

    @cached_property
    def digest(self) -> str:
        """Names the snapshot: sha256 of its `path NUL hash LF` lines in path order."""
        lines = "".join(f"{path}\0{digest}\n" for path, digest in sorted(self.files.items()))
        return hashlib.sha256(lines.encode()).hexdigest()

    @classmethod
    def take(cls, root: Path = ROOT) -> Snapshot:
        """Hash every file git lists in `root` (tracked or not, ignored excluded) that still exists."""
        present = listed(root)
        return cls(
            root=root,
            head=_git(root, "rev-parse", "HEAD").strip(),
            files={path: _sha256(root / path) for path in present},
            dirty=_dirty(root, present),
        )

    def copy_to(self, dest: Path) -> None:
        """Copy every listed file under `dest`, refusing a copy whose bytes are not the ones the digest names."""
        for path, digest in self.files.items():
            target = dest / path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(self.root / path, target)
            if _sha256(target) != digest:
                raise SnapshotError(f"{path} changed while the snapshot was copied")

    def conflicts(self, paths: Iterable[str]) -> list[str]:
        """The paths whose file in `root` is no longer the one the snapshot holds: changed, created or removed."""
        return [path for path in paths if _sha256_or_none(self.root / path) != self.files.get(path)]

    @staticmethod
    def diff(base: Path, work: Path, paths: Sequence[str]) -> str:
        """`diff -ruN` of sibling folder `work` against `base` for `paths`, labelled for `patch -p1`."""
        chunks = []
        for path in paths:
            completed = subprocess.run(
                ["diff", "-ruN", f"{base.name}/{path}", f"{work.name}/{path}"],
                cwd=base.parent,
                capture_output=True,
                text=True,
                check=False,
            )
            if completed.returncode > 1:
                raise SnapshotError(completed.stderr.strip())
            chunks.append(completed.stdout)
        return "".join(chunks)

    def apply(self, directory: Path, paths: Sequence[str]) -> None:
        """Apply `directory`'s work changes for `paths` to `root`; apply nothing and name each changed file instead.

        `patch` would leave a file the work copy deleted behind as an empty file, so those are unlinked after the patch.
        """
        changed = self.conflicts(paths)
        if changed:
            raise SnapshotError("\n".join(f"conflict: {path} changed since snapshot {self.digest}" for path in changed))
        work = directory / "work"
        removed = [path for path in paths if not (work / path).is_file() and (self.root / path).is_file()]
        kept = [path for path in paths if path not in removed]
        text = self.diff(directory / "base", work, kept)
        if text:
            _patch(self.root, text, "--dry-run")
            _patch(self.root, text)
        for path in removed:
            (self.root / path).unlink()
        LOG.info("applied %d path(s) to %s", len(paths), self.root)

    def save(self, path: Path) -> None:
        """Write the snapshot as JSON; `root` is not stored, `load` takes it again."""
        record = {"head": self.head, "digest": self.digest, "dirty": self.dirty, "files": self.files}
        path.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")

    @classmethod
    def load(cls, path: Path, root: Path = ROOT) -> Snapshot:
        """Read a snapshot written by `save`, refusing a file whose recorded digest no longer matches its hashes."""
        record = json.loads(path.read_text())
        snapshot = cls(root=root, head=record["head"], files=record["files"], dirty=tuple(record["dirty"]))
        if snapshot.digest != record["digest"]:
            raise SnapshotError(f"{path} does not match its recorded digest {record['digest']}")
        return snapshot


def take_snapshot(
    *,
    out: Annotated[Path, cyclopts.Parameter(help="new folder to create; it holds base, work and snapshot.json")],
    root: Annotated[Path, cyclopts.Parameter(help="git repository to copy; trials pass a throwaway one")] = ROOT,
) -> None:
    """Copy the tree into `OUT/base` and `OUT/work`, record `OUT/snapshot.json`, and log the digest and commands."""
    snapshot = Snapshot.take(root)
    folder = out.resolve()
    folder.mkdir(parents=True)
    snapshot.copy_to(folder / "base")
    snapshot.copy_to(folder / "work")
    snapshot.save(folder / SNAPSHOT_FILE)
    work = folder / "work"
    LOG.info("digest %s", snapshot.digest)
    LOG.info("files %d, head %s, dirty %d", len(snapshot.files), snapshot.head, len(snapshot.dirty))
    LOG.info('python: mb run --env krn env PYTHONPATH=%s/src python -c "import krn; print(krn.__file__)"', work)
    LOG.info(
        "tests: mb run --timeout %d --env krn python -m pytest -c %s/pyproject.toml "
        "--rootdir %s %s/tests/arithmetic -p no:cacheprovider --no-cov",
        TIMEOUT_SECONDS,
        work,
        work,
        work,
    )


def show_patch(
    directory: Annotated[Path, cyclopts.Parameter(help="snapshot folder made by `snapshot`")],
    *,
    paths: Annotated[list[str], cyclopts.Parameter(help="paths relative to krn/krn.py")],
) -> None:
    """Print the diff of `DIRECTORY/work` against `DIRECTORY/base` for `--paths` only."""
    sys.stdout.write(Snapshot.diff(directory / "base", directory / "work", paths))


def apply_patch(
    directory: Annotated[Path, cyclopts.Parameter(help="snapshot folder made by `snapshot`")],
    *,
    paths: Annotated[list[str], cyclopts.Parameter(help="paths relative to krn/krn.py")],
) -> None:
    """Apply the work changes for `--paths`; exit 1 and apply nothing when one changed since the snapshot."""
    snapshot = Snapshot.load(directory / SNAPSHOT_FILE)
    try:
        snapshot.apply(directory, paths)
    except SnapshotError as error:
        LOG.error("%s", error)
        raise SystemExit(1) from error
