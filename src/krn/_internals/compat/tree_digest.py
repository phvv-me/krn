"""The digest of the source tree a run was built from, for the software of its scope.

`git` answers only `uncommitted` for a dirty tree, so the digest adds what HEAD leaves out: the diff of the shipped and
tested folders against HEAD, and every untracked file in them. One byte changed in any of those changes the digest.
"""

import hashlib
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
FOLDERS = ("src", "tests", "examples")


def tree_digest(root: Path = ROOT) -> str:
    """`HEAD:<sha256>`, where the sha256 covers the diff against HEAD and each untracked file under `FOLDERS`; a tree
    shipped without git is named `source:<digest>` by the digest Mainboard gives its sources."""
    if not (root / ".git").exists():
        return _shipped_digest()
    digest = hashlib.sha256(_git(root, "diff", "HEAD", "--binary", "--", *FOLDERS))
    for name in _git(root, "ls-files", "--others", "--exclude-standard", "-z", "--", *FOLDERS).decode().split("\0"):
        if name:
            digest.update(name.encode())
            digest.update((root / name).read_bytes())
    head = _git(root, "rev-parse", "HEAD").decode().strip()
    return f"{head}:{digest.hexdigest()}"


def _shipped_digest() -> str:
    """The digest Mainboard computed for the sources it shipped to this job, which it exposes as MB_SOURCE_DIGEST."""
    if digest := os.environ.get("MB_SOURCE_DIGEST"):
        return f"source:{digest}"
    raise RuntimeError("the tree has no git checkout and MB_SOURCE_DIGEST is unset, so its identity cannot be recorded")


def _git(root: Path, *args: str) -> bytes:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, check=True, timeout=120).stdout
