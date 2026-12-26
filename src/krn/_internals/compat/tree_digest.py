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


def package_digest(root: Path) -> str:
    """The sha256 of the modules under `root`, a folder of krn's package, with or without git."""
    if not (root / "__init__.py").is_file():
        raise ValueError(f"Missing package in {root}")
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _shipped_digest() -> str:
    """The digest Mainboard computed for the sources it shipped to this job, which it exposes as MB_SOURCE_DIGEST."""
    if digest := os.environ.get("MB_SOURCE_DIGEST"):
        return f"source:{digest}"
    raise RuntimeError("the tree has no git checkout and MB_SOURCE_DIGEST is unset, so its identity cannot be recorded")


def _git(root: Path, *args: str) -> bytes:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, check=True, timeout=120).stdout
