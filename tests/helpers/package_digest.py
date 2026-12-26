import hashlib
from pathlib import Path


def package_digest(root: Path) -> str:
    """The sha256 of the modules under `root`, a folder of krn's package, with or without git."""
    if not (root / "__init__.py").is_file():
        raise ValueError(f"Missing package in {root}")
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()
