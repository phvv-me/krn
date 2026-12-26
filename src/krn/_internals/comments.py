"""The comments krn keeps: `TODO` and `FIXME`. `python -m krn._internals.comments [--write] PATH...` reports every
other comment, or removes it, and `tests/conftest.py` refuses a session that finds one (owner, 2026-12-19)."""

import logging
import re
import tokenize
from pathlib import Path

LOG = logging.getLogger(__name__)
KEPT = re.compile(r"#\s*(TODO|FIXME)\b")


def comments(path: Path) -> dict[int, int]:
    """The line and the column of every comment of `path` that is neither a `TODO` nor a `FIXME`."""
    with tokenize.open(path) as file:
        tokens = tokenize.generate_tokens(file.readline)
        return dict(t.start for t in tokens if t.type == tokenize.COMMENT and not KEPT.match(t.string))


def sources(tree: Path) -> list[Path]:
    """The Python files and stubs under `tree`, in order."""
    return sorted(path for suffix in ("*.py", "*.pyi") for path in tree.rglob(suffix))


def main(*paths: Path, write: bool = False) -> None:
    """Report each comment under `paths` that is neither a `TODO` nor a `FIXME`, or remove it with `--write`."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    found = {path: at for tree in paths for path in sources(tree) if (at := comments(path))}
    for path, at in found.items():
        LOG.info("%s", "\n".join(f"{path}:{line}" for line in at))
        if write:
            lines = path.read_text().splitlines()
            for line, column in at.items():
                lines[line - 1] = lines[line - 1][:column].rstrip()
            path.write_text("".join(f"{text}\n" for line, text in enumerate(lines, 1) if text or line not in at))
    if found and not write:
        raise SystemExit(1)


if __name__ == "__main__":
    import cyclopts

    cyclopts.run(main)
