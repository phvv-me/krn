"""The comments krn keeps: `TODO` and `FIXME`, which name work to do. What a line means is said by its names, its types
and its docstring, and a checker is never silenced by a comment.

`python -m krn._internals.comments [--write] PATH...` reports every other comment, or removes it, and
`tests/conftest.py` refuses a session that finds one (owner, 2026-12-19: "remove all comments in general and just leave
TODO or FIXME")."""

import io
import logging
import re
import sys
import tokenize
from collections.abc import Sequence
from pathlib import Path

from .dataclass import value

LOG = logging.getLogger(__name__)
KEPT = re.compile(r"#\s*(TODO|FIXME)\b")


@value
class Comment:
    """One comment that is neither a `TODO` nor a `FIXME`, at a line and a column of its file."""

    path: Path
    line: int
    column: int
    text: str


def comments(path: Path) -> list[Comment]:
    """Every comment of `path` that is neither a `TODO` nor a `FIXME`."""
    tokens = tokenize.generate_tokens(io.StringIO(path.read_text()).readline)
    return [
        Comment(path=path, line=token.start[0], column=token.start[1], text=token.string)
        for token in tokens
        if token.type == tokenize.COMMENT and not KEPT.match(token.string)
    ]


def sources(tree: Path) -> list[Path]:
    """The Python files and stubs under `tree`, in order."""
    return sorted(path for suffix in ("*.py", "*.pyi") for path in tree.rglob(suffix))


def _stripped(path: Path, found: Sequence[Comment]) -> str:
    """`path` without the comments of `found`: a line that held only a comment goes with it."""
    lines = path.read_text().splitlines(keepends=True)
    for comment in found:
        line = lines[comment.line - 1]
        code = line[: comment.column].rstrip()
        lines[comment.line - 1] = code + line[len(line.rstrip("\r\n")) :] if code else ""
    return "".join(lines)


def main(*paths: Path, write: bool = False) -> None:
    """Report each comment under `paths` that is neither a `TODO` nor a `FIXME`; `--write` removes them."""
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    files = [p for path in paths for p in (sources(path) if path.is_dir() else [path])]
    found = {path: lines for path in files if (lines := comments(path))}
    for path, lines in found.items():
        if write:
            path.write_text(_stripped(path, lines))
        else:
            LOG.info("%s", "\n".join(f"{path}:{comment.line}: {comment.text}" for comment in lines))
    total = sum(map(len, found.values()))
    LOG.info("%d comments %s", total, "removed" if write else "found")
    if total and not write:
        raise SystemExit(1)


if __name__ == "__main__":
    import cyclopts

    APP = cyclopts.App(
        name="comments", help="Report, or with --write remove, every comment that is not a TODO or a FIXME."
    )
    APP.default(main)
    APP()
