"""Evidence audit of the roadmap: each path, test and item id a page names, checked against the tree and item states."""

import logging
import re
import sys
from collections.abc import Iterator
from enum import StrEnum, auto
from functools import cache
from pathlib import Path
from typing import Annotated

import cyclopts

from krn._internals.dataclass import value

from .roadmap import FOLDER, HEADING, SECTION, STATE_OF_MARK, Item, Roadmap, State
from .snapshot import ROOT

LOG = logging.getLogger(__name__)
RoadmapOption = Annotated[Path, cyclopts.Parameter(help="roadmap folder to audit")]
MARK_OF = {state: mark for mark, state in STATE_OF_MARK.items()}
HOMES = frozenset({"examples", "helpers", "integration", "kernels", "properties", "typing"})
PARENTS = (ROOT, ROOT.parents[1], ROOT.parent)
EXTENSIONS = (".py", ".md", ".mdx", ".toml", ".json", ".ts", ".astro", ".svelte", ".jl", ".mojo", ".ini", ".yml", ".sh")
WORD = re.compile(r"`([^`]+)`")
PATH = re.compile(r"[\w.*+/-]+")
REF = re.compile(r"(?<![\w&])#([a-z][a-z0-9-]*[a-z0-9])")
NOTE = re.compile(r"^(?:Triage|Decision), ", re.MULTILINE)


class Severity(StrEnum):
    """An error fails the audit; a note is a planned or retired reference the round must still see."""

    ERROR = auto()
    NOTE = auto()


@value
class Finding:
    """One cited path or item id that the tree or the item's own state does not support."""

    file: str
    item: str
    mark: str
    field: str
    cited: str
    severity: Severity
    reason: str


def _files(folder: Path) -> dict[str, str]:
    """The roadmap file each item id is headed in, relative to the parent of the folder."""
    return {
        match["id"]: str(path.relative_to(folder.parent))
        for path in sorted(folder.rglob("*.md"))
        for line in path.read_text(encoding="utf-8").splitlines()
        if (match := HEADING.match(line))
    }


@cache
def _names() -> frozenset[str]:
    """Every file name under the krn.py root, so that a bare name such as `test_numerics.py` resolves."""
    return frozenset(path.name for path in ROOT.rglob("*") if path.is_file() and "__pycache__" not in path.parts)


def _path(word: str) -> str | None:
    """The tree path a backticked word names, or None for a command, a URL, a host or lake path, or a Python name."""
    word = re.sub(r"(?:::|:\d).*$", "", word).rstrip(".,;)")
    if " " in word or "://" in word or word.startswith(("/", "~", "evidence/", "$")) or not PATH.fullmatch(word):
        return None
    if "/" in word or word.endswith(EXTENSIONS):
        return word.removeprefix("krn/krn.py/")
    return None


def _exists(path: str) -> bool:
    if "/" not in path and path in _names():
        return True
    return any(any(base.glob(path)) if "*" in path else (base / path).exists() for base in PARENTS)


def _removed(path: str) -> bool:
    """A test under a folder the three test homes and the fixture folders do not include (rule 28)."""
    parts = path.split("/")
    return parts[0] == "tests" and len(parts) >= 2 and "." not in parts[1] and parts[1] not in HOMES


def _texts(item: Item) -> Iterator[tuple[str, str]]:
    """The Files line, then each body section; Triage and Decision notes are skipped, being newer and citing history."""
    yield "Files", item.value("Files")
    body = NOTE.split(item.text, maxsplit=1)[0]
    marks = [(0, "text")] + [(match.start(), match[1]) for match in SECTION.finditer(body)]
    ends = [start for start, _ in marks[1:]] + [len(body)]
    for (start, label), end in zip(marks, ends, strict=True):
        yield label, body[start:end]


def _path_findings(text: str, state: State) -> Iterator[tuple[str, Severity, str]]:
    tokens = (token for span in WORD.findall(text) for token in span.split())
    for word in dict.fromkeys(filter(None, map(_path, tokens))):
        if _removed(word):
            severity = Severity.NOTE if state is State.RETIRED else Severity.ERROR
            yield word, severity, "outside the test homes examples, integration and properties (rule 28)"
        elif not _exists(word):
            severity = Severity.ERROR if state is State.ACCEPTED else Severity.NOTE
            yield word, severity, "missing: no such path in the tree"


def _ref_findings(
    refs: Iterator[str], state: State, roadmap: Roadmap, *, dependency: bool
) -> Iterator[tuple[str, Severity, str]]:
    """A retired id is an error; an unknown id is one in Depends, and a note in prose, where it may be a page anchor."""
    for ref in dict.fromkeys(refs):
        target = roadmap.items.get(ref)
        if target is not None and target.state is not State.RETIRED:
            continue
        if target is not None:
            severity, reason = Severity.ERROR, "names a retired item"
        else:
            severity, reason = (Severity.ERROR if dependency else Severity.NOTE), "unknown item id"
        yield f"#{ref}", Severity.NOTE if state is State.RETIRED else severity, reason


def _findings(roadmap: Roadmap, files: dict[str, str]) -> Iterator[Finding]:
    for item in roadmap.items.values():
        place = {"file": files.get(item.id, "?"), "item": item.id, "mark": MARK_OF[item.state]}
        for field, text in _texts(item):
            found = [*_path_findings(text, item.state)]
            if field != "Files":
                prose = WORD.sub(" ", text)
                found += _ref_findings(iter(REF.findall(prose)), item.state, roadmap, dependency=False)
            for cited, severity, reason in found:
                yield Finding(**place, field=field, cited=cited, severity=severity, reason=reason)
        for cited, severity, reason in _ref_findings(iter(item.depends), item.state, roadmap, dependency=True):
            yield Finding(**place, field="Depends", cited=cited, severity=severity, reason=reason)


def audit_roadmap(*, roadmap: RoadmapOption = FOLDER) -> None:
    """Print each path, test and item id the roadmap cites that the tree or the item's state does not support.

    Exit 1 when a finding is an error: an accepted item citing missing proof, a test outside the test homes, or a
    retired item or unknown dependency. Planned paths of open items are notes.
    """
    loaded = Roadmap.load(roadmap)
    found = list(_findings(loaded, _files(roadmap)))
    current = None
    for finding in found:
        if finding.file != current:
            sys.stdout.write(f"{finding.file}\n")
            current = finding.file
        sys.stdout.write(
            f"  {finding.item} [{finding.mark}] {finding.field} {finding.severity}: {finding.reason}: {finding.cited}\n"
        )
    errors = sum(finding.severity is Severity.ERROR for finding in found)
    LOG.info("%d items audited: %d errors, %d notes", len(loaded.items), errors, len(found) - errors)
    if errors:
        raise SystemExit(1)
