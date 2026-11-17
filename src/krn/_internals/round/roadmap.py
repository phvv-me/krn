"""The roadmap folder as the round reads it: each item's state, dependencies and writable paths, from its headings."""

import re
from collections.abc import Iterator
from dataclasses import replace
from enum import StrEnum, auto
from functools import cached_property
from pathlib import Path

from krn._internals.dataclass import value

from .snapshot import ROOT

FOLDER = ROOT / "roadmap"
HEADING = re.compile(
    r"^(?P<marks>#{1,6}) \[(?P<mark>[ ~!x-])\] (?P<title>.+?) \{#(?P<id>[^\s}]+)(?: \.(?P<badge>[a-z]+))?\}$"
)
META = re.compile(r"^(?P<key>Gate|Depends|Files|Refs|Evidence): (?P<value>.+)$")
LINK = re.compile(r"^\d+\. \[[^\]]+\]\((?P<path>[^)]+\.md)\)$")
PATH = re.compile(r"[\w.*/-]+")
SECTION = re.compile(r"^\*\*(Do|Needs|Deliver|Check)\.\*\*", re.MULTILINE)


def paths(text: str) -> tuple[str, ...]:
    """The path-shaped backticked words of `text`: each has a slash or a dot and no other character than a path has."""
    return tuple(
        word for word in re.findall(r"`([^`]+)`", text) if PATH.fullmatch(word) and ("/" in word or "." in word)
    )


class State(StrEnum):
    """The mark of a roadmap item: `[ ]`, `[~]`, `[!]`, `[x]` or `[-]` (retired, its premise is gone)."""

    OPEN = auto()
    ACTIVE = auto()
    BLOCKED = auto()
    ACCEPTED = auto()
    RETIRED = auto()


STATE_OF_MARK = {
    " ": State.OPEN,
    "~": State.ACTIVE,
    "!": State.BLOCKED,
    "x": State.ACCEPTED,
    "-": State.RETIRED,
}
SETTLED = frozenset({State.ACCEPTED, State.RETIRED})


@value
class Item:
    """One milestone, feature or task: its id, mark, badge, its `Key: value` lines and its children."""

    id: str
    state: State
    badge: str | None
    meta: dict[str, str]
    children: tuple[Item, ...]
    title: str = ""
    text: str = ""

    def value(self, key: str) -> str:
        return self.meta.get(key, "")

    @cached_property
    def depends(self) -> tuple[str, ...]:
        return tuple(re.findall(r"#([^\s,]+)", self.value("Depends")))

    @cached_property
    def sections(self) -> dict[str, str]:
        """The Do, Needs, Deliver and Check paragraphs of the text, each verbatim through the next one."""
        starts = [(match[1], match.start()) for match in SECTION.finditer(self.text)]
        ends = [start for _, start in starts[1:]] + [len(self.text)]
        return {label: self.text[start:end].strip() for (label, start), end in zip(starts, ends, strict=True)}

    def walk(self) -> Iterator[Item]:
        yield self
        for child in self.children:
            yield from child.walk()


def _blocks(lines: list[str]) -> list[tuple[re.Match[str], list[str]]]:
    """Each item heading with the lines under it; headings inside code fences are text."""
    blocks: list[tuple[re.Match[str], list[str]]] = []
    fenced = False
    for line in lines:
        fenced ^= line.startswith("```")
        if not fenced and (match := HEADING.match(line)):
            blocks.append((match, []))
        elif blocks:
            blocks[-1][1].append(line)
    return blocks


def _item(heading: re.Match[str], body: list[str], children: tuple[Item, ...]) -> Item:
    meta, rest = {}, list(body)
    while rest and (match := META.match(rest[0])):
        meta[match["key"]] = match["value"]
        rest.pop(0)
    return Item(
        id=heading["id"],
        state=STATE_OF_MARK[heading["mark"]],
        badge=heading["badge"],
        meta=meta,
        children=children,
        title=heading["title"],
        text="\n".join(rest).strip(),
    )


def _trees(lines: list[str]) -> tuple[Item, ...]:
    """The heading trees of one file: a heading's children are the deeper headings that follow it."""
    blocks = _blocks(lines)

    def build(at: int) -> tuple[Item, int]:
        heading, body = blocks[at]
        level, children, at = len(heading["marks"]), [], at + 1
        while at < len(blocks) and len(blocks[at][0]["marks"]) > level:
            child, at = build(at)
            children.append(child)
        return _item(heading, body, tuple(children)), at

    roots, at = [], 0
    while at < len(blocks):
        root, at = build(at)
        roots.append(root)
    return tuple(roots)


def _milestone(readme: Path) -> Item:
    """A milestone README: its `#` item, then the feature files its `## Features` list links, in order."""
    lines = readme.read_text(encoding="utf-8").splitlines()
    split = lines.index("## Features")
    (root,) = _trees(lines[:split])
    features = tuple(
        feature
        for line in lines[split + 1 :]
        if (link := LINK.match(line))
        for feature in _trees((readme.parent / link["path"]).read_text(encoding="utf-8").splitlines())
    )
    return replace(root, children=features)


@value
class Roadmap:
    """The milestone trees in review order; an item inherits the Depends and Files of its ancestors."""

    milestones: tuple[Item, ...]
    folder: Path = FOLDER

    @classmethod
    def load(cls, folder: Path = FOLDER) -> Roadmap:
        lines = (folder / "README.md").read_text(encoding="utf-8").splitlines()
        links = [match for line in lines[lines.index("## Milestones") :] if (match := LINK.match(line))]
        return cls(milestones=tuple(_milestone(folder / match["path"]) for match in links), folder=folder)

    @cached_property
    def items(self) -> dict[str, Item]:
        return {item.id: item for root in self.milestones for item in root.walk()}

    @cached_property
    def parents(self) -> dict[str, Item]:
        return {child.id: item for item in self.items.values() for child in item.children}

    def files(self, item: Item) -> tuple[str, ...]:
        """The path-shaped backticked words of the nearest `Files:` line, the item's own or its feature's."""
        return paths(next((each.value("Files") for each in self.lineage(item) if each.value("Files")), ""))

    def context(self, item: Item) -> str:
        """The contracts above the item, milestone first: each ancestor's title, id and own text."""
        ancestors = list(self.lineage(item))[1:]
        return "\n\n".join(f"{each.title} {{#{each.id}}}\n{each.text}" for each in reversed(ancestors))

    def ready(self) -> list[Item]:
        """Open leaves whose own and ancestors' dependencies are accepted or retired, in roadmap order.

        A `review` item also waits for every other leaf of its milestone, since reviewing the milestone is its task.
        """
        return [item for item in self.items.values() if self._ready(item)]

    def lineage(self, item: Item) -> Iterator[Item]:
        """The item, then its ancestors from the nearest to the milestone."""
        yield item
        if parent := self.parents.get(item.id):
            yield from self.lineage(parent)

    def _ready(self, item: Item) -> bool:
        if item.state is not State.OPEN or item.children:
            return False
        lineage = list(self.lineage(item))
        if any(each.state is State.RETIRED for each in lineage):
            return False
        dependencies = [dep for each in lineage for dep in each.depends]
        if not all(dep in self.items and self.items[dep].state in SETTLED for dep in dependencies):
            return False
        if item.badge != "review":
            return True
        return all(leaf.state in SETTLED for leaf in lineage[-1].walk() if not leaf.children and leaf is not item)
