"""Feature reviews as checkable tables: one row per leaf with its traces and conclusion, approved leaf by leaf."""

import hashlib
import logging
import sys
from datetime import UTC, datetime
from enum import StrEnum, auto
from pathlib import Path
from typing import Annotated

import cyclopts

from krn._internals.dataclass import value

from .brief import EVIDENCE, EvidenceOption
from .coordinator import LEDGER, LedgerOption, Refusal, RoadmapOption
from .ledger import Event, Kind, Ledger
from .roadmap import FOLDER, Item, Roadmap

LOG = logging.getLogger(__name__)
COLUMNS = ("id", "parent contracts", "success trace", "failure trace", "unresolved", "conclusion")
TRACES = ("success trace", "failure trace")
EMPTY_CELLS = "|  |  |  |  |"


class Conclusion(StrEnum):
    """What the reviewer concludes about one leaf."""

    APPROVE = auto()
    CHANGES = auto()
    BLOCKED = auto()


def _rows(text: str) -> list[dict[str, str]]:
    """The data rows of the review table in `text`, each keyed by its column; the header and separator are skipped."""
    rows = []
    for line in text.splitlines():
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if cells[0] in {"id", ""} or set("".join(cells)) <= {"-"}:
            continue
        rows.append({column: cell for column, cell in zip(COLUMNS, cells, strict=False)})
    return rows


@value
class Reviews:
    """The review of one feature's leaves: the table written for the lead, and the check that accepts it."""

    roadmap: Roadmap
    evidence: Path = EVIDENCE

    def feature(self, task: str) -> Item:
        item = self.roadmap.items.get(task)
        if item is None or not item.children:
            raise Refusal(f"{task} is not a feature with leaves")
        return item

    def leaves(self, feature: Item) -> list[Item]:
        return [each for each in feature.walk() if not each.children and each is not feature]

    def write(self, feature: Item) -> Path:
        """Write the next review table of the feature into its review folder and return its path."""
        folder = self.evidence / feature.id / "review"
        number = 1 + sum(1 for each in folder.iterdir() if each.is_dir()) if folder.exists() else 1
        target = folder / str(number) / "review.md"
        target.parent.mkdir(parents=True)
        lines = [
            f"# Review of feature #{feature.id}",
            "",
            "Trace one successful input and one failure through each leaf, then fill its row.",
            "",
            f"| {' | '.join(COLUMNS)} |",
            "| " + " | ".join("---" for _ in COLUMNS) + " |",
        ]
        lines += [f"| {leaf.id} | {self._parents(feature, leaf)} {EMPTY_CELLS}" for leaf in self.leaves(feature)]
        target.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return target

    def problems(self, feature: Item, text: str) -> list[str]:
        """Every reason the table in `text` cannot approve the feature's leaves; none means it can."""
        rows = {row.get("id", "").strip("`#"): row for row in _rows(text)}
        leaves = [leaf.id for leaf in self.leaves(feature)]
        problems = [f"leaf #{leaf} is missing from the review" for leaf in leaves if leaf not in rows]
        problems += [f"row #{each} is not a leaf of {feature.id}" for each in rows if each not in leaves]
        for leaf in leaves:
            row = rows.get(leaf)
            if row is None:
                continue
            problems += [f"leaf #{leaf} has an empty {trace}" for trace in TRACES if not row.get(trace)]
            conclusion = row.get("conclusion", "")
            if conclusion not in {each.value for each in Conclusion}:
                problems.append(f"leaf #{leaf} has conclusion {conclusion or 'empty'}; use approve, changes or blocked")
        return problems

    def _parents(self, feature: Item, leaf: Item) -> str:
        """The titles of the leaf's parent contracts, from the feature down to the nearest parent."""
        titles = []
        for each in list(self.roadmap.lineage(leaf))[1:]:
            titles.append(each.title.replace("|", "/"))
            if each.id == feature.id:
                break
        return " > ".join(reversed(titles))


def review_feature(
    task: Annotated[str, cyclopts.Parameter(help="id of the feature to review")],
    *,
    evidence: EvidenceOption = EVIDENCE,
    roadmap: RoadmapOption = FOLDER,
) -> None:
    """Write the review table of FEATURE with one row per leaf, and print its path."""
    reviews = Reviews(roadmap=Roadmap.load(roadmap), evidence=evidence)
    try:
        target = reviews.write(reviews.feature(task))
    except Refusal as refusal:
        LOG.error("%s", refusal)
        raise SystemExit(1) from refusal
    sys.stdout.write(f"{target}\n")


def accept_review(
    task: Annotated[str, cyclopts.Parameter(help="id of the feature the table reviews")],
    *,
    file: Annotated[Path, cyclopts.Parameter(help="the review.md the lead filled in")],
    ledger: LedgerOption = LEDGER,
    roadmap: RoadmapOption = FOLDER,
) -> None:
    """Approve exactly the leaves of FEATURE in `--file`, recording its digest; exit 1 listing every gap instead."""
    reviews = Reviews(roadmap=Roadmap.load(roadmap))
    try:
        feature = reviews.feature(task)
    except Refusal as refusal:
        LOG.error("%s", refusal)
        raise SystemExit(1) from refusal
    text = file.read_text(encoding="utf-8")
    if problems := reviews.problems(feature, text):
        for problem in problems:
            LOG.error("%s", problem)
        raise SystemExit(1)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    leaves = [leaf.id for leaf in reviews.leaves(feature)]
    record = Ledger(path=ledger)
    with record.exclusive():
        record.append(
            Event(
                at=datetime.now(UTC).isoformat(timespec="seconds"),
                kind=Kind.REVIEWED,
                task=feature.id,
                attempt=f"review.{feature.id}.{digest[:8]}",
                data={"digest": digest, "file": str(file), "leaves": leaves},
            )
        )
    sys.stdout.write(f"approves exactly these leaves and nothing else: {', '.join(leaves)}\n")
