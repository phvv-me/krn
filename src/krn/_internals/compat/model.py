"""The compatibility matrix as data: features, targets, and the support of each feature on each target.

A cell has four fields that do not imply one another: its implementation (`status`), the evidence behind it, the result
of what ran, and the reproducibility of its bits. `legal` is the one rule that joins evidence and result. The JSON form
is sorted and versioned, so a regenerated file differs only where a cell changed.
"""

import json
from collections.abc import Mapping
from dataclasses import asdict, field
from enum import StrEnum, auto
from hashlib import sha256

from krn._internals.artifacts import JsonValue
from krn._internals.dataclass import value

from .requires import Requires

SCHEMA = "krn.compat.matrix"
VERSION = 5  # 4 carried the levels krn no longer has; a v4 file is rejected by version, not misread


class Status(StrEnum):
    NATIVE = auto()  # one hardware instruction or library call
    COMPOSED = auto()  # a software sequence: correct everywhere, with a cost
    REFUSED = auto()  # the target cannot compile it; the note is the reason and `instead` the alternative
    UNKNOWN = auto()  # not analyzed, or analyzed to an error krn does not classify as a refusal


class Evidence(StrEnum):
    DECLARED = auto()  # a document or a table says so, and nothing ran it
    COMPILE_TESTED = auto()  # krn captured and emitted it for this target, and the vendor compiler accepted it
    DEVICE_TESTED = auto()  # it executed on the named device


class Result(StrEnum):
    PASS = auto()  # what ran agreed with what was expected
    FAIL = auto()  # what ran did not agree
    SKIP = auto()  # an optional lane was not run
    EXPECTED_FAILURE = auto()  # a documented refusal, raised as documented
    UNAVAILABLE = auto()  # a required device or tool is absent
    UNKNOWN = auto()  # never run


class Reproducibility(StrEnum):
    NATIVE = auto()  # the target's own arithmetic, with no promise about its bits
    REPEATABLE = auto()  # identical bits for identical input bits under a declared envelope
    PORTABLE = auto()  # identical bits across a named set of targets, operations and dtypes
    UNKNOWN = auto()  # not decided


class Level(StrEnum):
    """How far a case ran. The examples and the receipts name the same levels."""

    INSPECT = auto()  # read from a document or a table, nothing compiled
    CAPTURE = auto()  # captured and emitted for a target
    DEVICE = auto()  # an accelerator

    def evidence(self) -> Evidence:
        match self:
            case Level.INSPECT:
                return Evidence.DECLARED
            case Level.CAPTURE:
                return Evidence.COMPILE_TESTED
            case Level.DEVICE:
                return Evidence.DEVICE_TESTED


RAN = frozenset({Result.PASS, Result.FAIL, Result.EXPECTED_FAILURE})


def legal(evidence: Evidence, result: Result) -> bool:
    """Whether a result may stand with this evidence. A result of nothing run (SKIP, UNAVAILABLE, UNKNOWN) goes only
    with DECLARED, so a skip or an absent device never raises evidence. Any other result says something ran, and a
    DECLARED one is an inspection of a claim."""
    return result in RAN or evidence is Evidence.DECLARED


ANALYSIS = frozenset({Evidence.DECLARED, Evidence.COMPILE_TESTED})


@value
class Scope:
    """The envelope one run is read inside: its feature, dtypes, shape and layout limits, memory scope and arithmetic
    policy, the architecture, the software it ran with and the machine. A result holds only inside its scope.

    `software` holds (name, version) pairs: krn and its tree digest, the toolkit, driver, OS and Python. `key` is the
    sha256 of the canonical JSON, so two runs share a key exactly when every field is equal.
    """

    feature: str
    dtypes: tuple[str, ...]
    envelope: str
    memory: str
    policy: str
    arch: str
    software: tuple[tuple[str, str], ...]
    machine: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "dtypes", tuple(self.dtypes))
        object.__setattr__(self, "software", tuple(tuple(pair) for pair in self.software))

    def key(self) -> str:
        return sha256(json.dumps(asdict(self), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@value
class Run:
    """A hardware run that matched its independent reference inside `scope`, and the tolerance it checked."""

    scope: Scope
    tolerance: str


@value
class Support:
    """What one feature does on one target. `length` is the estimated instruction count of a COMPOSED sequence.

    `evidence` is the analysis level of the cell, DECLARED or COMPILE_TESTED, and never a device result. Device runs sit
    in `measured` and are read through `at(scope)`, so one run is DEVICE_TESTED for its own scope and nowhere else.
    """

    status: Status
    evidence: Evidence
    result: Result
    reproducibility: Reproducibility = Reproducibility.UNKNOWN
    note: str = ""
    instead: str = ""
    requires: Requires | None = None
    length: int | None = None
    measured: tuple[Run, ...] = ()

    def __post_init__(self) -> None:
        if self.evidence not in ANALYSIS:
            raise ValueError(
                "a cell's evidence is its analysis level; device runs sit in measured and are read through at(scope)"
            )
        if self.status is Status.REFUSED and not (self.note and self.instead):
            raise ValueError("a REFUSED cell names its reason and an alternative")
        if self.status is Status.REFUSED and self.result is Result.PASS:
            raise ValueError("a REFUSED cell never has a PASS result")
        if not legal(self.evidence, self.result):
            raise ValueError(
                f"({self.evidence}, {self.result}) is illegal: a result of nothing run cannot carry {self.evidence} "
                "evidence"
            )
        if self.length is not None and self.status is not Status.COMPOSED:
            raise ValueError(f"only a COMPOSED cell has a length, got {self.status}")

    def at(self, scope: Scope) -> Evidence:
        """DEVICE_TESTED when a run matched this exact scope, else the analysis level of the cell."""
        key = scope.key()
        if any(run.scope.key() == key for run in self.measured):
            return Evidence.DEVICE_TESTED
        return self.evidence


@value
class Feature:
    """A row: a catalog intrinsic, a general function on one operand type, or a number type's operation.

    `id` is unique: the name, with the operand type in brackets when one row per type exists. `doc` is the first line of
    the docstring, or the note that says what the row stands for.
    """

    id: str
    module: str
    group: str
    name: str
    signature: str = ""
    doc: str = ""


@value
class Hardware:
    """A column: a target with its vendor and the family that decides what it has."""

    arch: str
    vendor: str
    family: str


@value
class Matrix:
    """Features and targets in the order the JSON keeps them, and the cells by feature id, then target arch."""

    features: tuple[Feature, ...]
    targets: tuple[Hardware, ...]
    cells: Mapping[str, Mapping[str, Support]]
    generated_from: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        ids = [feature.id for feature in self.features]
        if len(set(ids)) != len(ids):
            raise ValueError("feature ids are not unique")
        arches = {target.arch for target in self.targets}
        for feature_id, row in self.cells.items():
            if feature_id not in ids or not set(row) <= arches:
                raise ValueError(f"cell row {feature_id} names an unknown feature or target")

    def counts(self) -> dict[str, dict[tuple[Status, Evidence, Result], int]]:
        """How many cells of each target have each (status, analysis level, result) triple: `counts()[arch][triple]`. An
        UNKNOWN status, or an UNKNOWN or UNAVAILABLE result, is a key of its own, never folded into REFUSED or FAIL."""
        out: dict[str, dict[tuple[Status, Evidence, Result], int]] = {target.arch: {} for target in self.targets}
        for row in self.cells.values():
            for arch, support in row.items():
                bucket = out[arch]
                key = (support.status, support.evidence, support.result)
                bucket[key] = bucket.get(key, 0) + 1
        return out

    def device_runs(self) -> dict[str, int]:
        """How many matched device runs each target has, over all its cells: `device_runs()[arch]`."""
        out = {target.arch: 0 for target in self.targets}
        for row in self.cells.values():
            for arch, support in row.items():
                out[arch] += len(support.measured)
        return out


def _support_json(
    support: Support, alternatives: Mapping[str, int], requirements: Mapping[Requires, int]
) -> dict[str, JsonValue]:
    fields = {
        "implementation": support.status.value,
        "evidence": support.evidence.value,
        "result": support.result.value,
        "reproducibility": support.reproducibility.value,
        "note": support.note,
        "instead": alternatives.get(support.instead),
        "requires": requirements.get(support.requires) if support.requires else None,
        "length": support.length,
        "measured": [asdict(run) for run in support.measured] or None,
    }
    return {key: value for key, value in fields.items() if value not in ("", None)}


def _requires_json(requires: Requires) -> dict[str, str]:
    """The facts that are set, and their one-line summary for the page, which `loads` does not read back."""
    facts = {key: value for key, value in asdict(requires).items() if value}
    return {**facts, "summary": requires.summary()}


def _requires_from(item: Mapping[str, str]) -> Requires:
    return Requires(**{key: value for key, value in item.items() if key != "summary"})


def dumps(matrix: Matrix) -> str:
    """The matrix as JSON, one feature per line. Each distinct alternative and each requirement is stored once, in the
    head, and a cell refers to it by index. The same matrix always gives the same bytes."""
    supports = [s for row in matrix.cells.values() for s in row.values()]
    alternatives = sorted({s.instead for s in supports if s.instead})
    requirements = sorted({s.requires for s in supports if s.requires}, key=lambda r: json.dumps(_requires_json(r)))
    index = {text: number for number, text in enumerate(alternatives)}
    requirement_index = {requires: number for number, requires in enumerate(requirements)}
    head = {
        "alternatives": alternatives,
        "generated_from": dict(sorted(matrix.generated_from.items())),
        "requirements": [_requires_json(r) for r in requirements],
        "schema": SCHEMA,
        "targets": [{"arch": t.arch, "family": t.family, "vendor": t.vendor} for t in matrix.targets],
        "version": VERSION,
    }
    features = [
        {"doc": f.doc, "group": f.group, "id": f.id, "module": f.module, "name": f.name, "signature": f.signature}
        for f in matrix.features
    ]
    lines = [
        f"{json.dumps(key)}: {json.dumps(value, ensure_ascii=False, sort_keys=True)}" for key, value in head.items()
    ]
    lines.append(
        '"features": [\n' + ",\n".join(json.dumps(f, ensure_ascii=False, sort_keys=True) for f in features) + "\n]"
    )
    rows = []
    for feature_id in sorted(matrix.cells):
        row = {
            arch: _support_json(matrix.cells[feature_id][arch], index, requirement_index)
            for arch in sorted(matrix.cells[feature_id])
        }
        rows.append(
            f"{json.dumps(feature_id)}: {json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(',', ':'))}"
        )
    lines.append('"cells": {\n' + ",\n".join(rows) + "\n}")
    return "{\n" + ",\n".join(lines) + "\n}\n"


def loads(text: str) -> Matrix:
    """The matrix of a JSON document written by `dumps`. A document of another schema or version is an error."""
    document = json.loads(text)
    if document.get("schema") != SCHEMA or document.get("version") != VERSION:
        raise ValueError(f"expected {SCHEMA} version {VERSION}, got {document.get('schema')} {document.get('version')}")
    alternatives = document["alternatives"]
    requirements = [_requires_from(item) for item in document["requirements"]]
    cells = {
        feature_id: {
            arch: Support(
                status=Status(item["implementation"]),
                evidence=Evidence(item["evidence"]),
                result=Result(item["result"]),
                reproducibility=Reproducibility(item["reproducibility"]),
                note=item.get("note", ""),
                instead=alternatives[item["instead"]] if "instead" in item else "",
                requires=requirements[item["requires"]] if "requires" in item else None,
                length=item.get("length"),
                measured=tuple(
                    Run(scope=Scope(**run["scope"]), tolerance=run["tolerance"]) for run in item.get("measured", ())
                ),
            )
            for arch, item in row.items()
        }
        for feature_id, row in document["cells"].items()
    }
    return Matrix(
        features=tuple(Feature(**row) for row in document["features"]),
        targets=tuple(Hardware(**row) for row in document["targets"]),
        cells=cells,
        generated_from=document["generated_from"],
    )
