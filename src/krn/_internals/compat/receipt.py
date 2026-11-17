"""The receipt: what one case ran, where, against what, and what it found. One shape serves every level, from an
inspection to a device run, and only a receipt that `validate` accepts and `Receipt` builds may leave the repository.

A receipt's evidence is its level's own (`Level.evidence()`), its result is legal with that evidence (`legal`), and its
device is the one the level names: none for inspect and capture, a GPU for device.
`dumps` writes canonical JSON that `validate` checks against `krn/_internals/receipts/schema.json`; `loads` reads it.
"""

import json
import re
from dataclasses import asdict
from functools import cache
from pathlib import Path
from typing import ClassVar

import jsonschema
from jsonschema.protocols import Validator

from krn._internals.dataclass import value

from .model import Evidence, Level, Reproducibility, Result, Scope, Status, legal

SCHEMA_FILE = Path(__file__).parents[1] / "receipts" / "schema.json"


def slug(text: str) -> str:
    """A file-name form of a machine or a case: `Apple M4 Pro` is `apple-m4-pro`."""
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


@value
class Environment:
    """What the run was built and run with: Python, krn and its source tree, the workspace lock, and the `KRN_*`
    variables that were set. Each is the digest or the value, so two runs share it exactly when built alike."""

    python: str
    krn: str
    tree: str
    lock: str
    variables: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "variables", tuple(tuple(pair) for pair in self.variables))


@value
class ReceiptDevice:
    """The device that ran a case, taken from the device object: its vendor and arch, its name, the token that keys it,
    its runtime ordinal and its driver. This is the receipt's view of `Adapter.token`."""

    vendor: str
    arch: str
    name: str
    identity: str
    ordinal: int | None
    driver: str


@value
class Receipt:
    """One case's record. `case` is the roadmap task id, the example path or the test node id; `content_sha256` is the
    text the case ran from, an example file or a documentation block, and None for a test. `oracle`, `metric` and
    `threshold` name the numerical claim (C3 and C4 of the example contract), and `observed` is the value it measured.
    `evidence_location` is the lake path of the ingested run, empty until `export.py locate` sets it. `exercised` is the
    feature ids the run touched (`exercise.touched` over its captured IR); `warnings` are the warnings it printed. A
    record fills a cell only when it passed, printed no warning and lists the cell's feature in `exercised`."""

    schema: ClassVar[str] = "krn.receipt"
    version: ClassVar[int] = 4

    case: str
    level: Level
    implementation: Status
    evidence: Evidence
    result: Result
    reproducibility: Reproducibility
    scope: Scope
    source_sha256: str
    environment: Environment
    device: ReceiptDevice | None = None
    ir_sha256: str | None = None
    content_sha256: str | None = None
    artifacts: tuple[tuple[str, str], ...] = ()
    command: tuple[str, ...] = ()
    oracle: str = ""
    metric: str = ""
    threshold: str = ""
    observed: float | None = None
    evidence_location: str = ""
    exercised: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    test: str = (
        ""  # the test node the case ran as, so one case id (`example-000`, `reconcile-mean`) can cover many tests
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "artifacts", tuple(tuple(pair) for pair in self.artifacts))
        object.__setattr__(self, "command", tuple(self.command))
        object.__setattr__(self, "exercised", tuple(self.exercised))
        object.__setattr__(self, "warnings", tuple(self.warnings))
        if self.evidence is not self.level.evidence():
            raise ValueError(f"level '{self.level}' gives {self.level.evidence()} evidence, not {self.evidence}")
        if not legal(self.evidence, self.result):
            raise ValueError(
                f"({self.evidence}, {self.result}) is illegal: a result of nothing run cannot carry evidence"
            )
        _check_device(self.level, self.device)


def _check_device(level: Level, device: ReceiptDevice | None) -> None:
    """The device a level needs: a GPU for device, and none for the other levels."""
    if level is Level.DEVICE:
        if device is None:
            raise ValueError("level 'device' needs the actual device")
        if device.vendor == "cpu":
            raise ValueError("level 'device' needs a GPU, got the host CPU of vendor 'cpu'")
    elif device is not None:
        raise ValueError(f"level '{level}' runs no device, got a device of vendor '{device.vendor}'")


def dumps(receipt: Receipt) -> str:
    """The receipt as canonical JSON: sorted keys, two-space indent, and the schema and version it was written under."""
    body = {"schema": Receipt.schema, "version": Receipt.version, **asdict(receipt)}
    return json.dumps(body, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def loads(text: str) -> Receipt:
    """The receipt of a JSON document written by `dumps`. Another schema or version is an error."""
    document = json.loads(text)
    if document.get("schema") != Receipt.schema or document.get("version") != Receipt.version:
        found = f"{document.get('schema')} {document.get('version')}"
        raise ValueError(f"expected {Receipt.schema} version {Receipt.version}, got {found}")
    device = document["device"]
    environment = document["environment"]
    return Receipt(
        case=document["case"],
        level=Level(document["level"]),
        implementation=Status(document["implementation"]),
        evidence=Evidence(document["evidence"]),
        result=Result(document["result"]),
        reproducibility=Reproducibility(document["reproducibility"]),
        scope=Scope(**document["scope"]),
        source_sha256=document["source_sha256"],
        environment=Environment(**environment),
        device=None if device is None else ReceiptDevice(**device),
        ir_sha256=document["ir_sha256"],
        content_sha256=document["content_sha256"],
        artifacts=document["artifacts"],
        command=document["command"],
        oracle=document["oracle"],
        metric=document["metric"],
        threshold=document["threshold"],
        observed=document["observed"],
        evidence_location=document["evidence_location"],
        exercised=document["exercised"],
        warnings=document["warnings"],
        test=document["test"],
    )


@cache
def _validator() -> Validator:
    return jsonschema.Draft202012Validator(json.loads(SCHEMA_FILE.read_text()))


def validate(text: str) -> None:
    """Raise `jsonschema.ValidationError` when a receipt document does not match the schema. The schema checks the
    shape; `loads` checks the rules of the fields that relate to one another."""
    _validator().validate(json.loads(text))
