import json
import re
from dataclasses import asdict
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from ..dataclass import value
from .model import Evidence, Level, Reproducibility, Result, Scope, Status, legal

if TYPE_CHECKING:
    from jsonschema.protocols import Validator

SCHEMA_FILE = Path(__file__).parents[1] / "receipts" / "schema.json"


def slug(text: str) -> str:
    """A file-name form of a machine or a case: `Apple M4 Pro` is `apple-m4-pro`."""
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


@value
class Environment:
    """The interpreter, source, workspace lock and krn configuration used to run a case."""

    python: str
    krn: str
    tree: str
    lock: str
    variables: tuple[tuple[str, str], ...] = ()  # recorded by older writers
    settings: str | None = None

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
    text the case ran from, an example file or a documentation block, and None for a test."""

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
    test: str = ""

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
    body = asdict(receipt)
    body.update(schema=Receipt.schema, version=Receipt.version)
    if receipt.environment.settings is None:
        del body["environment"]["settings"]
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
    import jsonschema

    return jsonschema.Draft202012Validator(json.loads(SCHEMA_FILE.read_text()))


def validate(text: str) -> None:
    """Raise `jsonschema.ValidationError` when a receipt document does not match the schema. The schema checks the
    shape; `loads` checks the rules of the fields that relate to one another."""
    _validator().validate(json.loads(text))
