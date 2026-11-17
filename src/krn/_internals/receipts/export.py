"""Locate the receipts a run wrote in the lake, and export the ones that may leave the repository, with an index.

`locate` names the lake path of each receipt's run, and `export` validates every receipt and refuses any that is
invalid, unscoped or unlocated, listing each refusal and exiting 1. It runs by path, so it imports only the receipt
module: `mb run --env krn python krn/krn.py/src/krn/_internals/receipts/export.py export --from DIR --out DIR`.
"""

import json
import logging
import sys
from dataclasses import replace
from pathlib import Path
from typing import Annotated

import cyclopts
import jsonschema

from krn._internals.compat.receipt import Receipt, dumps, loads, slug, validate

APP = cyclopts.App(name="export", help=__doc__.splitlines()[0])
LOG = logging.getLogger(__name__)
INDEX_SCHEMA = "krn.receipt.index"


def _files(directory: Path) -> list[Path]:
    return sorted(directory.rglob("*.json"))


def _read(path: Path) -> Receipt:
    """The receipt of a file that validates against the schema and obeys the rules of `loads`."""
    text = path.read_text()
    validate(text)
    return loads(text)


@APP.command
def locate(
    *,
    from_: Annotated[Path, cyclopts.Parameter(name="--from", help="the directory the run wrote its receipts to")],
    at: Annotated[str, cyclopts.Parameter(help="the lake path the run was ingested to, relative to the lake root")],
) -> None:
    """Set the evidence location of every receipt under a directory to its path in the lake."""
    for path in _files(from_):
        location = f"{at.rstrip('/')}/{path.relative_to(from_).as_posix()}"
        path.write_text(dumps(replace(loads(path.read_text()), evidence_location=location)))
        LOG.info("located %s at %s", path, location)


@APP.command
def export(
    *,
    from_: Annotated[Path, cyclopts.Parameter(name="--from", help="the directory the run wrote its receipts to")],
    out: Annotated[
        Path,
        cyclopts.Parameter(
            help="the directory that receives receipts/; no default, so no run writes into a checkout by accident"
        ),
    ],
) -> None:
    """Write each valid, scoped and located receipt to `OUT/receipts/<case>.json`, and an index beside them."""
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    accepted: dict[str, Receipt] = {}
    refusals: list[str] = []
    for path in _files(from_):
        try:
            receipt = _read(path)
        except jsonschema.ValidationError as error:
            refusals.append(f"{path}: {error.message}")
            continue
        except ValueError as error:
            refusals.append(f"{path}: {error}")
            continue
        if (reason := _refusal(receipt)) is not None:
            refusals.append(f"{path}: {reason}")
        elif (name := slug(receipt.case)) in accepted:
            refusals.append(f"{path}: case '{receipt.case}' names the same file as another receipt")
        else:
            accepted[name] = receipt
    if refusals:
        for refusal in refusals:
            LOG.error("refused %s", refusal)
        raise SystemExit(1)
    folder = out / "receipts"
    folder.mkdir(parents=True, exist_ok=True)
    for name, receipt in accepted.items():
        (folder / f"{name}.json").write_text(dumps(receipt))
    (folder / "index.json").write_text(_index(accepted))
    LOG.info("exported %d receipts to %s", len(accepted), folder)


def _refusal(receipt: Receipt) -> str | None:
    if not receipt.scope.software:
        return f"case '{receipt.case}': scope.software is empty"
    if not receipt.evidence_location:
        return f"case '{receipt.case}': evidence_location is empty; ingest the run and run locate"
    return None


def _index(accepted: dict[str, Receipt]) -> str:
    """The index of the exported receipts: each case with its file, level, five fields and where its run lives."""
    entries = [
        {
            "case": receipt.case,
            "file": f"{name}.json",
            "level": receipt.level.value,
            "implementation": receipt.implementation.value,
            "evidence": receipt.evidence.value,
            "result": receipt.result.value,
            "reproducibility": receipt.reproducibility.value,
            "scope": receipt.scope.key(),
            "device": None if receipt.device is None else receipt.device.name,
            "evidence_location": receipt.evidence_location,
        }
        for name, receipt in sorted(accepted.items())
    ]
    return json.dumps({"schema": INDEX_SCHEMA, "version": 1, "receipts": entries}, indent=2, sort_keys=True) + "\n"


if __name__ == "__main__":
    APP()
