"""The site-facing views of the matrix: a summary and one shard per target, so no reader loads the whole matrix."""

import json
from collections.abc import Mapping

from .model import VERSION, Matrix, Support


def views(matrix: Matrix) -> dict[str, str]:
    """Each view's path under the data folder, with its JSON text: `summary.json` (counts per target and device runs)
    and `targets/<arch>.json` (the cell of every feature on that target)."""
    summary = {
        "schema": "krn.compat.summary",
        "version": VERSION,
        "features": len(matrix.features),
        "targets": {
            arch: {"|".join(map(str, key)): count for key, count in sorted(counts.items())}
            for arch, counts in matrix.counts().items()
        },
        "device_runs": matrix.device_runs(),
    }
    out = {"summary.json": _json(summary)}
    for target in matrix.targets:
        cells = {
            feature_id: _cell(row[target.arch])
            for feature_id, row in sorted(matrix.cells.items())
            if target.arch in row
        }
        out[f"targets/{target.arch}.json"] = _json(
            {"schema": "krn.compat.target", "version": VERSION, "arch": target.arch, "cells": cells}
        )
    return out


def _cell(support: Support) -> dict[str, str | int]:
    cell: dict[str, str | int] = {
        "implementation": str(support.status),
        "evidence": str(support.evidence),
        "result": str(support.result),
        "reproducibility": str(support.reproducibility),
        "measured": len(support.measured),
    }
    if support.note:
        cell["note"] = support.note
    if support.instead:
        cell["instead"] = support.instead
    return cell


type JSON = str | int | Mapping[str, JSON]


def _json(document: Mapping[str, JSON]) -> str:
    return json.dumps(document, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
