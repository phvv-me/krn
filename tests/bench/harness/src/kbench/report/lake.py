"""Reads of the lake for the generated pages: `mb data query` runs an SQL file from the workspace root."""

import csv
import subprocess
from pathlib import Path


class ReportError(RuntimeError):
    """An input the lake does not give, so no page is written."""


def query(sql: Path, scratch: Path, workspace: Path) -> list[dict[str, str]]:
    """The rows of an SQL file run from `workspace`, exported as CSV to scratch by `mb data query`."""
    scratch.parent.mkdir(parents=True, exist_ok=True)
    scratch.unlink(missing_ok=True)
    command = ["mb", "data", "query", "--file", str(sql), "--timeout", "60", "--out", str(scratch)]
    completed = subprocess.run(command, cwd=workspace, capture_output=True, text=True, timeout=180, check=False)
    if completed.returncode != 0:
        raise ReportError(f"mb data query failed: {completed.stderr.strip()}")
    with scratch.open(newline="") as handle:
        return list(csv.DictReader(handle))
