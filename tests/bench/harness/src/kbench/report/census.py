"""The token census: every version file of the examples root counted once, with no run, as the token rows the report
joins to the benchmark rows by source_sha256 and language. A count is a property of a version's source, so the census
runs on any machine whose tokenizers are cached, whichever languages that machine can run.
"""

import logging
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import cyclopts

from .. import languages
from ..common import is_version
from ..records import TokenRow, source_sha256, write_json
from ..tokens import Size, measure, size_geomean
from .lake import ReportError

LOG = logging.getLogger(__name__)


def write_census(
    examples: Annotated[Path, cyclopts.Parameter(help="the examples root whose folders hold the version files")],
    out: Annotated[Path, cyclopts.Parameter(help="the directory the census file, named for its UTC time, goes to")],
) -> None:
    """Count every version file under `examples` and write its token rows to a new `tokens-<UTC time>.json` in `out`.
    Run it from the workspace root, where the paths resolve. It writes nothing when the tokenizers cannot count."""
    stamp = datetime.now(UTC)
    versions = sorted(path for path in examples.glob("*/*") if is_version(path))
    rows = [_row(path, stamp.isoformat(timespec="seconds")) for path in versions]
    if not rows:
        raise ReportError(f"no version files under {examples}, so no census is written")
    if (unavailable := next((row.tokens_unavailable for row in rows if row.tokens_unavailable), None)) is not None:
        raise ReportError(f"the tokenizers cannot count, so no census is written: {unavailable}")
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"tokens-{stamp.strftime('%Y%m%dT%H%M%SZ')}.json"
    write_json(rows, target)
    LOG.info("wrote %d token rows to %s", len(rows), target)


def _row(path: Path, measured_at: str) -> TokenRow:
    language = languages.language_of(path)
    counted = measure(path)
    kernel, implementation = counted.kernel, counted.implementation
    return TokenRow(
        example=path.parent.name,
        kind=languages.get(language).kind,
        language=language,
        measured_at=measured_at,
        source_sha256=source_sha256(path),
        tokens_deepseek_implementation=_part(implementation, lambda size: size.deepseek),
        tokens_deepseek_kernel=_part(kernel, lambda size: size.deepseek),
        tokens_implementation=size_geomean(implementation),
        tokens_kernel=size_geomean(kernel),
        tokens_kimi_implementation=_part(implementation, lambda size: size.kimi),
        tokens_kimi_kernel=_part(kernel, lambda size: size.kimi),
        lines_implementation=_part(implementation, lambda size: size.lines),
        lines_kernel=_part(kernel, lambda size: size.lines),
        tokens_lexical=counted.lexical,
        tokens_unavailable=counted.unavailable,
        tokens_zstd=counted.zstd_bytes,
    )


def _part[T](size: Size | None, pick: Callable[[Size], T]) -> T | None:
    """One count of a text's size, None where the text was not counted."""
    return None if size is None else pick(size)
