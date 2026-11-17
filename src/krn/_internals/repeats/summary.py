"""The distinct outputs and per-element mismatch frequencies of repeats of one kind."""

import hashlib
from collections import Counter
from collections.abc import Sequence

import numpy as np

from krn._internals.dataclass import value

from .distinct import DistinctOutput
from .kinds import RepeatKind


@value
class RepeatSummary:
    """What the repeats of one kind produced.

    distinct: each output pattern, most frequent first; equal counts keep their first appearance.
    mismatch: per element in C order, the fraction of repeats whose bits differ from the modal output.
    any_mismatch: the fraction of repeats whose output differs from the modal output in some element.
    """

    kind: RepeatKind
    runs: int
    shape: tuple[int, ...]
    distinct: tuple[DistinctOutput, ...]
    mismatch: tuple[float, ...]
    any_mismatch: float


def summarize(kind: RepeatKind, outputs: Sequence[np.ndarray]) -> RepeatSummary:
    """Summarize the outputs of repeats of one kind, which must share one shape and dtype.

    The modal output is the reference, so a mismatch is a repeat that disagrees with what the kind most often produced.
    Comparison is bitwise: -0.0 differs from 0.0, and NaNs with different payloads differ.
    """
    if not outputs:
        raise ValueError("a summary needs at least one repeat")
    first = outputs[0]
    if any(output.shape != first.shape or output.dtype != first.dtype for output in outputs):
        raise ValueError("repeats of one kind must share one shape and dtype")
    rows = np.stack(outputs).reshape(len(outputs), -1).view(np.uint8)
    patterns = Counter(row.tobytes() for row in rows)
    modal = np.frombuffer(patterns.most_common(1)[0][0], dtype=np.uint8)
    differs = (rows != modal).reshape(len(outputs), first.size, first.dtype.itemsize).any(axis=2)
    return RepeatSummary(
        kind=kind,
        runs=len(outputs),
        shape=first.shape,
        distinct=tuple(
            DistinctOutput(digest=hashlib.sha256(pattern).hexdigest(), count=count)
            for pattern, count in patterns.most_common()
        ),
        mismatch=tuple(float(share) for share in differs.mean(axis=0)),
        any_mismatch=float(differs.any(axis=1).mean()),
    )
