"""The compatibility matrix: which features compile on which targets, as data.

`krn._internals.compat.analyze.analyze` builds a matrix from probes; `dumps` and `loads` write and read its JSON.
"""

from .model import (
    Evidence,
    Feature,
    Hardware,
    Level,
    Matrix,
    Reproducibility,
    Result,
    Run,
    Scope,
    Status,
    Support,
    dumps,
    legal,
    loads,
)
from .requires import Requires

__all__ = [
    "Evidence",
    "Feature",
    "Hardware",
    "Level",
    "Matrix",
    "Reproducibility",
    "Requires",
    "Result",
    "Run",
    "Scope",
    "Status",
    "Support",
    "dumps",
    "legal",
    "loads",
]
