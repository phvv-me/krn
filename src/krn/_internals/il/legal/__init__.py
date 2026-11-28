"""The legal stage: vendor nodes, and the rows that turn a planned kernel into one a target spells.

`legalize(kernel, context)` is the pass; it returns a kernel, or the `Dispatches` of a kernel with device barriers. The
rows of each target class are registered when their module is imported: `nv`, `apple` and `host` hold the vendor and CPU
forms, `matrix` the matrix unit, `pinned` the calls of `krn.lang.apple` and `krn.lang.nv`, and `fallback` the shuffles
every target can run. `TABLE` ranks them as `operation.resolve` ranks its rows and refuses a tie at registration.
`spells_directly(target)` answers the collectives pass whether a target has an instruction of its own for a node.
"""

from . import apple, fallback, host, matrix, nv, pinned
from .legalize import DIRECT, Legalize, Legalizer, legalize, spells_directly
from .table import TABLE, Key, Row, Site, Table, keep, refuse, row

__all__ = [
    "DIRECT",
    "TABLE",
    "Key",
    "Legalize",
    "Legalizer",
    "Row",
    "Site",
    "Table",
    "apple",
    "fallback",
    "host",
    "keep",
    "legalize",
    "matrix",
    "nv",
    "pinned",
    "refuse",
    "row",
    "spells_directly",
]
