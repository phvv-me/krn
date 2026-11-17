"""Read an example notebook as the spec and the harness need it: its first markdown cell is the docstring a script would
carry, and its code cells, in order, are the source. The notebook is JSON, so no notebook library is imported."""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from krn._internals.dataclass import value

type Json = str | int | float | bool | Sequence[Json] | Mapping[str, Json] | None


@value
class Notebook:
    """The header and the source of an example notebook."""

    docstring: str
    source: str


def read(path: Path) -> Notebook:
    """The notebook at `path`, whose first cell must be a markdown header: its title heading is dropped, so the title
    reads as a docstring's first line."""
    cells: list[Mapping[str, Json]] = json.loads(path.read_text())["cells"]
    if cells[0]["cell_type"] != "markdown":
        raise ValueError(f"{path.name} must begin with a markdown cell holding its header")
    title, _, rest = _text(cells[0]).partition("\n")
    code = [_text(cell).rstrip() for cell in cells if cell["cell_type"] == "code"]
    return Notebook(docstring=f"{title.removeprefix('# ')}\n{rest}", source="\n\n".join(code) + "\n")


def _text(cell: Mapping[str, Json]) -> str:
    source = cell["source"]
    return "".join(str(line) for line in source) if isinstance(source, list) else str(source)
