import re
import sys
from collections.abc import Iterable
from contextlib import ExitStack
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbformat import NotebookNode

from . import example_launch, mirror

TRAILER = "_run.end()\n"
ANSI_COLOR = re.compile(r"\x1b\[[0-9;]*m")


class Run:
    """One notebook's run in its kernel: the level counts, and the card's device scope on a card row."""

    def __init__(self, *, hardware: bool, mirrored: bool, backend: str | None, target: str | None) -> None:
        example_launch.configured(hardware=hardware, backend=backend, target=target)
        self._scopes = ExitStack()
        self._counts = self._scopes.enter_context(example_launch.observing())
        self._device = self._scopes.enter_context(mirror.scope()) if mirrored else None

    def end(self) -> None:
        """Print the `observed:` line, and the `mirror:` line on a card row, then leave the scopes."""
        sys.stdout.write(example_launch.observed_line(self._counts))
        if self._device is not None:
            sys.stdout.write(mirror.launches_line(self._counts, self._device))
        self._scopes.close()


def read_notebook(path: Path) -> NotebookNode:
    """The notebook at `path` in format 4; nbformat returns a node for it, and anything else is a broken file."""
    notebook = nbformat.read(path, as_version=4)
    if not isinstance(notebook, NotebookNode):
        raise TypeError(f"{path} is not a notebook")
    return notebook


def main(path: Path, *, hardware: bool, mirrored: bool, backend: str | None, target: str | None) -> None:
    """Run the notebook at `path` in a fresh kernel and print its report. A failing cell ends the run with SystemExit,
    which names the cell, its error and its traceback."""
    prelude = (
        "from tests.helpers.notebook_run import Run\n"
        f"_run = Run(hardware={hardware!r}, mirrored={mirrored!r}, backend={backend!r}, target={target!r})"
    )
    cells = [cell for cell in read_notebook(path).cells if cell.cell_type == "code"]
    run = nbformat.v4.new_notebook(
        cells=[nbformat.v4.new_code_cell(prelude), *cells, nbformat.v4.new_code_cell(TRAILER)]
    )
    client = NotebookClient(
        run, timeout=300, kernel_name="python3", allow_errors=True, resources={"metadata": {"path": str(path.parent)}}
    )
    client.execute()
    _print_streams(run.cells)
    names = ["the prelude", *(_named(number, cell) for number, cell in enumerate(cells, 1)), "the trailer"]
    failure = next(
        (
            (index, output)
            for index, cell in enumerate(run.cells)
            for output in cell.get("outputs", [])
            if output.output_type == "error"
        ),
        None,
    )
    if failure is not None:
        index, output = failure
        traceback = "\n".join(ANSI_COLOR.sub("", line) for line in output.traceback)
        raise SystemExit(f"{names[index]} raised {output.ename}: {output.evalue}\n{traceback}")


def _named(number: int, cell: NotebookNode) -> str:
    """A code cell by its position among the code cells, with the first line of its source."""
    return f"cell {number} (first line: {cell.source.partition('\n')[0]})"


def _print_streams(cells: Iterable[NotebookNode]) -> None:
    """The stream outputs of the cells, stdout and stderr alike, in order."""
    for cell in cells:
        for output in cell.get("outputs", []):
            if output.output_type == "stream":
                sys.stdout.write(output.text if output.text.endswith("\n") else f"{output.text}\n")


if __name__ == "__main__":
    args = example_launch.arguments()
    main(args.path, hardware=args.hardware, mirrored=args.mirror, backend=args.backend, target=args.target)
