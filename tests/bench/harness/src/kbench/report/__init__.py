"""Generated benchmark pages: each page is rendered from the measurements the lake keeps, never typed by hand."""

import cyclopts

from .benchmarks import write_benchmarks
from .census import write_census
from .grid import write_grid

APP = cyclopts.App(name="kbench-report", help=__doc__.splitlines()[0])
APP.default(write_benchmarks)
APP.command(write_census, name="tokens")
APP.command(write_grid, name="grid")
# loaded on use, so an environment without PyMC still writes the other pages
APP.command("kbench.report.best:write_best", name="best")
APP.command("kbench.report.best:write_replication", name="best-replication")
