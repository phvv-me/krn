"""`python -m kbench`: run and show examples (`kbench.run`), campaigns (`kbench.campaign`) and the report pages."""

import cyclopts

from .run import run_examples, show_run

APP = cyclopts.App(name="kbench", help=__doc__.splitlines()[0])
APP.command(run_examples, name="run")
APP.command(show_run, name="show")
APP.command("kbench.campaign:APP", name="campaign")
APP.command("kbench.report:APP", name="report")
APP()
