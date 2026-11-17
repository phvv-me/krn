"""Generated krn benchmark page: GEMM 600, rendered from the measurements the lake keeps. The kernelbench pages are
kbench's."""

import cyclopts

from .gemm600 import write_gemm600

APP = cyclopts.App(name="krn-report", help=__doc__.splitlines()[0])
APP.default(write_gemm600)
