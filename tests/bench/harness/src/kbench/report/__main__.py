"""Entry point of `python -m kbench.report`, run from the workspace root by the `krn-report` task of mb.toml."""

import logging
import sys

from . import APP

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    APP()
