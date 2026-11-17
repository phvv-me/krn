"""Entry point of `python -m krn._internals.round`, the `krn-round` task of the workspace."""

import logging
import sys

from . import APP

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    APP()
