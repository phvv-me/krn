"""Entry point of `python -m krn._internals.release`, the clean-install verifier of a release candidate."""

import logging
import sys

from . import APP

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    APP()
