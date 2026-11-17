"""One fresh-process repeat: `python -m krn._internals.repeats.child SPEC OUT.npy`.

It resolves SPEC, runs it once in this new interpreter and saves the returned host array to OUT.npy, which the parent
reads back. The environment, including KRN_CACHE_DIR and KRN_TARGET, is set by the parent.
"""

import sys
from pathlib import Path

import numpy as np

from .runs import resolve


def main(spec: str, out: Path) -> None:
    np.save(out, resolve(spec)())


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
