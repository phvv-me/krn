from functools import cache
from hashlib import sha256
from pathlib import Path

PACKAGE = Path(__file__).parents[3]
SOURCES = (
    "ops/product/kernels.py",
    "ops/product/ours/dense.py",
    "ops/product/ours/spmv.py",
    "ops/product/ours/spmm.py",
    "la/sparse/rows.py",
    "la/sparse/structured.py",
)


@cache
def digest(*names: str) -> str:
    """The digest of the source files `names`, paths from the `krn` package, as a kernel's version."""
    return sha256(b"".join((PACKAGE / name).read_bytes() for name in names)).hexdigest()[:16]


def own() -> str:
    """The version of krn's own product kernels: the digest of their source, named by a promise of bits."""
    return digest(*SOURCES)
