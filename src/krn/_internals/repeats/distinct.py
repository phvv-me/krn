from krn._internals.dataclass import value


@value
class DistinctOutput:
    """One native output pattern and the number of repeats that produced it.

    digest: SHA-256 of the output's bytes in C order, so equal digests name bit-identical outputs.
    """

    digest: str
    count: int
