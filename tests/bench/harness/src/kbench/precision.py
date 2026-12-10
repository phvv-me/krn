import re


def subbyte(dtype: str) -> bool:
    """Read the lane width from benchmark dtype names, including packed and ml_dtypes spellings."""
    match = re.fullmatch(
        r"(?:mx(?:fp)?|nv(?:fp)?|fp|float|u?int|[fiu])([0-9]+)(?:_.*|e[0-9]+m[0-9]+(?:fn(?:uz)?)?(?:x[0-9]+)?|x[0-9]+)?",
        dtype.lower(),
    )
    return match is not None and 0 < int(match[1]) < 8
