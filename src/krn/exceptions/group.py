from itertools import islice
from types import CodeType

from ..errors import LaunchOrigin


def origin_at(code: CodeType, offset: int, kernel: str, target: str, geometry: str) -> LaunchOrigin:
    """The origin of a launch whose call is at bytecode `offset` of `code`; the line is read here, on failure only."""
    return LaunchOrigin(
        kernel=kernel,
        target=target,
        file=code.co_filename,
        line=next(islice(code.co_positions(), offset // 2, None))[0],
        geometry=geometry,
    )
