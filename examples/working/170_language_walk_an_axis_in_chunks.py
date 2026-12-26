"""Walk an axis in chunks: `for cs in chunks(n, tile)` yields each tile of the axis as a slice, and a ragged last one is
shorter

`chunks` is the loop for an axis read one tile at a time, the loop `pipelined` is without its copy ring. Each chunk `cs`
is `tile` long, and the last one may run past `n`: its lanes past the end read nothing and store nothing, so the result
has exactly `n` elements. `pipelined` takes `stages` and `schedule`; `chunks` takes neither, and a call that passes them
is refused by name, which the second kernel shows. A type checker refuses that call as well, so the example holds the
kernel as text (`krn.debug.from_text`).

Milestone: 1
Topics: loops over an axis, chunks, ragged tiles, refusals
Needs: 105_language_write_elementwise_array_kernels
"""

import logging

import numpy as np

import krn
from krn import Blocks, chunks, debug, empty_like, kernel
from krn import types as T
from krn.errors import CaptureError

REFUSED = debug.from_text(
    """
    from krn import chunks, empty_like, kernel
    from krn import types as T


    @kernel
    def staged_chunks(x: T.vf32) -> T.vf32:
        out = empty_like(x)
        for cs in chunks(x.shape[0], 4, stages=2):
            out[cs] = x[cs] + 1.0
        return out
    """,
    "refused_chunks",
)

log = logging.getLogger("170_language_walk_an_axis_in_chunks")


@kernel
def plus_one_by_chunks(x: T.vf32) -> T.vf32:
    out = empty_like(x)
    for cs in chunks(x.shape[0], 4):
        out[cs] = x[cs] + 1.0
    return out


def main() -> None:
    level = f"[device {krn.device().target.arch}]"
    one_block = Blocks(1)

    x = np.arange(10, dtype=np.float32)
    y = plus_one_by_chunks(x, launch=one_block).numpy()
    np.testing.assert_array_equal(y, x + np.float32(1))
    log.info("%s chunks of 4 over 10 elements: %s", level, y.tolist())

    try:
        REFUSED.staged_chunks(x, launch=one_block)
    except CaptureError as error:
        assert "chunks takes extent and tile" in str(error), str(error)
        log.info("%s stages= on chunks is refused by name: %s", level, error)
    else:
        raise AssertionError("expected CaptureError for stages= on chunks")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
