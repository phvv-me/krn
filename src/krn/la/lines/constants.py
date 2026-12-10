from typing import Final
from typing import Literal as L

from .shapes import TileShape

AT_ZERO: Final = 0
AT_MEAN: Final = 1
AT_LOWEST: Final = 2
AT_HIGHEST: Final = 3
AFFINE: Final = 0
EXP: Final = 1
LOG: Final = 2

type Center = L[0, 1, 2, 3]  # one of the AT_ codes
type Write = L[0, 1, 2]  # AFFINE, EXP or LOG
SHAPES_KEPT = 128

# `longest`: a softmax stages its padded tile three times at 8 bytes a value (roadmap board-campaigns.md#board-7).
# `widest` on NVIDIA: rows of 10,000 in one tile of 10,240 took 222 us on GH200, against 450 in the chunked path and
# 442 in a tile of 16,384 (roadmap anatomy.md#anatomy-softmax).
TILE_SHAPES = {
    "apple": TileShape(
        values=256, per_thread=8, fewest=128, most_shared=512, most_single=512, longest=1024, step=1024, widest=1024
    ),
    "nv": TileShape(
        values=256, per_thread=16, fewest=32, most_shared=256, most_single=512, longest=4096, step=2048, widest=10240
    ),
    # A CPU runs a block's threads one after another, each a frame that a barrier suspends, so a block is one thread
    # that walks its tile: blocks of 128 threads took the softmax of 1,000 lines of 1,000 to 77 ms on the M4 Pro's CPU.
    "cpu": TileShape(
        values=1024, per_thread=8, fewest=1, most_shared=1, most_single=1, longest=2048, step=2048, widest=2048
    ),
}
# `widest` on a CPU and elsewhere: a CPU's block-shared memory is a stack tile of 32 KiB, and a layer norm of 4096
# float32 values stages 40 KiB, its line, the line moved and a part of the line moved twice (example 298).
TILE_DEFAULT = TileShape(
    values=1024, per_thread=8, fewest=128, most_shared=512, most_single=512, longest=2048, step=2048, widest=2048
)
