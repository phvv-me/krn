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
TILE_SHAPES = {
    "apple": TileShape(values=256, per_thread=8, fewest=128, most_shared=512, longest=1024),
    "nv": TileShape(values=256, per_thread=16, fewest=32, most_shared=256, longest=4096),
}
TILE_DEFAULT = TileShape(values=1024, per_thread=8, fewest=128, most_shared=512, longest=4096)
