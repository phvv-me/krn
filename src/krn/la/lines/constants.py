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

type Center = L[0, 1, 2, 3]
type Write = L[0, 1, 2]
LINES_ALONE = 256
LINES_SHARED = 4
SHAPES_KEPT = 128

TILE_SHAPES = {
    "apple": TileShape(values=256, per_thread=8, fewest=32, most=512, longest=1024, step=1024, widest=1024),
    "nv": TileShape(values=256, per_thread=16, fewest=32, most=512, longest=4096, step=2048, widest=10240),
    "cpu": TileShape(values=1024, per_thread=8, fewest=1, most=1, longest=2048, step=2048, widest=2048),
}
TILE_DEFAULT = TileShape(values=256, per_thread=8, fewest=32, most=512, longest=2048, step=2048, widest=2048)
