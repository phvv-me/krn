"""The constants of the line schedules: the centers a long line's partials give, as the code its plan carries (the
host picks one for `normalize`'s center, and the kernels of `partials` read it), and the tile shape each vendor's GPU
runs short lines fastest with.

The tile shapes were measured by #pattern-decide: the M4 Pro on 2026-11-22, and the RTX 3090 on 2026-11-23, where small
tiles of 16 values a thread run lines of 64 to 256 values twice as fast as 1024-value tiles of 8, and two 4096-value
lines a tile run 1.2 times as fast on 256 threads as on 512."""

from .shapes import TileShape

AT_ZERO = 0  # no center
AT_MEAN = 1  # the line's mean
AT_LOWEST = 2  # its smallest value
AT_HIGHEST = 3  # its largest value, which each softmax centers on
SHAPES_KEPT = 128  # the shapes of lines whose tile and launch are kept

TILE_SHAPES = {
    "apple": TileShape(values=256, per_thread=8, fewest=128, most_shared=512),
    "nv": TileShape(values=256, per_thread=16, fewest=32, most_shared=256),
}
TILE_DEFAULT = TileShape(values=1024, per_thread=8, fewest=128, most_shared=512)
