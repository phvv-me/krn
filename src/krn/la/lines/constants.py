from .shapes import TileShape

AT_ZERO = 0
AT_MEAN = 1
AT_LOWEST = 2
AT_HIGHEST = 3
SHAPES_KEPT = 128

TILE_SHAPES = {
    "apple": TileShape(values=256, per_thread=8, fewest=128, most_shared=512),
    "nv": TileShape(values=256, per_thread=16, fewest=32, most_shared=256),
}
TILE_DEFAULT = TileShape(values=1024, per_thread=8, fewest=128, most_shared=512)
