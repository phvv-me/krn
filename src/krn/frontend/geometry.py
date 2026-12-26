from dataclasses import dataclass
from math import prod

from .._internals.arithmetic import ceildiv

MAX_CLUSTER = 8


@dataclass(frozen=True)
class Items:
    """Launch the default block for `count` items: the device profile chooses the block size, and the grid holds
    ceil(count / block) blocks, so threads past the count exist."""

    count: int


@dataclass(frozen=True)
class Blocks:
    """Launch an explicit grid of blocks, run in clusters of `cluster` blocks per axis when one is given."""

    x: int
    y: int = 1
    z: int = 1
    threads: int | None = None
    cluster: tuple[int, int, int] | None = None

    def parameters(self) -> tuple[tuple[str, int], ...]:
        """Expose only the launch dimensions fixed by this grid."""
        counts = (("grid_x", self.x), ("grid_y", self.y), ("grid_z", self.z), ("grid_blocks", self.x * self.y * self.z))
        return counts if self.threads is None else (*counts, ("threads_per_block", self.threads))

    def __post_init__(self) -> None:
        if self.cluster is None:
            return
        if not all(1 <= size <= MAX_CLUSTER for size in self.cluster) or prod(self.cluster) > MAX_CLUSTER:
            raise ValueError(
                f"cluster={self.cluster} is not a portable cluster: each axis takes 1 to {MAX_CLUSTER} blocks, and a "
                f"cluster holds at most {MAX_CLUSTER} blocks in all. Pick a smaller cluster"
            )
        grid = (self.x, self.y, self.z)
        if any(blocks % size for blocks, size in zip(grid, self.cluster, strict=True)):
            raise ValueError(
                f"the grid {grid} is not a whole number of clusters of {self.cluster} blocks: pick a grid the cluster "
                "divides, counted in blocks"
            )


@dataclass(frozen=True)
class Tiles:
    """Launch one block per tile of an output: `Tiles(c.shape, (bm, bn))` covers a matrix with ceiling division."""

    shape: tuple[int, ...]
    tile: tuple[int, ...]

    @property
    def blocks(self) -> Blocks:
        counts = [ceildiv(extent, size) for extent, size in zip(self.shape, self.tile, strict=True)]
        if len(counts) > 3:
            raise ValueError(f"a grid of blocks has three axes, and Tiles maps {len(counts)} axes of its shape to it")
        x, y, z = (*reversed(counts), 1, 1)[:3]
        return Blocks(x, y, z)


type Geometry = Items | Blocks | Tiles
