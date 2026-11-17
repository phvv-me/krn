"""The CuTe DSL translator: prints a tile-only checked kernel as a `cute.kernel` in which each thread owns one element
of its block's tile, and names each construct it refuses. The tiles are proved in range at launch."""
