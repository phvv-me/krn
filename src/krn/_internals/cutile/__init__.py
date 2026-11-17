"""The cuTile translator: prints a tile-only checked kernel as the `cuda.tile` function that `ct.kernel` compiles.

Tile-only means no fragment and no thread-level statement. The translator refuses each construct it does not admit by
name: a thread-level one points at cuda-python, which runs it, and a tile one it does not print yet names its item.
"""
