"""The structures an operand of a workload may have, and the seeded draw of each."""

import numpy as np

STRUCTURES = ("csr", "coo", "ell", "bsr4", "bsr16", "nm", "symmetric")


def impose(values: np.ndarray, structure: str, seed: int, index: int, pattern: str) -> None:
    """Give a drawn operand its structure in place. The compressed layouts store one `pattern`, so they share a draw."""
    if structure == "symmetric":
        _mirror(values)
    elif structure == "nm":
        _two_of_four(values, seed, index)
    elif pattern == "partial":
        _partial(values, seed, index)
    else:
        _blocks(values, seed, index, pattern)


def _mirror(values: np.ndarray) -> None:
    """Repeat the entries below the diagonal above it."""
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValueError(f"A symmetric operand has equal sides, not {values.shape}")
    values[:] = np.tril(values) + np.tril(values, -1).T


def _two_of_four(values: np.ndarray, seed: int, index: int) -> None:
    """Keep two entries of every four adjacent columns of a row, each pair of places alike."""
    rows, columns = values.shape
    if columns % 4:
        raise ValueError(f"A 2:4 operand has a multiple of 4 columns, not {columns}")
    places = np.broadcast_to(np.arange(4), (rows, columns // 4, 4))
    ranks = np.random.default_rng((seed, index, 7777)).permuted(places, axis=-1)
    values.reshape(places.shape)[ranks >= 2] = 0


def _blocks(values: np.ndarray, seed: int, index: int, pattern: str) -> None:
    """Keep one quarter of the entries, independently of the storage layout."""
    rows, columns = values.shape
    if rows % 16 or columns % 64:
        raise ValueError("Block pattern requires multiples of 16 rows and 64 columns")
    rng = np.random.default_rng((seed, index, 7777))
    if pattern == "ragged":
        width = 16 if columns % 128 == 0 else 8
        bands = columns // (8 * width)
        ranks = rng.permuted(np.broadcast_to(np.arange(8), (rows // 8, bands, 8)), axis=-1)
        count = 1 + 2 * (np.arange(rows // 8) % 2)
        blocks = values.reshape(rows // 8, 8, bands, 8, width).transpose(0, 2, 3, 1, 4)
        blocks[ranks >= count[:, None, None]] = 0
        return
    if pattern not in ("blocked", "irregular"):
        raise ValueError(f"Unknown sparse pattern {pattern!r}")
    height = 16 if pattern == "blocked" else 1
    kept = rng.integers(4, size=(rows // height, columns // 64))
    blocks = values.reshape(rows // height, height, columns // 64, 4, 16).transpose(0, 2, 3, 1, 4)
    blocks[kept[:, :, None] != np.arange(4)] = 0


def _partial(values: np.ndarray, seed: int, index: int) -> None:
    """Keep one random quarter of each 64-column strip, rounding the tail up."""
    matrix = values.reshape(1, -1) if values.ndim == 1 else values
    rows, columns = matrix.shape
    blocks, tail = divmod(columns, 64)
    rng = np.random.default_rng((seed, index, 7777))
    if blocks:
        strips = matrix[:, : blocks * 64].reshape(rows, blocks, 4, 16)
        if values.ndim == 1:
            kept = np.repeat(rng.integers(4, size=(blocks + 15) // 16), 16)[None, :blocks]
        else:
            kept = np.repeat(rng.integers(4, size=((rows + 15) // 16, blocks)), 16, axis=0)[:rows]
        strips[kept[:, :, None] != np.arange(4)] = 0
    if tail:
        count = (tail + 3) // 4
        first = rng.integers(tail - count + 1, size=(rows, 1))
        position = np.arange(tail) - first
        matrix[:, -tail:][(position < 0) | (position >= count)] = 0
