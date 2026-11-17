"""Correctness folder U1 in krn: the validity, first invalid byte and code-point count of every two-byte row, from the
`krn.data.strings` kernels over one Strings of 65536 rows, checked against the Python decoder of common.py."""

import numpy as np
from kbench import setup

import krn
from krn import Items
from krn.data import strings as S
from krn.data.columns import offsets_array, padded, validity_words
from krn.types import u32


def _strings(device, chars: np.ndarray, rows: int) -> S.Strings:
    """A Strings of `rows` two-byte rows cut from `chars`, every row valid."""
    return S.Strings(
        krn.tensor(padded(chars), device=device),
        krn.tensor(offsets_array(np.full(rows, 2, np.uint64)), device=device),
        krn.tensor(validity_words(np.ones(rows, bool)), device=device),
        u32(rows),
    )


@setup
def check(data, device):
    (codes,) = data.inputs
    rows = np.stack([codes >> 8, codes & 0xFF], axis=1).astype(np.uint8)
    n = codes.size
    strings = _strings(device, rows.ravel(), n)
    is_valid = np.zeros(n, np.uint8)
    first_bad = np.zeros(n, np.uint32)
    S.is_valid_utf8[device](strings, is_valid, launch=Items(n))
    S.first_invalid_byte[device](strings, first_bad, launch=Items(n))
    valid = is_valid.astype(bool)
    well_formed = rows[valid]
    characters = np.zeros(well_formed.shape[0], np.uint32)
    S.count_characters[device](
        _strings(device, well_formed.ravel(), well_formed.shape[0]), characters, launch=Items(characters.size)
    )
    counted = np.zeros(n, np.uint32)
    counted[valid] = characters
    data.check(np.stack([first_bad, is_valid, counted], axis=1).astype(np.float64))
