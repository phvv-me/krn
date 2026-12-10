"""Correctness folder U1 in krn: the validity, first invalid byte and code-point count of every two-byte row, from the
`krn.data.strings` kernels over one Strings of 65536 rows, checked against the Python decoder of common.py."""

import numpy as np
from kbench import setup

import krn
from krn import Items
from krn.data import strings as S
from krn.data.columns import offsets_array, padded, validity_words
from krn.types import u8, u32


def _strings(device, chars: np.ndarray, rows: int) -> S.Strings:
    """A Strings of `rows` two-byte rows cut from `chars`, every row valid."""
    return S.Strings(
        krn.tensor(padded(chars), device=device),
        krn.tensor(offsets_array(np.full(rows, 2, np.uint64)), device=device),
        krn.tensor(validity_words(np.ones(rows, bool)), device=device),
        u32(rows),
    )


def _decode(strings: S.Strings, first_bad, is_valid, characters, device) -> None:
    with device:
        rows = Items(is_valid.shape[0])
        S.first_invalid_byte(strings, first_bad, launch=rows)
        S.is_valid_utf8(strings, is_valid, launch=rows)
        S.count_characters(strings, characters, launch=rows)


@setup
def check(data, bench, device):
    (codes,) = data.inputs
    rows = np.stack([codes >> 8, codes & 0xFF], axis=1).astype(np.uint8)
    n = codes.size
    first_bad, characters = (krn.empty(n, dtype=u32, device=device) for _ in range(2))
    is_valid = krn.empty(n, dtype=u8, device=device)
    bench(_decode)(_strings(device, rows.ravel(), n), first_bad, is_valid, characters, device)
    valid = is_valid.numpy().astype(bool)
    counted = np.where(valid, characters.numpy(), 0)  # a row that is not well formed has no code points to count
    data.check(np.stack([first_bad.numpy(), valid, counted], axis=1).astype(np.float64))
