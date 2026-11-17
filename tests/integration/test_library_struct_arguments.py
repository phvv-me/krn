"""A library struct imported by its absolute name is a kernel argument, as a struct of the user's own file is. The row
lengths of `Strings` are read on every device `krn.devices()` lists and compared with the lengths of the Python rows."""

import numpy as np

import krn
from krn import Vector, items, kernel
from krn.types import u32
from krn.types.string import Strings


@kernel
def row_bytes(s: Strings, out: Vector[u32]) -> None:
    for r in items(s.rows):
        out[r] = u32(s.offsets[r + 1] - s.offsets[r])


def test_a_library_struct_imported_by_its_absolute_name_is_an_argument_on_every_device() -> None:
    rows = [b"ab", b"", b"xyz", b"", b"q"]
    chars = np.frombuffer(b"".join(rows), np.uint8)
    offsets = np.cumsum([0, *(len(row) for row in rows)]).astype(np.int32)
    valid = np.array([0b11111], np.uint32)
    want = np.array([len(row) for row in rows], np.uint32)
    for device in krn.devices():
        s = Strings(
            chars=krn.tensor(chars, device=device),
            offsets=krn.tensor(offsets, device=device),
            valid=krn.tensor(valid, device=device),
            rows=u32(len(rows)),
        )
        out = np.zeros(len(rows), np.uint32)
        row_bytes[device](s, out)
        np.testing.assert_array_equal(out, want, err_msg=f"row lengths on {device}")
