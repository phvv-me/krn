"""The notes of a delivered device exception name its source and its logical index on every device `krn.devices()`
lists: the kernel and the file, line and column that raised, the item and the block and thread that held it, and the
launch that failed. The lane that raises is item 1 of `[1, 0, 2]`, so the notes name item 1."""

import re

import numpy as np
import pytest

import krn
from krn import Vector, items, kernel
from krn import types as T


@kernel
def reciprocal_checked(x: Vector[T.f32], y: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        if x[i] == 0.0:
            raise ValueError("zero input")
        y[i] = 1.0 / x[i]


def test_a_delivered_error_notes_its_source_its_item_and_its_launch_on_every_device() -> None:
    source = re.compile(rf"raised in kernel reciprocal_checked at {re.escape(__file__)}:\d+:\d+")
    for device in krn.devices():
        x = krn.tensor(np.array([1, 0, 2], np.float32), device=device)
        y = krn.empty(3, dtype=T.f32, device=device)
        with pytest.raises(ValueError, match="zero input") as caught:
            reciprocal_checked[device](x, y)
            device.sync()
        notes = caught.value.__notes__
        assert any(source.fullmatch(note) for note in notes), (str(device.target.arch), notes)
        assert any(re.fullmatch(r"item 1 \(block \d+, thread \d+\)", note) for note in notes), notes
        assert any(note.startswith("launched at ") and "reciprocal_checked" in note for note in notes), notes
