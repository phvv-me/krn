"""Tables a kernel reads stay on the device, counted in bytes and bounded by a budget

A lookup table is uploaded once and read by many launches. `krn.cache.Resident(build)` names a table, and its
`on(device)` calls `build(device)` the first time and hands back the same device tensors after, so a program never
uploads a table twice and never keeps one in a global of its own. `krn.data.strings.UNICODE` is one such
table, the Unicode class and case tables that the string kernels read, about 165 KB in nine vectors.
`krn.cache.usage()` reports every cache in entries and bytes: the compiled programs on disk and the tables on each
device. `krn.Cache(device_bytes=...)` bounds what a device keeps: once the tables pass it, the least recently used one
is let go and is built again on its next use, and a table the program still holds stays valid. `krn.cache.clear()` lets
go of them all. The table here is indexed by a u8, whose 256 values fill it exactly. Every value a kernel reads through
a table is checked against NumPy.

Milestone: 7
Topics: cache, resident tables, byte budget, usage, Unicode tables
Needs: 843_launch_repeat_a_call_with_the_same_and_with_other_arguments
"""

import logging

import numpy as np

import krn
from krn import Vector, host, items, kernel
from krn import types as T
from krn.cache import Resident, Tier, Usage, clear, usage
from krn.data import strings
from krn.data.unicode_tables import unicode_arrays

ENTRIES = 256
SIZE = 4096
log = logging.getLogger("844_launch_keep_tables_on_the_device_within_a_byte_budget")


@kernel
def look_up(table: Vector[T.f32], index: Vector[T.u8], out: Vector[T.f32]) -> None:
    for i in items(index.shape[0]):
        out[i] = table[index[i]]


def _cubes(device: host.Device) -> Vector[T.f32]:
    """The cubes of 0 to 255 as a float32 vector on `device`."""
    return krn.tensor(np.arange(ENTRIES, dtype=np.float32) ** 3, device=device)


TABLE_OF_CUBES = Resident(_cubes)


def _squares(device: host.Device) -> Vector[T.f32]:
    """The squares of 0 to 255 as a float32 vector on `device`."""
    return krn.tensor(np.arange(ENTRIES, dtype=np.float32) ** 2, device=device)


TABLE_OF_SQUARES = Resident(_squares)


def _tables(device: host.Device) -> Usage:
    """The usage record of the tables `device` keeps."""
    return next(found for found in usage() if found.tier is Tier.DEVICE and found.where == device.target.arch)


def _reads(device: host.Device, rng: np.random.Generator) -> None:
    """Two launches read one table, which is built once."""
    index = rng.integers(0, ENTRIES, SIZE, dtype=np.uint8)
    on_device = krn.tensor(index, device=device)
    out = krn.empty((SIZE,), dtype=T.f32, device=device)
    for _ in range(2):
        look_up(TABLE_OF_SQUARES.on(device), on_device, out)
    np.testing.assert_array_equal(out.numpy(), index.astype(np.float32) ** 2)
    assert TABLE_OF_SQUARES.on(device) is TABLE_OF_SQUARES.on(device)


def _unicode(device: host.Device) -> int:
    """The Unicode tables are one resident table, equal to the host arrays field by field.

    Returns their bytes."""
    tables = strings.UNICODE.on(device)
    assert strings.UNICODE.on(device) is tables
    for name, array in unicode_arrays().items():
        np.testing.assert_array_equal(getattr(tables, name).numpy(), array, err_msg=name)
    return sum(array.nbytes for array in unicode_arrays().values())


def _budget(device: host.Device) -> None:
    """A budget of one small table keeps the newest and lets go of the others.

    A table the program holds stays valid."""
    held = TABLE_OF_SQUARES.on(device)
    with krn.configure(cache=krn.Cache(device_bytes=ENTRIES * 4)):
        TABLE_OF_CUBES.on(device)  # the newest table stays, and the tables before it go
        found = _tables(device)
        assert (found.entries, found.nbytes, found.budget) == (1, ENTRIES * 4, ENTRIES * 4), found
        assert TABLE_OF_SQUARES.on(device) is not held  # built again on use
    np.testing.assert_array_equal(held.numpy(), np.arange(ENTRIES, dtype=np.float32) ** 2)


def main() -> None:
    device = krn.device()
    clear()
    _reads(device, np.random.default_rng(0))  # seed 0
    unicode_bytes = _unicode(device)
    found = _tables(device)
    assert (found.entries, found.nbytes) == (2, ENTRIES * 4 + unicode_bytes), found
    _budget(device)
    clear()
    assert _tables(device).entries == 0
    log.info(
        "[device %s] two tables took %d bytes on the device (%d of them Unicode); on disk: %s",
        device.target.arch,
        found.nbytes,
        unicode_bytes,
        ", ".join(
            f"{kept.store} {kept.entries} programs, {kept.nbytes} bytes" for kept in usage() if kept.tier is Tier.DISK
        )
        or "nothing",
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
