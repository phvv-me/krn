"""UTF-8 validity, code-point counts and code-point spans of the `krn.data.strings` kernels, on every device
`krn.devices()` lists.

Every 2-byte row (65536) and every 3-byte row (16777216) goes through `is_valid_utf8` and `first_invalid_byte`, and
every well-formed row's code points go through `count_characters`. The reference is Python's `bytes.decode("utf-8")`:
the validity, the first invalid byte (`UnicodeDecodeError.start`) and the code-point count. A closed form of Unicode's
well-formed byte table (Table 3-7) must match Python on every row first, and its totals must be the closed-form counts:
18304 valid two-byte rows, 2650112 valid three-byte rows, 1920 two-byte sequences (U+0080 to U+07FF) and 61440
three-byte sequences (U+0800 to U+FFFF without surrogates). The spans
check reverses, slices and searches rows that hold one of those code points followed by an ASCII byte, so every code
point boundary must be found.
"""

import functools

import numpy as np

import krn
from krn import Items
from krn.data import strings as S
from krn.data.columns import empty, offsets_array, padded, validity_words
from krn.runtime.host import Device
from krn.types import u32

NONE = 0xFFFFFFFF
Z = ord("Z")


def cont(x: np.ndarray) -> np.ndarray:
    """Continuation bytes, 0x80 to 0xBF."""
    return (x >= 0x80) & (x <= 0xBF)


def closed_form(rows: np.ndarray) -> np.ndarray:
    """The first invalid byte of each row of 2 or 3 bytes, from Unicode's well-formed byte table; NONE when valid."""
    a, b = rows[:, 0].astype(np.int64), rows[:, 1].astype(np.int64)
    ascii_a = a < 0x80
    lead2 = (a >= 0xC2) & (a <= 0xDF)
    if rows.shape[1] == 2:
        return np.select([ascii_a & (b < 0x80), ascii_a, lead2 & cont(b)], [NONE, 1, NONE], default=0).astype(np.uint32)
    c = rows[:, 2].astype(np.int64)
    lead3 = (a >= 0xE0) & (a <= 0xEF)
    low = np.where(a == 0xE0, 0xA0, 0x80)
    high = np.where(a == 0xED, 0x9F, 0xBF)
    lead3_ok = lead3 & (b >= low) & (b <= high) & cont(c)
    second_lead2 = (b >= 0xC2) & (b <= 0xDF)
    choices = [
        np.where(c < 0x80, NONE, 2),
        np.where(cont(c), NONE, 1),
        1,
        np.where(c < 0x80, NONE, 2),
        0,
        np.where(lead3_ok, NONE, 0),
    ]
    conditions = [ascii_a & (b < 0x80), ascii_a & second_lead2, ascii_a, lead2 & cont(b), lead2, lead3]
    return np.select(conditions, choices, default=0).astype(np.uint32)


def all_rows(width: int) -> np.ndarray:
    """Every row of `width` bytes, in the order of the row read as a big-endian integer."""
    values = np.arange(256**width, dtype=np.uint32)
    return np.stack([((values >> (8 * (width - 1 - k))) & 255).astype(np.uint8) for k in range(width)], axis=1)


def python_reference(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The first invalid byte (`UnicodeDecodeError.start`, NONE when valid) and the code-point count of each row."""
    width = rows.shape[1]
    flat = rows.tobytes()
    first = np.full(rows.shape[0], NONE, np.uint32)
    count = np.zeros(rows.shape[0], np.uint32)
    for i in range(rows.shape[0]):
        try:
            count[i] = len(flat[i * width : (i + 1) * width].decode("utf-8"))
        except UnicodeDecodeError as error:
            first[i] = error.start
    return first, count


@functools.cache
def exhaustive(width: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every row of `width` bytes with Python's first invalid byte and code-point count; the closed form must agree."""
    rows = all_rows(width)
    first, count = python_reference(rows)
    assert np.array_equal(closed_form(rows), first), ("closed form", width)
    return rows, first, count


def strings_on(device: Device, chars: np.ndarray, lengths: np.ndarray) -> S.Strings:
    """Rows cut from `chars` by `lengths`, every row valid, with the struct's tensors on `device`."""
    return S.Strings(
        krn.tensor(padded(chars), device=device),
        krn.tensor(offsets_array(lengths.astype(np.uint64)), device=device),
        krn.tensor(validity_words(np.ones(lengths.size, bool)), device=device),
        u32(lengths.size),
    )


def launch_on(device: Device) -> S.Launch:
    def launch(name: str, rows: int, arguments: list[S.Argument]) -> None:
        getattr(S, name)[device](*arguments, launch=Items(rows))

    return launch


def test_every_2_byte_row_is_validated_and_counted_as_python_decodes_it_on_every_device() -> None:
    rows, first, count = exhaustive(2)
    valid = first == NONE
    assert valid.sum() == 128 * 128 + 30 * 64, valid.sum()
    chars, lengths = rows.ravel(), np.full(rows.shape[0], 2)
    for device in krn.devices():
        s = strings_on(device, chars, lengths)
        is_valid = np.zeros(rows.shape[0], np.uint8)
        first_bad = np.zeros(rows.shape[0], np.uint32)
        S.is_valid_utf8[device](s, is_valid, launch=Items(rows.shape[0]))
        S.first_invalid_byte[device](s, first_bad, launch=Items(rows.shape[0]))
        assert np.array_equal(first_bad, first), ("first invalid byte", device)
        assert np.array_equal(is_valid.astype(bool), valid), ("validity", device)
        well_formed = rows[valid].ravel()
        counted = strings_on(device, well_formed, np.full(int(valid.sum()), 2))
        characters = np.zeros(int(valid.sum()), np.uint32)
        S.count_characters[device](counted, characters, launch=Items(characters.size))
        assert np.array_equal(characters, count[valid]), ("code points", device)


def test_every_3_byte_row_is_validated_and_counted_as_python_decodes_it_on_every_device() -> None:
    rows, first, count = exhaustive(3)
    valid = first == NONE
    assert valid.sum() == 2650112, valid.sum()
    chars, lengths = rows.ravel(), np.full(rows.shape[0], 3)
    well_formed = rows[valid].ravel()
    well_formed_lengths = np.full(int(valid.sum()), 3)
    for device in krn.devices():
        s = strings_on(device, chars, lengths)
        is_valid = np.zeros(rows.shape[0], np.uint8)
        first_bad = np.zeros(rows.shape[0], np.uint32)
        S.is_valid_utf8[device](s, is_valid, launch=Items(rows.shape[0]))
        S.first_invalid_byte[device](s, first_bad, launch=Items(rows.shape[0]))
        assert np.array_equal(first_bad, first), ("first invalid byte", device)
        assert np.array_equal(is_valid.astype(bool), valid), ("validity", device)
        counted = strings_on(device, well_formed, well_formed_lengths)
        characters = np.zeros(int(valid.sum()), np.uint32)
        S.count_characters[device](counted, characters, launch=Items(characters.size))
        assert np.array_equal(characters, count[valid]), ("code points", device)


def test_code_point_spans_of_every_valid_sequence_on_every_device() -> None:
    rows2, first2, _ = exhaustive(2)
    rows3, first3, _ = exhaustive(3)
    three = rows3[(first3 == NONE) & (rows3[:, 0] >= 0xE0)]
    two = rows2[(first2 == NONE) & (rows2[:, 0] >= 0xC2)]
    assert len(three) == 61440 and len(two) == 1920, (len(three), len(two))
    code_points = [bytes(row) for row in three] + [bytes(row) for row in two]
    rows = [cp + bytes([Z]) for cp in code_points]
    lengths = np.array([len(row) for row in rows])
    chars = np.frombuffer(b"".join(rows), np.uint8).copy()
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    n = len(rows)
    for device in krn.devices():
        launch = launch_on(device)
        s = strings_on(device, chars, lengths)
        characters = np.zeros(n, np.uint32)
        S.count_characters[device](s, characters, launch=Items(n))
        assert np.array_equal(characters, np.full(n, 2)), ("code points", device)
        reversed_chars = empty(chars.size, np.uint8)
        S.reverse[device](s, reversed_chars, launch=Items(n))
        for i, cp in enumerate(code_points):
            assert bytes(reversed_chars[offsets[i] : offsets[i + 1]]) == bytes([Z]) + cp, ("reverse", device, i)
        found = np.zeros(n, np.int32)
        last = np.zeros(n, np.int32)
        pattern = np.frombuffer(bytes([Z]), np.uint8).copy()
        S.find[device](s, pattern, found, launch=Items(n))
        S.rfind[device](s, pattern, last, launch=Items(n))
        assert np.array_equal(found, np.ones(n)) and np.array_equal(last, np.ones(n)), ("find", device)
        heads = S.strings_values(S.head(launch, s, 1))
        tails = S.strings_values(S.tail(launch, s, 1))
        assert heads == code_points and tails == [bytes([Z])] * n, ("head and tail", device)
