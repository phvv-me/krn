import re

import numpy as np

import krn
from krn import Vector
from krn.data import strings as S
from krn.data.unicode_tables import unicode_arrays
from krn.runtime.host import Device
from krn.types import u8

from ..helpers.placed import placed

ALPHABET = "ab 9é€😀\t"
CASE_ALPHABET = "aZéÉßøØ" + chr(0x3B1) + chr(0x3A3) + chr(0x3C2) + "😀 "
GREEK_OMEGA_WORD = "ΟΔΟΣ"
GREEK_SIGMA_PHRASE = "ΟΔΟΣ ΑΣ."
PATTERNS = ("é", "ab", "😀", "b 9", "€")
INTEGERS = [
    "0",
    "+7",
    "-12",
    "00",
    "",
    "+",
    "-",
    "1a",
    " 1",
    "--1",
    "9223372036854775807",
    "-9223372036854775808",
    "9223372036854775808",
    "-9223372036854775809",
    "12345678901234567890",
    None,
]


def random_strings(seed: int, rows: int, alphabet: str = ALPHABET) -> list[str | None]:
    rng = np.random.default_rng(seed)
    return [
        None if rng.random() < 0.15 else "".join(rng.choice(list(alphabet), rng.integers(0, 9))) for _ in range(rows)
    ]


def encoded(text: str, device: Device) -> Vector[u8]:
    return krn.tensor(np.frombuffer(text.encode(), np.uint8).copy(), device=device)


def decoded(arrays: S.Strings) -> list[str | None]:
    return [None if value is None else value.decode() for value in S.strings_values(arrays)]


def unicode_tables() -> S.Unicode:
    """The case tables as device tensors, one per field of `strings.Unicode`."""
    arrays = unicode_arrays()
    return S.Unicode(
        class_index=krn.tensor(arrays["class_index"]),
        class_pages=krn.tensor(arrays["class_pages"]),
        upper_index=krn.tensor(arrays["upper_index"]),
        upper_pages=krn.tensor(arrays["upper_pages"]),
        lower_index=krn.tensor(arrays["lower_index"]),
        lower_pages=krn.tensor(arrays["lower_pages"]),
        fold_index=krn.tensor(arrays["fold_index"]),
        fold_pages=krn.tensor(arrays["fold_pages"]),
        case_pool=krn.tensor(arrays["case_pool"]),
    )


def integer_of(text: str) -> int | None:
    """The value of a signed decimal in the i64 range, else None; ASCII digits only."""
    if re.fullmatch(r"[+-]?[0-9]+", text) is None:
        return None
    value = int(text)
    return value if -(2**63) <= value < 2**63 else None


def test_byte_and_character_counts_match_python_on_every_device() -> None:
    values = random_strings(0, 200)
    for device in krn.devices():
        s = placed(device, S.strings_arrays(values))
        sizes = S.column(S.count_bytes, s.rows, np.uint32, s)
        lengths = S.column(S.count_characters, s.rows, np.uint32, s)
        for value, nbytes, nchars in zip(values, sizes, lengths, strict=True):
            if value is not None:
                assert (nbytes, nchars) == (len(value.encode()), len(value)), (value, nbytes, nchars)


def test_starts_ends_contains_find_and_rfind_match_python_on_every_device() -> None:
    values = random_strings(1, 150)
    for device in krn.devices():
        s = placed(device, S.strings_arrays(values))
        for pattern in PATTERNS:
            needle = encoded(pattern, device)
            starts = S.column(S.starts_with, s.rows, np.uint8, s, needle)
            ends = S.column(S.ends_with, s.rows, np.uint8, s, needle)
            contains = S.column(S.contains, s.rows, np.uint8, s, needle)
            first = S.column(S.find, s.rows, np.int32, s, needle)
            last = S.column(S.rfind, s.rows, np.int32, s, needle)
            for i, value in enumerate(values):
                if value is not None:
                    got = (bool(starts[i]), bool(ends[i]), bool(contains[i]), first[i], last[i])
                    want = (
                        value.startswith(pattern),
                        value.endswith(pattern),
                        pattern in value,
                        value.find(pattern),
                        value.rfind(pattern),
                    )
                    assert got == want, (value, pattern, got, want)


def test_equal_and_compare_order_rows_like_their_bytes_on_every_device() -> None:
    left = random_strings(2, 200)
    right = [b if i % 5 == 0 else a for i, (a, b) in enumerate(zip(left, random_strings(3, 200), strict=True))]
    for device in krn.devices():
        a, b = placed(device, S.strings_arrays(left)), placed(device, S.strings_arrays(right))
        equal = S.column(S.equal, a.rows, np.uint8, a, b)
        order = S.column(S.compare, a.rows, np.int32, a, b)
        for x, y, same, sign in zip(left, right, equal, order, strict=True):
            if x is not None and y is not None:
                assert (bool(same), sign) == (x == y, (x.encode() > y.encode()) - (x.encode() < y.encode())), (x, y)


def test_integer_parsing_accepts_exactly_the_signed_decimals_in_range_on_every_device() -> None:
    for device in krn.devices():
        s = placed(device, S.strings_arrays(INTEGERS))
        good = S.column(S.is_integer, s.rows, np.uint8, s)
        values = S.column(S.to_integers, s.rows, np.int64, s)
        for text, ok, value in zip(INTEGERS, good, values, strict=True):
            expected = None if text is None else integer_of(text)
            assert bool(ok) == (expected is not None), (text, ok)
            if expected is not None:
                assert value == expected, (text, value)


def test_upper_lower_and_casefold_match_python_full_mappings_on_every_device() -> None:
    values = ["ßa", GREEK_OMEGA_WORD, GREEK_SIGMA_PHRASE, "straße", None, *random_strings(4, 120, CASE_ALPHABET)]
    for device in krn.devices():
        s = placed(device, S.strings_arrays(values))
        tables = placed(device, unicode_tables())
        uppers = decoded(S.rewritten(S.Upper(s, tables)))
        lowers = decoded(S.rewritten(S.Lower(s, tables)))
        folds = decoded(S.rewritten(S.CaseFold(s, tables)))
        for value, up, low, fold in zip(values, uppers, lowers, folds, strict=True):
            if value is not None:
                assert (up, low, fold) == (value.upper(), value.lower(), value.casefold()), value
