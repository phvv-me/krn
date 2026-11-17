"""The string kernels of `krn.data.strings`, on every device `krn.devices()` lists, each checked against Python's
own str and bytes operations: counts, searches, ordering, integer parsing, case mapping, stripping, padding,
replacement, slicing, concatenation, reversal and UTF-8 validation. A null row is checked as a null, and a launch goes
through the `Launch` the library's host helpers take."""

import re

import numpy as np

import krn
from krn import Items
from krn.data import strings as S
from krn.data.unicode_tables import unicode_arrays
from krn.runtime.api import Device
from tests.helpers.placed import placed

ALPHABET = "ab 9é€😀\t"  # ASCII, two-, three- and four-byte code points, and a tab
CASE_ALPHABET = "aZéÉßøØ" + chr(0x3B1) + chr(0x3A3) + chr(0x3C2) + "😀 "  # full case mappings (ß to SS), final sigma
SPACE_ALPHABET = " \tab" + chr(0xA0) + chr(0x3000) + "é"  # ASCII, no-break and ideographic spaces, and a letter
GREEK_OMEGA_WORD = "ΟΔΟΣ"  # ΟΔΟΣ, whose final sigma lowers to ς
GREEK_SIGMA_PHRASE = "ΟΔΟΣ ΑΣ."  # ΟΔΟΣ ΑΣ.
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
BROKEN = [b"\xff", b"ab\xe2\x82", b"\xe2\x82\xac", b"\xed\xa0\x80", b"\xf4\x90\x80\x80", b"a\xc3", b"", b"\xc0\xaf"]


def random_strings(seed: int, rows: int, alphabet: str = ALPHABET) -> list[str | None]:
    rng = np.random.default_rng(seed)
    return [
        None if rng.random() < 0.15 else "".join(rng.choice(list(alphabet), rng.integers(0, 9))) for _ in range(rows)
    ]


def encoded(text: str) -> np.ndarray:
    return np.frombuffer(text.encode(), np.uint8).copy()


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


def launch_on(device: Device) -> S.Launch:
    """The launch the host helpers take: a named kernel of `krn.data.strings`, run over `rows` items on `device`."""

    def launch(name: str, rows: int, arguments: list[S.Argument]) -> None:
        getattr(S, name)[device](*arguments, launch=Items(rows))

    return launch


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
        launch = launch_on(device)
        sizes = S.column(launch, "count_bytes", s.rows, np.uint32, s)
        lengths = S.column(launch, "count_characters", s.rows, np.uint32, s)
        for value, nbytes, nchars in zip(values, sizes, lengths, strict=True):
            if value is not None:
                assert (nbytes, nchars) == (len(value.encode()), len(value)), (value, nbytes, nchars)


def test_starts_ends_contains_find_and_rfind_match_python_on_every_device() -> None:
    values = random_strings(1, 150)
    for device in krn.devices():
        s = placed(device, S.strings_arrays(values))
        launch = launch_on(device)
        for pattern in PATTERNS:
            needle = encoded(pattern)
            starts = S.column(launch, "starts_with", s.rows, np.uint8, s, needle)
            ends = S.column(launch, "ends_with", s.rows, np.uint8, s, needle)
            contains = S.column(launch, "contains", s.rows, np.uint8, s, needle)
            first = S.column(launch, "find", s.rows, np.int32, s, needle)
            last = S.column(launch, "rfind", s.rows, np.int32, s, needle)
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
        launch = launch_on(device)
        equal = S.column(launch, "equal", a.rows, np.uint8, a, b)
        order = S.column(launch, "compare", a.rows, np.int32, a, b)
        for x, y, same, sign in zip(left, right, equal, order, strict=True):
            if x is not None and y is not None:
                assert (bool(same), sign) == (x == y, (x.encode() > y.encode()) - (x.encode() < y.encode())), (x, y)


def test_integer_parsing_accepts_exactly_the_signed_decimals_in_range_on_every_device() -> None:
    for device in krn.devices():
        s = placed(device, S.strings_arrays(INTEGERS))
        launch = launch_on(device)
        good = S.column(launch, "is_integer", s.rows, np.uint8, s)
        values = S.column(launch, "to_integers", s.rows, np.int64, s)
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
        launch = launch_on(device)
        uppers = decoded(S.sized(launch, "to_upper", s.rows, s, tables))
        lowers = decoded(S.sized(launch, "to_lower", s.rows, s, tables))
        folds = decoded(S.sized(launch, "casefold", s.rows, s, tables))
        for value, up, low, fold in zip(values, uppers, lowers, folds, strict=True):
            if value is not None:
                assert (up, low, fold) == (value.upper(), value.lower(), value.casefold()), value


def test_strip_removes_python_whitespace_from_each_side_on_every_device() -> None:
    values = random_strings(5, 120, SPACE_ALPHABET)
    stripped = {"left": str.lstrip, "right": str.rstrip, "both": str.strip}
    for device in krn.devices():
        s = placed(device, S.strings_arrays(values))
        tables = placed(device, unicode_tables())
        launch = launch_on(device)
        for side, (name, reference) in zip((0, 1, 2), stripped.items(), strict=True):
            got = decoded(S.sized(launch, "strip", s.rows, s, tables, side))
            assert got == [None if v is None else reference(v) for v in values], name


def test_pad_zfill_and_replace_match_python_on_every_device() -> None:
    values = random_strings(9, 120)
    needle, replacement = encoded("ab"), encoded("é€")
    for device in krn.devices():
        s = placed(device, S.strings_arrays(values))
        launch = launch_on(device)
        left_padded = decoded(S.sized(launch, "pad", s.rows, s, 6, ord("*"), 0))
        right_padded = decoded(S.sized(launch, "pad", s.rows, s, 6, ord("*"), 1))
        zeroed = decoded(S.sized(launch, "zfill", s.rows, s, 6))
        replaced = decoded(S.sized(launch, "replace", s.rows, s, needle, replacement, 0xFFFFFFFF))
        for value, pad_left, pad_right, zero, swapped in zip(
            values, left_padded, right_padded, zeroed, replaced, strict=True
        ):
            if value is not None:
                want = (value.rjust(6, "*"), value.ljust(6, "*"), value.zfill(6), value.replace("ab", "é€"))
                assert (pad_left, pad_right, zero, swapped) == want, value


def test_head_and_tail_match_python_slices_on_every_device() -> None:
    values = random_strings(6, 120)
    for device in krn.devices():
        s = placed(device, S.strings_arrays(values))
        launch = launch_on(device)
        heads = decoded(S.head(launch, s, 3))
        tails = decoded(S.tail(launch, s, 3))
        for value, head, tail in zip(values, heads, tails, strict=True):
            assert head == (None if value is None else value[:3]), (value, head)
            assert tail == (None if value is None else value[-3:]), (value, tail)


def test_concatenate_joins_two_columns_with_a_separator_on_every_device() -> None:
    left, right = random_strings(7, 120), random_strings(8, 120)
    separator = encoded("-")
    for device in krn.devices():
        a, b = placed(device, S.strings_arrays(left)), placed(device, S.strings_arrays(right))
        joined = decoded(S.sized(launch_on(device), "concatenate", a.rows, a, b, separator))
        for x, y, join in zip(left, right, joined, strict=True):
            assert join == (None if x is None or y is None else f"{x}-{y}"), (x, y, join)


def test_reverse_puts_each_rows_code_points_back_in_reverse_order_on_every_device() -> None:
    values = random_strings(8, 100)
    for device in krn.devices():
        s = placed(device, S.strings_arrays(values))
        offsets = s.offsets.numpy()
        chars = np.zeros_like(s.chars.numpy())
        launch_on(device)("reverse", int(s.rows), [s, chars])
        for i, value in enumerate(values):
            if value is not None:
                row = bytes(chars[offsets[i] : offsets[i + 1]]).decode()
                assert row == value[::-1], (value, row)


def test_utf8_validation_reports_the_first_bad_byte_as_python_does_on_every_device() -> None:
    for device in krn.devices():
        s = placed(device, S.strings_arrays(BROKEN))
        launch = launch_on(device)
        valid = S.column(launch, "is_valid_utf8", s.rows, np.uint8, s)
        first_bad = S.column(launch, "first_invalid_byte", s.rows, np.uint32, s)
        for raw, ok, bad in zip(BROKEN, valid, first_bad, strict=True):
            try:
                raw.decode("utf-8")
            except UnicodeDecodeError as error:
                expected = error.start
            else:
                expected = 0xFFFFFFFF
            assert (bool(ok), bad) == (expected == 0xFFFFFFFF, expected), raw
