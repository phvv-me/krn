"""The instruction descriptor of a `tcgen05.mma`, which names what its text does not.

It holds the types of the tiles and, for a block-scaled one, of the scales, the columns, and where each row's scales
start in their word (PTX ISA 9.5, `tcgen05.mma`, instruction descriptor; the same fields as `UMMA::InstrDescriptor`
and `UMMA::InstrDescriptorBlockScaled` of CUTLASS)."""

from ...constants import PACKED_E2M1, TCGEN05_COLUMN_STEP, TCGEN05_COLUMNS, TCGEN05_ROWS

_PLAIN_CODES = {"f16": 0, "bf16": 1}
_BYTE_CODES = {"f8e4m3fn": 0, "f8e5m2": 1, "f6e2m3": 3, "f6e3m2": 4, "f4e2m1": 5}
_PACKED_CODES = {PACKED_E2M1: 1}
_SCALINGS = {(False, "e8m0"): (1, 1), (True, "e8m0"): (1, 2), (True, "f8e4m3fn"): (0, 4)}


def instruction(m: int, n: int, dtype: str, *, transpose_b: bool = False) -> int:
    """The descriptor of an `m` by `n` `kind::f16` multiply into FP32. Transposed B uses N-major storage.

    dtype: f16 or bf16 by name. The fields are those of `UMMA::InstrDescriptor` of CUTLASS.
    """
    if m not in (TCGEN05_ROWS // 2, TCGEN05_ROWS) or n % TCGEN05_COLUMN_STEP or not 0 < n <= TCGEN05_COLUMNS:
        raise ValueError(
            f"tcgen05 multiplies {TCGEN05_ROWS // 2} or {TCGEN05_ROWS} rows by {TCGEN05_COLUMN_STEP} to "
            f"{TCGEN05_COLUMNS} columns in steps of {TCGEN05_COLUMN_STEP}, not {m} by {n}"
        )
    if dtype not in _PLAIN_CODES:
        raise TypeError(f"tcgen05.mma kind::f16 multiplies {' or '.join(_PLAIN_CODES)} tiles, not {dtype}")
    float32 = 1
    if type(transpose_b) is not bool:
        raise TypeError("transpose_b must be a boolean")
    formats = float32 << 4 | _PLAIN_CODES[dtype] << 7 | _PLAIN_CODES[dtype] << 10
    return formats | int(transpose_b) << 16 | n >> 3 << 17 | m >> 4 << 24


def scaled_instruction(m: int, n: int, lhs: str, rhs: str, scale: str, a_byte: int = 0, b_byte: int = 0) -> int:
    """The descriptor of a 128 by `n` multiply of tiles of `lhs` and `rhs` codes scaled by `scale`, into float32.

    lhs, rhs, scale: the types by name. The codes of `kind::mxf8f6f4` pair freely and take e8m0 scales (1 a row);
        packed e2m1 pairs with itself and takes e8m0 (2 a row) or f8e4m3fn, read unsigned (4 a row). A row's 16 bytes
        of a tile hold its codes packed from the lowest bit at their own width, so 6-bit and 4-bit codes of
        `kind::mxf8f6f4` fill 12 and 8 of them.
    a_byte, b_byte: the byte of each row's word where the scales of this multiply start, a multiple of their count.
    """
    if m != TCGEN05_ROWS or n % TCGEN05_COLUMN_STEP or not TCGEN05_COLUMN_STEP <= n <= TCGEN05_COLUMNS:
        raise ValueError(
            f"tcgen05 scales {TCGEN05_ROWS} rows by {TCGEN05_COLUMN_STEP} to {TCGEN05_COLUMNS} columns in steps of "
            f"{TCGEN05_COLUMN_STEP}, not {m} by {n}"
        )
    packed = lhs in _PACKED_CODES
    codes = _PACKED_CODES if packed else _BYTE_CODES
    if lhs not in codes or rhs not in codes or (packed, scale) not in _SCALINGS:
        raise TypeError(
            f"tcgen05.mma scales {', '.join(_BYTE_CODES)} codes by e8m0 and {PACKED_E2M1} codes by e8m0 or f8e4m3fn, "
            f"not {lhs} by {rhs} codes by {scale}"
        )
    scale_type, scales = _SCALINGS[packed, scale]
    if a_byte % scales or b_byte % scales or not (0 <= a_byte < 4 and 0 <= b_byte < 4):
        raise ValueError(f"the {scales} scales of a multiply start at a byte that is a multiple of {scales} below 4")
    return (
        b_byte << 4 | codes[lhs] << 7 | codes[rhs] << 10 | n >> 3 << 17 | scale_type << 23 | m >> 7 << 27 | a_byte << 29
    )
