"""Morton bit interleaving on every device `krn.devices()` lists, on scalars and on tiles. `interleave_bits` and
`morton2` match a NumPy reference that loops over the bit positions, for every u8 pair and for random u16 and u32
values, and `deinterleave_bits` returns the even and odd bits of every u16 and of random u32 and u64 words."""

import numpy as np

import krn
from krn import Items, Matrix, Vector, block, items, kernel, math
from krn import types as T
from krn.frontend.kernel import Kernel
from krn.runtime.api import Device


@kernel
def interleave8(even: Vector[T.u8], odd: Vector[T.u8], word: Vector[T.u16]) -> None:
    for i in items(even.shape[0]):
        word[i] = math.interleave_bits(even[i], odd[i])


@kernel
def interleave16(even: Vector[T.u16], odd: Vector[T.u16], word: Vector[T.u32]) -> None:
    for i in items(even.shape[0]):
        word[i] = math.interleave_bits(even[i], odd[i])


@kernel
def interleave32(even: Vector[T.u32], odd: Vector[T.u32], word: Vector[T.u64]) -> None:
    for i in items(even.shape[0]):
        word[i] = math.interleave_bits(even[i], odd[i])


@kernel
def split16(word: Vector[T.u16], even: Vector[T.u8], odd: Vector[T.u8]) -> None:
    for i in items(word.shape[0]):
        low, high = math.deinterleave_bits(word[i])
        even[i] = low
        odd[i] = high


@kernel
def split32(word: Vector[T.u32], even: Vector[T.u16], odd: Vector[T.u16]) -> None:
    for i in items(word.shape[0]):
        low, high = math.deinterleave_bits(word[i])
        even[i] = low
        odd[i] = high


@kernel
def split64(word: Vector[T.u64], even: Vector[T.u32], odd: Vector[T.u32]) -> None:
    for i in items(word.shape[0]):
        low, high = math.deinterleave_bits(word[i])
        even[i] = low
        odd[i] = high


@kernel
def morton8(x: Vector[T.u8], y: Vector[T.u8], key: Vector[T.u16]) -> None:
    for i in items(x.shape[0]):
        key[i] = math.morton2(x[i], y[i])


@kernel
def interleave8_tiles(even: Matrix[T.u8], odd: Matrix[T.u8], word: Matrix[T.u16]) -> None:
    rows, cols = block.tile(4), slice(0, 256)
    word[rows, cols] = math.interleave_bits(even[rows, cols], odd[rows, cols])


@kernel
def interleave16_tiles(even: Matrix[T.u16], odd: Matrix[T.u16], word: Matrix[T.u32]) -> None:
    rows, cols = block.tile(4), slice(0, 256)
    word[rows, cols] = math.interleave_bits(even[rows, cols], odd[rows, cols])


@kernel
def interleave32_tiles(even: Matrix[T.u32], odd: Matrix[T.u32], word: Matrix[T.u64]) -> None:
    rows, cols = block.tile(4), slice(0, 256)
    word[rows, cols] = math.interleave_bits(even[rows, cols], odd[rows, cols])


@kernel
def split16_tiles(word: Matrix[T.u16], even: Matrix[T.u8], odd: Matrix[T.u8]) -> None:
    rows, cols = block.tile(4), slice(0, 256)
    low, high = math.deinterleave_bits(word[rows, cols])
    even[rows, cols] = low
    odd[rows, cols] = high


@kernel
def split32_tiles(word: Matrix[T.u32], even: Matrix[T.u16], odd: Matrix[T.u16]) -> None:
    rows, cols = block.tile(4), slice(0, 256)
    low, high = math.deinterleave_bits(word[rows, cols])
    even[rows, cols] = low
    odd[rows, cols] = high


@kernel
def split64_tiles(word: Matrix[T.u64], even: Matrix[T.u32], odd: Matrix[T.u32]) -> None:
    rows, cols = block.tile(4), slice(0, 256)
    low, high = math.deinterleave_bits(word[rows, cols])
    even[rows, cols] = low
    odd[rows, cols] = high


@kernel
def morton8_tiles(x: Matrix[T.u8], y: Matrix[T.u8], key: Matrix[T.u16]) -> None:
    rows, cols = block.tile(4), slice(0, 256)
    key[rows, cols] = math.morton2(x[rows, cols], y[rows, cols])


def _interleave_reference(even: np.ndarray, odd: np.ndarray, width: int) -> np.ndarray:
    """Bit 2i of the result is bit i of `even`, and bit 2i+1 is bit i of `odd`, one bit position at a time."""
    result = np.zeros(even.shape, np.uint64)
    for bit in range(width):
        result |= ((even.astype(np.uint64) >> bit) & 1) << (2 * bit)
        result |= ((odd.astype(np.uint64) >> bit) & 1) << (2 * bit + 1)
    return result


def _split_reference(word: np.ndarray, width: int) -> tuple[np.ndarray, np.ndarray]:
    """Bit i of the even result is bit 2i of `word`, and bit i of the odd result is bit 2i+1, one bit position at a
    time."""
    word = word.astype(np.uint64)
    even, odd = np.zeros(word.shape, np.uint64), np.zeros(word.shape, np.uint64)
    for bit in range(width):
        even |= ((word >> (2 * bit)) & 1) << bit
        odd |= ((word >> (2 * bit + 1)) & 1) << bit
    return even, odd


def _every_u8_pair() -> tuple[np.ndarray, np.ndarray]:
    """Every pair of u8 values, as two 256 by 256 grids: the row is `even` and the column is `odd`."""
    values = np.arange(256, dtype=np.uint8)
    even, odd = np.meshgrid(values, values, indexing="ij")
    return even, odd


def _random(dtype: type[np.unsignedinteger], seed: int) -> np.ndarray:
    """A 5 by 256 array of random values of `dtype` led by edge values: the block is ragged over its rows. The edges are
    zero, one, the top bit, all ones and the two alternating patterns that the spreading masks keep and drop."""
    bits = np.dtype(dtype).itemsize * 8
    values = np.random.default_rng(seed).integers(0, 2**bits, (5, 256), dtype=np.uint64).astype(dtype)
    top, ones = 1 << (bits - 1), (1 << bits) - 1
    values[0, :6] = [0, 1, top, ones, int("01" * (bits // 2), 2), int("10" * (bits // 2), 2)]
    return values


def _run_flat(kernel_fn: Kernel[..., None], device: Device, *arrays: np.ndarray) -> None:
    """One launch of an elementwise kernel over flat arrays: one item per element."""
    kernel_fn[device](*arrays, launch=Items(arrays[0].size))


def _interleave_on(
    device: Device,
    pairs: tuple[np.ndarray, np.ndarray],
    scalar: Kernel[..., None],
    tile: Kernel[..., None],
    dtype: type[np.unsignedinteger],
) -> tuple[np.ndarray, np.ndarray]:
    """The interleave of the pairs on `device`, as the scalar kernel and as the tile kernel, each over the same grid."""
    even, odd = pairs
    flat = np.zeros(even.size, dtype)
    _run_flat(scalar, device, even.ravel(), odd.ravel(), flat)
    grid = np.zeros(even.shape, dtype)
    tile[device](even, odd, grid)
    return flat.reshape(even.shape), grid


def _split_on(
    device: Device,
    word: np.ndarray,
    scalar: Kernel[..., None],
    tile: Kernel[..., None],
    dtype: type[np.unsignedinteger],
) -> tuple[np.ndarray, ...]:
    """The even and odd bits of `word` on `device`: each result is the scalar kernel's and the tile kernel's."""
    even, odd = np.zeros(word.size, dtype), np.zeros(word.size, dtype)
    _run_flat(scalar, device, word.ravel(), even, odd)
    even_grid, odd_grid = np.zeros(word.shape, dtype), np.zeros(word.shape, dtype)
    tile[device](word, even_grid, odd_grid)
    return even.reshape(word.shape), odd.reshape(word.shape), even_grid, odd_grid


def test_every_u8_pair_interleaves_like_the_bit_loop_on_scalars_tiles_and_morton_keys_on_every_device() -> None:
    even, odd = _every_u8_pair()
    want = _interleave_reference(even, odd, 8).astype(np.uint16)
    for device in krn.devices():
        flat, grid = _interleave_on(device, (even, odd), interleave8, interleave8_tiles, np.uint16)
        np.testing.assert_array_equal(flat, want)
        np.testing.assert_array_equal(grid, want)
        key = np.zeros(even.size, np.uint16)
        _run_flat(morton8, device, even.ravel(), odd.ravel(), key)
        np.testing.assert_array_equal(key.reshape(even.shape), want)
        key_grid = np.zeros(even.shape, np.uint16)
        morton8_tiles[device](even, odd, key_grid)
        np.testing.assert_array_equal(key_grid, want)


def test_random_u16_and_u32_interleave_like_the_bit_loop_on_scalars_and_tiles_on_every_device() -> None:
    even16, odd16 = _random(np.uint16, 16), _random(np.uint16, 17)
    even32, odd32 = _random(np.uint32, 32), _random(np.uint32, 33)
    want16 = _interleave_reference(even16, odd16, 16).astype(np.uint32)
    want32 = _interleave_reference(even32, odd32, 32).astype(np.uint64)
    for device in krn.devices():
        flat, grid = _interleave_on(device, (even16, odd16), interleave16, interleave16_tiles, np.uint32)
        np.testing.assert_array_equal(flat, want16)
        np.testing.assert_array_equal(grid, want16)
        flat, grid = _interleave_on(device, (even32, odd32), interleave32, interleave32_tiles, np.uint64)
        np.testing.assert_array_equal(flat, want32)
        np.testing.assert_array_equal(grid, want32)


def test_deinterleave_splits_every_u16_and_random_u32_and_u64_like_the_bit_loop_on_every_device() -> None:
    word16 = np.arange(2**16, dtype=np.uint16).reshape(256, 256)
    word32, word64 = _random(np.uint32, 48), _random(np.uint64, 64)
    for device in krn.devices():
        for word, width, (scalar, tile), dtype in (
            (word16, 8, (split16, split16_tiles), np.uint8),
            (word32, 16, (split32, split32_tiles), np.uint16),
            (word64, 32, (split64, split64_tiles), np.uint32),
        ):
            want_even, want_odd = _split_reference(word, width)
            flat_even, flat_odd, grid_even, grid_odd = _split_on(device, word, scalar, tile, dtype)
            np.testing.assert_array_equal(flat_even, want_even.astype(dtype))
            np.testing.assert_array_equal(flat_odd, want_odd.astype(dtype))
            np.testing.assert_array_equal(grid_even, want_even.astype(dtype))
            np.testing.assert_array_equal(grid_odd, want_odd.astype(dtype))


def test_deinterleave_inverts_interleave_for_every_u8_pair_and_random_u32_pairs_on_every_device() -> None:
    even8, odd8 = _every_u8_pair()
    even32, odd32 = _random(np.uint32, 80), _random(np.uint32, 81)
    for device in krn.devices():
        words8, _ = _interleave_on(device, (even8, odd8), interleave8, interleave8_tiles, np.uint16)
        split_even, split_odd, _, _ = _split_on(device, words8, split16, split16_tiles, np.uint8)
        np.testing.assert_array_equal(split_even, even8)
        np.testing.assert_array_equal(split_odd, odd8)
        words32, _ = _interleave_on(device, (even32, odd32), interleave32, interleave32_tiles, np.uint64)
        split_even, split_odd, _, _ = _split_on(device, words32, split64, split64_tiles, np.uint32)
        np.testing.assert_array_equal(split_even, even32)
        np.testing.assert_array_equal(split_odd, odd32)


@kernel
def bfe_each(x: Vector[T.u32], pos: Vector[T.u32], length: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.bfe(x[i], pos[i], length[i])


@kernel
def bfi_each(
    insert: Vector[T.u32], base: Vector[T.u32], pos: Vector[T.u32], length: Vector[T.u32], out: Vector[T.u32]
) -> None:
    for i in items(insert.shape[0]):
        out[i] = math.bfi(insert[i], base[i], pos[i], length[i])


@kernel
def byte_perm_each(x: Vector[T.u32], y: Vector[T.u32], selector: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.byte_perm(x[i], y[i], selector[i])


@kernel
def funnel_l_each(lo: Vector[T.u32], hi: Vector[T.u32], shift: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(lo.shape[0]):
        out[i] = math.funnelshift_l(lo[i], hi[i], shift[i])


@kernel
def funnel_lc_each(lo: Vector[T.u32], hi: Vector[T.u32], shift: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(lo.shape[0]):
        out[i] = math.funnelshift_lc(lo[i], hi[i], shift[i])


@kernel
def funnel_r_each(lo: Vector[T.u32], hi: Vector[T.u32], shift: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(lo.shape[0]):
        out[i] = math.funnelshift_r(lo[i], hi[i], shift[i])


@kernel
def funnel_rc_each(lo: Vector[T.u32], hi: Vector[T.u32], shift: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(lo.shape[0]):
        out[i] = math.funnelshift_rc(lo[i], hi[i], shift[i])


@kernel
def xor3_each(a: Vector[T.u32], b: Vector[T.u32], c: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.lop3(a[i], b[i], c[i], 0x96)


@kernel
def majority_each(a: Vector[T.u32], b: Vector[T.u32], c: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.lop3(a[i], b[i], c[i], 0xE8)


def _u64(values: np.ndarray) -> np.ndarray:
    return values.astype(np.uint64)


def _funnel_reference(lo: np.ndarray, hi: np.ndarray, shift: np.ndarray, *, left: bool, clamp: bool) -> np.ndarray:
    count = np.minimum(_u64(shift), np.uint64(32)) if clamp else _u64(shift) & np.uint64(31)
    wide = (_u64(hi) << np.uint64(32)) | _u64(lo)
    word = (wide << count) >> np.uint64(32) if left else wide >> count
    return (word & np.uint64(0xFFFFFFFF)).astype(np.uint32)


def _byte_perm_reference(x: np.ndarray, y: np.ndarray, selector: np.ndarray) -> np.ndarray:
    """Result byte i is byte `nibble i` of `x` (bytes 0 to 3) and `y` (bytes 4 to 7), sign-replicate bit clear."""
    bytes_ = [(_u64(x) >> np.uint64(8 * k)) & np.uint64(0xFF) for k in range(4)]
    bytes_ += [(_u64(y) >> np.uint64(8 * k)) & np.uint64(0xFF) for k in range(4)]
    out = np.zeros(x.shape, np.uint64)
    for i in range(4):
        index = (_u64(selector) >> np.uint64(4 * i)) & np.uint64(7)
        chosen = np.choose(index.astype(np.intp), bytes_)
        out |= chosen << np.uint64(8 * i)
    return out.astype(np.uint32)


def test_bit_field_funnel_and_lop3_rows_match_the_bit_loop_on_every_device() -> None:
    rng = np.random.default_rng(31)
    n = 512
    x, y, z = (rng.integers(0, 2**32, n, dtype=np.uint64).astype(np.uint32) for _ in range(3))
    pos = rng.integers(0, 32, n).astype(np.uint32)
    length = (rng.random(n) * (33 - pos)).astype(np.uint32)  # pos + length <= 32
    shift = rng.integers(0, 36, n).astype(np.uint32)
    selector = (rng.integers(0, 2**32, n, dtype=np.uint64) & np.uint64(0x77777777)).astype(np.uint32)
    field_mask = ((np.uint64(1) << _u64(length)) - np.uint64(1)) << _u64(pos)
    bfe_expected = ((_u64(x) >> _u64(pos)) & ((np.uint64(1) << _u64(length)) - np.uint64(1))).astype(np.uint32)
    bfi_expected = (((_u64(y) & ~field_mask) | ((_u64(x) << _u64(pos)) & field_mask)) & np.uint64(0xFFFFFFFF)).astype(
        np.uint32
    )
    for device in krn.devices():
        out = np.zeros(n, np.uint32)
        bfe_each[device](x, pos, length, out, launch=Items(n))
        np.testing.assert_array_equal(out, bfe_expected, err_msg=f"bfe on {device.target.arch}")
        out = np.zeros(n, np.uint32)
        bfi_each[device](x, y, pos, length, out, launch=Items(n))
        np.testing.assert_array_equal(out, bfi_expected, err_msg=f"bfi on {device.target.arch}")
        out = np.zeros(n, np.uint32)
        byte_perm_each[device](x, y, selector, out, launch=Items(n))
        np.testing.assert_array_equal(
            out, _byte_perm_reference(x, y, selector), err_msg=f"byte_perm on {device.target.arch}"
        )
        for kernel_fn, left, clamp, name in (
            (funnel_l_each, True, False, "funnelshift_l"),
            (funnel_lc_each, True, True, "funnelshift_lc"),
            (funnel_r_each, False, False, "funnelshift_r"),
            (funnel_rc_each, False, True, "funnelshift_rc"),
        ):
            out = np.zeros(n, np.uint32)
            kernel_fn[device](x, y, shift, out, launch=Items(n))
            expected = _funnel_reference(x, y, shift, left=left, clamp=clamp)
            np.testing.assert_array_equal(out, expected, err_msg=f"{name} on {device.target.arch}")
        out = np.zeros(n, np.uint32)
        xor3_each[device](x, y, z, out, launch=Items(n))
        np.testing.assert_array_equal(out, x ^ y ^ z, err_msg=f"lop3 xor3 on {device.target.arch}")
        out = np.zeros(n, np.uint32)
        majority_each[device](x, y, z, out, launch=Items(n))
        np.testing.assert_array_equal(
            out, (x & y) | (x & z) | (y & z), err_msg=f"lop3 majority on {device.target.arch}"
        )
