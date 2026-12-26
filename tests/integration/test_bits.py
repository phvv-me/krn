import numpy as np

import krn
from krn import Items, Vector, items, kernel, math
from krn import types as T


@kernel
def bfe_each(x: Vector[T.u32], pos: Vector[T.u32], length: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(x):
        out[i] = math.bfe(x[i], pos[i], length[i])


@kernel
def bfi_each(
    insert: Vector[T.u32], base: Vector[T.u32], pos: Vector[T.u32], length: Vector[T.u32], out: Vector[T.u32]
) -> None:
    for i in items(insert):
        out[i] = math.bfi(insert[i], base[i], pos[i], length[i])


@kernel
def byte_perm_each(x: Vector[T.u32], y: Vector[T.u32], selector: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(x):
        out[i] = math.byte_perm(x[i], y[i], selector[i])


@kernel
def funnel_l_each(lo: Vector[T.u32], hi: Vector[T.u32], shift: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(lo):
        out[i] = math.funnelshift_l(lo[i], hi[i], shift[i])


@kernel
def funnel_lc_each(lo: Vector[T.u32], hi: Vector[T.u32], shift: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(lo):
        out[i] = math.funnelshift_lc(lo[i], hi[i], shift[i])


@kernel
def funnel_r_each(lo: Vector[T.u32], hi: Vector[T.u32], shift: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(lo):
        out[i] = math.funnelshift_r(lo[i], hi[i], shift[i])


@kernel
def funnel_rc_each(lo: Vector[T.u32], hi: Vector[T.u32], shift: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(lo):
        out[i] = math.funnelshift_rc(lo[i], hi[i], shift[i])


@kernel
def xor3_each(a: Vector[T.u32], b: Vector[T.u32], c: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(a):
        out[i] = math.lop3(a[i], b[i], c[i], 0x96)


@kernel
def majority_each(a: Vector[T.u32], b: Vector[T.u32], c: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(a):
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
    length = (rng.random(n) * (33 - pos)).astype(np.uint32)
    shift = rng.integers(0, 36, n).astype(np.uint32)
    selector = (rng.integers(0, 2**32, n, dtype=np.uint64) & np.uint64(0x77777777)).astype(np.uint32)
    field_mask = ((np.uint64(1) << _u64(length)) - np.uint64(1)) << _u64(pos)
    bfe_expected = ((_u64(x) >> _u64(pos)) & ((np.uint64(1) << _u64(length)) - np.uint64(1))).astype(np.uint32)
    bfi_expected = (((_u64(y) & ~field_mask) | ((_u64(x) << _u64(pos)) & field_mask)) & np.uint64(0xFFFFFFFF)).astype(
        np.uint32
    )
    for device in krn.devices():
        with device:
            out = np.zeros(n, np.uint32)
            bfe_each(x, pos, length, out, launch=Items(n))
            np.testing.assert_array_equal(out, bfe_expected, err_msg=f"bfe on {device.target.arch}")
            out = np.zeros(n, np.uint32)
            bfi_each(x, y, pos, length, out, launch=Items(n))
            np.testing.assert_array_equal(out, bfi_expected, err_msg=f"bfi on {device.target.arch}")
            out = np.zeros(n, np.uint32)
            byte_perm_each(x, y, selector, out, launch=Items(n))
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
                kernel_fn(x, y, shift, out, launch=Items(n))
                expected = _funnel_reference(x, y, shift, left=left, clamp=clamp)
                np.testing.assert_array_equal(out, expected, err_msg=f"{name} on {device.target.arch}")
            out = np.zeros(n, np.uint32)
            xor3_each(x, y, z, out, launch=Items(n))
            np.testing.assert_array_equal(out, x ^ y ^ z, err_msg=f"lop3 xor3 on {device.target.arch}")
            out = np.zeros(n, np.uint32)
            majority_each(x, y, z, out, launch=Items(n))
            np.testing.assert_array_equal(
                out, (x & y) | (x & z) | (y & z), err_msg=f"lop3 majority on {device.target.arch}"
            )
