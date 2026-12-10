from collections.abc import Callable
from functools import partial

import numpy as np
import pytest

import krn
from krn import lib
from krn.errors import TargetError
from krn.facts.targets import NV
from krn.la.sparse import N1M2, N2M4, NM
from krn.lang.nv import loaded, nm_matmul
from krn.lib.lib import NoCandidate
from krn.runtime.host import Device

ML = pytest.importorskip("ml_dtypes")
M, K, N = 64, 256, 48


def reference_prune(dense: np.ndarray) -> np.ndarray:
    """Each group of four keeps its two largest magnitudes, ties to the earlier entry, and zeroes the other two."""
    pruned = np.zeros_like(dense)
    for row in range(dense.shape[0]):
        for start in range(0, dense.shape[1], 4):
            group = dense[row, start : start + 4]
            for position in sorted(sorted(range(4), key=lambda j: (-abs(group[j]), j))[:2]):
                pruned[row, start + position] = group[position]
    return pruned


def integers(seed: int, shape: tuple[int, int]) -> np.ndarray:
    return np.random.default_rng(seed).integers(-3, 4, size=shape).astype(np.float32)


@pytest.mark.parametrize("host", [np.float16, ML.bfloat16], ids=["f16", "bf16"])
def test_nm_product_is_exact_against_numpy_on_every_nvidia_device(host: type) -> None:
    devices = [device for device in krn.devices() if isinstance(device.target, NV)]
    if not devices:
        pytest.skip("no NVIDIA device is listed")
    dense = integers(11, (M, K))
    b = integers(12, (K, N))
    pruned = reference_prune(dense)
    want = pruned.astype(np.float64) @ b.astype(np.float64)
    a_host = dense.astype(host)
    b_host = b.astype(host)
    for device in devices:
        a = NM.prune(krn.tensor(a_host, device=device), N2M4)
        out = nm_matmul(a, krn.tensor(b_host, device=device)).numpy()
        np.testing.assert_array_equal(out, want.astype(np.float32), err_msg=f"2:4 product on {device.target.arch}")


def test_nm_product_accepts_a_strided_dense_operand_on_every_nvidia_device() -> None:
    devices = [device for device in krn.devices() if isinstance(device.target, NV)]
    if not devices:
        pytest.skip("no NVIDIA device is listed")
    dense = integers(21, (M, K))
    b = integers(22, (N, K)).T
    want = reference_prune(dense).astype(np.float64) @ b.astype(np.float64)
    for device in devices:
        a = NM.prune(krn.tensor(dense.astype(np.float16), device=device), N2M4)
        stored = krn.tensor(np.ascontiguousarray(b.T).astype(np.float16), device=device)
        out = nm_matmul(a, stored.T).numpy()
        np.testing.assert_array_equal(out, want.astype(np.float32), err_msg=f"strided b on {device.target.arch}")


def test_nm_product_refuses_targets_without_sparse_tensor_cores_by_name() -> None:
    others = [device for device in krn.devices() if not isinstance(device.target, NV)]
    if not others:
        pytest.skip("every listed device is NVIDIA, so no target lacks the sparse tensor cores")
    for device in others:
        a = NM.prune(krn.tensor(integers(31, (M, K)).astype(np.float16), device=device), N2M4)
        with pytest.raises(TargetError, match=r"mma\.sp") as refusal:
            nm_matmul(a, krn.tensor(integers(32, (K, N)).astype(np.float16), device=device))
        assert device.target.arch in str(refusal.value), f"the refusal names {device.target.arch}"


def test_nm_prune_preserves_zero_fills_in_nan_groups() -> None:
    dense = np.ones((16, 32), dtype=np.float16)
    dense[0, :8] = [3, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan]
    sparse = NM.prune(krn.tensor(dense, device=krn.device()), N2M4)
    np.testing.assert_array_equal(sparse.to_dense()[0, :8], [3, 0, 0, 0, 0, 0, 0, 0])


def test_nm_from_dense_names_the_group_that_breaks_the_pattern() -> None:
    dense = reference_prune(integers(41, (M, K))).astype(np.float16)
    dense[5, 8:12] = [1, 2, 3, 0]
    with pytest.raises(ValueError, match="row 5 has 3 nonzero entries in columns 8 to 11"):
        NM.from_dense(krn.tensor(dense, device=krn.device()), N2M4)


def test_pattern_compression_keeps_input_precision_and_breaks_ties_by_column() -> None:
    a = np.array([[1.0, 1.0001, 1.0002, -1.0, -2.0, 2.0, 2.0, 1.0]], np.float32)
    values, positions = N2M4.compress(a)
    np.testing.assert_array_equal(positions, [[[1, 2], [0, 1]]])
    np.testing.assert_array_equal(values, a[:, [1, 2, 4, 5]].reshape(1, 2, 2))
    _, half_positions = N2M4.compress(a.astype(np.float16))
    np.testing.assert_array_equal(half_positions[0, 0], [0, 1])


@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
def test_pattern_compression_orders_adjacent_64_bit_magnitudes(dtype) -> None:
    limit = np.iinfo(dtype).max
    highest = -(limit + 1) if dtype is np.int64 else limit
    dense = np.array([[limit - 2, limit - 1, highest, 1]], dtype=dtype)
    values, positions = N2M4.compress(dense)
    np.testing.assert_array_equal(positions, [[[1, 2]]])
    np.testing.assert_array_equal(values[0, 0], dense[0, 1:3])


def test_nm_prune_keeps_the_reference_and_decompresses_to_it() -> None:
    device = krn.device()
    dense = integers(51, (M, K)).astype(np.float16)
    a = NM.prune(krn.tensor(dense, device=device), N2M4)
    np.testing.assert_array_equal(a.to_dense(), reference_prune(dense.astype(np.float32)).astype(np.float16))


def nvidia_devices() -> list[Device]:
    devices = [device for device in krn.devices() if isinstance(device.target, NV)]
    if not devices:
        pytest.skip("no NVIDIA device is listed")
    return devices


def refused_below(device: Device, minimum_sm: int, product: Callable[[], object]) -> bool:
    """Whether `device` lacks the instruction. Then the product must be refused by name, the error naming the sm it
    needs and the device, and the caller moves on."""
    target = device.target
    if not isinstance(target, NV) or target.sm >= minimum_sm:
        return False
    with pytest.raises(TargetError, match=f"sm_{minimum_sm}") as refusal:
        product()
    assert target.arch in str(refusal.value), f"the refusal names {target.arch}"
    return True


def reference_prune_pairs(dense: np.ndarray) -> np.ndarray:
    """Each pair keeps its larger magnitude, ties to the earlier entry, and zeroes the other."""
    pruned = np.zeros_like(dense)
    for row in range(dense.shape[0]):
        for start in range(0, dense.shape[1], 2):
            first, second = dense[row, start], dense[row, start + 1]
            keep = start if abs(first) >= abs(second) else start + 1
            pruned[row, keep] = dense[row, keep]
    return pruned


def truncate_tf32(x: np.ndarray) -> np.ndarray:
    """The f32 values as the tf32 unit reads them: the low 13 mantissa bits dropped, the rest kept."""
    return (x.view(np.uint32) & np.uint32(0xFFFFE000)).view(np.float32)


@pytest.mark.parametrize("host", [np.int8, np.uint8], ids=["s8", "u8"])
def test_nm_integer_product_accumulates_in_i32_against_numpy_on_every_nvidia_device(host: type) -> None:
    dense, b = integers(101, (M, K)), integers(102, (K, N))
    if host is np.uint8:
        dense, b = np.abs(dense), np.abs(b)
    want = (reference_prune(dense).astype(np.float64) @ b.astype(np.float64)).astype(np.int32)
    for device in nvidia_devices():
        a = NM.prune(krn.tensor(dense.astype(host), device=device), N2M4)
        b_device = krn.tensor(b.astype(host), device=device)
        if refused_below(device, 80, partial(nm_matmul, a, b_device)):
            continue
        out = nm_matmul(a, b_device).numpy()
        assert out.dtype == np.int32, "the integer rows accumulate in i32"
        np.testing.assert_array_equal(out, want, err_msg=f"{host.__name__} product on {device.target.arch}")


@pytest.mark.parametrize("host", [ML.float8_e4m3fn, ML.float8_e5m2], ids=["e4m3", "e5m2"])
def test_nm_fp8_product_is_exact_on_sm_89_and_refused_by_name_below_it(host: type) -> None:
    dense, b = integers(111, (M, K)), integers(112, (K, N))
    want = (reference_prune(dense).astype(np.float64) @ b.astype(np.float64)).astype(np.float32)
    for device in nvidia_devices():
        a = NM.prune(krn.tensor(dense.astype(host), device=device), N2M4)
        b_device = krn.tensor(b.astype(host), device=device)
        if refused_below(device, 89, partial(nm_matmul, a, b_device)):
            continue
        out = nm_matmul(a, b_device).numpy()
        np.testing.assert_array_equal(out, want, err_msg=f"{host.__name__} product on {device.target.arch}")


def test_nm_tf32_product_reads_its_operands_truncated_to_tf32_on_every_nvidia_device() -> None:
    dense = np.random.default_rng(91).standard_normal((M, K)).astype(np.float32)
    b = np.random.default_rng(92).standard_normal((K, N)).astype(np.float32)
    a_operand, b_operand = truncate_tf32(reference_prune_pairs(dense)), truncate_tf32(b)
    want = a_operand.astype(np.float64) @ b_operand.astype(np.float64)
    scale = np.abs(a_operand).astype(np.float64) @ np.abs(b_operand).astype(np.float64)
    for device in nvidia_devices():
        a = NM.prune(krn.tensor(dense, device=device), N1M2)
        b_device = krn.tensor(b, device=device)
        if refused_below(device, 80, partial(nm_matmul, a, b_device, precision="tf32")):
            continue
        out = nm_matmul(a, b_device, precision="tf32").numpy()
        assert np.all(np.abs(out - want) <= 1e-5 * scale), f"tf32 product on {device.target.arch}"


def test_lib_spmm_runs_the_nm_row_on_the_default_nvidia_device_against_numpy() -> None:
    device = krn.device()
    if not (isinstance(device.target, NV) and device.target.sm >= 80):
        pytest.skip("the library row runs on the default device, which is not an NVIDIA sm_80 or newer device")
    dense, b = integers(61, (M, K)), integers(62, (K, N))
    a = NM.prune(krn.tensor(dense.astype(np.float16), device=device), N2M4)
    out = lib.spmm(a, krn.tensor(b.astype(np.float16), device=device)).numpy()
    assert out.dtype == np.float32, "the 2:4 row writes f32 whatever its f16 operands"
    want = reference_prune(dense).astype(np.float64) @ b.astype(np.float64)
    np.testing.assert_array_equal(out, want.astype(np.float32), err_msg=f"lib.spmm on {device.target.arch}")


def test_lib_spmm_refuses_the_nm_row_by_name_without_sparse_tensor_cores() -> None:
    device = krn.device()
    if isinstance(device.target, NV) and device.target.sm >= 80:
        pytest.skip("the default device has sparse tensor cores, so the library row runs there")
    a = NM.prune(krn.tensor(integers(71, (M, K)).astype(np.float16), device=device), N2M4)
    with pytest.raises(NoCandidate, match="2:4 structured sparse tensor cores need an NVIDIA sm_80 or newer device"):
        lib.spmm(a, krn.tensor(integers(72, (K, N)).astype(np.float16), device=device))


RAGGED = ((16, 64, 8), (48, 192, 24), (80, 128, 40), (32, 256, 16), (256, 256, 256))


@pytest.mark.parametrize(
    ("host", "minimum_sm"),
    [(np.float16, 80), (ML.bfloat16, 80), (np.int8, 80), (np.uint8, 80), (ML.float8_e4m3fn, 89), (ML.float8_e5m2, 89)],
    ids=["f16", "bf16", "s8", "u8", "e4m3", "e5m2"],
)
@pytest.mark.parametrize(("rows", "k", "columns"), RAGGED)
def test_nm_product_is_exact_on_ragged_shapes_on_every_nvidia_device(
    host: type, minimum_sm: int, rows: int, k: int, columns: int
) -> None:
    dense, b = integers(201, (rows, k)), integers(202, (k, columns))
    if host is np.uint8:
        dense, b = np.abs(dense), np.abs(b)
    want = reference_prune(dense).astype(np.float64) @ b.astype(np.float64)
    for device in nvidia_devices():
        a = NM.prune(krn.tensor(dense.astype(host), device=device), N2M4)
        b_device = krn.tensor(b.astype(host), device=device)
        if refused_below(device, minimum_sm, partial(nm_matmul, a, b_device)):
            continue
        out = nm_matmul(a, b_device).numpy()
        np.testing.assert_array_equal(
            out, want.astype(out.dtype), err_msg=f"{host.__name__} {rows}x{k}x{columns} on {device.target.arch}"
        )


def test_nm_product_repeats_on_one_loaded_kernel_and_reports_it_loaded() -> None:
    device = krn.device()
    if not (isinstance(device.target, NV) and device.target.sm >= 80):
        pytest.skip("the default device is not an NVIDIA sm_80 or newer device")
    dense, b = integers(211, (128, 256)), integers(212, (256, 128))
    a = NM.prune(krn.tensor(dense.astype(np.float16), device=device), N2M4)
    b_device = krn.tensor(b.astype(np.float16), device=device)
    first = nm_matmul(a, b_device).numpy()
    assert loaded(a, 128), "a launched product reports its kernel loaded, so a graph capture may record it"
    np.testing.assert_array_equal(nm_matmul(a, b_device).numpy(), first, err_msg="a second launch of the same kernel")


def test_sparse_kernel_exports_a_shared_symbol_the_ptx_assembler_can_read() -> None:
    import re

    from llvmlite import binding as llvm

    from krn._internals.nvvm import sparse_mma
    from krn.compiler.dtypes import F16

    ins = sparse_mma.instruction(F16, 2, 4, "sm_90a")
    module = llvm.parse_assembly(sparse_mma.module(ins, sparse_mma.tiling(ins, 16, 8, 4096)))
    module.verify()
    llvm.initialize_all_targets()
    llvm.initialize_all_asmprinters()
    try:
        target = llvm.Target.from_triple("nvptx64-nvidia-cuda")
    except RuntimeError:
        pytest.skip("this LLVM build has no NVPTX target")
    ptx = target.create_target_machine(cpu="sm_90a", features="+ptx86").emit_assembly(module)
    external = next(line for line in ptx.splitlines() if ".extern .shared" in line)
    assert re.fullmatch(r"\s*\.extern \.shared \.align 16 \.b8 [a-zA-Z_][\w$]*\[\];", external)
