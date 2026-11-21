"""The host CPU backend on every device `krn.devices()` lists, against NumPy and closed forms: an elementwise kernel,
a serial reduction, and the named refusal the CPU target documents. The CPU receipt pins the host the JIT compiles
for."""

import platform
from concurrent.futures import ThreadPoolExecutor

import llvmlite
import llvmlite.binding as llvm
import numpy as np
import pytest

import krn
from krn import Blocks, Items, Vector, debug, empty, grid, items, kernel, math
from krn import types as T
from krn._internals.jit import exports, host
from krn.errors import TargetError
from krn.frontend.groups import block


@kernel
def add_one(x):
    out = empty(x.shape, T.f32)
    i = grid.thread_rank()
    if i < x.shape[0]:
        out[i] = x[i] + 1
    return out


@kernel
def total(x, out):
    acc = T.f32(0)
    for i in range(x.shape[0]):
        acc += x[i]
    out[0] = acc


@kernel
def barrier_after_store(x):
    out = empty(x.shape, T.f32)
    i = grid.thread_rank()
    if i < x.shape[0]:
        out[i] = x[i]
    block.sync()
    return out


def test_elementwise_plus_one_matches_numpy_on_every_device() -> None:
    x = np.random.default_rng(0).standard_normal(1000).astype(np.float32)
    for device in krn.devices():
        np.testing.assert_array_equal(add_one[device](x).numpy(), x + np.float32(1))


def test_the_example_fixture_gives_two_three_four_on_every_device() -> None:
    x = np.array([1, 2, 3], np.float32)
    for device in krn.devices():
        np.testing.assert_array_equal(add_one[device](x).numpy(), np.array([2, 3, 4], np.float32))


def test_a_serial_sum_over_a_loop_is_exact_on_every_device() -> None:
    x = np.array([1, 2, 3], np.float32)
    for device in krn.devices():
        out = np.zeros(1, np.float32)
        total[device](x, out, launch=Blocks(1, threads=1))
        assert out[0] == np.float32(6)


def test_the_cpu_receipt_pins_the_host_the_jit_compiles_for() -> None:
    """The receipt matches what llvmlite and the platform report read independently, and the module the backend prints
    declares the same triple and DataLayout the receipt pins."""
    receipt = host()
    assert receipt.triple == llvm.get_default_triple()
    assert receipt.cpu == llvm.get_host_cpu_name()
    assert receipt.llvmlite_version == llvmlite.__version__
    assert receipt.llvm_version == ".".join(str(part) for part in llvm.llvm_version_info)
    assert receipt.architecture == platform.machine()
    assert receipt.system.startswith(platform.system())
    assert receipt.features == llvm.get_host_cpu_features().flatten()
    cpu = [device for device in krn.devices() if device.target.vendor == "cpu"]
    if not cpu:
        pytest.skip("the host CPU is not a listed device here")
    text = debug.emit(debug.capture(add_one, np.zeros(4, np.float32), target=cpu[0]), cpu[0].target)
    assert f'target triple = "{receipt.triple}"' in text
    assert f'target datalayout = "{receipt.datalayout}"' in text


def test_a_block_barrier_runs_on_the_cpu_as_a_phase_boundary() -> None:
    """The host runs a block's threads in lockstep rounds, so a barrier after the stores is a phase boundary and the
    kernel returns its input unchanged (test_cpu_block_barriers.py covers the shared-memory semantics)."""
    cpu = [device for device in krn.devices() if device.target.vendor == "cpu"]
    if not cpu:
        pytest.skip("the host CPU is not a listed device here")
    x = np.array([1, 2, 3, 4], np.float32)
    np.testing.assert_array_equal(barrier_after_store[cpu[0]](x, launch=Blocks(1, threads=4)).numpy(), x)


def _ordered(values: np.ndarray) -> np.ndarray:
    """The float32 bit patterns mapped to integers that increase with the value, so a difference counts ulps."""
    bits = values.view(np.int32)
    return np.where(bits < 0, -(bits & 0x7FFFFFFF), bits).astype(np.int64)


@kernel
def exp10_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.exp10(x[i])


@kernel
def exp10_f64(x: Vector[T.f64], out: Vector[T.f64]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.exp10(x[i])


def test_exp10_on_the_cpu_is_within_its_measured_bound_of_float64() -> None:
    """exp10 on the CPU is exp2(x * log2(10)) in float64, because the host exports no exp10f. Its stated bound is 1 ulp
    against the float64 reference, and its overflow and underflow sets must agree with the reference."""
    cpu = [device for device in krn.devices() if device.target.vendor == "cpu"]
    if not cpu:
        pytest.skip("the host CPU is not a listed device here")
    rng = np.random.default_rng(11)
    x = rng.uniform(-40, 40, 1 << 16).astype(np.float32)
    out = np.zeros(x.size, np.float32)
    exp10_each[cpu[0]](x, out, launch=Items(x.size))
    with np.errstate(over="ignore"):  # the reference overflows float32 exactly where exp10 does, and that is compared
        reference = np.power(np.float64(10.0), x.astype(np.float64)).astype(np.float32)
    finite = np.isfinite(reference)
    ulps = np.abs(_ordered(out[finite]) - _ordered(reference[finite]))
    assert ulps.max() <= 1, int(ulps.max())
    np.testing.assert_array_equal(np.isinf(out), np.isinf(reference))


def test_exp10_on_float64_follows_the_host_under_the_name_it_exports_and_is_refused_where_it_has_none() -> None:
    """A float64 exp10 calls the host's own function under the name the process exports.

    That name is `exp10` with glibc and `__exp10` on Darwin. A host that exports neither refuses the call by name: a
    call to a symbol the process lacks would crash it. Where it is called, it is within two ulps of the float64
    reference."""
    cpu = [device for device in krn.devices() if device.target.vendor == "cpu"]
    if not cpu:
        pytest.skip("the host CPU is not a listed device here")
    x = np.array([-300.0, -1.5, 0.0, 0.25, 2.0, 7.0])
    out = np.zeros_like(x)
    if exports("exp10") or exports("__exp10"):
        exp10_f64[cpu[0]](x, out, launch=Items(x.size))
        reference = np.power(np.float64(10.0), x)
        assert np.all(np.abs(out - reference) <= 2 * np.spacing(reference)), (out, reference)
    else:
        with pytest.raises(TargetError, match="exports no exp10"):
            exp10_f64[cpu[0]](x, out, launch=Items(x.size))


def test_one_compiled_kernel_launched_with_other_shapes_from_one_thread_and_from_threads_is_exact() -> None:
    """The form math-b saw: the same compiled kernel launched again with other shapes, in one process, first from one
    thread and then from eight threads at once. Each result equals NumPy exactly, so a reused program cannot bleed one
    launch's geometry or values into another."""
    cpu = [device for device in krn.devices() if device.target.vendor == "cpu"]
    if not cpu:
        pytest.skip("the host CPU is not a listed device here")
    device = cpu[0]
    rng = np.random.default_rng(7)
    for n in (1, 2, 3, 17, 255, 256, 257, 1000, 4096):
        x = rng.standard_normal(n).astype(np.float32)
        np.testing.assert_array_equal(add_one[device](x).numpy(), x + np.float32(1))

    def worker(seed: int) -> bool:
        local = np.random.default_rng(seed)
        for _ in range(20):
            x = local.standard_normal(int(local.integers(1, 3000))).astype(np.float32)
            if not np.array_equal(add_one[device](x).numpy(), x + np.float32(1)):
                return False
        return True

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert all(pool.map(worker, range(8)))


@kernel
def expf(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.exp(x[i])


def test_a_kernel_named_as_the_libm_function_it_calls_runs_on_every_device() -> None:
    """A host module declares `expf` to call it, so the launch enters the kernel by a name of its own."""
    x = np.array([0.0, 1.0, -2.5, 10.0], np.float32)
    for device in krn.devices():
        out = np.zeros_like(x)
        expf[device](x, out)
        np.testing.assert_allclose(out, np.exp(x.astype(np.float64)), rtol=3e-7)
