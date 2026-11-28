"""The adapter conformance suite: one compile, execute and refusal suite for every registered backend, on every device
`krn.devices()` lists, with the compile-only rows kept apart from the device rows.

The backends are `krn.backends.routes()`, and whether one admits a device is `Route.admits`, never a list kept here. For
each backend, device and kernel (the affine, the whole-tensor reduction and the tile GEMM):

- an admitted device either runs the kernel and agrees with NumPy within the contract, or refuses it by name (a
  `TargetError` in the named form);
- a device the backend does not admit refuses it by name when the backend is configured, with the registry's reason;
- a backend whose package is not installed skips by name with the registry's reason, which is not evidence.

`test_compile_only_*` lowers each kernel through the backend without launching it. `test_run_*` launches them. They are
separate tests on purpose, so a row that compiles but does not run is never counted as a run. The card round runs the
NVIDIA rows; the Mac runs the Apple and CPU rows.
"""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

import krn
from krn import Blocks, Matrix, Tiles, Vector, block, configure, items, kernel, pipelined, zeros
from krn import types as T
from krn.backends import routes
from krn.compiler.api import Kernel as IrKernel
from krn.debug import Artifact, Debug
from krn.errors import TargetError

ROUTE_NAMES = tuple(route.name for route in routes())
REDUCTION_THREADS = 64


@kernel
def affine(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x):
        out[i] = x[i] * 2.0 + 1.0


@kernel
def reduction(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    out[0] = x.sum()


@kernel
def gemm(a: Matrix[T.f32], b: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(16, 16)
    acc = zeros(T.f32, 16, 16)
    for ks in pipelined(a.shape[1], 16):
        acc += a[rows, ks] @ b[ks, cols]
    out[rows, cols] = acc


def named_refusal(error: TargetError) -> None:
    """A refusal by name: the named form, with the reason and what to do instead."""
    assert " is not available on " in str(error), str(error)
    assert "Instead:" in str(error), str(error)


def launches(device: krn.host.Device) -> dict[str, Callable[[], None]]:
    """One launch per kernel on `device`, each checking its own result against NumPy. Integer-valued operands keep the
    reduction and the GEMM exact in float32, so their checks are equalities."""
    rng = np.random.default_rng(23)
    x = rng.uniform(-4.0, 4.0, 64).astype(np.float32)
    ints = rng.integers(-3, 4, 64).astype(np.float32)
    a = rng.integers(-3, 4, (16, 16)).astype(np.float32)
    b = rng.integers(-3, 4, (16, 16)).astype(np.float32)

    def run_affine() -> None:
        out = krn.empty(64, dtype=T.f32, device=device)
        affine[device](krn.tensor(x, device=device), out)
        np.testing.assert_allclose(out.numpy(), x * 2.0 + 1.0, rtol=1e-6, err_msg=f"affine on {device}")

    def run_reduction() -> None:
        total = krn.empty(1, dtype=T.f32, device=device)
        reduction[device](krn.tensor(ints, device=device), total, launch=Blocks(1, threads=REDUCTION_THREADS))
        assert total.numpy()[0] == ints.sum(), f"reduction on {device}"

    def run_gemm() -> None:
        product = krn.empty((16, 16), dtype=T.f32, device=device)
        gemm[device](
            krn.tensor(a, device=device), krn.tensor(b, device=device), product, launch=Tiles((16, 16), (16, 16))
        )
        exact = (a.astype(np.float64) @ b.astype(np.float64)).astype(np.float32)
        np.testing.assert_array_equal(product.numpy(), exact, err_msg=f"gemm on {device}")

    return {"affine": run_affine, "reduction": run_reduction, "gemm": run_gemm}


def captures(device: krn.host.Device) -> dict[str, IrKernel]:
    """Each kernel captured for the device's target: a capture needs no device, only its target."""
    return {
        "affine": krn.debug.capture(affine, target=device.target),
        "reduction": krn.debug.capture(reduction, target=device.target),
        "gemm": krn.debug.capture(gemm, target=device.target),
    }


def registered(name: str):
    """The route of backend `name`, or a skip by name when its package is not installed on this machine."""
    route = next(route for route in routes() if route.name == name)
    if (reason := route.backend.unavailable_reason()) is not None:
        pytest.skip(f"backend {name} is not installed on this machine: {reason}")
    return route


@pytest.mark.parametrize("name", ROUTE_NAMES)
def test_compile_only_each_backend_lowers_or_refuses_each_kernel_by_name(name: str, tmp_path: Path) -> None:
    route = registered(name)
    for device in krn.devices():
        for captured in captures(device).values():
            with configure(backend=name):
                if not route.admits(device.target):
                    with pytest.raises(TargetError) as refused:
                        krn.debug.inspect_kernel(
                            captured, device.target, debug=Debug(keep=frozenset({Artifact.SOURCE}))
                        )
                    named_refusal(refused.value)
                    continue
                try:
                    krn.debug.inspect_kernel(
                        captured, device.target, debug=Debug(keep=frozenset({Artifact.SOURCE}), dump_dir=tmp_path)
                    )
                except TargetError as refusal:
                    named_refusal(refusal)


@pytest.mark.parametrize("name", ROUTE_NAMES)
def test_run_each_backend_agrees_with_numpy_or_refuses_each_kernel_by_name(name: str) -> None:
    route = registered(name)
    for device in krn.devices():
        for run in launches(device).values():
            with configure(backend=name):
                if not route.admits(device.target):
                    with pytest.raises(TargetError, match=rf"backend '{name}' is not available on"):
                        run()
                    continue
                try:
                    run()
                except TargetError as refusal:
                    named_refusal(refusal)
