"""The product of two matrices on the Apple GPU, krn's routes against every competitor's, one table: for each stored
type and shape (m, k, n), the best mean call of every route, measured in one process with one protocol, and the error
of a sample of rows against the float64 product of the stored values. One JSON line a cell and route, written as it is
measured.

python apple_table.py <out.jsonl> [--types f16,bf16] [--shapes 1024x1024x1024,...] [--routes krn,mlx,...]

Run it in the bench-metal environment (krn, torch's MPS, MLX and the PyObjC frameworks) with
`env KMP_DUPLICATE_LIB_OK=TRUE PYTHONPATH=<tree>/src`, with nothing else on the GPU.
"""

import gc
import importlib.util
import json
import logging
import sys
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import ClassVar

import ml_dtypes
import numpy as np

import krn
from krn import lib
from krn.lib.lib import dispatcher
from krn.runtime.settings import Lib, configure

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[3]
FOLDER = ROOT / "tests" / "bench" / "L1_001_square_matmul"
SQUARE = (256, 512, 1024, 2048, 4096, 8192)
SHAPES = (*((n, n, n) for n in SQUARE), (4096, 4096, 256), (256, 4096, 4096), (8192, 1024, 1024))
TYPES = ("f16", "bf16", "f32", "f8e4m3fn")
STORED = {
    "f16": np.float16,
    "bf16": ml_dtypes.bfloat16,
    "f32": np.float32,
    "f8e4m3fn": ml_dtypes.float8_e4m3fn,
}
ROUNDS, BATCHES, BATCH_SECONDS, SAMPLE_ROWS = 3, 2, 0.15, 8


@dataclass(frozen=True)
class Prepared:
    """One route set up for one cell: `call` enqueues a product, `wait` returns when everything enqueued is done, and
    `fetch` is the last product as float32."""

    call: Callable[[], None]
    wait: Callable[[], None]
    fetch: Callable[[], np.ndarray]
    detail: str = ""


class Contestant(ABC):
    """A route of the table: what it takes, and how it is set up on a cell's operands (float32 values already rounded to
    the stored type, and that type's numpy name)."""

    name: ClassVar[str]

    def refusal(self, stored: str) -> str | None:
        return None

    @abstractmethod
    def prepare(self, a: np.ndarray, b: np.ndarray, stored: str) -> Prepared: ...


@cache
def _load(name: str):
    """The leaderboard's version file `name` of the square product, imported once under its own name, which a kernel
    reads its annotations through."""
    spec = importlib.util.spec_from_file_location(name, FOLDER / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = sys.modules[name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _gpu():
    return next(d for d in krn.devices() if d.kind == "gpu")


def _stored(x: np.ndarray, stored: str) -> np.ndarray:
    return x.astype(STORED[stored])


class KrnWritten(Contestant):
    """The leaderboard's written kernel: 64 by 64 tiles, 16 of K a step (32 for a byte type), what the compiler takes
    for the rest."""

    name = "krn"

    def prepare(self, a: np.ndarray, b: np.ndarray, stored: str) -> Prepared:
        module, device = _load("_krn"), _gpu()
        left, right = (krn.tensor(_stored(x, stored), device=device) for x in (a, b))
        out = krn.empty((a.shape[0], b.shape[1]), dtype=module._output_type(_stored(a[:1, :1], stored), left.dtype), device=device)
        launch = krn.Tiles(out.shape, (module.ROWS, module.COLS))
        step = 32 if _stored(a[:1, :1], stored).dtype.itemsize == 1 else 16

        def call() -> None:
            module.matmul[device](left, right, out, step, launch=launch)

        return Prepared(call, device.sync, lambda: out.numpy().astype(np.float32))


class KrnAutotune(Contestant):
    """The leaderboard's measured schedule: its candidates timed on the operands, the fastest kept."""

    name = "krn_autotune"

    def prepare(self, a: np.ndarray, b: np.ndarray, stored: str) -> Prepared:
        module, device = _load("_krn_autotune"), _gpu()
        left, right = (krn.tensor(_stored(x, stored), device=device) for x in (a, b))
        out = krn.empty((a.shape[0], b.shape[1]), dtype=module._output_type(_stored(a[:1, :1], stored), left.dtype), device=device)
        schedule = module._fastest(left, right, out, device)
        launch = module._launch(out.shape, schedule)

        def call() -> None:
            module.matmul[device](left, right, out, *schedule[:4], launch=launch)

        return Prepared(call, device.sync, lambda: out.numpy().astype(np.float32), str(schedule))


class KrnLibrary(Contestant):
    """The host call `lib.matmul(a, b)`: the library's measured choice among its bodies, as it stands after the contest
    its eighth call starts, which this waits for."""

    name = "krn_library"
    mode = "auto"

    def prepare(self, a: np.ndarray, b: np.ndarray, stored: str) -> Prepared:
        module, device = _load("_krn"), _gpu()
        left, right = (krn.tensor(_stored(x, stored), device=device) for x in (a, b))
        out = krn.empty((a.shape[0], b.shape[1]), dtype=module._output_type(_stored(a[:1, :1], stored), left.dtype), device=device)

        def call() -> None:
            with configure(lib=Lib(mode=self.mode)):
                lib.matmul(left, right, out=out)

        for _ in range(10):
            call()
        device.sync()
        for contest in dispatcher(device.target).measuring:
            contest.join()
        with configure(lib=Lib(mode=self.mode)):
            route = lib.explain_matmul(left, right).algorithm
        return Prepared(call, device.sync, lambda: out.numpy().astype(np.float32), route)


class KrnPlan(KrnLibrary):
    """A plan of the product (`lib.plan_matmul`): the body chosen by timing each body's prepared run, and what a body
    builds on every call built once. It reads the tensors it was made on, as a kernel launched again does."""

    name = "krn_plan"

    def prepare(self, a: np.ndarray, b: np.ndarray, stored: str) -> Prepared:
        module, device = _load("_krn"), _gpu()
        left, right = (krn.tensor(_stored(x, stored), device=device) for x in (a, b))
        out = krn.empty((a.shape[0], b.shape[1]), dtype=module._output_type(_stored(a[:1, :1], stored), left.dtype), device=device)
        plan = lib.plan_matmul(left, right, out=out)
        return Prepared(plan, device.sync, lambda: out.numpy().astype(np.float32), plan.algorithm)


class KrnMps(KrnLibrary):
    """The library pinned to MPS's matrix multiplication, which it took before the NPU."""

    name = "krn_mps"
    mode = "mps"


class KrnNpu(KrnLibrary):
    """The library pinned to the NPU route, with the rows it splits between the engine and the GPU."""

    name = "krn_npu"
    mode = "npu"

    def refusal(self, stored: str) -> str | None:
        return None if stored == "f16" else "the NPU multiplies in float16"


class Mlx(Contestant):
    name = "mlx"

    def refusal(self, stored: str) -> str | None:
        return None if stored in ("f16", "bf16", "f32") else "MLX has no 8-bit float product"

    def prepare(self, a: np.ndarray, b: np.ndarray, stored: str) -> Prepared:
        import mlx.core as mx

        dtype = {"f16": mx.float16, "bf16": mx.bfloat16, "f32": mx.float32}[stored]
        left, right = (mx.array(x).astype(dtype) for x in (a, b))
        mx.eval(left, right)
        last: list[mx.array] = []

        def call() -> None:
            product = left @ right
            mx.async_eval(product)
            last[:] = [product]

        def fetch() -> np.ndarray:
            mx.eval(last[0])
            return np.array(last[0].astype(mx.float32))

        return Prepared(call, mx.synchronize, fetch)


class Torch(Contestant):
    name = "torch"

    def refusal(self, stored: str) -> str | None:
        return None if stored in ("f16", "bf16", "f32") else "torch's MPS has no 8-bit float product"

    def prepare(self, a: np.ndarray, b: np.ndarray, stored: str) -> Prepared:
        import torch

        dtype = {"f16": torch.float16, "bf16": torch.bfloat16, "f32": torch.float32}[stored]
        raw = {"f16": np.float16, "bf16": np.int16, "f32": np.float32}[stored]  # no conversion on the CPU: libomp hangs it
        left, right = (torch.from_numpy(_stored(x, stored).view(raw)).view(dtype).to("mps") for x in (a, b))
        last: list[torch.Tensor] = []

        def call() -> None:
            last[:] = [left @ right]

        def fetch() -> np.ndarray:
            torch.mps.synchronize()
            return last[0].float().cpu().numpy()

        return Prepared(call, torch.mps.synchronize, fetch)


class Metal:
    """What the two MPS routes share: the system device, a command queue, buffers holding numpy arrays."""

    def __init__(self) -> None:
        import Metal as metal

        self.api = metal
        self.device = metal.MTLCreateSystemDefaultDevice()
        self.queue = self.device.newCommandQueue()

    def buffer(self, x: np.ndarray):
        return self.device.newBufferWithBytes_length_options_(x.tobytes(), x.nbytes, self.api.MTLResourceStorageModeShared)

    def empty(self, nbytes: int):
        return self.device.newBufferWithLength_options_(nbytes, self.api.MTLResourceStorageModeShared)

    def committed(self, encode: Callable[[object], object | None]) -> object:
        """Encode into a new command buffer and commit it without waiting. `encode` returns the buffer to commit and
        wait on when that is not the one it was given: MPSGraph commits a big graph's buffer part way and goes on in a
        new one, which only its wrapper knows."""
        command = self.queue.commandBuffer()
        target = encode(command) or command
        target.commit()
        return target


class Mps(Contestant):
    """MPSMatrixMultiplication, the kernel under `lib.matmul` on this machine."""

    name = "mps"

    def refusal(self, stored: str) -> str | None:
        return None if stored in ("f16", "f32") else "MPSMatrixMultiplication has no bf16 or 8-bit product"

    def prepare(self, a: np.ndarray, b: np.ndarray, stored: str) -> Prepared:
        import MetalPerformanceShaders as mps

        m, k = a.shape
        n = b.shape[1]
        metal = Metal()
        code, itemsize = (mps.MPSDataTypeFloat16, 2) if stored == "f16" else (mps.MPSDataTypeFloat32, 4)
        left, right = (metal.buffer(_stored(x, stored)) for x in (a, b))
        out = metal.empty(m * n * itemsize)

        def matrix(buffer, rows: int, columns: int):
            descriptor = mps.MPSMatrixDescriptor.matrixDescriptorWithRows_columns_rowBytes_dataType_(
                rows, columns, columns * itemsize, code
            )
            return mps.MPSMatrix.alloc().initWithBuffer_offset_descriptor_(buffer, 0, descriptor)

        kernel = mps.MPSMatrixMultiplication.alloc().initWithDevice_transposeLeft_transposeRight_resultRows_resultColumns_interiorColumns_alpha_beta_(
            metal.device, False, False, m, n, k, 1.0, 0.0
        )
        operands = matrix(left, m, k), matrix(right, k, n), matrix(out, m, n)
        pending: list[object] = []

        def call() -> None:
            pending[:] = [metal.committed(lambda command: kernel.encodeToCommandBuffer_leftMatrix_rightMatrix_resultMatrix_(command, *operands))]

        def wait() -> None:
            pending[0].waitUntilCompleted()

        def fetch() -> np.ndarray:
            wait()
            dtype = np.float16 if stored == "f16" else np.float32
            return np.frombuffer(out.contents().as_buffer(m * n * itemsize), dtype=dtype).reshape(m, n).astype(np.float32)

        return Prepared(call, wait, fetch)


class MpsGraph(Contestant):
    """One MPSGraph matrix multiplication, built once for the cell."""

    name = "mpsgraph"

    def refusal(self, stored: str) -> str | None:
        return None if stored in ("f16", "bf16", "f32") else "MPSGraph has no 8-bit float product"

    def prepare(self, a: np.ndarray, b: np.ndarray, stored: str) -> Prepared:
        import MetalPerformanceShaders as mps
        import MetalPerformanceShadersGraph as mpsg

        m, k = a.shape
        n = b.shape[1]
        metal = Metal()
        code = {"f16": mps.MPSDataTypeFloat16, "bf16": mps.MPSDataTypeBFloat16, "f32": mps.MPSDataTypeFloat32}[stored]
        itemsize = 4 if stored == "f32" else 2
        raw = {"f16": np.float16, "bf16": np.uint16, "f32": np.float32}[stored]
        graph = mpsg.MPSGraph.new()
        left_in, right_in = (graph.placeholderWithShape_dataType_name_(list(shape), code, None) for shape in ((m, k), (k, n)))
        result = graph.matrixMultiplicationWithPrimaryTensor_secondaryTensor_name_(left_in, right_in, None)
        shaped = {
            left_in: mpsg.MPSGraphShapedType.alloc().initWithShape_dataType_([m, k], code),
            right_in: mpsg.MPSGraphShapedType.alloc().initWithShape_dataType_([k, n], code),
        }
        executable = graph.compileWithDevice_feeds_targetTensors_targetOperations_compilationDescriptor_(
            mpsg.MPSGraphDevice.deviceWithMTLDevice_(metal.device), shaped, [result], None, None
        )
        buffers = [metal.buffer(_stored(x, stored).view(raw)) for x in (a, b)]
        out = metal.empty(m * n * itemsize)

        def data(buffer, shape: tuple[int, int]):
            return mpsg.MPSGraphTensorData.alloc().initWithMTLBuffer_shape_dataType_(buffer, list(shape), code)

        inputs, results = [data(buffers[0], (m, k)), data(buffers[1], (k, n))], [data(out, (m, n))]
        pending: list[object] = []

        def encode(command):
            wrapped = mps.MPSCommandBuffer.commandBufferWithCommandBuffer_(command)
            executable.encodeToCommandBuffer_inputsArray_resultsArray_executionDescriptor_(wrapped, inputs, results, None)
            return wrapped

        def call() -> None:
            pending[:] = [metal.committed(encode)]

        def wait() -> None:
            pending[0].waitUntilCompleted()

        def fetch() -> np.ndarray:
            wait()
            view = np.frombuffer(out.contents().as_buffer(m * n * itemsize), dtype=raw).reshape(m, n)
            return (view.view(ml_dtypes.bfloat16) if stored == "bf16" else view).astype(np.float32)

        return Prepared(call, wait, fetch)


ROUTES: dict[str, Contestant] = {
    c.name: c
    for c in (KrnWritten(), KrnAutotune(), KrnLibrary(), KrnPlan(), KrnMps(), KrnNpu(), Mlx(), Mps(), MpsGraph(), Torch())
}


def reference(a: np.ndarray, b: np.ndarray, stored: str, rows: np.ndarray) -> np.ndarray:
    """The float64 product of the stored values, for the sampled rows of the result."""
    left = _stored(a[rows], stored).astype(np.float64)
    return left @ _stored(b, stored).astype(np.float64)


class Timing:
    """The protocol: batches of calls sized to last `BATCH_SECONDS`, the best mean call over `ROUNDS` rounds that visit
    every route in turn, so that drift reaches them all alike."""

    def __init__(self, routes: dict[str, Prepared]) -> None:
        self.routes = routes
        self.calls: dict[str, int] = {}
        self.means: dict[str, list[float]] = {name: [] for name in routes}

    def measure(self) -> dict[str, list[float]]:
        for name, route in self.routes.items():
            for _ in range(2):
                route.call()
            route.wait()
            start = time.perf_counter()
            route.call()
            route.wait()
            self.calls[name] = max(2, min(2000, int(BATCH_SECONDS / max(time.perf_counter() - start, 1e-6))))
        for _ in range(ROUNDS):
            for name, route in self.routes.items():
                for _ in range(BATCHES):
                    start = time.perf_counter()
                    for _ in range(self.calls[name]):
                        route.call()
                    route.wait()
                    self.means[name].append((time.perf_counter() - start) / self.calls[name])
        return self.means


def cell(out, stored: str, shape: tuple[int, int, int], names: list[str], rng: np.random.Generator) -> None:
    m, k, n = shape
    a, b = (rng.uniform(-1, 1, extent).astype(np.float32) for extent in ((m, k), (k, n)))
    rows = np.unique(np.r_[0, m - 1, rng.integers(0, m, SAMPLE_ROWS)])
    want = reference(a, b, stored, rows)
    routes: dict[str, Prepared] = {}
    for name in names:
        if (why := ROUTES[name].refusal(stored)) is not None:
            out.write(json.dumps({"stored": stored, "m": m, "k": k, "n": n, "route": name, "refused": why}) + "\n")
            continue
        try:
            routes[name] = ROUTES[name].prepare(a, b, stored)
            routes[name].call()
            routes[name].wait()
        except Exception as refusal:  # a route that cannot run the cell is a row that says why
            out.write(json.dumps({"stored": stored, "m": m, "k": k, "n": n, "route": name, "refused": f"{type(refusal).__name__}: {' '.join(str(refusal).split())[:200]}"}) + "\n")
    means = Timing(routes).measure()
    for name, route in routes.items():
        error = float(np.abs(route.fetch()[rows] - want).max() / max(np.abs(want).max(), 1e-9))
        best = min(means[name])
        row = {"stored": stored, "m": m, "k": k, "n": n, "route": name, "us": best * 1e6, "tflops": 2 * m * k * n / best / 1e12,
               "error": error, "batches_us": [round(x * 1e6, 2) for x in means[name]], "detail": route.detail}
        out.write(json.dumps(row) + "\n")
        out.flush()
        logger.info(f"{stored} {m}x{k}x{n} {name}: {row['us']:.1f} us {row['tflops']:.2f} TFLOP/s error {error:.1e} {route.detail}")
    routes.clear()
    gc.collect()


def option(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(sys.argv[sys.argv.index(name) + 1].split(",")) if name in sys.argv else default


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    shapes = tuple(tuple(map(int, s.split("x"))) for s in option("--shapes", ())) or SHAPES
    names = list(option("--routes", tuple(ROUTES)))
    generator = np.random.default_rng(0)
    with open(sys.argv[1], "a") as sink:
        for kind in option("--types", TYPES):
            for extents in shapes:
                cell(sink, kind, extents, names, generator)
