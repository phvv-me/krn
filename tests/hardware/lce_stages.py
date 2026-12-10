"""The stages of the linear cross entropy folder's krn version, timed apart on every device krn lists.

The first route is the product through `lib.matmul`, with the classifier read transposed (as the folder does) and
stored transposed, then a row statistic over a `logits[row, :]` tile; the second is the product into float32, then
`la.log_softmax` and a gather of each token's class, the folder's route since December 7, when the first route's row
statistic took 16.5 ms at one token on the GH200 against torch's 0.39. `explain_matmul` names the body each product
took and the row kernel's `explain()` how krn mapped its tile.

argv: token counts. Run from a tree's root with `PYTHONPATH=src:.`.
"""

import itertools
import logging
import statistics
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

import krn
from krn import arange, items, kernel, la, lib, math
from krn import types as T
from krn.errors import BackendUnavailable, CaptureError, HardwareError, KernelError, KernelErrorGroup

log = logging.getLogger("lce_stages")
DIM, CLASSES = 2048, 128256
REFUSALS = (BackendUnavailable, CaptureError, HardwareError, KernelError, KernelErrorGroup)


@kernel
def row_losses(logits, targets, parts, classes: int) -> None:
    for row in items(logits.shape[0]):
        values = logits[row, :].to(T.f32)
        label = math.min((targets[row, :].to(T.f32).sum() * classes).to(T.i32), T.i32(classes - 1))
        chosen = math.where(arange(classes) == label, values, 0.0).sum()
        parts[row] = values.logsumexp() - chosen


@kernel
def picked(logp, targets, parts, classes: int) -> None:
    for row in items(logp.shape[0]):
        label = math.min((targets[row, :].to(T.f32).sum() * classes).to(T.i32), T.i32(classes - 1))
        parts[row] = -logp[row, label]


@dataclass(frozen=True, kw_only=True)
class Operands:
    """One case's tensors on a device: the inputs, the classifier stored transposed, and logits in two types."""

    embeddings: krn.Tensor
    classifier: krn.Tensor
    stored: krn.Tensor
    targets: krn.Tensor
    logits: krn.Tensor
    wide: krn.Tensor
    parts: krn.Tensor

    @classmethod
    def drawn(cls, device: krn.Device, kind: type[np.floating], tokens: int) -> Operands:
        rng = np.random.default_rng(7)

        def held(shape: tuple[int, int], scale: float = 1.0) -> krn.Tensor:
            return krn.tensor((rng.standard_normal(shape, dtype=np.float32) * scale).astype(kind), device=device)

        classifier = held((CLASSES, DIM), 1 / 64)
        return cls(
            embeddings=held((tokens, DIM)),
            classifier=classifier,
            stored=held((DIM, CLASSES), 1 / 64),
            targets=krn.tensor(rng.random((tokens, 1), dtype=np.float32).astype(kind), device=device),
            logits=krn.empty((tokens, CLASSES), dtype=classifier.dtype, device=device),
            wide=krn.empty((tokens, CLASSES), dtype=T.f32, device=device),
            parts=krn.empty(tokens, dtype=T.f32, device=device),
        )

    def error(self) -> float:
        """Return the largest error of `parts` against the float64 loss of `wide`, over the largest loss."""
        values = self.wide.numpy().astype(np.float64)
        targets = self.targets.numpy()[:, 0].astype(np.float32)
        label = np.minimum((targets * np.float32(CLASSES)).astype(np.int64), CLASSES - 1)
        top = values.max(axis=1)
        exact = np.log(np.exp(values - top[:, None]).sum(axis=1)) + top - values[np.arange(len(values)), label]
        return float(np.abs(self.parts.numpy() - exact).max() / np.abs(exact).max())


def milliseconds(call: Callable[[], krn.Tensor | None], device: krn.Device) -> float:
    call()
    device.sync()
    times = []
    for _ in range(5):
        start = time.perf_counter()
        call()
        device.sync()
        times.append(time.perf_counter() - start)
    return 1e3 * statistics.median(times)


def tile_route(case: Operands, device: krn.Device) -> tuple[float, float, float]:
    """Return the times of the product of C.T, of C stored transposed, and of the tile row statistic."""
    read = milliseconds(lambda: lib.matmul(case.embeddings, case.classifier.T, out=case.logits), device)
    held = milliseconds(lambda: lib.matmul(case.embeddings, case.stored, out=case.logits), device)
    rows = milliseconds(lambda: row_losses(case.logits, case.targets, case.parts, CLASSES), device)
    return read, held, rows


def lines_route(case: Operands, device: krn.Device) -> tuple[float, float, float]:
    """Return the times of the product into float32, of `la.log_softmax` and of the class gather."""
    widened = milliseconds(lambda: lib.matmul(case.embeddings, case.classifier.T, out=case.wide), device)
    lines = milliseconds(lambda: la.log_softmax(case.wide), device)
    logp = la.log_softmax(case.wide)
    gather = milliseconds(lambda: picked(logp, case.targets, case.parts, CLASSES), device)
    return widened, lines, gather


def stages(device: krn.Device, dtype: str, tokens: int) -> None:
    kind = {"f32": np.float32, "f16": np.float16}[dtype]
    case = Operands.drawn(device, kind, tokens)
    with device:
        body = lib.explain_matmul(case.embeddings, case.classifier.T, out=case.logits)
        tile, lines = tile_route(case, device), lines_route(case, device)
    floor = 1e3 * CLASSES * DIM * np.dtype(kind).itemsize / (device.adapter.peak.memory_bandwidth_gbs or np.nan) / 1e9
    log.info(
        "%s %s tokens=%d, the classifier's read floor %.3f ms, product body %s",
        device.kind,
        dtype,
        tokens,
        floor,
        body.algorithm,
    )
    log.info("  tile route: product of C.T %.3f ms, of C stored transposed %.3f, row statistic %.3f", *tile)
    log.info(
        "  lines route: product into f32 %.3f ms, la.log_softmax %.3f, gather %.3f, relative error %.1e",
        *lines,
        case.error(),
    )
    explained = str(row_losses.explain(case.logits, case.targets, case.parts, CLASSES))
    log.info("  row kernel: %s", explained.replace("\n", " | ")[:1500])


def main(counts: Sequence[int]) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for device, dtype, tokens in itertools.product(krn.devices(), ("f32", "f16"), counts):
        try:
            stages(device, dtype, tokens)
        except REFUSALS as error:
            log.info("%s %s tokens=%d refused: %s", device.kind, dtype, tokens, str(error)[:300])


if __name__ == "__main__":
    main([int(n) for n in sys.argv[1:]])
