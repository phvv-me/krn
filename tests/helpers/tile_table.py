"""Generated status table for the public methods of krn.frontend.tile.Tile, per device column.

Regenerate from the workspace root (on the Mac; the NVIDIA columns are filled by the card rounds):
    mb run --timeout 900 --env krn python krn/krn.py/tests/helpers/tile_table.py
The table is written to TABLE and its summary is logged.
Columns: each device krn.devices() lists on this machine (executed / partial / refused / mismatch / compile failure),
and the NVIDIA columns, which read "card pending" until a card round runs them. A method with no runner entry in the
house test (tests/integration/test_tile_methods.py) reads "no runner entry". The house caller column is a text search
of tests/ for `.name(`: a hit names a file that calls the method somewhere, not a verified call on a Tile. The
generator never marks a method executed without running it.
"""

import ast
import logging
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]  # krn/krn.py
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import krn  # noqa: E402
from krn.errors import (  # noqa: E402
    CaptureError,
    CompileFailure,
    TargetError,
)
from tests.integration import test_tile_methods as runner  # noqa: E402

log = logging.getLogger(__name__)
TABLE = pathlib.Path("/tmp/krn/tile_table_generated.md")
NVIDIA = ("nv/gpu silo RTX 5080", "nv/gpu pedro-cvlab RTX 4090", "nv/gpu crimson RTX 3090 GPU 1")


def tile_names() -> list[str]:
    tree = ast.parse((ROOT / "src/krn/frontend/tile.py").read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Tile")
    return sorted({f.name for f in cls.body if isinstance(f, ast.FunctionDef) and not f.name.startswith("_")})


def callers_of(name: str) -> str:
    needle = f".{name}("
    for path in sorted((ROOT / "tests").rglob("*.py")):
        try:
            if needle in path.read_text():
                return str(path.relative_to(ROOT))
        except UnicodeDecodeError:
            continue
    return "none found"


def status(run) -> str:
    try:
        run()
    except AssertionError:
        return "mismatch"
    except CompileFailure:  # a printer or compiler defect, never a named refusal, even when its text says "Instead:"
        return "compile failure (defect)"
    except (TargetError, CaptureError) as error:
        return "refused" if "Instead:" in str(error) else "refused (no Instead)"
    return "executed"


def reference_of(name: str):
    """The NumPy reference and domain of a method, from the house table or the later groups' table."""
    return runner.REFERENCE.get(name) or runner.REFERENCE_MORE.get(name)


def measure(name: str, device) -> str:
    if name.endswith("_") and name[:-1] in runner.TILE_INPLACE:
        base = name[:-1]
        reference, domain = reference_of(base)
        x = runner._matrix(domain)
        want = reference(x.astype(np.float64))
        return status(lambda: _inplace(base, device, x, want))
    if name in runner.GROUP4_ROWS:
        kernel_of, reference, domain = runner.GROUP4_ROWS[name]
        x = runner._matrix(domain)
        want = reference(x.astype(np.float64))
        return status(lambda: _row(kernel_of, device, x, want, name))
    if name in runner.GROUP4_ARG:
        kernel_of, _ = runner.GROUP4_ARG[name]
        x = runner._matrix(runner.GENERAL)
        want = (np.argmax if name == "argmax" else np.argmin)(x, axis=1)
        return status(lambda: _arg(kernel_of, device, x, want, name))
    if name in GROUP5_NAMES:
        return group5_status(name, device)
    if name in runner.GROUP6_RUNS:
        return group6_status(name, device)
    if name == "cumsum":
        kernel_of, reference, domain = runner.GROUP4_CUMSUM
        x = runner._wide(domain)
        want = reference(x.astype(np.float64))
        return status(lambda: _cumsum(kernel_of, device, x, want))
    if reference_of(name) is None:
        return "no runner entry"
    reference, domain = reference_of(name)
    x = runner._matrix(domain)
    want = reference(x.astype(np.float64))
    if name in runner.REFERENCE_MORE and name not in runner.REFERENCE:
        return status(lambda: _tile_more(name, device, x, want))
    tile_state = status(lambda: _tile(name, device, x, want))
    tensor_state = status(lambda: _tensor(name, device, x, want))
    if tile_state == tensor_state == "executed":
        return "executed"
    if "executed" in (tile_state, tensor_state):
        return f"partial (tile {tile_state}; in place {tensor_state})"
    return tile_state


GROUP5_NAMES = {"softmax", "log_softmax", "softmax_", "log_softmax_"}


def group6_status(name: str, device) -> str:
    """A group 6 runner returns "executed" or "refused" after asserting its result or its named refusal."""
    labels: list[str] = []

    def run() -> None:
        labels.append(runner.GROUP6_RUNS[name](device))

    outcome = status(run)
    return labels[0] if outcome == "executed" else outcome


def group5_status(name: str, device) -> str:
    """Each softmax-family form on the 5 by 256 matrix, one warp per row; the launch is the test's."""
    x = runner._wide(runner.GENERAL)
    launch = runner.Blocks(1, 5, threads=32)
    if name == "softmax":
        want = runner._softmax_rows(x.astype(np.float64))

        def run():
            out = np.zeros_like(x)
            runner.tile_softmax[device](x, out, launch=launch)
            runner._check(out, want, f"softmax on {device}")
    elif name == "log_softmax":
        want = runner._log_softmax_rows(x.astype(np.float64))

        def run():
            out = np.zeros_like(x)
            runner.tile_log_softmax[device](x, out, launch=launch)
            runner._check(out, want, f"log_softmax on {device}")
    elif name == "softmax_":
        want = runner._softmax_blocks(x.astype(np.float64))

        def run():
            stored = x.copy()
            runner.tile_inplace_softmax_blocks[device](stored, launch=launch)
            runner._check(stored, want, f"softmax_ blocks on {device}")
    else:
        want = runner._log_softmax_blocks(x.astype(np.float64))

        def run():
            stored = x.copy()
            runner.tile_inplace_log_softmax_blocks[device](stored, launch=launch)
            runner._check(stored, want, f"log_softmax_ blocks on {device}")

    return status(run)


def _row(kernel_of, device, x, want, name):
    out = np.zeros((5, 1), np.float32)
    kernel_of[device](x, out)
    np.testing.assert_allclose(out, want, rtol=1e-4, atol=1e-5, err_msg=f"{name} on {device}")


def _arg(kernel_of, device, x, want, name):
    out = np.zeros((5, 1), np.int32)
    kernel_of[device](x, out)
    np.testing.assert_array_equal(out.ravel(), want, err_msg=f"{name} on {device}")


def _cumsum(kernel_of, device, x, want):
    out = np.zeros_like(x)
    kernel_of[device](x, out, launch=runner.Blocks(1, 5, threads=32))
    runner._check(out, want, f"cumsum on {device}")


def _tile_more(name, device, x, want):
    out = np.zeros_like(x)
    runner.TILE_MORE[name][device](x, out)
    runner._check(out, want, f"tile {name} on {device}")


def _inplace(name, device, x, want):
    stored = x.copy()
    runner.TILE_INPLACE[name][device](stored)
    runner._check(stored, want, f"tile {name}_ on {device}")


def _tile(name, device, x, want):
    out = np.zeros_like(x)
    runner.TILE[name][device](x, out)
    runner._check(out, want, f"tile {name} on {device}")


def _tensor(name, device, x, want):
    stored = x.copy()
    runner.TENSOR[name][device](stored)
    runner._check(stored, want, f"tensor {name}_ on {device}")


def main() -> None:
    devices = list(krn.devices())
    names = tile_names()
    header = ["method", *(f"{d.target.arch} ({d.adapter.name})" for d in devices), *NVIDIA, "house caller (tests/)"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    counts: dict[str, int] = {}
    for name in names:
        cells = [measure(name, device) for device in devices]
        for cell in cells:
            counts[cell.split(" (")[0]] = counts.get(cell.split(" (")[0], 0) + 1
        lines.append("| " + " | ".join([name, *cells, *("card pending" for _ in NVIDIA), callers_of(name)]) + " |")
    summary = ", ".join(f"{key} {value}" for key, value in sorted(counts.items()))
    text = f"Tile public methods: {len(names)} unique names. Mac device cells: {summary}.\n\n" + "\n".join(lines) + "\n"
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    TABLE.write_text(text)
    log.info("tile table written to %s: %s", TABLE, summary)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
