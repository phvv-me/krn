"""The clean install: krn built as a wheel and as an sdist installs with pip and with uv into an empty venv, and each
venv's interpreter runs the installation example twice and probes its device. The rows are run by the verifier of
`krn._internals.release`, which writes the receipt; this file only judges the rows.

The lane is the GPU this machine has: its vendor's extra is installed and the run targets the machine's own GPU, so the
example runs on that device. Without a GPU the test is skipped, since the CPU backend is not built yet.
--release-index VERSION installs krn==VERSION from the index instead of the local build."""

from pathlib import Path

import pytest

from krn._internals.release.verify import verify
from krn.hw import System, Vendor

EXTRA = {Vendor.NV: "nvidia", Vendor.APPLE: "apple", Vendor.AMD: "amd", Vendor.INTEL: "intel"}
pytestmark = pytest.mark.release
ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples" / "working" / "000_baseline_hash_integers_on_a_device.py"


def _lane() -> tuple[str, str]:
    """The extra and the target of this machine's GPU lane; skips when it has none."""
    gpu = System().default_gpu
    if gpu is None or gpu.target is None:
        pytest.skip("no GPU lane on this machine: the CPU backend is not built yet")
    return EXTRA[gpu.vendor], gpu.target.arch


def test_every_row_installs_and_runs_the_example(tmp_path: Path, pytestconfig: pytest.Config) -> None:
    index = pytestconfig.getoption("release_index")
    if not (pytestconfig.getoption("release") or index):
        pytest.skip("pass --release to build and install krn")
    extra, target = _lane()
    install = f"krn=={index}" if index else "local"
    receipt = verify(EXAMPLE, tmp_path, install=install, extra=(extra,), target=target, hide=None)
    assert len(receipt.rows) == (2 if index else 4)
    assert [(row.name, row.failure) for row in receipt.rows if not row.passed] == []
