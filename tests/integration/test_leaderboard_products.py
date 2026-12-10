import json
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.hardware
@pytest.mark.parametrize(
    ("problem", "sizes", "status"),
    [
        ("L1_002_standard_matmul", "m=3,k=0,n=5", "correct"),
        ("L1_002_standard_matmul", "m=0,k=2,n=5", "timed"),
        ("L1_002_standard_matmul", "m=3,k=2,n=0", "timed"),
        ("L1_003_batched_matmul", "batch=0,m=3,k=2,n=5", "empty"),
    ],
)
def test_zero_extent_product_matches_its_leaderboard_oracle(tmp_path: Path, problem, sizes, status):
    bench = Path(__file__).resolve().parents[1] / "bench"
    run = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-c",
            str(bench / "pytest.ini"),
            str(bench / "L1_matmul/_krn.py"),
            f"--bench-problem={problem}",
            f"--bench-set={sizes}",
            f"--bench-json={tmp_path}/",
            "-m",
            "float32 or mxfp8",
        ],
        cwd=bench,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    rows = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert {row["dtype"] for row in rows} == {"float32", "mxfp8"}
    assert all(row["status"] == status for row in rows)
    if status == "correct":
        assert all(row["max_error"] == 0.0 for row in rows)
    elif status == "empty":
        assert all(row["empty_shape"] == [0, 3, 5] for row in rows)
