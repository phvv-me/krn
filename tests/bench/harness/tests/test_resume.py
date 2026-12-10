import json
from pathlib import Path

import pytest

from kbench.records import Session
from kbench.resume import Checkpoint, completed, history


def write(path, status="correct", at="2026-12-03T00:00:00+00:00", **changes):
    row = {
        "resume_sha256": "this cell",
        "measured_at": at,
        "median_ns": 2,
        "status": status,
        "ran_on": "gpu",
        "requested_kind": "gpu",
        "workload_sha256": "workload",
        "harness_sha": "harness",
        "source_changed": False,
        "rejected": False,
        **changes,
    }
    path.write_text(json.dumps([row]))


@pytest.mark.parametrize(
    "change",
    [
        {"rejected": True},
        {"conditions": {"thermal_ok": False}},
        {"median_ns": 0},
        {"source_changed": True},
        {"workload_sha256": None},
        {"harness_sha": None},
        {"native_precision": False},
        {"ran_on": "cpu"},
        {"status": "timeout"},
        {"resume_sha256": None},
    ],
)
def test_resume_retries_unusable_measurements(tmp_path: Path, change):
    write(tmp_path / "row.json", **change)
    assert completed(tmp_path) == set()


def test_resume_keeps_an_impossible_row_as_a_finished_measurement(tmp_path: Path):
    write(tmp_path / "row.json", "impossible", oracle_status="correct")
    assert completed(tmp_path) == {"this cell"}


def test_resume_under_a_named_seed_keeps_only_the_rows_drawn_with_it(tmp_path: Path):
    write(tmp_path / "row.json", seed=7)
    assert {seed: history(tmp_path, seed=seed).cells["this cell"][1] for seed in (None, 7, 11)} == {
        None: True,
        7: True,
        11: False,
    }


def test_resume_uses_latest_attempt_and_retries_a_tied_failure(tmp_path: Path):
    write(tmp_path / "a.json")
    write(tmp_path / "b.json", "failed")
    assert completed(tmp_path) == set()
    write(tmp_path / "c.json", at="2026-12-03T00:00:05+00:00")
    assert completed(tmp_path) == {"this cell"}
    write(tmp_path / "d.json", "timeout", at="2026-12-03T00:00:06+00:00")
    assert completed(tmp_path) == set()


def test_resume_retries_cells_in_conflicting_snapshots(tmp_path: Path):
    write(tmp_path / "run.json")
    other = tmp_path / ".conflicts/hash/run.json"
    other.parent.mkdir(parents=True)
    write(other, resume_sha256="another cell")
    assert completed(tmp_path) == set()


def test_resumption_rotates_cases_after_attempts_including_archived_failures(tmp_path: Path):
    folder = tmp_path / "receipts"
    folder.mkdir()
    session = dict(campaign="board", environment="gh200", replicate=3, order=0)
    fields = dict(folder="attention", session=session)
    write(folder / "first.json", example="prefill", resume_sha256="first", **fields)
    write(folder / "second.json", "timeout", at="2026-12-03T00:01:00+00:00", example="decode", **fields)
    write(folder / "other.json", at="2026-12-03T00:03:00+00:00", example="other", **(fields | {"session": None}))
    archived = tmp_path / "checkpoint.json"
    write(archived, "failed", at="2026-12-03T00:02:00+00:00", example="prefill", resume_sha256="first", **fields)
    attempts = history(folder, archived=[archived], session=Session(**session))
    assert attempts.last_run("attention", "other") == attempts.last_run("attention", "unseen")
    assert attempts.last_run("attention", "unseen") < attempts.last_run("attention", "decode")
    assert attempts.last_run("attention", "decode") < attempts.last_run("attention", "prefill")
    assert attempts.cells["first"][1] is False


def test_checkpoint_restores_growing_and_independent_receipts(tmp_path: Path):
    folder = tmp_path / "fetch"
    first = Checkpoint(tmp_path / "archive", folder)
    archive = first.output("result.json")
    archive.write_text('[{"n":1}]')
    first.restore(folder)
    archive.write_text('[{"n":1},{"n":2}]')
    first.restore(folder)
    kept = folder / "result.json"
    assert kept.read_bytes() == archive.read_bytes()
    second = Checkpoint(tmp_path / "archive", folder)
    another = second.output("result.json")
    another.write_text('[{"n":3}]')
    archive.write_text('[{"n":1}]')
    second.restore(folder)
    second.restore(folder)
    assert sorted(json.loads(p.read_bytes())[0]["n"] for p in folder.glob("*.json")) == [1, 3]
    assert len(json.loads(kept.read_bytes())) == 2


def test_resume_accepts_only_verified_untimed_empty_shapes(tmp_path: Path):
    fields = dict(
        oracle_status="empty", empty_shape=[2, 0], ran_on="unknown", median_ns=None, bytes=0, flop=0, harness_sha=None
    )
    receipt = tmp_path / "row.json"
    write(receipt, "empty", **fields)
    assert completed(tmp_path) == {"this cell"}
    for wrong in (
        {"empty_shape": [2]},
        {"empty_shape": [False]},
        {"bytes": 4},
        {"oracle_status": None},
        {"median_ns": 2},
        {"ran_on": "gpu"},
        {"first_call_ns": 7},
    ):
        write(receipt, "empty", **(fields | wrong))
        assert completed(tmp_path) == set()
