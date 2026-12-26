"""Verify a local screen and check its intended Hugging Face locations without writing."""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi

from .snapshot import (
    CLOCKS,
    POST_SAMPLES,
    ROTATION,
    SCHEDULED,
    WARM_METRICS,
    WINDOWS,
    _warm_window,
    check_error,
    check_hashes,
    history_schema,
    packing_summary,
    rotation_starts,
    sample_columns,
)


def verify(directory: Path) -> tuple[str, str]:
    """Require the static export to match the checksummed history."""
    prefix, digest, _ = _verified(directory)
    return prefix, digest


def _verified(directory: Path) -> tuple[str, str, pa.Table]:
    local = json.loads((directory / "latest.json").read_text())
    campaign, train = local["campaign"], local["train"]
    if not all(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name) for name in (campaign, train)):
        raise ValueError("Invalid campaign or train")
    history = directory / f"{campaign}.parquet"
    digest = hashlib.sha256(history.read_bytes()).hexdigest()
    if history.with_suffix(".sha256").read_text() != f"{digest}  {history.name}\n":
        raise ValueError("Invalid Parquet checksum")
    table = pq.ParquetFile(history).read()
    version = local["schema"]
    if not table.num_rows or table.schema != history_schema(version):
        raise ValueError("Expected nonempty screen history")
    rows = table.drop_columns(list(sample_columns(version))).to_pylist()
    if any((row["campaign"], row["train"]) != (campaign, train) for row in rows):
        raise ValueError("Mixed campaign or train")
    if local != {"schema": version, "stage": "screen", "campaign": campaign, "train": train, "rows": rows}:
        raise ValueError("Snapshot differs from Parquet")
    for row in rows:
        if version >= 8:
            check_hashes(row)
        if row["status"] == "correct":
            check_error(row["folder"], row.get("max_error"))
    if version >= 9:
        for row in table.select(
            ["status", "input_sets", "warm_samples_ns", "steady_samples_ns", *ROTATION]
        ).to_pylist():
            if row["status"] == "correct" and row["steady_samples_ns"]:
                rotation_starts(row)
    if version >= 10:
        from dataclasses import asdict

        from .harness.src.kbench.protocol import Protocol

        protocol = asdict(Protocol())
        for row in table.select(
            ["status", "warm_ns", "warm_samples_ns", "steady_samples_ns", *WARM_METRICS, *WINDOWS, POST_SAMPLES]
        ).to_pylist():
            if row["status"] == "correct":
                checked = row.copy()
                _warm_window(checked, protocol)
                if row != checked:
                    raise ValueError("Inconsistent synchronized window statistics")
    if version >= 6:
        _verify_packing(rows)
    return f"screens/v{version}/{train}/{campaign}", digest, table


def _verify_packing(rows: Iterable[dict]) -> None:
    for row in rows:
        if row["sparse_input"] and row["status"] == "correct":
            if not packing_summary(row).items() <= row.items():
                raise ValueError("Incorrect rotation summary")
        elif row.get("packed_inputs") is not None:
            raise ValueError("Unexpected packed inputs")


MEASURES = {
    "first_use": ("first_call_ns", "first_call_cold"),
    "hot": ("warm_ns",),
    "warm_window": WARM_METRICS,
    "sustained": ("steady_median_ns", "completed_calls", "elapsed_ns", "calls_per_10ms"),
    "isolated": ("median_ns", "p10_ns", "p90_ns"),
    "stability": ("stable", "steady_stable", "rejected", "drift", "steady_drift"),
    "effective_samples": ("samples_effective", "steady_effective"),
    "error": ("max_error",),
    "ulp": ("max_ulp",),
    "source_size": ("tokens_lexical", "tokens_zstd"),
    "peak_memory": ("peak_device_bytes",),
    "device_time": ("profile_gpu_ms",),
    "kernel_resources": ("profile_regs", "profile_shared_bytes", "profile_threads"),
    "implementation_tokens": ("tokens_implementation",),
    "implementation_complexity": ("cyclomatic_implementation",),
    "kernel_tokens": ("tokens_kernel",),
    "kernel_complexity": ("cyclomatic_kernel",),
    "checked_schedules": ("schedule_ids",),
    "logical_inputs": ("input_hashes",),
    "packed_rotation": ("packed_inputs",),
    "timing_rotation": ROTATION,
    "post_batch": ("post_batch_ns",),
    "clocks": CLOCKS,
    "packing": ("storage_bytes", "metadata_bytes", "pack_ns", "product_route"),
}


def _stable(row: dict) -> bool:
    return (
        row.get("stable") is True
        and row.get("steady_stable") is True
        and row.get("warm_stable", True) is True
        and row.get("rejected") is False
    )


def _coordinates(rows: list[dict]) -> list[dict]:
    """Collapse replicates without inferring a physical GPU from a target name."""
    entries = {}
    for row in rows:
        entry = tuple(row.get(k) for k in ("folder", "example", "language"))
        point = tuple(row.get(k) for k in ("arch", "device", "size_class", "dtype", "sparsity"))
        if None in entry or None in point:
            continue
        entries.setdefault(entry, {}).setdefault(point, []).append(row)
    return [
        {
            "folder": folder,
            "example": example,
            "language": language,
            "attempted": len(points),
            "all_correct": sum(all(r["status"] == "correct" for r in group) for group in points.values()),
            "all_stable_correct": sum(
                all(r["status"] == "correct" and _stable(r) for r in group) for group in points.values()
            ),
        }
        for (folder, example, language), points in sorted(entries.items())
    ]


def _setup_memory(rows: list[dict]) -> dict:
    """Separate driver deltas above baseline from unavailable readings and unchanged reservations."""
    by_language = {}
    for row in rows:
        by_language.setdefault(row.get("language", "unknown"), []).append(row.get("peak_device_bytes"))
    report = {}
    for name, values in by_language.items():
        if any(v is not None and (type(v) is not int or v < 0) for v in values):
            raise ValueError("Expected a nonnegative device memory delta in bytes")
        positive = [v for v in values if v]
        report[name] = dict(
            missing=values.count(None),
            zero=values.count(0),
            positive=len(positive),
            min_positive_bytes=min(positive, default=None),
            max_positive_bytes=max(positive, default=None),
        )
    return report


def _batch_duration(rows: list[dict]) -> dict:
    """Audit calibration per runner. Each row contributes its mean synchronized batch time."""
    report = {}
    for row in rows:
        name = row.get("language") or "unknown"
        counts: dict = report.setdefault(
            name, dict(missing=0, measured=0, one_call=0, min_mean_ns=None, max_mean_ns=None)
        )
        calls, completed = row.get("steady_batch_calls"), row.get("completed_calls")
        elapsed, target = row.get("elapsed_ns"), row.get("batch_target_ns")
        if calls is None or completed is None or elapsed is None or target is None:
            counts["missing"] += 1
            continue
        values = calls, completed, elapsed, target
        if any(type(n) is not int or n <= 0 for n in values) or completed % calls:
            raise ValueError("Invalid synchronized batch totals")
        batches = completed // calls
        duration = round(elapsed / batches)
        counts["measured"] += 1
        counts["one_call"] += calls == 1
        if (windows := row.get("steady_batch_ns")) is not None:
            if len(windows) != batches or min(windows) <= 0 or sum(windows) != elapsed:
                raise ValueError("Batch durations differ from synchronized totals")
            counts["windows"] = counts.get("windows", 0) + batches
            short = sum(2 * ns < target for ns in windows)
            counts["under_half_target"] = counts.get("under_half_target", 0) + short
        counts["min_mean_ns"] = min(counts["min_mean_ns"] or duration, duration)
        counts["max_mean_ns"] = max(counts["max_mean_ns"] or duration, duration)
    return report


def coverage(rows: list[dict]) -> dict:
    """Count evidence on correct observations, without treating repeats as extra board cells."""
    correct = [r for r in rows if r["status"] == "correct"]
    counts = {}
    for name, fields in MEASURES.items():
        eligible = correct
        if name in ("kernel_tokens", "kernel_complexity"):
            eligible = [r for r in correct if r.get("kind") != "library"]
        elif name == "checked_schedules":
            eligible = [r for r in correct if r.get("language") == "krn" and r["folder"] in SCHEDULED]
        elif name in ("packing", "packed_rotation", "logical_inputs"):
            eligible = [r for r in correct if r.get("sparse_input")]
        present = sum(all(r.get(field) is not None for field in fields) for r in eligible)
        counts[name] = {"present": present, "applicable": len(eligible)}
    return {
        "status": dict(Counter(r["status"] for r in rows)),
        "observed": {
            key: sorted({r[key] for r in rows if r.get(key)}) for key in ("arch", "size_class", "dtype", "sparsity")
        },
        "metrics": counts,
        "batch_duration": _batch_duration(correct),
        "setup_memory_delta": _setup_memory(correct),
        "recounted": sum(r.get("token_source") == "recount" for r in correct),
        "stable_unrejected": sum(_stable(r) for r in correct),
        "first_in_session": sum(
            r.get("first_call_cold") is True and r.get("first_call_ns") is not None for r in correct
        ),
        "observed_coordinates": _coordinates(rows),
        "outside_snapshot": ["empty_cache_cold_start", "helper_closure", "unchanged_source_flexibility"],
    }


def check(directory: Path, repo: str | None = None) -> None:
    prefix, digest, history = _verified(directory)
    sys.stdout.write(json.dumps(coverage(history.to_pylist()), indent=2) + "\n")
    if repo is None:
        return
    hub = HfApi()
    dataset = hub.dataset_info(repo)
    bucket = hub.bucket_info(repo)
    if any(file.rfilename.startswith(prefix + "/") for file in dataset.siblings or []):
        raise ValueError(f"Campaign already exists at {prefix}")
    sys.stdout.write(f"Dataset {dataset.id} @ {dataset.sha} (private={dataset.private})\n")
    sys.stdout.write(f"Bucket {bucket.id} (private={bucket.private})\n")
    sys.stdout.write(f"Proposed dataset directory {prefix}/\nParquet SHA-256 {digest}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("repo", nargs="?", help="Owner/name shared by the dataset and bucket")
    args = parser.parse_args()
    check(args.directory, args.repo)
