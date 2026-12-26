"""Export one campaign to local Parquet and a static, unranked website snapshot."""

import argparse
import hashlib
import json
import math
import re
import sys
import tomllib
from collections.abc import Mapping
from functools import cache
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

SCHEDULED = ("S4_spmm", "S5_attn", "S6_syrk")
PRODUCT_ROUTE = "product_route"
PACKED_INPUTS = "packed_inputs"
TEXT = (
    "train",
    "campaign",
    "family",
    "folder",
    "example",
    "size_class",
    "dtype",
    "arch",
    "device",
    "kind",
    "language",
    "environment",
    "status",
    "oracle_status",
    "package_sha256",
    "source_sha256",
    "workload_sha256",
    "harness_sha",
    "measured_at",
    "resume_sha256",
)
COUNTS = (
    "replicate",
    "order",
    "seed",
    "input_sets",
    "steady_batch_calls",
    "tokens_lexical",
    "cyclomatic_kernel",
    "cyclomatic_implementation",
    "peak_device_bytes",
)
METRICS = (
    "first_call_ns",
    "warm_ns",
    "median_ns",
    "p10_ns",
    "p90_ns",
    "steady_median_ns",
    "steady_calls_per_second",
    "steady_drift",
    "tokens_kernel",
    "tokens_implementation",
    "max_ulp",
)
FLAGS = ("prepared", "first_call_cold", "steady_stable", "native_precision")
SAMPLES = ("steady_batch_ns", "steady_samples_ns", "samples_ns")
KEY = (
    "sparsity",
    "campaign",
    "folder",
    "example",
    "size_class",
    "dtype",
    "arch",
    "device",
    "language",
    "environment",
    "replicate",
)
V1 = pa.schema(
    [
        *((name, pa.string()) for name in TEXT),
        *((name, pa.int64()) for name in COUNTS),
        *((name, pa.float64()) for name in METRICS),
        *((name, pa.bool_()) for name in FLAGS),
        *((name, pa.list_(pa.int64())) for name in SAMPLES),
    ]
)


V2 = pa.schema(
    [
        *V1,
        ("sparsity", pa.string()),
        ("sparse_input", pa.string()),
        ("input_nnz", pa.int64()),
        ("input_elements", pa.int64()),
        ("cache_flush", pa.string()),
        ("token_source", pa.string()),
        ("batch_target_ns", pa.int64()),
        ("completed_calls", pa.int64()),
        ("elapsed_ns", pa.int64()),
        ("calls_per_10ms", pa.float64()),
    ]
)


V3 = pa.schema(
    [
        *V2,
        ("storage_bytes", pa.int64()),
        ("metadata_bytes", pa.int64()),
        ("pack_ns", pa.int64()),
        (PRODUCT_ROUTE, pa.string()),
    ]
)


V4 = pa.schema(
    [
        *V3,
        ("stable", pa.bool_()),
        ("rejected", pa.bool_()),
        ("drift", pa.float64()),
        ("rcv", pa.float64()),
        ("samples_effective", pa.float64()),
        ("steady_effective", pa.float64()),
        ("max_error", pa.float64()),
        ("tokens_zstd", pa.int64()),
        ("profile_wall_ms", pa.float64()),
        ("profile_gpu_ms", pa.float64()),
        ("profile_wait_ms", pa.float64()),
        ("profile_kernels", pa.int64()),
        ("profile_regs", pa.int64()),
        ("profile_shared_bytes", pa.int64()),
        ("profile_threads", pa.int64()),
    ]
)


V5 = pa.schema([*V4, ("schedule_ids", pa.list_(pa.string()))])
PACKED = pa.struct(
    [
        ("index", pa.int64()),
        ("input_nnz", pa.int64()),
        ("input_elements", pa.int64()),
        ("storage_bytes", pa.int64()),
        ("metadata_bytes", pa.int64()),
        ("pack_ns", pa.int64()),
        (PRODUCT_ROUTE, pa.string()),
    ]
)
V6 = pa.schema([*V5, (PACKED_INPUTS, pa.list_(PACKED))])
WARM_SAMPLES = "warm_samples_ns"
WARM_METRICS = ("warm_stable", "warm_rcv", "warm_drift")
V7 = pa.schema(
    [
        *V6,
        (WARM_SAMPLES, pa.list_(pa.int64())),
        ("warm_rcv", pa.float64()),
        ("warm_drift", pa.float64()),
        ("warm_stable", pa.bool_()),
    ]
)


INPUT_HASHES = "input_hashes"
V8 = pa.schema([*V7, (INPUT_HASHES, pa.list_(pa.string())), ("gpu", pa.string()), ("device_index", pa.int64())])


ROTATION = ("warmup_calls", "calibration_batches")
V9 = pa.schema([*V8, *((key, pa.int64()) for key in ROTATION)])
CLOCKS = ("warm_clock_mhz", "steady_clock_mhz", "post_batch_clock_mhz", "clock_mhz")
POST_SAMPLES = "post_batch_samples_ns"
WINDOWS = ("clock_mode", *CLOCKS, "post_batch_ns", "post_batch_rcv", "post_batch_drift", "post_batch_stable")
V10 = pa.schema(
    [
        *V9,
        ("clock_mode", pa.string()),
        *((key, pa.float64()) for key in CLOCKS),
        (POST_SAMPLES, pa.list_(pa.int64())),
        ("post_batch_ns", pa.float64()),
        ("post_batch_rcv", pa.float64()),
        ("post_batch_drift", pa.float64()),
        ("post_batch_stable", pa.bool_()),
    ]
)
REVISION = ("lock_sha256", "driver", "system")
SCHEMA = pa.schema([*V10, *((key, pa.string()) for key in REVISION)])


def rotation_starts(row: Mapping) -> dict[str, int]:
    """A call or a whole batch advances the rotation once, including calibration."""
    sets, warm, pilots = row["input_sets"], row["warmup_calls"], row["calibration_batches"]
    tail = len(row[WARM_SAMPLES] or ())
    if not all(type(n) is int and n > 0 for n in (sets, warm, pilots)) or not 0 < tail <= warm:
        raise ValueError("Invalid timing rotation")
    starts = dict(warm=(warm - tail) % sets, steady=(warm + pilots) % sets)
    if row.get(POST_SAMPLES):
        starts["post_batch"] = (warm + pilots + len(row["steady_samples_ns"])) % sets
    return starts


def check_hashes(row: Mapping) -> None:
    """Version eight binds each timed sparse input set to its logical tensors."""
    hashes = row[INPUT_HASHES]
    if row["status"] == "correct" and row["sparse_input"]:
        if (
            not isinstance(hashes, list)
            or not hashes
            or len(hashes) != row["input_sets"]
            or any(not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest) for digest in hashes)
        ):
            raise ValueError("Expected a SHA-256 digest for each logical input set")
    elif hashes is not None:
        raise ValueError("Unexpected input hashes")


def sample_columns(version: int) -> tuple[str, ...]:
    """Keep individual calls in Parquet only."""
    if version >= 10:
        return (*SAMPLES, WARM_SAMPLES, POST_SAMPLES)
    return (*SAMPLES, WARM_SAMPLES) if version >= 7 else SAMPLES


def history_schema(version: int) -> pa.Schema:
    """Reject unknown versions before comparing the historical columns."""
    versions = (V1, V2, V3, V4, V5, V6, V7, V8, V9, V10, SCHEMA)
    if type(version) is not int or not 1 <= version <= len(versions):
        raise ValueError(f"Unknown history schema {version!r}")
    return versions[version - 1]


@cache
def _recount(directory: Path, folder: str, language: str, sha: str, workload: str) -> tuple[float, float, int | None]:
    """Count the exact same version locally if a remote worker lacked tokenizers."""
    from tests.bench.harness.src.kbench.languages import file_of
    from tests.bench.harness.src.kbench.sources import version_source
    from tests.bench.harness.src.kbench.tokens import measure

    path = file_of(directory / folder, language)
    if version_source(path) != (sha, workload):
        raise ValueError(f"Cannot recount a different source for {folder}")
    sizes = measure(path)
    if sizes.kernel is None or sizes.implementation is None:
        raise ValueError(f"Tokenizers missing for {folder}")
    return sizes.kernel.geomean, sizes.implementation.geomean, sizes.zstd_bytes


def _stable_window(rcv: float, drift: float, protocol: dict) -> bool:
    return rcv <= protocol["stable_rcv"] and protocol["drift_low"] <= drift <= protocol["drift_high"]


def _singles(row: dict, protocol: dict, name: str) -> None:
    """Recompute statistics for one window of synchronized calls."""
    from kbench.protocol import Stats

    samples = row[name + "_samples_ns"]
    if (
        not isinstance(samples, list)
        or len(samples) != protocol["warm_calls"]
        or any(type(n) is not int or n <= 0 for n in samples)
    ):
        raise ValueError(f"Invalid {name} call window")
    stats = Stats(samples=tuple(samples))
    if stats.median_ns != row[name + "_ns"]:
        raise ValueError(f"Incorrect {name} median")
    row[name + "_rcv"] = stats.rcv
    row[name + "_drift"] = stats.drift
    row[name + "_stable"] = _stable_window(stats.rcv, stats.drift, protocol)


def _warm_window(row: dict, protocol: dict) -> None:
    _singles(row, protocol, "warm")
    if POST_SAMPLES not in row:
        return
    clocks = [row[k] for k in CLOCKS if row[k] is not None]
    if any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in clocks):
        raise ValueError("Invalid GPU clock")
    if row["clock_mode"] not in (("endpoint", "residency") if clocks else (None,)):
        raise ValueError("Clock readings require their sampling method")
    if row["steady_samples_ns"] is not None:
        _singles(row, protocol, "post_batch")
    elif any(row[k] is not None for k in (POST_SAMPLES, "post_batch_ns", "post_batch_clock_mhz", "steady_clock_mhz")):
        raise ValueError("Post-batch timing requires synchronized batches")


def _throughput(row: dict, protocol: dict) -> float | None:
    """Check measured batch totals before projecting a rate onto a 10 ms window."""
    from kbench.protocol import Stats

    batches, calls = row["steady_batch_ns"], row["steady_batch_calls"]
    if all(row[key] is None for key in ("steady_median_ns", "steady_calls_per_second", "steady_batch_ns")):
        return None
    if (
        not isinstance(batches, list)
        or not batches
        or len(batches) != protocol["batches"]
        or any(type(n) is not int or n <= 0 for n in batches)
        or type(calls) is not int
        or calls < 1
    ):
        raise ValueError("Missing synchronized batch durations or counts")
    elapsed, completed = sum(batches), len(batches) * calls
    rate = completed * 1e9 / elapsed
    samples = [round(duration / calls) for duration in batches]
    stats = Stats(samples=tuple(samples))
    if min(samples) < 1 or samples != row["steady_samples_ns"] or stats.median_ns != row["steady_median_ns"]:
        raise ValueError("Steady median or samples differ from batch durations")
    if row["steady_drift"] != stats.drift or row["steady_stable"] is not _stable_window(
        stats.rcv, stats.drift, protocol
    ):
        raise ValueError("Steady drift or stability differs from batch durations")
    if not math.isclose(rate, row["steady_calls_per_second"] or 0, rel_tol=1e-12):
        raise ValueError("Throughput differs from completed work")
    row.update(
        completed_calls=completed,
        elapsed_ns=elapsed,
        calls_per_10ms=rate / 100,
        batch_target_ns=round(protocol["batch_seconds"] * 1e9),
    )
    return stats.rcv


def verify_windows(row: dict, protocol: dict) -> float:
    """Recompute timing windows and throughput from archived samples."""
    checked = row.copy()
    _warm_window(checked, protocol)
    spread = _throughput(checked, protocol)
    if spread is None or checked != row:
        raise ValueError("Timing summary differs from synchronized measurements")
    return spread


def _check_harnesses(settings: Mapping[str, dict]) -> None:
    """Allow per-shape input rotations on one device."""
    from kbench.harness import Harness

    protocols = set()
    for digest, harness in settings.items():
        shared = {key: value for key, value in harness.items() if key not in Harness.AUDIT}
        if hashlib.sha256(json.dumps(shared, sort_keys=True, default=str).encode()).hexdigest() != digest:
            raise ValueError("Timing harness differs from its recorded digest")
        size = shared.pop("flush_bytes", None)
        disabled = shared.get("flush") == "none"
        if type(size) is not int or size < 0 or (size == 0) != disabled:
            raise ValueError("Cache flush mode and size disagree")
        shared.pop("sets")
        protocols.add(json.dumps(shared, sort_keys=True))
    if len(protocols) != 1:
        raise ValueError("Separate campaigns with different timing protocols")


def _check_schedules(path: Path, raw: Mapping) -> list[str]:
    """Verify the decision and its own returned launch on every checked input."""
    schedules = raw.get("check_schedules")
    if not schedules or len(schedules) != raw["input_sets"] or not all(schedules):
        raise ValueError("Missing checked schedules for a packed krn run")
    if schedules[0]["decision"]["implementation"] != raw[PRODUCT_ROUTE]:
        raise ValueError("Export route differs from the first checked decision")
    identifiers = [_checked_id(schedule, raw["arch"], index) for index, schedule in enumerate(schedules)]
    if raw.get("profile_kernels") and raw["arch"].startswith("sm_"):
        _check_profile(path, raw, schedules[0])
    return identifiers


def _launch_order(decision: Mapping) -> dict[str, str]:
    """Reconstruct stage order from a receipt without importing the GPU runtime."""
    stages = {k.removesuffix("kernel"): v for k, v in decision["parameters"] if k.endswith(".kernel")}
    stages[""] = decision["implementation"]
    if len(stages) == 1 or not decision["bodies"]:
        return stages
    order = {}
    for body in decision["bodies"]:
        prefix = next((p for p, name in stages.items() if name == body), None)
        if prefix is None:
            raise ValueError(f"Unmatched launch body {body}")
        order[prefix] = stages.pop(prefix)
    if stages:
        raise ValueError(f"Unmatched launch stages {stages}")
    return order


def _check_profile(path: Path, raw: Mapping, schedule: Mapping) -> None:
    """Match linked CUDA launches to the first prepared input in execution order."""
    decision = schedule["decision"]
    facts = dict(decision["parameters"])
    order = _launch_order(decision)
    if raw["profile_kernels"] != len(order):
        raise ValueError("Profile count differs from checked schedule")
    if len(order) == 1:
        _check_launch_resources(raw, facts)
    elif decision["bodies"] != list(order.values()):
        raise ValueError("Launch order differs from checked schedule")
    artifact = raw.get("profile_artifact")
    root = path.with_suffix(".profiles").resolve()
    if not artifact or (source := (path.parent / artifact).resolve()).parent != root or not source.is_file():
        raise ValueError("Missing CUDA launch profile")
    capture = json.loads(source.read_text())
    spans, kernels = capture["launch_spans"], capture["kernels"]
    invocation = spans[0]["invocation_path"] if spans else None
    seen = set()
    for (prefix, name), span, kernel in zip(order.items(), spans, kernels, strict=True):
        link = span["external_id"]
        if not (
            span["schedule_id"] == schedule["schedule_id"]
            and invocation
            and span["invocation_path"] == invocation
            and span["target"] == kernel["target"] == raw["arch"]
            and span["name"] == kernel["name"] == name
            and link is not None
            and link == kernel["external_id"]
            and link not in seen
            and not span["failed"]
        ):
            raise ValueError(f"Unmatched profile launch for {name}")
        seen.add(link)
        grid = tuple(map(int, kernel["grid"].split("x")))
        if any(prefix + f"grid_{axis}" in facts for axis in "xyz"):
            expected = tuple(facts.get(prefix + f"grid_{axis}") for axis in "xyz")
            if grid != expected:
                raise ValueError(f"{name} expected grid {expected}, got {grid}")
        for field, measured in (
            ("grid_blocks", math.prod(grid)),
            ("threads_per_block", math.prod(map(int, kernel["block"].split("x")))),
            ("shared_bytes", kernel["static_shared_mem"] + kernel["dynamic_shared_mem"]),
        ):
            if (len(order) > 1 or field in facts) and facts.get(prefix + field) != measured:
                raise ValueError(f"{name} profile differs from {prefix}{field}")


def _grid_threads(facts: Mapping) -> int | None:
    if {"grid_blocks", "threads_per_block"} <= facts.keys():
        return facts["grid_blocks"] * facts["threads_per_block"]
    if not {"column_panels", "rows_per_block", "rows", "warp", "parts"} <= facts.keys():
        return None
    height = facts["rows_per_block"]
    tiles = (facts["rows"] + height - 1) // height
    warps = facts.get("warps_per_block", facts["parts"])
    return tiles * facts["column_panels"] * warps * facts["warp"]


def _check_launch_resources(raw: Mapping, facts: Mapping) -> None:
    """Compare a declared grid and scratch space with one measured CUDA launch."""
    threads = _grid_threads(facts)
    if threads is None or "shared_bytes" not in facts:
        return
    for name, expected in (("profile_threads", threads), ("profile_shared_bytes", facts["shared_bytes"])):
        if (measured := raw.get(name)) is not None and measured != expected:
            raise ValueError(f"{raw['product_route']} predicts {expected} for {name}, profiler recorded {measured}")


def decision_id(decision: Mapping) -> str:
    """Recompute the portable schedule ID from its recorded facts."""
    data = json.dumps(decision, sort_keys=True, separators=(",", ":")).encode()
    return "krn-v1-" + hashlib.sha256(data).hexdigest()


def _checked_id(schedule: Mapping, arch: str, index: int) -> str:
    decision = schedule["decision"]
    digest = decision_id(decision)
    if schedule.get("schedule_id") != digest or decision["target"] != arch:
        raise ValueError(f"Input {index} has a mismatched schedule or target")
    events = _returned_events(schedule, arch)
    choices = [event for event in events if event["kind"] in ("selection", "plan")]
    if len(choices) != 1 or choices[0]["name"] != decision["operation"]:
        raise ValueError(f"Input {index} has no unique checked selection")
    launched = [e["name"] for e in events if e["kind"] in ("launch", "bound", "replay")]
    expected = list(_launch_order(decision).values())
    if launched != expected:
        raise ValueError(f"Input {index} expected launches {expected}, got {launched}")
    return digest


def _returned_events(schedule: Mapping, arch: str) -> list[Mapping]:
    """Validate replay evidence and keep successful events for this decision."""
    events = schedule["events"]
    for event in events:
        if "binding" in event or "rebound" in event:
            _check_replay(event)
    return [
        event
        for event in events
        if event.get("schedule_id") == schedule["schedule_id"]
        and event["target"] == arch
        and event["outcome"] == "returned"
    ]


def _check_replay(event: Mapping) -> None:
    """Check replacement positions on held launches while accepting older receipts."""
    if "binding" not in event or "rebound" not in event:
        raise ValueError("Incomplete replay evidence")
    if event["kind"] != "replay" or event["route"] != "held":
        if event["binding"] is not None or event["rebound"] is not None:
            raise ValueError("Binding without held replay")
        return
    if event["binding"] not in ("direct", "prefix", "template", "workspace"):
        raise ValueError("Missing replay binding")
    _check_positions(event["rebound"])


def _check_positions(slots: list[int] | None) -> None:
    if not isinstance(slots, list) or any(type(n) is not int or n < 0 for n in slots):
        raise ValueError("Invalid rebound positions")
    if slots != sorted(set(slots)):
        raise ValueError("Expected unique, ordered rebound positions")


def _validate_operand(item: dict, index: int) -> None:
    if not isinstance(item, dict) or item.keys() != set(PACKED.names):
        raise ValueError("Missing packed input fields")
    _check_packing_types(item)
    if not (item["index"] == index and 0 <= item["input_nnz"] <= item["input_elements"]):
        raise ValueError("Invalid rotation slot or density")
    if not (0 < item["metadata_bytes"] <= item["storage_bytes"] and item["pack_ns"] > 0):
        raise ValueError("Invalid packed bytes or duration")


def _check_packing_types(item: Mapping) -> None:
    if any(type(item[name]) is not int for name in PACKED.names if name != PRODUCT_ROUTE):
        raise ValueError("Expected integer packing metrics")
    if not isinstance(item[PRODUCT_ROUTE], str) or not item[PRODUCT_ROUTE]:
        raise ValueError("Missing packed input route")


def packing_summary(row: Mapping) -> dict:
    """Summarize the largest operand and median setup time over the timed rotation."""
    items = row.get(PACKED_INPUTS)
    if not isinstance(items, list) or not items or len(items) != row["input_sets"]:
        raise ValueError("Expected one packed operand per input set")
    for index, item in enumerate(items):
        _validate_operand(item, index)
    for field in ("input_nnz", "input_elements"):
        if sum(item[field] for item in items) != row[field]:
            raise ValueError(f"Rotation differs from {field}")
    routes = {item[PRODUCT_ROUTE] for item in items}
    durations = sorted(item["pack_ns"] for item in items)
    mid = len(durations) // 2
    return dict(
        storage_bytes=max(item["storage_bytes"] for item in items),
        metadata_bytes=max(item["metadata_bytes"] for item in items),
        pack_ns=(durations[mid] + durations[-1 - mid] + 1) // 2,
        product_route=next(iter(routes)) if len(routes) == 1 else "mixed",
    )


def _rotation(raw: dict) -> dict:
    """Raw scalar packing fields describe slot zero in both old and new receipts."""
    summary = packing_summary(raw)
    items = raw[PACKED_INPUTS]
    if any(raw[key] != items[0][key] for key in summary):
        raise ValueError("First packed input differs from raw receipt")
    if schedules := raw.get("check_schedules"):
        for item, schedule in zip(items, schedules, strict=True):
            if item[PRODUCT_ROUTE] != schedule["decision"]["implementation"]:
                raise ValueError("Packed input differs from checked schedule")
    return dict(packed_inputs=items, **summary)


def check_error(folder: str, error: float | None) -> None:
    """Apply fixed absolute limits even to receipts marked correct."""
    if folder == "S6_syrk" and (error is None or not 0 <= error <= 1e-5):
        raise ValueError("Missing or out-of-budget SYRK error")


def observations(source: Path | list[Path], train: str, recount: bool = False) -> list[dict]:
    """Allow only public fields. Refuse mixed campaigns or duplicate process observations."""
    directory = Path(__file__).parent
    modes = tomllib.loads((directory / "leaderboard.toml").read_text())["sparsity"]
    families = tomllib.loads((directory / "families.toml").read_text())["family"]
    family = {folder: name for name, folders in families.items() for folder in folders}
    seen = set()
    settings: dict[tuple[str, str], dict[str, dict]] = {}
    devices: dict[tuple[str, str], int] = {}
    shapes: dict[tuple[str, ...], str] = {}
    rows = []
    roots = [source] if isinstance(source, Path) else source
    files = (
        (p.parent if p.is_file() else p, file) for p in roots for file in ([p] if p.is_file() else p.rglob("*.json"))
    )
    for root, path in sorted(files):
        if any(part.endswith(".profiles") for part in path.relative_to(root).parts[:-1]):
            continue
        records = json.loads(path.read_text())
        if not isinstance(records, list):
            raise ValueError(f"Expected a receipt list in {path}")
        for raw in records:
            if raw["status"] in {"scaling", "tokens"}:
                continue
            if not raw.get("session") or raw.get("source_changed"):
                raise ValueError(f"{path} needs a stable version and a campaign")
            row = {k: raw.get(k) for k in V4.names}
            row["schedule_ids"] = None
            if REVISION[0] in raw:
                row.update({key: raw[key] for key in REVISION})
            if POST_SAMPLES in raw or "post_batch_ns" in raw:
                fields = ("clock_mode", *CLOCKS, POST_SAMPLES, "post_batch_ns")
                if not all(key in raw for key in (*ROTATION, *fields)):
                    raise ValueError("Incomplete post-batch receipt")
                row.update(dict.fromkeys(WINDOWS))
                row.update({key: raw[key] for key in fields})
            if any(key in raw for key in ROTATION):
                if INPUT_HASHES not in raw or not all(key in raw for key in ROTATION):
                    raise ValueError("Incomplete timing rotation receipt")
                row.update({key: raw[key] for key in ROTATION})
                if raw["status"] == "correct" and raw.get("steady_samples_ns"):
                    rotation_starts(raw)
            if INPUT_HASHES in raw:
                if WARM_SAMPLES not in raw:
                    raise ValueError("Input hashes require warm-window receipts")
                row[INPUT_HASHES] = raw[INPUT_HASHES]
                row.update(gpu=raw["gpu"], device_index=raw["device_index"])
                check_hashes(row)
            if WARM_SAMPLES in raw:
                if PACKED_INPUTS not in raw:
                    raise ValueError("A warm window requires a rotation-aware receipt")
                row[WARM_SAMPLES] = raw[WARM_SAMPLES]
                row.update(dict.fromkeys(WARM_METRICS))
            if PACKED_INPUTS in raw:
                row[PACKED_INPUTS] = None
            row.update({k: raw["session"][k] for k in ("campaign", "environment", "replicate", "order")})
            row.update(train=train, family=family[row["folder"]])
            row["sparsity"] = raw.get("sparsity", "dense")
            sparse = row["sparse_input"]
            if row["sparsity"] not in modes if sparse else row["sparsity"] != "dense":
                raise ValueError("Invalid sparsity or missing operand")
            harness = raw.get("harness") or {}
            row["cache_flush"] = harness.get("flush")
            if digest := row["harness_sha"]:
                device = row["arch"], row["device"]
                flush = harness["flush_bytes"]
                if devices.setdefault(device, flush) != flush:
                    raise ValueError(f"Different cache flush sizes for {device}")
                if type(row["input_sets"]) is not int or row["input_sets"] < 1 or harness["sets"] != row["input_sets"]:
                    raise ValueError(f"Input rotation differs from the timing harness in {path}")
                shape = (*device, row["folder"], row["example"], row["size_class"])
                if shapes.setdefault(shape, digest) != digest:
                    raise ValueError(f"Different timing harnesses for {shape}")
                settings.setdefault(device, {}).setdefault(digest, harness)
            if row["tokens_implementation"] is not None:
                row["token_source"] = "worker"
            elif recount and row["language"] in (
                "krn",
                "triton",
                "tlx",
                "nvmath",
                "nvmath_syrkx",
                "nvmath_batched",
                "nvmath_repeatable",
                "quack",
                "quack_symmetric",
                "flash_attn4",
                "torch",
                "mlx",
            ):
                row["tokens_kernel"], row["tokens_implementation"], row["tokens_zstd"] = _recount(
                    directory, row["folder"], row["language"], row["source_sha256"], row["workload_sha256"]
                )
                row["token_source"] = "recount"
            if row["kind"] == "library":
                row["tokens_kernel"] = row["cyclomatic_kernel"] = None
            key = tuple(row[k] for k in KEY)
            if key in seen:
                raise ValueError(f"Duplicate process record {key}")
            seen.add(key)
            if row["status"] == "correct":
                if row["oracle_status"] != "correct" or not row["harness_sha"]:
                    raise ValueError(f"Unverified result {key}")
                check_error(row["folder"], row["max_error"])
                if sparse and not 0 <= row["input_nnz"] <= row["input_elements"]:
                    raise ValueError(f"Invalid density {key}")
                if sparse and not (
                    row[PRODUCT_ROUTE]
                    and row["pack_ns"]
                    and row["pack_ns"] > 0
                    and row["storage_bytes"]
                    and row["metadata_bytes"]
                    and 0 < row["metadata_bytes"] <= row["storage_bytes"]
                ):
                    raise ValueError(f"Missing compressed storage evidence {key}")
                if row["language"] == "krn" and row["folder"] in SCHEDULED:
                    row["schedule_ids"] = _check_schedules(path, raw)
                if sparse and PACKED_INPUTS in raw:
                    row.update(_rotation(raw))
                if WARM_SAMPLES in row:
                    _warm_window(row, harness["protocol"])
                _throughput(row, harness["protocol"])
            rows.append(row)
    for harnesses in settings.values():
        _check_harnesses(harnesses)
    if len({r["campaign"] for r in rows}) != 1:
        raise ValueError("Supply one nonempty campaign")
    return rows


def recorded_table(rows: list[dict]) -> tuple[int, pa.Table]:
    """The schema version that recorded `rows`, one for all of them, and the rows as its table."""
    fields = (
        (REVISION[0], 11),
        (POST_SAMPLES, 10),
        (ROTATION[0], 9),
        (INPUT_HASHES, 8),
        (WARM_SAMPLES, 7),
        (PACKED_INPUTS, 6),
    )
    versions = {next((version for field, version in fields if field in row), 5) for row in rows}
    if len(versions) != 1:
        raise ValueError("Separate receipts with different packing or warm-window schemas")
    version = versions.pop()
    return version, pa.Table.from_pylist(rows, schema=history_schema(version))


def export(
    source: Path | list[Path], destination: Path, train: str, trees: list[str] | None = None, *, recount: bool = False
) -> None:
    from krn._internals.compat.tree_digest import package_digest

    rows = observations(source, train, recount)
    hashes = {}
    for item in trees or ():
        name, separator, folder = item.partition("=")
        if not separator or not folder or name in hashes:
            raise ValueError("Use one --package environment=path per frozen package")
        hashes[name] = package_digest(Path(folder))
    if hashes and hashes.keys() != {row["environment"] for row in rows}:
        raise ValueError("Package names must exactly match the session environments")
    for row in rows:
        row["package_sha256"] = hashes.get(row["environment"], row["package_sha256"])
    campaign = rows[0]["campaign"]
    if not all(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name) for name in (campaign, train)):
        raise ValueError("Use plain identifiers for campaign and train")
    version, table = recorded_table(rows)
    compact = table.drop_columns(list(sample_columns(version))).to_pylist()
    snapshot = {"schema": version, "campaign": campaign, "train": train, "stage": "screen", "rows": compact}
    content = json.dumps(snapshot, allow_nan=False, separators=(",", ":"))
    destination.mkdir(parents=True, exist_ok=True)
    history = destination / f"{campaign}.parquet"
    with history.open("xb") as file:
        pq.write_table(table, file, compression="zstd")
    digest = hashlib.sha256(history.read_bytes()).hexdigest()
    (destination / f"{campaign}.sha256").write_text(f"{digest}  {history.name}\n")
    temporary = destination / f"{campaign}.json.tmp"
    temporary.write_text(content + "\n")
    temporary.replace(destination / "latest.json")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="+", help="receipt files or directories from one campaign")
    parser.add_argument("destination", type=Path)
    parser.add_argument("--train", required=True)
    parser.add_argument("--package", action="append", metavar="ENV=SRC/KRN")
    parser.add_argument(
        "--recount",
        action="store_true",
        help="Fill missing krn, Triton, nvmath, torch and MLX token counts from matching sources",
    )
    args = parser.parse_args()
    export(args.source, args.destination, args.train, args.package, recount=args.recount)
