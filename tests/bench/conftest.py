import subprocess
import sys
import tomllib
from collections.abc import Iterator
from functools import cache, partial
from pathlib import Path

import pytest
from kbench import languages, resume
from kbench.common import is_version
from kbench.host import Machine, default
from kbench.plugin import (
    DEVICES,
    LEADERBOARD_FORMATS,
    LEADERBOARD_SIZES,
    RECORDER,
    Cell,
    Place,
    cell_of,
    mark,
    mark_precision,
)

import krn
from krn import quantization as quant
from krn.facts.targets import CPU, Dtype, Target
from krn.profile.bench.host import KrnHost
from krn.runtime.host import Device
from krn.runtime.settings import current_settings

collect_ignore = ["harness"]
COMPARISONS = pytest.StashKey[dict[str, dict[str, list[str]]]]()
sys.path.insert(0, str(Path(__file__).parent / "common" / "py"))  # the modules the Python versions share


@cache
def _runtime_revision(device: Device, language: str) -> str | None:
    """The runtime a cell of `language` runs on `device`. Only krn's own languages pin krn's source, so a change to krn
    measures krn's cells again and leaves every competitor's standing."""
    packages = (Path(krn.__file__).resolve().parent,) if languages.is_ours(language) else ()
    try:
        target = device.fingerprint
    except ImportError, OSError, RuntimeError:
        return None  # execution reports unavailable toolchains through the usual pytest case
    return resume.digest(
        resume.environment(Path(__file__).parent, *packages), target, device.adapter.driver, current_settings().key
    )


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config: pytest.Config) -> None:
    """Every device krn lists, by target architecture, in the order krn lists them."""
    paths = [Path(arg.split("::", 1)[0]) for arg in config.args]
    if len(paths) == 1 and config.getoption("bench_languages") is None:
        manifest = paths[0] / "common.toml"
        if manifest.is_file() and (choices := tomllib.loads(manifest.read_text()).get("comparisons")):
            config.stash[COMPARISONS] = choices
            config.option.bench_languages = ",".join(("krn", *choices))
    if not any(config.getoption(name) for name in ("bench_size", "bench_set", "bench_grid", "bench_ladder")):
        config.option.leaderboard = True
    profile = tomllib.loads(Path(__file__).with_name("leaderboard.toml").read_text())
    if config.getoption("bench_run_seconds") is None:
        config.option.bench_run_seconds = profile["run_seconds"]
    formats, sizes = tuple(profile["formats"]), tuple(profile["sizes"])
    if not formats or len(set(formats)) != len(formats):
        raise pytest.UsageError("leaderboard formats must be distinct and nonempty")
    if not sizes or len(set(sizes)) != len(sizes) or any(type(n) is not int or n < 0 for n in sizes):
        raise pytest.UsageError("leaderboard sizes must be distinct nonnegative integers")
    for word in ("native", "native_dtype", "small", "fixed_size", *formats, *(f"size_{n}" for n in sizes)):
        mark(config, word)
    if config.getoption("leaderboard"):
        if config.getoption("bench_languages") is None and paths and all(is_version(path) for path in paths):
            config.option.bench_languages = ",".join(dict.fromkeys(languages.language_of(path) for path in paths))
        config.stash[LEADERBOARD_FORMATS] = formats
        config.stash[LEADERBOARD_SIZES] = sizes
    if config.getoption("leaderboard") and config.getoption("bench_json") is None:
        config.option.bench_json = str(Path(__file__).resolve().parents[2] / "evidence/bench/leaderboard/local") + "/"
    config.stash[DEVICES] = tuple(
        Place(
            index=i,
            label=device.target.arch,
            device=device,
            host=KrnHost(device),
            revision=partial(_runtime_revision, device),
        )
        for i, device in enumerate(krn.devices())
    )


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session: pytest.Session) -> None:
    """Refresh the workspace leaderboard after a local sweep has written its final receipt."""
    config = session.config
    if not config.getoption("leaderboard") or config.option.collectonly or not config.stash[RECORDER].rows:
        return
    root = Path(__file__).resolve().parents[4]
    local = Path(__file__).resolve().parents[2] / "evidence/bench/leaderboard/local"
    in_workspace = (root / "packages/kbench/src/kbench/report").is_dir()
    if in_workspace and Path(config.getoption("bench_json")).resolve() == local:
        subprocess.run([sys.executable, "-m", "kbench.report.leaderboard"], cwd=root, check=True)


def _hardware_native(dtype: str, arch: str) -> bool:
    """Check arithmetic and block-scale support against the target capability table."""
    formats = {fmt.name: fmt for fmt in (quant.MXFP4(), quant.NVFP4(), quant.MXFP6())}
    elements = {
        "float4_e2m1fn": Dtype.F4E2M1,
        "float6_e2m3fn": Dtype.F6E2M3,
        "float6_e3m2fn": Dtype.F6E3M2,
        "int4": Dtype.I4,
    }
    try:
        target = Target.of(arch)
    except KeyError:
        return False
    return target.mma_native(formats[dtype]) if dtype in formats else elements.get(dtype) in target.mma


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Expose device kind and architecture to pytest selection on every preset."""
    omitted = []
    choices = config.stash.get(COMPARISONS, {})
    for item in items:
        cell = cell_of(item)
        if cell is None:
            continue
        if rule := choices.get(cell.language):
            host = cell.place.host if cell.place is not None else None
            if not _competitive(rule, (host or default()).machine, cell.kind or "float32"):
                omitted.append(item)
                continue
        mark_precision(item, cell, _hardware_native)
        if (place := cell.place) is not None:
            on_cpu = isinstance(place.device, Device) and isinstance(place.device.target, CPU)
            item.add_marker(mark(config, "cpu" if on_cpu else "gpu"))
            item.add_marker(mark(config, place.label))
    if omitted:
        excluded = set(omitted)
        items[:] = [item for item in items if item not in excluded]
        config.hook.pytest_deselected(items=omitted)


def _competitive(rule: dict[str, list[str]], machine: Machine, dtype: str) -> bool:
    target = machine.vendor if machine.kind == "gpu" else machine.kind
    return (machine.arch in rule["targets"] or target in rule["targets"]) and dtype in rule.get(
        "dtypes", ["float32", "float16", "bfloat16"]
    )


@pytest.fixture
def device(cell: Cell[Device]) -> Device:
    """The device of this item. kbench times each call through the host that owns this device."""
    if cell.place is None:
        raise pytest.UsageError("a version that takes `device` needs a session whose conftest lists devices")
    return cell.place.device


@pytest.fixture
def cuda_device(device: Device) -> Iterator[int]:
    """Keep the selected CUDA ordinal current through setup, correctness checks and timed calls."""
    if device.kind != "gpu" or device.target.vendor != "nv" or device.ordinal is None:
        pytest.skip("unsupported: this implementation requires a selected NVIDIA GPU")
    torch = pytest.importorskip("torch")
    if device.ordinal >= torch.cuda.device_count():
        pytest.skip(f"unsupported: PyTorch cannot access CUDA device {device.ordinal}")
    with torch.cuda.device(device.ordinal):
        yield device.ordinal
