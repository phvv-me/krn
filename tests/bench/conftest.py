import subprocess
import sys
import tomllib
from collections.abc import Generator, Iterator
from functools import cache, partial
from importlib.metadata import entry_points
from pathlib import Path

import pytest
from kbench import languages, resume
from kbench.build import Build
from kbench.common import is_version
from kbench.host import Machine, default, provide
from kbench.plugin import (
    DEVICES,
    LEADERBOARD_FORMATS,
    LEADERBOARD_SIZES,
    RECORDER,
    Cell,
    NamedRefusal,
    Place,
    cell_of,
    mark,
    mark_precision,
)
from kbench.sparsity import MODES

import krn
from krn import quantization as quant
from krn._internals.package_digest import package_digest
from krn.errors import TargetError
from krn.facts.targets import CPU, Dtype, Target
from krn.ops import NoCandidate
from krn.profile.bench.host import KrnHost, default_host
from krn.runtime.host import Device
from krn.runtime.settings import current_settings

collect_ignore = ["harness"]
pytest_plugins = () if any(entry.name == "kbench" for entry in entry_points(group="pytest11")) else ("kbench.plugin",)
COMPARISONS = pytest.StashKey[dict[str, dict[str, list[str]]]]()
REFUSED = pytest.StashKey[dict[str, list[str]]]()
sys.path.insert(0, str(Path(__file__).parent / "common" / "py"))


@cache
def _runtime_revision(device: Device, language: str) -> str | None:
    """The runtime a cell of `language` runs on `device`. Only krn's own languages pin krn's source, so a change to krn
    measures krn's cells again and leaves every competitor's standing."""
    packages = (Path(krn.__file__).resolve().parent,) if languages.is_ours(language) else ()
    try:
        target = device.target.fingerprint + device.toolchain
    except ImportError, OSError, RuntimeError:
        return None
    return resume.digest(
        resume.environment(Path(__file__).parent, *packages), target, device.adapter.driver, current_settings().key
    )


@cache
def _build(device: Device, language: str) -> Build:
    """What a cell of `language` runs on `device`: krn's own source for krn's languages, a release for the others."""
    package = package_digest(Path(krn.__file__).resolve().parent) if languages.is_ours(language) else None
    return Build.of(package_sha256=package, driver=device.adapter.driver)


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config: pytest.Config) -> None:
    """Every device krn lists, by architecture and in its order, and krn as every language's host."""
    provide(default_host)
    paths = [Path(arg.split("::", 1)[0]) for arg in config.args]
    if len(paths) == 1 and config.getoption("bench_languages") is None:
        manifest = paths[0] / "common.toml"
        if manifest.is_file() and (choices := tomllib.loads(manifest.read_text()).get("comparisons")):
            config.stash[COMPARISONS] = choices
            config.option.bench_languages = ",".join(("krn", *choices))
    if not any(config.getoption(name) for name in ("bench_size", "bench_set", "bench_grid", "bench_ladder")):
        config.option.leaderboard = True
    profile = tomllib.loads(Path(__file__).with_name("leaderboard.toml").read_text())
    config.stash[REFUSED] = profile["refused"]
    if config.getoption("bench_run_seconds") is None:
        config.option.bench_run_seconds = profile["run_seconds"]
    if tuple(profile["sparsity"]) != MODES:
        raise pytest.UsageError("Leaderboard and harness disagree on sparsity")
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
    measured = not config.getoption("bench_disable")
    if measured and config.getoption("leaderboard") and config.getoption("bench_json") is None:
        folder = "leaderboard" if config.getoption("bench_sparsity") == "dense" else "7777"
        config.option.bench_json = str(Path(__file__).resolve().parents[2] / "evidence/bench" / folder / "local") + "/"
    local = Path(__file__).resolve().parents[2] / "evidence/bench/leaderboard/local"
    destination = config.getoption("bench_json")
    if destination and Path(destination).resolve() == local and config.getoption("bench_sparsity") != "dense":
        raise pytest.UsageError("Choose a separate 7777 destination for sparse-input results")
    config.stash[DEVICES] = tuple(
        Place(
            index=i,
            label=device.target.arch,
            device=device,
            host=KrnHost(device),
            revision=partial(_runtime_revision, device),
            build=partial(_build, device),
        )
        for i, device in enumerate(krn.devices())
    )


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session: pytest.Session) -> None:
    """Refresh the workspace leaderboard after a local sweep has written its final receipt."""
    config = session.config
    if not config.getoption("leaderboard") or config.option.collectonly or not config.stash[RECORDER].rows:
        return
    if config.getoption("bench_disable"):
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


@pytest.hookimpl(wrapper=True)
def pytest_pyfunc_call(pyfuncitem: pytest.Function) -> Generator[None, bool | None, bool | None]:
    """Record a refusal `leaderboard.toml` lists for the cell's device as that cell's `unsupported` row.

    krn refuses by name a feature a device lacks (`TargetError`) and an operation none of whose bodies takes the
    operands there (`NoCandidate`). The `[refused]` table names the known ones by a phrase of the message, a device at
    a time; the row carries krn's reason and is never a pass. A refusal the table does not name fails its cell, so a
    kernel krn stops taking on a device is seen."""
    try:
        return (yield)
    except (TargetError, NoCandidate) as refused:
        if (listed := _listed(pyfuncitem, refused)) is None:
            raise
        raise listed from refused


def _listed(item: pytest.Function, refused: TargetError | NoCandidate) -> NamedRefusal | None:
    """The `unsupported` verdict of a krn cell whose device lists `refused`, else None."""
    cell = cell_of(item)
    if cell is None or cell.place is None or not languages.is_ours(cell.language):
        return None
    arch, message = cell.place.label, str(refused)
    if not any(phrase in message for phrase in item.config.stash[REFUSED].get(arch, ())):
        return None
    reason = f"{refused.feature}: {refused.reason}" if isinstance(refused, TargetError) else message
    return NamedRefusal(f"unsupported on {arch}: {reason}")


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
