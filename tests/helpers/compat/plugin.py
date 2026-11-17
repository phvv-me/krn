"""Write a receipt for each case that ran, and regenerate the committed matrix.

`--compat-out DIR` turns the recorder on. A test that runs on a device and compares its result with its independent
reference writes the receipt of one run of one feature on one target, and a test marked `receipt(case=..., level=...)`
writes one receipt whatever the lane, at the level its marker names. Receipts go to `DIR/<machine>/<case>.json`, and a
device receipt that did not pass fails the session. `--compat-write` regenerates the committed matrix before the tests
run.
"""

import os
import platform
import socket
import subprocess
import sys
import warnings
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from functools import cache
from hashlib import sha256
from pathlib import Path

import pytest

import krn
from krn._devices.session import DeviceSession
from krn._internals.compat import Level, Reproducibility, Result, Scope, Status, dumps, measured, site
from krn._internals.compat.docstrings import DEFAULT_MATRIX
from krn._internals.compat.receipt import Environment, Receipt, ReceiptDevice, slug
from krn._internals.compat.receipt import dumps as receipt_dumps
from krn._internals.compat.tree_digest import tree_digest
from krn.compiler.touched import recording
from krn.runtime.api import Device, device_session
from tests.helpers.compat.matrix import analyzed
from tests.helpers.marks import DEVICE_FIXTURES

PACKED_TESTS = {"test_general_packed_runs_on_the_card"}
VIDEO_TESTS = {"test_every_name_runs_on_the_card"}
VIDEO_TARGET = "sm_120a"  # test_video captures its kernels for this target
MEASURED = DEFAULT_MATRIX.parent / "measured"  # the device receipts `--compat-write` reads: `<machine>/<case>.json`
WORKSPACE_LOCK = Path(__file__).resolve().parents[5] / "mb.lock"
TOUCHED = pytest.StashKey[frozenset[str]]()  # the names the test's captures recorded (`krn.compiler.touched`)
WARNED = pytest.StashKey[tuple[str, ...]]()  # the warnings the test printed, in order


@dataclass(frozen=True, kw_only=True)
class Place:
    """Where a case ran: the arch and vendor it names, the toolchain that built it, the machine it ran on and the device
    record, which is None for a case that ran on no device."""

    arch: str
    vendor: str
    toolchain: str
    machine: str
    device: ReceiptDevice | None


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--compat-out", default=None, help="write the receipts of the cases that ran to this directory")
    parser.addoption(
        "--compat-write",
        action="store_true",
        help=f"regenerate {DEFAULT_MATRIX} from the analysis and the measured runs before the tests run",
    )


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "receipt(case, level, threshold='', content=''): write one receipt for this test at the level, whatever the "
        "lane; content is the file the case ran from",
    )
    if out := config.getoption("compat_out"):
        config.pluginmanager.register(Recorder(Path(out)), "compat-recorder")


def pytest_sessionstart(session: pytest.Session) -> None:
    """Write the committed matrix first, so the tests that compare the docstrings with it read the regenerated file."""
    if session.config.getoption("compat_write"):
        _regenerate()


def _regenerate() -> None:
    """Write the committed matrix from the analysis and the measured runs of this tree. A cell no run reached keeps its
    analysis level, and a result nothing ran is UNKNOWN (DECLARED evidence), so the matrix shows no device claim it
    cannot back. Every cell passes `Support`'s legality check when it is built, so an illegal pair cannot be written.
    The site reads the summary and the per-target shards written beside the matrix, not the whole matrix."""
    matrix = measured.attach(analyzed(), measured.read(MEASURED))
    DEFAULT_MATRIX.write_text(dumps(matrix))
    for name, text in site.views(matrix).items():
        (DEFAULT_MATRIX.parent / name).parent.mkdir(parents=True, exist_ok=True)
        (DEFAULT_MATRIX.parent / name).write_text(text)


class Recorder:
    """Collects one receipt per case that ran, writes them at the end of the session, and fails it for a device receipt
    that did not pass."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.receipts: list[Receipt] = []
        self.warned: dict[str, list[str]] = {}

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_call(self, item: pytest.Item) -> Iterator[None]:
        with recording() as names:
            yield
        item.stash[TOUCHED] = frozenset(names)

    def pytest_warning_recorded(self, warning_message: warnings.WarningMessage, nodeid: str) -> None:
        self.warned.setdefault(nodeid, []).append(f"{warning_message.category.__name__}: {warning_message.message}")

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_makereport(self, item: pytest.Item, call: pytest.CallInfo) -> Iterator[pytest.TestReport | None]:
        item.stash[WARNED] = tuple(self.warned.get(item.nodeid, ()))
        report = yield
        if not isinstance(item, pytest.Function) or call.when != "call" or report is None or report.skipped:
            return report
        self.receipts.extend(_receipts(item, call))
        return report

    def pytest_sessionfinish(self, session: pytest.Session) -> None:
        if not self.receipts:
            return
        writer = session.config.get_terminal_writer()
        for receipt in self.receipts:
            name = f"{receipt.case}-{receipt.scope.arch}-{receipt.test}"  # one file per case, device and test node
            path = self.directory / slug(receipt.scope.machine) / f"{slug(name)}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(receipt_dumps(receipt))
        writer.line(f"compat: wrote {len(self.receipts)} receipts to {self.directory}")
        for receipt in measured.failures(self.receipts):
            writer.line(f"compat: {receipt.case} on {receipt.scope.arch}: {receipt.result}", red=True)
            session.exitstatus = pytest.ExitCode.TESTS_FAILED


def _receipts(item: pytest.Function, call: pytest.CallInfo) -> list[Receipt]:
    """The receipts of a case that ran: a marked test writes one per device it reported (`krn.device` properties), and a
    device test of the matrix writes its one. Empty for a test that neither is."""
    if (marker := item.get_closest_marker("receipt")) is not None:
        return _marked(item, call, marker.kwargs)
    if (run := _identify(item)) is None:
        return []
    scope, tolerance, device = run
    record = _record(device, device.target.vendor, device.target.arch)
    return [_build(item, call, case=item.nodeid, level=Level.DEVICE, scope=scope, device=record, threshold=tolerance)]


def _marked(item: pytest.Function, call: pytest.CallInfo, options: Mapping[str, object]) -> list[Receipt]:
    """One receipt per device a device-level test reported. A CPU row gets none: the CPU is a device, but a device
    receipt needs an accelerator and no level names the CPU, so the row is left out by name in the test's report."""
    level = Level(options["level"])
    if level is not Level.DEVICE or _fixture_device(item) is not None:
        return [_on(item, call, options, level, _place(item, level))]
    if call.excinfo is not None:  # a failed run has no per-device outcome to record: the failure is the record
        return []
    arches = _reported(item)
    if not arches:
        raise ValueError(f"{item.nodeid}: a device-level receipt needs a device, and the test reported none")
    return [_on(item, call, options, level, _place_on(item, arch)) for arch in arches if not _is_cpu(item, arch)]


def _on(
    item: pytest.Function, call: pytest.CallInfo, options: Mapping[str, object], level: Level, place: Place
) -> Receipt:
    scope = Scope(
        feature=str(options["case"]),
        dtypes=(),
        envelope="the test's own inputs",
        memory="global",
        policy="target default compile options",
        arch=place.arch,
        software=_software(place.vendor, place.toolchain),
        machine=place.machine,
    )
    threshold = str(options.get("threshold", ""))
    content = str(options.get("content", ""))
    return _build(
        item,
        call,
        case=str(options["case"]),  # the stable case id; the test node and device tell the files apart
        level=level,
        scope=scope,
        device=place.device,
        threshold=threshold,
        content_sha256=sha256(Path(content).read_bytes()).hexdigest() if content else None,
    )


def _build(
    item: pytest.Function,
    call: pytest.CallInfo,
    *,
    case: str,
    level: Level,
    scope: Scope,
    device: ReceiptDevice | None,
    threshold: str,
    content_sha256: str | None = None,
) -> Receipt:
    """The receipt of one case: the outcome of its call, the file it ran from, and the environment it ran in. A test
    does not classify its own implementation, so the implementation and the reproducibility stay UNKNOWN."""
    return Receipt(
        case=case,
        level=level,
        implementation=Status.UNKNOWN,
        evidence=level.evidence(),
        result=Result.PASS if call.excinfo is None else Result.FAIL,
        reproducibility=Reproducibility.UNKNOWN,
        scope=scope,
        source_sha256=sha256(Path(item.path).read_bytes()).hexdigest(),
        content_sha256=content_sha256,
        environment=Environment(
            python=platform.python_version(),
            krn=krn.__version__,
            tree=tree_digest(),
            lock=_lock(),
            variables=tuple(sorted((k, v) for k, v in os.environ.items() if k.startswith("KRN_"))),
        ),
        device=device,
        command=tuple(sys.argv),
        threshold=threshold,
        exercised=(scope.feature, *sorted(item.stash.get(TOUCHED, frozenset()) - {scope.feature})),
        warnings=item.stash.get(WARNED, ()),
        test=item.nodeid,
    )


def _place(item: pytest.Function, level: Level) -> Place:
    """The device of a test's fixture for level device, and the host with no device otherwise."""
    if level is Level.DEVICE and (device := _fixture_device(item)) is not None:
        return _place_of(device)
    return Place(arch="host", vendor="host", toolchain="", machine=f"{_host()} {platform.machine()}", device=None)


def _place_on(item: pytest.Function, arch: str) -> Place:
    """The place of a device the test reported: the one of `krn.devices()` with that arch. A report naming no listed
    device raises, since a receipt on an invented device is never written."""
    return _place_of(_listed(item, arch))


def _place_of(device: Device) -> Place:
    return Place(
        arch=device.target.arch,
        vendor=device.target.vendor,
        toolchain=device.toolchain,
        machine=machine_label(device, device_session()),
        device=_record(device, device.target.vendor, device.target.arch),
    )


def _is_cpu(item: pytest.Function, arch: str) -> bool:
    return _listed(item, arch).target.vendor == "cpu"


def _reported(item: pytest.Function) -> list[str]:
    """The archs of the devices a test reported in its `krn.device` properties, in the order it ran them."""
    return list(dict.fromkeys(str(value) for key, value in item.user_properties if key == "krn.device"))


def _listed(item: pytest.Function, arch: str) -> Device:
    """The device of `krn.devices()` whose target is `arch`; none is an error, so no receipt names an unlisted one."""
    if (listed := next((device for device in krn.devices() if device.target.arch == arch), None)) is None:
        raise ValueError(f"{item.nodeid}: the example reported device {arch}, which krn.devices() does not list")
    return listed


def _record(device: Device, vendor: str, arch: str) -> ReceiptDevice:
    return ReceiptDevice(
        vendor=vendor,
        arch=arch,
        name=device.adapter.name,
        identity=device.token,
        ordinal=device.ordinal,
        driver=_driver(vendor),
    )


def _fixture_device(item: pytest.Function) -> Device | None:
    device = next((item.funcargs[name] for name in DEVICE_FIXTURES if name in item.funcargs), None)
    return device if isinstance(device, Device) else None


def _identify(item: pytest.Function) -> tuple[Scope, str, Device] | None:
    """The scope, tolerance and device of a measured test, or None for a test the matrix does not measure."""
    device = _fixture_device(item)
    if device is None:
        return None
    args = item.funcargs
    if item.originalname in VIDEO_TESTS:
        kernel = args.get("name")
        if device.target.arch != VIDEO_TARGET or not isinstance(kernel, str):
            return None
        return _scope(f"simd.{kernel}", (), device), "exact", device
    op, ty = args.get("op"), args.get("ty")
    if item.originalname in PACKED_TESTS and isinstance(op, str) and isinstance(ty, str):
        return _scope(f"krn.math.{op}[{ty}]", (ty,), device), "exact", device
    return None


def machine_label(device: Device, session: DeviceSession) -> str:
    """The machine a run ran on: the short host name and the architecture. The first eight characters of the device's
    physical key join them when the session holds several adapters of that architecture, so their rows stay apart."""
    label = f"{_host()} {device.target.arch}"
    peers = [d for d in session.devices if d.adapter.target is not None and d.adapter.target.arch == device.target.arch]
    return f"{label} {device.token.rsplit('/', 1)[-1][:8]}" if len(peers) > 1 else label


def _host() -> str:
    return socket.gethostname().split(".")[0]


def _scope(feature: str, dtypes: tuple[str, ...], device: Device) -> Scope:
    """The scope of a run: the dtypes the test ran, the target's default compile options over the test's own shapes in
    global memory, the software of this session and the machine that ran it."""
    return Scope(
        feature=feature,
        dtypes=dtypes,
        envelope="the test's own shapes and layouts",
        memory="global",
        policy="target default compile options",
        arch=device.target.arch,
        software=_software(device.target.vendor, device.toolchain),
        machine=machine_label(device, device_session()),
    )


@cache
def _software(vendor: str, toolchain: str) -> tuple[tuple[str, str], ...]:
    """The versions a run depends on: krn and its source tree, the toolchain that built the kernel (libNVVM through
    cuda-python), Python, the OS and the vendor driver."""
    return (
        ("krn", krn.__version__),
        ("tree", tree_digest()),
        ("toolchain", toolchain),
        ("python", platform.python_version()),
        ("os", _os()),
        ("driver", _driver(vendor)),
    )


@cache
def _lock() -> str:
    """The digest of the workspace lock the run was built from, or empty when the workspace has none."""
    return sha256(WORKSPACE_LOCK.read_bytes()).hexdigest() if WORKSPACE_LOCK.exists() else ""


def _os() -> str:
    if platform.system() == "Darwin":
        return f"macOS {platform.mac_ver()[0]}"
    return f"{platform.system()} {platform.release()}"


@cache
def _driver(vendor: str) -> str:
    """The driver the runs of one vendor used: the NVIDIA driver of the machine for CUDA, and `none` where no vendor
    driver runs the case, as on the host."""
    match vendor:
        case "nv":
            version = subprocess.run(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                check=True,
                timeout=30,
            )
            return f"NVIDIA driver {version.stdout.strip()}"
        case _:
            return "none"
