"""Install krn into clean environments with pip and uv, run a script in each, and write a receipt of every row.

Run `mb run --env krn python -m krn._internals.release SCRIPT --out DIR` from the workspace root. `--install local`
(the default) builds one wheel and one sdist of this checkout, and each gets a row per installer; `--install
krn==VERSION` installs that release from the index instead. A row makes a fresh venv, installs the requirement with each
`--extra` as an extra, runs SCRIPT twice from an empty directory with only PATH, a fresh TMPDIR and KRN_TARGET (from
`--target`) in its environment, then runs a probe with `-I`. A row fails when the installer warns about a missing extra,
a step exits non-zero, or the probe disagrees with the artifact, the target or the import location. `--hide TOOL` drops
every PATH directory holding an executable TOOL, and that row passes only when SCRIPT fails and its stderr names TOOL
and "install". The exit code is 1 when any row fails. `receipt.json` under DIR records the git state, the artifact
digests, every step's exit code, duration and output tail, and the frozen packages of each row.
"""

import hashlib
import json
import logging
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import time
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Self

import cyclopts

from krn._internals.dataclass import value

ROOT = Path(__file__).resolve().parents[4]
LOG = logging.getLogger(__name__)
APP = cyclopts.App(name="verify-install", help=__doc__.splitlines()[0])
TIMEOUT = 900
TAIL = 2000
MISSING_EXTRA = ("does not provide the extra", "does not have an extra named")
PROBE = """\
import json
import sys
from importlib.metadata import version

import krn
from krn import host

refusal, device = None, None
try:
    device = host.Device.current()
except Exception as error:  # a refused device is a recorded result, not a failed probe
    refusal = str(error)
groups = host.System.detect().by_vendor.values()  # 0.0.1 calls the device tuple `devices`, the tree `adapters`
record = {
    "krn_file": krn.__file__,
    "version": version("krn"),
    "device": type(device).__name__,
    "arch": None if device is None else device.target.arch,
    "refusal": refusal,
    "adapters": [[a.vendor.name, a.name, a.target is not None] for group in groups for a in group],
    "gpu_libraries": sorted(n for n in ("cuda", "pyzes", "openvino", "hip", "Metal", "nvidia") if n in sys.modules),
}
sys.stdout.write(json.dumps(record) + "\\n")
"""


@value
class Process:
    """One step of a row: its phase, exit code, seconds, output tails and the installer lines naming a missing extra."""

    phase: str
    exit_code: int
    seconds: float
    stdout: str
    stderr: str
    flagged: tuple[str, ...]

    @classmethod
    def from_json(cls, data: dict) -> Self:
        return cls(
            phase=data["phase"],
            exit_code=data["exit_code"],
            seconds=data["seconds"],
            stdout=data["stdout"],
            stderr=data["stderr"],
            flagged=tuple(data["flagged"]),
        )


@value
class Probe:
    """What the probe saw: where krn was imported from, the device it opens or why it refused, the GPU adapters and
    the GPU libraries loaded into the process."""

    krn_file: str
    version: str
    device: str
    arch: str | None
    refusal: str | None
    adapters: tuple[tuple[str, str, bool], ...]
    gpu_libraries: tuple[str, ...]

    @classmethod
    def from_json(cls, data: dict) -> Self:
        return cls(
            krn_file=data["krn_file"],
            version=data["version"],
            device=data["device"],
            arch=data["arch"],
            refusal=data["refusal"],
            adapters=tuple(tuple(adapter) for adapter in data["adapters"]),
            gpu_libraries=tuple(data["gpu_libraries"]),
        )


@value
class Row:
    """One artifact installed by one installer. `failure` names its first failed step, and is empty when it passes."""

    name: str
    installer: str
    requirement: str
    processes: tuple[Process, ...]
    packages: tuple[str, ...]
    tmp_files: tuple[int, ...]
    probe: Probe | None
    failure: str

    @property
    def passed(self) -> bool:
        return not self.failure

    @classmethod
    def from_json(cls, data: dict) -> Self:
        return cls(
            name=data["name"],
            installer=data["installer"],
            requirement=data["requirement"],
            processes=tuple(Process.from_json(process) for process in data["processes"]),
            packages=tuple(data["packages"]),
            tmp_files=tuple(data["tmp_files"]),
            probe=None if data["probe"] is None else Probe.from_json(data["probe"]),
            failure=data["failure"],
        )


@value
class Receipt:
    """The record of one verification run: the tree it tested, its artifacts, the host and every row."""

    krn: str
    git_head: str
    dirty: dict[str, str]
    artifacts: dict[str, str]
    host: str
    machine: str
    platform: str
    python: str
    uv: str
    script: str
    script_sha256: str
    target: str | None
    hide: str | None
    rows: tuple[Row, ...]

    @property
    def passed(self) -> bool:
        return all(row.passed for row in self.rows)

    def write(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2) + "\n")

    @classmethod
    def load(cls, path: Path) -> Self:
        data = json.loads(path.read_text())
        return cls(**(data | {"rows": tuple(Row.from_json(row) for row in data["rows"])}))


@value
class Verification:
    """The script, target and hidden tool that every row of one run shares, and the krn version it expects."""

    script: Path
    target: str | None
    hide: str | None
    version: str | None

    def environment(self, tmp: Path) -> dict[str, str]:
        path = os.environ["PATH"] if self.hide is None else filter_path(os.environ["PATH"], self.hide)
        return {"PATH": path, "TMPDIR": str(tmp)} | ({"KRN_TARGET": self.target} if self.target else {})

    def row(self, *, name: str, installer: str, requirement: str, home: Path) -> Row:
        venv, empty, tmp = home / "venv", home / "empty", home / "tmp"
        empty.mkdir(parents=True)
        tmp.mkdir()
        python = venv / "bin" / "python"
        environment = self.environment(tmp)
        if installer == "uv":
            create = ["uv", "venv", "--quiet", "--python", sys.executable, str(venv)]
            install = ["uv", "pip", "install", "--no-cache", "--python", str(python), requirement]
            freeze = ["uv", "pip", "freeze", "--python", str(python)]
        else:
            pip = [str(python), "-m", "pip"]
            create = [sys.executable, "-m", "venv", str(venv)]
            install = [*pip, "install", "--no-cache-dir", "--disable-pip-version-check", "--no-input", requirement]
            freeze = [*pip, "freeze", "--all"]
        venv_step, _ = _timed("venv", create)
        install_step, _ = _timed("install", install)
        freeze_step, frozen = _timed("freeze", freeze)
        run_1, _ = _timed("run-1", [str(python), "-I", str(self.script)], cwd=empty, env=environment)
        after_1 = _files(tmp)
        run_2, _ = _timed("run-2", [str(python), "-I", str(self.script)], cwd=empty, env=environment)
        after_2 = _files(tmp)
        probe_step, probed = _timed("probe", [str(python), "-I", "-c", PROBE], cwd=empty, env=environment)
        processes = (venv_step, install_step, freeze_step, run_1, run_2, probe_step)
        probe = _probe(probed.stdout) if probe_step.exit_code == 0 else None
        return Row(
            name=name,
            installer=installer,
            requirement=requirement,
            processes=processes,
            packages=tuple(frozen.stdout.splitlines()),
            tmp_files=(after_1, after_2),
            probe=probe,
            failure=judge(processes, probe, target=self.target, version=self.version, hide=self.hide),
        )


def filter_path(path: str, tool: str) -> str:
    """`path` without the directories that hold an executable `tool`, so a child process cannot find that tool."""
    return os.pathsep.join(entry for entry in path.split(os.pathsep) if not _holds(entry, tool))


def judge(
    processes: Sequence[Process], probe: Probe | None, *, target: str | None, version: str | None, hide: str | None
) -> str:
    """The reason a row fails, or "" when it passes. With a hidden tool the probe is not judged: the script must fail
    and name the tool with "install", which is the explained refusal the hidden tool must produce."""
    phases = {process.phase: process for process in processes}
    for phase in ("venv", "install"):
        if phases[phase].exit_code:
            return f"{phase} exits {phases[phase].exit_code}"
    if flagged := phases["install"].flagged:
        return f"installer warns: {flagged[0]}"
    if hide is not None:
        script = phases["run-1"]
        if script.exit_code == 0:
            return f"script runs although {hide} is hidden"
        if hide not in script.stderr or "install" not in script.stderr.lower():
            return f"script exits {script.exit_code} without naming {hide} and install"
        return ""
    for phase in ("run-1", "run-2", "probe"):
        if phases[phase].exit_code:
            return f"{phase} exits {phases[phase].exit_code}"
    if probe is None:
        return "probe printed no record"
    if probe.refusal is not None:
        return f"probe refused: {probe.refusal}"
    if "site-packages" not in Path(probe.krn_file).parts:
        return f"krn imported from {probe.krn_file}, not site-packages"
    if version is not None and probe.version != version:
        return f"krn {probe.version} installed, expected {version}"
    if target is not None and probe.arch != target:
        return f"device arch {probe.arch} does not match target {target}"
    return ""


def build(out: Path) -> dict[str, Path]:
    """One wheel and one sdist of this checkout, built by uv into `out/dist`."""
    dist = out / "dist"
    shutil.rmtree(dist, ignore_errors=True)
    build_command = ["uv", "build", "--sdist", "--wheel", "--out-dir", str(dist), str(ROOT)]
    subprocess.run(build_command, check=True, timeout=TIMEOUT)
    return {"wheel": next(dist.glob("*.whl")), "sdist": next(dist.glob("*.tar.gz"))}


def verify(
    script: Path, out: Path, *, install: str, extra: Sequence[str], target: str | None, hide: str | None
) -> Receipt:
    """Run every row, write `receipt.json` under `out`, and return the receipt."""
    script, out = script.resolve(), out.resolve()
    head, dirty = _source()
    shutil.rmtree(out / "work", ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    extras = f"[{','.join(extra)}]" if extra else ""
    if install == "local":
        built = build(out)
        digests = {kind: _digest(path) for kind, path in built.items()}
        requirements = {kind: f"krn{extras} @ {path.as_uri()}" for kind, path in built.items()}
        version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    else:
        digests = {"index": install}
        requirements = {"index": f"krn{extras}{install.removeprefix('krn')}"}
        pinned = re.fullmatch(r"krn==(\S+)", install)
        version = pinned.group(1) if pinned else None
    verification = Verification(script=script, target=target, hide=hide, version=version)
    rows = tuple(
        verification.row(
            name=f"{kind}-{installer}",
            installer=installer,
            requirement=requirement,
            home=out / "work" / f"{kind}-{installer}",
        )
        for kind, requirement in requirements.items()
        for installer in ("pip", "uv")
    )
    receipt = Receipt(
        krn=version or install,
        git_head=head,
        dirty=dirty,
        artifacts=digests,
        host=socket.gethostname(),
        machine=platform.machine(),
        platform=platform.platform(),
        python=sys.version,
        uv=_uv_version(),
        script=str(script),
        script_sha256=_digest(script),
        target=target,
        hide=hide,
        rows=rows,
    )
    receipt.write(out / "receipt.json")
    for row in rows:
        LOG.info("%s: %s", row.name, row.failure or "ok")
    return receipt


@APP.default
def verify_install(
    script: Path,
    *,
    out: Path,
    install: str = "local",
    extra: tuple[str, ...] = (),
    target: str | None = None,
    hide: str | None = None,
) -> None:
    """Install krn with pip and uv into clean environments, run SCRIPT in each and write `receipt.json` under --out.

    script: the program each row runs twice from an empty directory, then probes.
    out: where the receipt, the rows' environments and the built artifacts go.
    install: `local` builds one wheel and one sdist of this checkout; `krn==VERSION` installs from the index.
    extra: an extra every requirement asks for, such as `nvidia`; repeat the option for several.
    target: the KRN_TARGET of every run.
    hide: a tool whose PATH directories are dropped from every run, which must then fail naming it.
    """
    receipt = verify(script, out, install=install, extra=extra, target=target, hide=hide)
    if not receipt.passed:
        raise SystemExit(1)


def _timed(
    phase: str, argv: Sequence[str], *, cwd: Path | None = None, env: Mapping[str, str] | None = None
) -> tuple[Process, subprocess.CompletedProcess[str]]:
    started = time.perf_counter()
    done = subprocess.run(argv, cwd=cwd, env=env, capture_output=True, text=True, timeout=TIMEOUT, check=False)
    step = Process(
        phase=phase,
        exit_code=done.returncode,
        seconds=round(time.perf_counter() - started, 3),
        stdout=done.stdout[-TAIL:],
        stderr=done.stderr[-TAIL:],
        flagged=_flagged(done.stdout, done.stderr),
    )
    return step, done


def _flagged(*texts: str) -> tuple[str, ...]:
    """The lines that name a missing extra, read from the whole output rather than its tail."""
    return tuple(
        line.strip() for text in texts for line in text.splitlines() if any(marker in line for marker in MISSING_EXTRA)
    )


def _holds(directory: str, tool: str) -> bool:
    candidate = Path(directory, tool)
    return candidate.is_file() and os.access(candidate, os.X_OK)


def _files(directory: Path) -> int:
    return sum(1 for path in directory.rglob("*") if path.is_file())


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _probe(stdout: str) -> Probe:
    return Probe.from_json(json.loads(stdout.splitlines()[-1]))


def _git(*args: str) -> str:
    done = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True, timeout=120)
    return done.stdout


def _source() -> tuple[str, dict[str, str]]:
    """The HEAD of the checkout and the digest of every uncommitted file under src, which HEAD alone does not name."""
    dirty = {}
    for line in _git("status", "--porcelain", "--untracked-files=all", "--", "src").splitlines():
        path = line[3:].split(" -> ")[-1]
        dirty[path] = _digest(ROOT / path) if (ROOT / path).is_file() else "deleted"
    return _git("rev-parse", "HEAD").strip(), dirty


def _uv_version() -> str:
    return subprocess.run(["uv", "--version"], capture_output=True, text=True, check=True, timeout=60).stdout.strip()
