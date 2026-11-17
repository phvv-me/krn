"""Reproduce one example from a commit and the workspace lock: `record` runs it and writes a receipt, `verify` runs it
again from the same commit and exits 1 naming each field that differs.

`record COMMIT EXAMPLE --out DIR` extracts COMMIT with `git archive` into `DIR/tree`, runs EXAMPLE there under the krn
environment of Mainboard and writes `DIR/receipt.json`. `verify RECEIPT` repeats the extraction and the run in a new
directory. Stdout and stderr are compared with the extraction path replaced by `<tree>`, since krn's examples log their
result to stderr and a warning may name the path. Each run compiles into its own cache, because the compiler
warns only when it compiles and a shared cache would make stderr depend on the run before. A changed `mb.lock`,
a different commit or an edited example changes the lock, the tree or the archive, and `verify` names that field.
"""

import hashlib
import io
import json
import logging
import platform
import subprocess
import tarfile
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

import cyclopts

from krn._internals.dataclass import value

ROOT = Path(__file__).resolve().parents[3]
WORKSPACE = ROOT.parents[1]
LOCK = WORKSPACE / "mb.lock"
COMPARED = ("lock_sha256", "tree", "archive_sha256", "stdout_sha256", "stderr_sha256", "exit")
TIMEOUT = 300
LOG = logging.getLogger(__name__)
APP = cyclopts.App(name="reproduce", help=__doc__.splitlines()[0])


@value
class SourceReceipt:
    """What one run of an example produced, with the commit, tree, archive and lock it ran from."""

    repository: str
    commit: str
    tree: str
    archive_sha256: str
    lock_sha256: str
    python: str
    target: str
    example: str
    command: list[str]
    exit: int
    stdout: str
    stdout_sha256: str
    stderr: str
    stderr_sha256: str

    def differences(self, current: SourceReceipt) -> list[str]:
        """Each compared field whose recorded value is not the current one, as `field differs: recorded != current`."""
        recorded, now = asdict(self), asdict(current)
        return [f"{name} differs: {recorded[name]} != {now[name]}" for name in COMPARED if recorded[name] != now[name]]

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2) + "\n")

    @classmethod
    def load(cls, path: Path) -> SourceReceipt:
        return cls(**json.loads(path.read_text()))


def _git(repository: Path, *args: str) -> bytes:
    return subprocess.run(["git", "-C", str(repository), *args], capture_output=True, check=True).stdout


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _strip(text: str, tree: Path) -> str:
    """The text with the extraction path replaced, the resolved spelling first since /tmp is a link to /private/tmp."""
    for path in (tree.resolve(), tree):
        text = text.replace(str(path), "<tree>")
    return text


def _reproduce(*, repository: Path, commit: str, example: str, target: str, workdir: Path) -> SourceReceipt:
    """Extract COMMIT into `workdir/tree`, run EXAMPLE there under Mainboard and describe the run."""
    commit_id, tree_id = _git(repository, "rev-parse", f"{commit}^{{commit}}", f"{commit}^{{tree}}").decode().split()
    archive = _git(repository, "archive", "--format=tar", commit_id)
    workdir = workdir.absolute()
    tree = workdir / "tree"
    tree.mkdir()
    with tarfile.open(fileobj=io.BytesIO(archive)) as members:
        members.extractall(tree, filter="data")
    lock = _digest(LOCK.read_bytes())
    command = [
        "mb",
        "run",
        "--env",
        "krn",
        "env",
        f"PYTHONPATH={tree / 'src'}",
        f"KRN_TARGET={target}",
        f"KRN_CACHE_DIR={workdir / 'cache'}",
        "python",
        str(tree / example),
    ]
    run = subprocess.run(command, cwd=WORKSPACE, capture_output=True, text=True, timeout=TIMEOUT, check=False)
    if _digest(LOCK.read_bytes()) != lock:
        raise RuntimeError(f"mb run changed {LOCK}, so the receipt would name a lock the run did not use")
    return SourceReceipt(
        repository=str(repository),
        commit=commit_id,
        tree=tree_id,
        archive_sha256=_digest(archive),
        lock_sha256=lock,
        python=platform.python_version(),
        target=target,
        example=example,
        command=command,
        exit=run.returncode,
        stdout=run.stdout,
        stdout_sha256=_digest(_strip(run.stdout, tree).encode()),
        stderr=run.stderr,
        stderr_sha256=_digest(_strip(run.stderr, tree).encode()),
    )


@APP.command
def record(
    commit: str,
    example: str,
    *,
    out: Annotated[Path, cyclopts.Parameter(help="directory for tree/ and receipt.json; it must not hold a tree yet")],
    target: str = "avx512",
    repository: Path = ROOT,
) -> None:
    """Run EXAMPLE from COMMIT and write its receipt to `OUT/receipt.json`."""
    out.mkdir(parents=True, exist_ok=True)
    receipt = _reproduce(repository=repository, commit=commit, example=example, target=target, workdir=out)
    receipt.save(out / "receipt.json")
    LOG.info("%s from %s exited %d; receipt in %s", example, receipt.commit, receipt.exit, out)


@APP.command
def verify(receipt: Path) -> None:
    """Run the receipt's example again from its commit; exit 1 naming each field that differs."""
    recorded = SourceReceipt.load(receipt)
    with tempfile.TemporaryDirectory() as workdir:
        current = _reproduce(
            repository=Path(recorded.repository),
            commit=recorded.commit,
            example=recorded.example,
            target=recorded.target,
            workdir=Path(workdir),
        )
    differences = recorded.differences(current)
    for difference in differences:
        LOG.error("%s", difference)
    if differences:
        raise SystemExit(1)
    LOG.info("%s from %s reproduces", recorded.example, recorded.commit)
