"""Every example is a test: it runs as a user runs it, as a script in a fresh interpreter from an empty directory. It
must exit 0 and name the device it ran on, or be one of the few that only capture."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

WORKING = Path(__file__).resolve().parents[2] / "examples" / "working"
EXAMPLES = sorted(WORKING.glob("[!_.]*"))
GROUPS = "baseline language numerics diagnostics threads tiles dense workloads launch debugging"
SECONDS = 840


def test_every_example_states_its_header_and_its_number() -> None:
    """A name reads `NNN_<group>_<words>.py` with the group its hundreds digit names, a number is used once, and a
    header gives the milestone, the topics and the examples to read first. None uses krn's private modules."""
    stems = {path.stem for path in EXAMPLES}
    assert len({stem[:3] for stem in stems}) == len(EXAMPLES)
    for path in EXAMPLES:
        named = re.fullmatch(r"(\d)\d\d_([a-z]+)_[a-z0-9_]+\.py", path.name)
        assert named and GROUPS.split()[int(named[1])] == named[2], path.name
        assert "krn._internals" not in path.read_text(), path.name
        fields = dict(re.findall(r"^(Milestone|Topics|Needs): (.+)$", path.read_text(), re.MULTILINE))
        assert fields["Milestone"].isdigit() and fields["Topics"], path.name
        assert set(fields["Needs"].split(", ")) <= stems | {"none"}, path.name


@pytest.mark.hardware
@pytest.mark.timeout(SECONDS + 60)
@pytest.mark.parametrize("example", EXAMPLES, ids=lambda path: path.stem)
def test_the_example_runs(example: Path, tmp_path: Path) -> None:
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    environment.pop("PYTHONBREAKPOINT", None)
    done = subprocess.run(
        [sys.executable, str(example)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env=environment,
        stdin=subprocess.DEVNULL,
        timeout=SECONDS,
        check=False,
    )
    output = done.stdout + done.stderr
    assert done.returncode == 0, output[-2500:]
    assert re.search(r"^\[device ", output, re.MULTILINE), output[-2500:]
