"""Print at the end of the session how many launches each device checked, and how many a named refusal kept from
running.

A launch that did not run is never reported as a pass: this summary is where those counts stay visible.
"""

from _pytest.terminal import TerminalReporter

from tests.helpers.named_refusals import OUTCOMES


def pytest_terminal_summary(terminalreporter: TerminalReporter) -> None:
    """One line per device and outcome, from the launches that went through `tests.helpers.named_refusals`."""
    if not OUTCOMES:
        return
    terminalreporter.section("launches per device: checked and not run")
    for (arch, outcome), count in sorted(OUTCOMES.items()):
        terminalreporter.write_line(f"{arch}: {outcome} x{count}")
