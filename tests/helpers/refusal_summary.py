from _pytest.terminal import TerminalReporter

from .named_refusals import OUTCOMES


def pytest_terminal_summary(terminalreporter: TerminalReporter) -> None:
    """One line per device and outcome, from the launches that went through `tests.helpers.named_refusals`."""
    if not OUTCOMES:
        return
    terminalreporter.section("launches per device: checked and not run")
    for (arch, outcome), count in sorted(OUTCOMES.items()):
        terminalreporter.write_line(f"{arch}: {outcome} x{count}")
