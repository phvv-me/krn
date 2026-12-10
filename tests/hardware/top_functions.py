"""The host functions of a run kept by cProfile (`python -m cProfile -o run.prof -m pytest ...`), by own time.

A kbench session cannot be profiled a cell at a time from outside, so two sessions that differ by one cell are
profiled whole and their lists compared: a function whose calls a launch grows between them names the path that cell
took. Times are the profiler's, several times a plain call's; the call counts are exact.

argv: the profile file, a pattern a function's file must match (`krn`), the lines to print, then the functions whose
callers to list, each a pattern (`closure_digest`)."""

import io
import logging
import pstats
import sys

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("top-functions")


def main() -> None:
    profile, pattern, lines, *called = sys.argv[1:]
    text = io.StringIO()
    stats = pstats.Stats(profile, stream=text).sort_stats("tottime")
    stats.print_stats(pattern, int(lines))
    for name in called:
        stats.print_callers(name)
    log.info("%s", text.getvalue())


if __name__ == "__main__":
    main()
