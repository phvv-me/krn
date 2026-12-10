"""Counts where a function's thread stood in the samples `stacks_plugin.py` wrote.

argv: the samples file, the function whose calls to read (`proxy` is kbench's first call, `_steady` its timed
series), then how many lines to list. A sample counts when a thread's stack holds that function. Each is counted
twice: by its innermost frame, and by its innermost frame under `src/krn`, which names krn's own part of a wait in
a vendor's call. One sample is one interval of the plugin (a second by default)."""

import logging
import re
import sys
from collections import Counter
from pathlib import Path

logging.basicConfig(stream=sys.stdout, level=logging.INFO, format="%(message)s")
log = logging.getLogger("stack-samples")
FRAME = re.compile(r'  File "(?P<file>[^"]+)", line (?P<line>\d+) in (?P<name>\S+)')

path, within, count = sys.argv[1:]
threads = re.split(r"\n(?=(?:Current thread|Thread) 0x)", Path(path).read_text())
stacks = [[match.groupdict() for match in FRAME.finditer(thread)] for thread in threads]
held = [stack for stack in stacks if any(frame["name"] == within for frame in stack)]


def label(frame: dict[str, str]) -> str:
    return f"{'/'.join(frame['file'].split('/')[-3:])}:{frame['line']} {frame['name']}"


innermost = Counter(label(stack[0]) for stack in held)
ours = Counter(next((label(frame) for frame in stack if "/src/krn/" in frame["file"]), "outside krn") for stack in held)
log.info("%d samples inside %s", len(held), within)
for title, counts in (("innermost frame", innermost), ("innermost frame of krn", ours)):
    log.info("%s", title)
    for name, samples in counts.most_common(int(count)):
        log.info("%6d  %s", samples, name)
