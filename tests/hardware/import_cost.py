"""Logs what importing krn and its library costs a process, and how much of it the kernels' closure digests take.

Every body an operation registers is keyed by a digest of its closure at definition, so a process that imports the
library pays for bodies it never calls. Run with the tree's `src` on the path; argv: the modules to import after `krn`
(`krn.lib` when none), then how many functions to log by own time (12), or 0 to time the import alone, unprofiled.
"""

import cProfile
import importlib
import logging
import pstats
import sys
import time

logging.basicConfig(stream=sys.stdout, level=logging.INFO, format="%(message)s")
log = logging.getLogger("import_cost")
names = [name for name in sys.argv[1:] if not name.isdigit()] or ["krn.lib"]
rows = next((int(word) for word in sys.argv[1:] if word.isdigit()), 12)

plain = time.perf_counter()
importlib.import_module("numpy")
log.info("import of numpy: %.0f ms", (time.perf_counter() - plain) * 1e3)
profile = cProfile.Profile()
began = time.perf_counter()
if rows:
    profile.enable()
for name in ["krn", *names]:
    importlib.import_module(name)
profile.disable()
state = "under the profiler" if rows else "unprofiled"
log.info("import of krn, %s: %.0f ms %s", ", ".join(names), (time.perf_counter() - began) * 1e3, state)
functions = pstats.Stats(profile).get_stats_profile().func_profiles if rows else {}
for name, function in functions.items():
    if "digest" in name or "closure" in name:
        log.info(
            "%8.1f ms in all, %7.1f own, %7s calls  %s",
            function.cumtime * 1e3,
            function.tottime * 1e3,
            function.ncalls,
            name,
        )
for name, function in sorted(functions.items(), key=lambda entry: -entry[1].tottime)[:rows]:
    log.info(
        "%8.1f ms own, %7s calls  %s (%s:%d)",
        function.tottime * 1e3,
        function.ncalls,
        name,
        function.file_name,
        function.line_number,
    )
