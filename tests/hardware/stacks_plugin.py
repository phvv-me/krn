"""A pytest plugin that samples every thread's stack through a kbench session, to read where a slow call waits.

cProfile cannot split a session's call (kbench's memory watch thread is charged to whatever frame it interrupts),
and `first_call_profile.py` makes the cell outside a session, where a call can cost less. `-p stacks_plugin` with
this folder on `PYTHONPATH` has `faulthandler` write the stacks to `STACKS` (a file) every `STACKS_EVERY` seconds (1
by default) from its own C thread, which holds no lock of the interpreter's; `stack_samples.py` counts the frames
afterwards. kbench loads no conftest, so the sampling starts as the plugin is imported."""

import faulthandler
import os

SAMPLES = os.open(os.environ["STACKS"], os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
faulthandler.dump_traceback_later(float(os.environ.get("STACKS_EVERY", "1")), repeat=True, file=SAMPLES)
