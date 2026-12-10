import os
from pathlib import Path

# What outlives a session, the binaries and tuned choices a later one reads back: a PBS job's temporary directory goes
# with the job
CACHE = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "kbench"
