"""The instructions of one chosen path through a kept SASS listing, by role: the census's counts for a path whose
branches a uniform value decides, which a static listing cannot pick.

argv: the `.sass` file, then address ranges `first-last` (hex, both inclusive) that make up the path."""

import logging
import sys
from collections import Counter
from pathlib import Path

from sass_table import instructions
from sass_trip import ROLE_OF

logging.basicConfig(level=logging.INFO, format="%(message)s")
listing = instructions(Path(sys.argv[1]).read_text())
ranges = [tuple(int(end, 16) for end in each.split("-")) for each in sys.argv[2:]]
path = [each for each in listing if any(first <= each.address <= last for first, last in ranges)]
roles = Counter(ROLE_OF.get(each.kind, "control") for each in path)
moved = {kind: sum(each.width for each in path if each.kind == kind) for kind in ("global load", "global store")}
special = Counter(each.base for each in path if each.base in ("MUFU", "FCHK", "CALL"))
logging.info("%d instructions, %s, bytes %s, %s", len(path), dict(roles), moved, dict(special))
