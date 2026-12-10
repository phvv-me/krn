"""Each item of a bench session beside the body its `General` chose, read from the session's INFO log.

argv: run folders, each holding a `pytest.log` written with `-o log_cli=true --log-cli-level=INFO` and the session's
bench JSON. A `General` logs "<name>: <target> takes <body> of {<body>: seconds}" when a problem is first called and
"<body> leaves the call: <reason>" for a body that refuses it; an item with neither ran a body chosen by an earlier
item of the same problem (shown `earlier`). An item named without a type is read as float32. One line an item:
place, example, size, type, status, largest ULP error, steady µs, the body and each measured body's ms, then the count
of each body by place and type."""

import ast
import json
import logging
import re
import sys
from collections import Counter
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(message)s")
HEADER = re.compile(r"^tests/bench/\S+::check\[(?P<id>[^\]]+)\]")
TAKES = re.compile(r": (?P<target>\S+) takes (?P<body>\S+) of (?P<seconds>\{.*\})")
LEAVES = re.compile(r": (?P<body>\S+) leaves the call: (?P<reason>.*)")
counts: Counter[tuple[str, str, str]] = Counter()
for folder in map(Path, sys.argv[1:]):
    rows = {}
    for path in folder.glob("*.json"):
        for row in json.loads(path.read_text()):
            if row.get("language", "").startswith("krn"):
                place = "cpu" if row.get("requested_kind") == "cpu" else "gpu"
                rows[row["example"], row["size_class"], row.get("dtype") or "base", place] = row
    item, chosen = None, {}
    lines = [*folder.joinpath("pytest.log").read_text().splitlines(), "tests/bench/end::check[end]"]
    for line in lines:
        if header := HEADER.match(line):
            if item is not None:
                example, size, *rest = item.split("-")
                *dtype, place = rest
                kind = "cpu" if place in {"neon", "x86_64", "avx2", "avx512"} else "gpu"
                row = rows.get((example, size, "-".join(dtype) or "float32", kind), {})
                body = chosen.get("body", "earlier" if row.get("status") not in {None, "unsupported"} else "")
                counts[place, "-".join(dtype) or "base", body] += 1
                us = row.get("steady_median_ns")
                logging.info(
                    "\t".join(
                        (
                            place,
                            example,
                            size,
                            "-".join(dtype) or "base",
                            str(row.get("status")),
                            f"{row['max_ulp']:.3g}" if row.get("max_ulp") is not None else "",
                            f"{us / 1e3:.1f}" if us else "",
                            body,
                            chosen.get("seconds", ""),
                            chosen.get("left", ""),
                        )
                    )
                )
            item, chosen = header["id"], {}
        elif takes := TAKES.search(line):
            measured = ast.literal_eval(takes["seconds"]).items()
            short = {name.rsplit(".", 1)[-1]: round(1e3 * value, 3) for name, value in measured}
            chosen.update(body=takes["body"].rsplit(".", 1)[-1], seconds=str(short))
        elif leaves := LEAVES.search(line):
            chosen["left"] = f"{chosen.get('left', '')}{leaves['body'].rsplit('.', 1)[-1]}: {leaves['reason'][:80]}; "
logging.info("place\ttype\tbody\titems")
for (place, dtype, body), count in sorted(counts.items()):
    logging.info("%s\t%s\t%s\t%d", place, dtype, body, count)
