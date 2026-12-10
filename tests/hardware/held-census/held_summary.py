"""The held census by kernel: each kernel's calls on each path (held, replayed, not held and why, cold) and its folders,
the kernels never held first; then the raise sites of the kernels that keep an error buffer, grouped by site; then the
tests that launched no krn kernel.

argv: held.jsonl."""

import json
import logging
import sys
from collections import Counter, defaultdict
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(message)s")
rows = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
paths: defaultdict[str, Counter[str]] = defaultdict(Counter)
folders: defaultdict[str, set[str]] = defaultdict(set)
sites: dict[str, list[str]] = {}
silent = sorted({row["test"] for row in rows if row["path"] == "no krn launch"})
for row in rows:
    if row["kernel"]:
        paths[row["kernel"]][row["path"]] += row["calls"]
        folders[row["kernel"]].add(row["test"].split("/")[0])
        sites[row["kernel"]] = row["sites"] or sites.get(row["kernel"], [])
never = {kernel for kernel, counts in paths.items() if not counts["held"]}
logging.info(
    "%d kernels, %d never held, %d tests, %d with no krn launch",
    len(paths),
    len(never),
    len({row["test"] for row in rows}),
    len(silent),
)
for kernel, counts in sorted(paths.items(), key=lambda item: (item[0] not in never, item[0])):
    share = counts["held"] / sum(counts.values())
    if share < 0.9:
        logging.info(
            "%-30s %4.0f%% held  %-60s %s", kernel, 100 * share, dict(counts), ",".join(sorted(folders[kernel]))[:70]
        )
logging.info("")
by_site: Counter[str] = Counter(site for kernel_sites in sites.values() for site in set(kernel_sites))
for site, count in by_site.most_common():
    logging.info("%3d kernels  %s", count, site)
logging.info("")
by_folder = Counter(test.split("/")[0] for test in silent)
logging.info("no krn launch: %s", dict(by_folder.most_common()))
