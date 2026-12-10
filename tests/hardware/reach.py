"""Writes a Mainboard batch that runs every bench folder's CPU cells on Grace under a listing plugin, to stdout.

argv: the plugin (`weighed` is tests/hardware/weighed.py, which reads the file named by `WEIGHED`), then the diffs
its tree takes after stack.txt's lines. Each of `JOBS` quarter-node jobs builds that tree and runs every `JOBS`th
bench folder on the CPU place under the plugin, a bounded session a folder that ends by an interrupt so the plugin
writes its list. The rows go to the node's scratch: the lists are what the job keeps, under
evidence/bench/checks-1208/<plugin>-reach-gh200-mig/<job>/. A folder cut short lists the cells it reached, so the
lists name folders, not every cell. tests/hardware/narrowed_reach.py is the same for `narrowed`, written first."""

import logging
import sys

logging.basicConfig(stream=sys.stdout, level=logging.INFO, format="%(message)s")
JOBS = 8
SECONDS = 150
PLUGIN, *DIFFS = sys.argv[1:]
NAME = f"krn-check-1208-{PLUGIN}-reach-gh200-mig"
FOLDER = f"krn/krn.py/evidence/bench/checks-1208/{PLUGIN}-reach-gh200-mig"
HEADER = f"""# What tests/hardware/{PLUGIN}.py lists across the leaderboard on Grace: every bench folder's CPU cells
# under it in the tree of stack.txt's lines{"".join(f" and {diff}.diff" for diff in DIFFS)}, {SECONDS} s a folder,
# on {JOBS} quarter GH200s (18 Grace cores). Written by tests/hardware/reach.py on December 8, 2026;
# roadmap/05-profiling/board-campaigns.md#board-19.
name = "{NAME}"

[defaults]
target = "miyabi-g"
queue = "debug-mig"
mem_gb = 25
walltime = "00:29:00"
"""
COMMAND = (
    "sh -c 'r=$PWD/krn/krn.py && o=$r/{folder}/j{job} && "
    "s=${{LOCALDIR:-/tmp}}/krn-{plugin}-reach-{job} && rm -rf $s && mkdir -p $o $s/home $s/rows && rm -rf $o/* && "
    "export TMPDIR=$s HOME=$s/home && cd $r && sh tests/hardware/stack.sh $s/tree all {diffs} > $o/stack.log 2>&1 && "
    'cd $s/tree && for folder in $(ls -d tests/bench/*/ | grep -v "/common/\\|/harness/\\|__pycache__" | '
    'awk "NR % {jobs} == {job}"); do n=$(basename $folder); {variable}=$o/{plugin}-$n.txt '
    "PYTHONPATH=tests/bench/harness/src:src:.:$r/tests/hardware timeout -s INT -k 30 {seconds} python -m pytest "
    "--confcutdir=tests/bench -p no:cacheprovider --no-cov -p {plugin} $folder --bench-places neon "
    "--bench-languages krn,krn_library --timeout 120 -q -W ignore --bench-compile-seconds 100 --bench-json $s/rows/ "
    "--bench-session reach:krn:1:{job} > $o/$n.log 2>&1; "
    'echo "$n exit $? lines $(cat $o/{plugin}-$n.txt 2>/dev/null | wc -l)"; done; '
    "cat $o/{plugin}-*.txt | cut -f2 | sort | uniq -c | sort -rn | head -40'"
)


def main() -> None:
    """Log the batch: its header, then one job a group of folders."""
    log = logging.getLogger("reach")
    log.info(HEADER)
    for job in range(JOBS):
        command = COMMAND.format(
            job=job,
            jobs=JOBS,
            seconds=SECONDS,
            plugin=PLUGIN,
            variable=PLUGIN.upper(),
            folder=FOLDER.removeprefix("krn/krn.py/"),
            diffs=" ".join(DIFFS),
        )
        log.info('[[jobs]]\nname = "%s-j%d"\nenv = "krn"\nfetch = "%s/j%d"', NAME, job, FOLDER, job)
        log.info("command = '''%s '''\n", command)


main()
