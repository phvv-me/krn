"""Writes a Mainboard batch that lists the kernels `narrow-blocks` shortens across the leaderboard, to stdout.

Each of `JOBS` quarter-node jobs builds stack.txt's whole tree and runs every `JOBS`th bench folder on the CPU place
under `tests/hardware/narrowed.py`, a bounded session a folder that ends by an interrupt so the plugin writes its
list. The rows go to the node's scratch: the lists are what the job keeps, under
evidence/bench/checks-1208/narrowed-reach-gh200-mig/<job>/. A folder cut short lists the kernels of the cells it
reached, so the lists name folders, not every cell."""

import logging
import sys

logging.basicConfig(stream=sys.stdout, level=logging.INFO, format="%(message)s")
JOBS = 8
SECONDS = 150
NAME = "krn-check-1208-narrowed-reach-gh200-mig"
FOLDER = "krn/krn.py/evidence/bench/checks-1208/narrowed-reach-gh200-mig"
HEADER = f"""# Which kernels narrow-blocks.diff shortens across the leaderboard on Grace: every bench folder's CPU
# cells under tests/hardware/narrowed.py in the tree of stack.txt's lines, {SECONDS} s a folder, on {JOBS} quarter
# GH200s (18 Grace cores). Written by tests/hardware/narrowed_reach.py on December 8, 2026;
# roadmap/05-profiling/board-campaigns.md#board-19.
name = "{NAME}"

[defaults]
target = "miyabi-g"
queue = "debug-mig"
mem_gb = 25
walltime = "00:29:00"
"""
COMMAND = (
    "sh -c 'r=$PWD/krn/krn.py && o=$r/evidence/bench/checks-1208/narrowed-reach-gh200-mig/j{job} && "
    "s=${{LOCALDIR:-/tmp}}/krn-reach-{job} && rm -rf $s && mkdir -p $o $s/home $s/rows && rm -rf $o/* && "
    "export TMPDIR=$s HOME=$s/home && cd $r && sh tests/hardware/stack.sh $s/tree all > $o/stack.log 2>&1 && "
    'cd $s/tree && for folder in $(ls -d tests/bench/*/ | grep -v "/common/\\|/harness/\\|__pycache__" | '
    'awk "NR % {jobs} == {job}"); do n=$(basename $folder); NARROWED=$o/narrowed-$n.txt '
    "PYTHONPATH=tests/bench/harness/src:src:.:$r/tests/hardware timeout -s INT -k 30 {seconds} python -m pytest "
    "--confcutdir=tests/bench -p no:cacheprovider --no-cov -p narrowed $folder --bench-places neon "
    "--bench-languages krn,krn_library --timeout 120 -q -W ignore --bench-compile-seconds 100 --bench-json $s/rows/ "
    '--bench-session reach:krn:1:{job} > $o/$n.log 2>&1; echo "$n exit $? lines $(cat $o/narrowed-$n.txt 2>/dev/null '
    "| wc -l)\"; done; cat $o/narrowed-*.txt | cut -f1 | sort | uniq -c | sort -rn | head -40'"
)


def main() -> None:
    """Log the batch: its header, then one job a group of folders."""
    log = logging.getLogger("narrowed_reach")
    log.info(HEADER)
    for job in range(JOBS):
        command = COMMAND.format(job=job, jobs=JOBS, seconds=SECONDS)
        log.info('[[jobs]]\nname = "%s-j%d"\nenv = "krn"\nfetch = "%s/j%d"', NAME, job, FOLDER, job)
        log.info("command = '''%s '''\n", command)


main()
