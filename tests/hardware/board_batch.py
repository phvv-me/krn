"""Writes a Mainboard batch of one board's krn part on Miyabi to stdout.

Each job builds stack.txt's tree with stack.sh in the node's scratch and times its selection there in one resumable
session, bounded, into evidence/bench/<board>/<part>, so a job that runs out of time continues where it stopped when
it is submitted again. kbench ends a session at a cell stuck in native code (exit 75), after writing that cell's row;
the job starts the session again inside its bound, and the resume goes on past the row.

argv: the board name, the part (the folder the rows go to under the board's), the queue, the line of stack.txt the
board measures through (a resume after the stack grew builds the same tree, which the resume key pins), then the plan:
a file of one job a line, its label, its exports (`NAME=value` joined by spaces, or nothing) and its pytest selection,
separated by tabs, with `#` lines as comments. Then, for another pass over the parts that ran out of time: the pass's
name (`again`) and those parts' labels. Its jobs keep the plan's sessions, so they skip the cells already written."""

import logging
import sys
from pathlib import Path

logging.basicConfig(stream=sys.stdout, level=logging.INFO, format="%(message)s")
SECONDS = 1560
STUCK = 75
FLAGS = (
    "--bench-languages krn,krn_library --timeout 600 -q -W ignore --bench-resume --bench-compile-seconds 300 "
    "--bench-json $o/ --bench-session {board}:krn:1:{index}"
)

board, part, queue, through, plan, *again = sys.argv[1:]
suffix = f"-{again[0]}" if again else ""
lines = [f'name = "krn-{board}-{part}{suffix}"', "", "[defaults]", 'target = "miyabi-g"', f'queue = "{queue}"']
lines += ['walltime = "00:30:00"', "mem_gb = 100", ""]
out = f"krn/krn.py/evidence/bench/{board}/{part}"
jobs = [line.split("\t") for line in Path(plan).read_text().splitlines() if line and not line.startswith("#")]
for index, (label, exports, selection) in enumerate(jobs):
    if again and label not in again[1:]:
        continue
    run = (
        f"e=$(($(date +%s) + {SECONDS})) && c={STUCK} && while [ $c -eq {STUCK} ] && [ $(date +%s) -lt $e ]; do "
        f"HOME=$s/home PYTHONPATH=tests/bench/harness/src:src:. {exports} timeout -k 10 $((e - $(date +%s))) "
        f"python -m pytest --confcutdir=tests/bench -p no:cacheprovider --no-cov {selection} "
        f"{FLAGS.format(board=board, index=index)}; c=$?; done; exit $c"
    )
    command = (
        f"o=$PWD/{out} && mkdir -p $o/logs && s=${{LOCALDIR:-/tmp}}/krn-{board} && mkdir -p $s && export TMPDIR=$s && "
        f"cd krn/krn.py && sh tests/hardware/stack.sh $s/tree {through} > $o/logs/{label}.stack.log 2>&1 && "
        f"mkdir -p $s/home && cd $s/tree && {run}"
    )
    lines += ["[[jobs]]", f'name = "krn-{board}-{part}-{label}{suffix}"', 'env = "krn"', f'fetch = "{out}"']
    lines += [f"command = '''sh -c '{command}' '''", ""]
logging.info("\n".join(lines))
