"""Writes a Mainboard batch of two-sided leaderboard checks on Miyabi to stdout: each job builds both sides with
stack.sh (stack.txt, then the stack given here, then the side's own diffs) and times its folders on each side in
turn, bounded, into evidence/bench/<evidence>/<job>/<side>.

argv: the batch name, the evidence folder under evidence/bench, the queue, the shared stack as diffs joined by
commas, then one job a word, `<job>/<place>/<a diffs>/<b diffs>/<folders>`, lists joined by commas and `-` for
none, folders under tests/bench."""

import logging
import sys

logging.basicConfig(stream=sys.stdout, level=logging.INFO, format="%(message)s")
SECONDS = 720
FLAGS = (
    '--leaderboard --bench-languages krn,krn_library --bench-places {place} -k "not mxfp4 and not mxfp6 and not nvfp4" '
    "--bench-run-seconds 20 --bench-compile-seconds 120 --bench-resume --bench-json $o/$side/ -q -W ignore "
    "-o log_cli=true --log-cli-level=INFO --timeout 300"
)


def _words(field: str) -> list[str]:
    return [] if field == "-" else field.split(",")


name, evidence, queue, stack, *jobs = sys.argv[1:]
lines = [f'name = "{name}"', "", "[defaults]", 'target = "miyabi-g"', f'queue = "{queue}"', 'walltime = "00:30:00"']
lines += ["mem_gb = 25", ""]
for job in jobs:
    label, place, side_a, side_b, folders = job.split("/")
    out = f"krn/krn.py/evidence/bench/{evidence}/{label}"
    builds = " && ".join(
        f"sh tests/hardware/stack.sh $s/{side} all {' '.join(_words(stack) + _words(diffs))} > $o/{side}/stack.log 2>&1"
        for side, diffs in (("a", side_a), ("b", side_b))
    )
    run = (
        f"cd $s/$side && mkdir -p home && HOME=$s/$side/home PYTHONPATH=tests/bench/harness/src:src:. timeout -k 10 "
        f"{SECONDS} sh tests/hardware/rerun.sh 4 --confcutdir=tests/bench -p no:cacheprovider --no-cov "
        f"{' '.join(f'tests/bench/{folder}' for folder in _words(folders))} {FLAGS.format(place=place)} "
        '> $o/$side/pytest.log 2>&1; echo "pytest_exit=$?" >> $o/$side/pytest.log'
    )
    command = (
        f"o=$PWD/{out} && rm -rf $o/* && mkdir -p $o/a $o/b && s=${{LOCALDIR:-/tmp}}/krn-{label} && mkdir -p $s && "
        f"export TMPDIR=$s && cd krn/krn.py && {builds} && for side in a b; do {run}; done"
    )
    lines += ["[[jobs]]", f'name = "krn-check-gh200-{label}"', 'env = "krn"', f'fetch = "{out}"']
    lines += [f"command = '''sh -c '{command}' '''", ""]
logging.info("\n".join(lines))
