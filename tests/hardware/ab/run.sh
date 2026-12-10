# One device's A/B: both sides built, then the panel on each, a fresh process a round, the order alternating.
# A side: a line of stack.txt or `all`, then `+`-joined diffs (`all+graph-replay`).
set -eu
[ $# -eq 6 ] || { echo "usage, from krn/krn.py: sh tests/hardware/ab/run.sh <out> <device> <kind> <rounds> <a> <b>" >&2; exit 2; }
device=$2 kind=$3 rounds=$4
mkdir -p "$1"
out=$(cd "$1" && pwd)
work=${LOCALDIR:-${TMPDIR:-/tmp}}/krn-ab-$device
rm -f "$out/rows.jsonl" "$out/warm.jsonl" "$out/panel.log"
build() {
    through=${2%%+*}
    extra=$(printf '%s' "$2" | sed -n 's/^[^+]*+//p' | tr '+' ' ')
    sh tests/hardware/stack.sh "$work/$1" "$through" $extra > "$out/stack-$1.log" 2>&1
}
build a "$5"
build b "$6"
{ hostname; nvidia-smi -L 2>/dev/null || sysctl -n machdep.cpu.brand_string; nvpmodel -q 2>/dev/null;
    for f in /sys/class/devfreq/*; do echo "$f $(cat "$f"/governor "$f"/max_freq 2>/dev/null | tr '\n' ' ')"; done;
} > "$out/node.log" 2>&1 || true
# Round 0 goes unrecorded: the first process after a build compiles and runs the library's contests, whose winners
# the later processes read from disk (anatomy.md#anatomy-ab).
round=0
while [ "$round" -le "$rounds" ]; do
    order="a b"
    [ $((round % 2)) -eq 0 ] && order="b a"
    rows=$out/rows.jsonl
    [ "$round" -eq 0 ] && rows=$out/warm.jsonl
    for side in $order; do
        (cd "$work/$side" && PYTHONPATH=src:. timeout -k 10 1200 python tests/hardware/ab/panel.py \
            "$rows" "$device" "$side" "$round" "$kind") >> "$out/panel.log" 2>&1 \
            || echo "$device $side $round exit $?" >> "$out/panel.log"
    done
    round=$((round + 1))
done
rm -rf "$work"
