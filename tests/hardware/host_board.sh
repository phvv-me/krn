# Run a board plan's parts one after another on a host without a queue (the Jetson Thor): each part is one resumable
# kbench session bounded like a Miyabi part, on stack.txt's tree through the named line. A second walk of the plan
# continues the parts that ran out of time (exit 124) in the same session, which skips the cells already written.
# The languages default to krn's two; any other list runs in the bench environment, which has no coverage plugin.
set -u
[ $# -eq 4 ] || [ $# -eq 5 ] || {
    echo "usage: sh host_board.sh <board> <rows folder> <line of stack.txt> <plan> [<languages>], paths absolute" >&2
    exit 2
}
board=$1
out=$2
through=$3
plan=$4
languages=${5:-krn,krn_library}
case $languages in krn*) kind=krn coverage=--no-cov ;; *) kind=bench coverage= ;; esac
here=$(cd "$(dirname "$0")" && pwd)
scratch=${TMPDIR:-/tmp}/krn-$board-$kind
mkdir -p "$out/logs" "$scratch/home"
export TMPDIR=$scratch
(cd "$here/../.." && sh tests/hardware/stack.sh "$scratch/tree" "$through") > "$out/logs/stack.log" 2>&1 || exit 1
cd "$scratch/tree" || exit 1
tab=$(printf '\t')
flags="--bench-languages $languages --timeout 600 -q -W ignore --bench-resume --bench-compile-seconds 300"
for pass in 1 2; do
    index=0
    grep -v '^#' "$plan" | sed "s/$tab/|/g" | while IFS='|' read -r label exports selection; do
        session=$board:$kind:1:$index
        index=$((index + 1))
        [ "$pass" = 1 ] || grep -q "^$label pass 1 exit 124$" "$out/logs/exits.txt" || continue
        run="python -m pytest --confcutdir=tests/bench -p no:cacheprovider $coverage $selection $flags"
        run="$run --bench-json $out/ --bench-session $session"
        HOME=$scratch/home PYTHONPATH=tests/bench/harness/src:src:. env $exports timeout -k 10 1560 sh -c "$run" \
            > "$out/logs/$label.$pass.log" 2>&1
        echo "$label pass $pass exit $?" >> "$out/logs/exits.txt"
    done
done
