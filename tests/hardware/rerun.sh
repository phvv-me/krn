# Run a bench session and run it again while it ends with status 75, a stuck phase or a cut call (cut-call.diff), at
# most <tries> times in all. Give it --bench-json and --bench-resume, so each rerun keeps the rows already written,
# runs the items not yet seen, and retries the cut one last.
set -u
[ $# -ge 2 ] || { echo "usage, from a krn tree: sh tests/hardware/rerun.sh <tries> <pytest argument>..." >&2; exit 2; }
tries=$1
shift
try=1
while :; do
    python -m pytest "$@"
    code=$?
    if [ "$code" -ne 75 ] || [ "$try" -ge "$tries" ]; then
        exit "$code"
    fi
    echo "rerun.sh: status 75 on try $try of $tries, resuming" >&2
    try=$((try + 1))
done
