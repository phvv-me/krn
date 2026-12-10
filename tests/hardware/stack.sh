# Copy krn's tree to an emptied <dest> with stack.txt's diffs applied through one of its lines, then the named diffs.
set -eu
[ $# -ge 2 ] || { echo "usage, from krn/krn.py: sh tests/hardware/stack.sh <dest> <line of stack.txt|all> [<diff>...]" >&2; exit 2; }
dest=$1
through=$2
shift 2
here=$(cd "$(dirname "$0")" && pwd)
names=$(sed -e 's/#.*//' -e '/^ *$/d' "$here/stack.txt")
if [ "$through" != all ]; then
    printf '%s\n' "$names" | grep -qx "$through" || { echo "stack.sh: $through is not a line of stack.txt" >&2; exit 2; }
    names=$(printf '%s\n' "$names" | sed "/^$through\$/q")
fi
rm -rf "$dest"
mkdir -p "$dest"
tar -C . --exclude=./evidence --exclude=./.git --exclude=./.mb --exclude=./.jj --exclude=.hypothesis \
    --exclude=.pytest_cache --exclude=.ruff_cache --exclude=__pycache__ --exclude=./.coverage -cf - . | tar -C "$dest" -xf -
for name in $names "$@"; do
    (cd "$dest" && patch -p1 -s < "$here/$name.diff") || { echo "stack.sh: $name does not apply" >&2; exit 1; }
done
fuzzed=$(cd "$dest" && find . -name '*.orig' | sed 's/\.orig$//' | sort | tr '\n' ' ')
(cd "$dest" && find . -name '*.orig' -exec rm {} +)
echo "stack.sh: $dest through $through $* ($(printf '%s\n' $names "$@" | wc -l | tr -d ' ') diffs; with fuzz: ${fuzzed:-none})"
