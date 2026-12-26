#!/bin/sh
# reach.sh <tree> <name> <jobs> <sizes>: the lines of krn that the leaderboard's folders and the contact programs run on this host
tree=$1; name=$2; jobs=$3; sizes=$4
case "$(hostname)" in odin*) CUDA_VISIBLE_DEVICES=${CARD:-GPU-7c7c0249-750e-3d31-9a3c-3d00c594f982}; export CUDA_VISIBLE_DEVICES;; esac
out=$tree/evidence/reach-1226/out/$name; mkdir -p "$out/board" "$out/contact" "$out/logs"
PYTHONPATH=$tree/tests/hardware/reach:$tree/src:$tree; export PYTHONPATH
export out sizes; cd "$tree" || exit 3
echo "start $(date +%H:%M)" > "$out/state"
KRN_REACHED=$out/board; export KRN_REACHED
for each in tests/bench/*/common.toml; do basename "$(dirname "$each")"; done | xargs -P "$jobs" -n 1 sh -c '
  python -m pytest -c tests/bench/pytest.ini "tests/bench/$0" --bench-languages=krn --bench-size="$sizes" --bench-disable --bench-no-lock --bench-compile-seconds=60 -p no:cacheprovider -W ignore -q -rfE --tb=line > "$out/logs/$0.log" 2>&1
  echo "$? $0 $(tail -1 "$out/logs/$0.log" | cut -c1-120)" >> "$out/parts"'
echo "board $(date +%H:%M) $(grep -c "^0 " "$out/parts") pass" >> "$out/state"
KRN_REACHED=$out/contact python -W ignore -m tests.contact.check --random 200 --seed 77 --jobs "$jobs" --results "$out/results" > "$out/logs/contact.txt" 2>&1
echo "contact $(date +%H:%M)" >> "$out/state"
cat "$out"/board/*.txt | sort -u > "$out/board.lines"; cat "$out"/contact/*.txt | sort -u > "$out/contact.lines"
echo "done $(date +%H:%M)" >> "$out/state"
