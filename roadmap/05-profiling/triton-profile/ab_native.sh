#!/bin/sh
# ab_native.sh <types...>: for each type and each of two frozen copies (krn-nv-head: before today's work, krn-nv: now), the best time of five schedules at 4096 cubed
for type in "$@"; do
  for copy in krn-nv-head krn-nv; do
    best=$(sh $HOME/krn-nv-probe/run_time_variant.sh $copy $type 4096 128,128,32,2,128 128,64,32,2,128 128,128,64,2,128 128,64,64,2,128 128,128,32,3,128 2>&1 | grep " us" | sed 's/.*: *//; s/ us.*//' | sort -n | head -1)
    echo "$type $copy best $best us"
  done
done
