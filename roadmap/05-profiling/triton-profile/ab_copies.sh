#!/bin/sh
# ab_copies.sh "<copy> <copy> ..." <args of krn_time.py>: each copy timed in turn, twice over
copies=$1; shift
for round in 1 2; do
  for copy in $copies; do echo $copy; sh $HOME/krn-nv-probe/run_time_variant.sh $copy "$@"; done
done
