#!/bin/sh
# rate_pairs.sh: the raw rate of the block-scaled fp8 instruction (the fastest form) for every pairing of the narrow types
for a in e4m3 e5m2 e3m2 e2m3 e2m1; do
  line="$a:"
  for b in e4m3 e5m2 e3m2 e2m3 e2m1; do
    r=$(FORM=scaled TYPES=$a.$b sh $HOME/krn-nv-probe/run_qmma_rate.sh 3 128 16 | sed 's/.*ms *//; s/ TFLOPS.*//')
    line="$line $b=$r"
  done
  echo "$line"
done
