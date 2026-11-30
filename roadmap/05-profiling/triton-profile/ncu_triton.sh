#!/bin/sh
# ncu_triton.sh <report> <triton args...>: the source counters of the Triton product, then the dynamic SASS as csv
report=$1; shift
NCU=$(ls -d /opt/nvidia/nsight-compute/*/ | sort | tail -1)ncu
B=$(ls -dt $HOME/.mb-jobs/.mb/prefixes/bench/*/ | head -1)
cd $HOME/krn-nv-probe
$NCU -f -o $report --kernel-name "regex:matmul_kernel" --launch-skip 2 --launch-count 1 --section SourceCounters --section InstructionStats --import-source yes $B/.pixi/envs/bench/bin/python triton_launch.py "$@" > $report.log 2>&1
echo "ncu exit $?"
$NCU -i $report.ncu-repz --page source --print-source sass --csv > $report.sass.csv 2> $report.err
wc -l $report.sass.csv
