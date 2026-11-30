#!/bin/sh
# ncu_source.sh <report> <kernel-regex> <command...>: one launch under Nsight Compute with its source counters kept, then the dynamic SASS listing as csv
report=$1; kernel=$2; shift 2
NCU=$(ls -d /opt/nvidia/nsight-compute/*/ | sort | tail -1)ncu
$NCU -f -o $report --kernel-name "regex:$kernel" --launch-skip 2 --launch-count 1 --section SourceCounters --section InstructionStats --import-source yes "$@" > $report.log 2>&1
echo "ncu exit $?"
$NCU -i $report.ncu-repz --page source --print-source sass --csv > $report.sass.csv 2> $report.err
echo "export exit $?"
wc -l $report.sass.csv
