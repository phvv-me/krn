#!/bin/sh
# One anatomy session a folder on the GPU, at one size, in float32 and bfloat16, from krn/krn.py:
#   run.sh <out> <languages> <folder>=<axis>=<extent>,...[:<-k filter>] ...
# Each folder's rows land in <out>/rows/ and its kernels in <out>/<folder>/ (anatomy_plugin.py). EXTRA adds pytest
# options (krn's environment needs --no-cov), PER_FOLDER bounds each session in seconds, and CUOBJDUMP names the
# disassembler, Miyabi's CUDA 13.4 by default.
out=$1
languages=$2
shift 2
export PYTHONPATH=tests/bench/harness/src:src:.:roadmap/05-profiling/anatomy
export CUOBJDUMP=${CUOBJDUMP:-/work/opt/local/aarch64/cores/cuda/13.4/bin/cuobjdump}
mkdir -p "$out/rows"
for pair in "$@"; do
    case $pair in
        *:*) filter=${pair#*:}; pair=${pair%%:*} ;;
        *) filter= ;;
    esac
    folder=${pair%%=*}
    ANATOMY_DIR="$out/$folder" timeout -k 10 "${PER_FOLDER:-360}" python -m pytest --confcutdir=tests/bench \
        -p no:cacheprovider -p anatomy_plugin $EXTRA "tests/bench/$folder" ${filter:+-k} ${filter:+"$filter"} \
        --bench-languages "$languages" --bench-places sm_90a -m "float32 or bfloat16" --bench-set "${pair#*=}" \
        --bench-run-seconds 5 --bench-compile-seconds 300 --timeout 330 --bench-json "$out/rows/" -q -W ignore
    echo "$folder exit $?"
done
