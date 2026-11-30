#!/bin/sh
# run_triton_time.sh <args of triton_time.py>: steady time of the Triton product in the bench environment
B=$(ls -dt $HOME/.mb-jobs/.mb/prefixes/bench/*/ | head -1)
cd $HOME/krn-nv-probe
timeout -k 10 900 $B/.pixi/envs/bench/bin/python triton_time.py "$@" 2>&1 | grep -v Warning
