#!/bin/sh
# run_ncu_torch.sh <m>: the counters of torch's fp8 product, from ~/krn-nv-probe with krn's source first
B=$(ls -dt $HOME/.mb-jobs/.mb/prefixes/bench/*/ | head -1)
cd $HOME/krn-nv-probe
PATH=$HOME/.mb-jobs/.mb/prefixes/krn/967c539c2300a053/.pixi/envs/krn/bin:$PATH KRN_HARDWARE=1 PYTHONPATH=$HOME/krn-nv/src:$HOME/krn-nv timeout -k 10 900 python ncu_torch.py $B/.pixi/envs/bench/bin/python "$@"
echo "exit $?"
