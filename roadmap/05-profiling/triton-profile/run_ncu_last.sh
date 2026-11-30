#!/bin/sh
# run_ncu_last.sh <script> <args...>: the counters of the last launches of a program in the krn environment, from ~/krn-nv-probe with krn's source first
cd $HOME/krn-nv-probe
PATH=$HOME/.mb-jobs/.mb/prefixes/krn/967c539c2300a053/.pixi/envs/krn/bin:$PATH KRN_HARDWARE=1 PYTHONPATH=$HOME/krn-nv/src:$HOME/krn-nv timeout -k 10 900 python ncu_last.py python "$@"
echo "exit $?"
