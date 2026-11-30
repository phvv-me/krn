#!/bin/sh
# run_time_variant.sh <copy> <args of krn_time.py>: krn_time.py on the frozen copy at ~/<copy>
copy=$1; shift
cd $HOME/krn-nv-probe
PATH=$HOME/.mb-jobs/.mb/prefixes/krn/967c539c2300a053/.pixi/envs/krn/bin:$PATH KRN_HARDWARE=1 PYTHONPATH=$HOME/$copy/src:$HOME/$copy timeout -k 10 900 python krn_time.py "$@" 2>&1 | grep -v "evicting\|Warning\|acc +="
