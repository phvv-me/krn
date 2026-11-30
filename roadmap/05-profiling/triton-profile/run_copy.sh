#!/bin/sh
cd $HOME/krn-nv-probe
PATH=$HOME/.mb-jobs/.mb/prefixes/krn/967c539c2300a053/.pixi/envs/krn/bin:$PATH KRN_HARDWARE=1 PYTHONPATH=$HOME/krn-nv/src:$HOME/krn-nv timeout -k 10 600 python copy_probe.py "$@" 2>&1 | grep -v "evicting\|Warning"
