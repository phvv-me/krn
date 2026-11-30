#!/bin/sh
cd $HOME/krn-nv-probe
PATH=$HOME/.mb-jobs/.mb/prefixes/krn/967c539c2300a053/.pixi/envs/krn/bin:$PATH KRN_HARDWARE=1 PYTHONPATH=$HOME/${COPY:-krn-nv}/src:$HOME/${COPY:-krn-nv} timeout -k 10 600 python scaled_ring_probe.py "$@" 2>&1 | grep -v "evicting\|Warning"
