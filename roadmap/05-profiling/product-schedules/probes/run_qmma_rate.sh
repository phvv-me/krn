#!/bin/sh
cd $HOME/krn-nv-probe
PATH=$HOME/.mb-jobs/.mb/prefixes/krn/967c539c2300a053/.pixi/envs/krn/bin:$PATH timeout -k 10 300 env FORM=$FORM TYPES=$TYPES python qmma_rate.py "$@" 2>&1 | tail -3
