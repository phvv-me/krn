#!/bin/sh
# run_source_krn.sh <tag> <krn_launch.py args>: the source-page instruction mix and stalls of one krn product, from ~/krn-nv-probe
tag=$1; shift
K=$HOME/.mb-jobs/.mb/prefixes/krn/967c539c2300a053/.pixi/envs/krn
cd $HOME/krn-nv-probe
mkdir -p $HOME/krn-nv-out/source
export PATH=$K/bin:$PATH KRN_HARDWARE=1 PYTHONPATH=$HOME/${COPY:-krn-nv}/src:$HOME/${COPY:-krn-nv}
timeout -k 10 900 sh ncu_source.sh $HOME/krn-nv-out/source/krn-$tag "multiply" python krn_launch.py "$@"
python dyn_mix.py $HOME/krn-nv-out/source/krn-$tag.sass.csv
python stall_lines.py $HOME/krn-nv-out/source/krn-$tag.sass.csv 24
