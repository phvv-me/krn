#!/bin/sh
# dump_sass.sh <out>: krn's kept PTX and SASS of the f16 product, and Triton's cubin disassembled, in <out>
out=$1; shift
mkdir -p $out
B=$(ls -dt $HOME/.mb-jobs/.mb/prefixes/bench/*/ | head -1)
K=$HOME/.mb-jobs/.mb/prefixes/krn/967c539c2300a053/.pixi/envs/krn
cd $HOME/krn-nv-probe
PATH=$K/bin:$PATH PYTHONPATH=$HOME/krn-nv/src:$HOME/krn-nv timeout -k 10 600 python krn_launch.py --dump-dir "$out" "$@" > $out/krn.log 2>&1
echo "krn exit $?"
