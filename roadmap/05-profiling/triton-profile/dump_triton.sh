#!/bin/sh
# dump_triton.sh <out> <dtype m bm bn bk stages warps>: Triton's PTX and cubin of the product, the cubin listed as SASS
out=$1; shift
mkdir -p $out
B=$(ls -dt $HOME/.mb-jobs/.mb/prefixes/bench/*/ | head -1)
K=$HOME/.mb-jobs/.mb/prefixes/krn/967c539c2300a053/.pixi/envs/krn
cd $HOME/krn-nv-probe
TRITON_OUT=$out timeout -k 10 600 $B/.pixi/envs/bench/bin/python triton_launch.py "$@"
for f in $out/triton-*.cubin; do $K/lib/python3.14/site-packages/nvidia/cu13/bin/nvdisasm -c $f > ${f%.cubin}.sass; done
echo "triton exit $?"
