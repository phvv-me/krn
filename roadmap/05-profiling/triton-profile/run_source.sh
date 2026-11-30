#!/bin/sh
# run_source.sh <tag> <type> <m> <tile_m> <tile_n> <step> <stages> <threads> <triton type> <bm> <bn> <bk> <triton stages> <triton warps>: source-page instruction mix of the krn and Triton products
tag=$1; shift
K=$HOME/.mb-jobs/.mb/prefixes/krn/967c539c2300a053/.pixi/envs/krn
cd $HOME/krn-nv-probe
mkdir -p $HOME/krn-nv-out/source
export PATH=$K/bin:$PATH KRN_HARDWARE=1 PYTHONPATH=$HOME/krn-nv/src:$HOME/krn-nv
kn=$1; km=$2; ktm=$3; ktn=$4; kst=$5; kstages=$6; kth=$7; shift 7
timeout -k 10 900 sh ncu_source.sh $HOME/krn-nv-out/source/krn-$tag "multiply" python krn_launch.py $kn $km $ktm $ktn $kst $kstages $kth
timeout -k 10 900 sh ncu_triton.sh $HOME/krn-nv-out/source/triton-$tag "$@"
for r in krn triton; do python dyn_mix.py $HOME/krn-nv-out/source/$r-$tag.sass.csv; done
echo "done"
