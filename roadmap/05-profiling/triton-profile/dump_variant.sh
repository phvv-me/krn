#!/bin/sh
# dump_variant.sh <copy> <out> <krn_launch.py args>: the kept PTX and SASS of one product built by the frozen copy at ~/<copy>
copy=$1; out=$2; shift 2
rm -rf $out; mkdir -p $out
cd $HOME/krn-nv-probe
PATH=$HOME/.mb-jobs/.mb/prefixes/krn/967c539c2300a053/.pixi/envs/krn/bin:$PATH KRN_HARDWARE=1 PYTHONPATH=$HOME/$copy/src:$HOME/$copy KRN_DEBUG_KEEP=ptx,sass KRN_DEBUG_DUMP_DIR=$out timeout -k 10 600 python krn_launch.py "$@" > $out/krn.log 2>&1
echo "exit $?"
for f in $out/*.sass; do
  grep -c "MOV" $f | sed 's/^/MOV lines: /'; grep -c "QMMA\|HMMA" $f | sed 's/^/MMA lines: /'
done
