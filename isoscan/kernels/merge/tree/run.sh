#!/bin/bash
# Build + run isolated TREE row merge. Usage: ./run.sh <P> <M>
set -e
P=${1:-4}; M=${2:-8}
DIR=/home/caesar/.tmp/merge_eval/tree
cd "$DIR"
source /home/caesar/workspace/venv/cerebras/bin/activate
export PATH=/home/caesar/workspace/cs_sdk:$PATH
# LOGP = ceil(log2(P)); non-power-of-two widths leave the final subtree partial.
LOGP=$(python3 -c "import math;print(int(math.ceil(math.log2($P))))")
FW=$((P + 7)); FH=$((1 + 8))
OUT="out_p${P}_M${M}"
cslc --arch=wse3 ./src/layout.csl --fabric-dims="${FW}","${FH}" --fabric-offsets=4,4 \
    --params=P:"$P",LOGP:"$LOGP",M:"$M" -o "$OUT" --memcpy --channels 1 --width-west-buf=0 --width-east-buf=0
cs_python "$DIR/harness.py" --P "$P" --M "$M" --name "$DIR/$OUT"
