#!/bin/bash
# Build + run isolated LINEAR merge. Usage: ./run.sh <P> <M>
set -e
P=${1:-4}; M=${2:-8}
DIR=/home/caesar/.tmp/merge_eval/linear
cd "$DIR"
source /home/caesar/workspace/venv/cerebras/bin/activate
export PATH=/home/caesar/workspace/cs_sdk:$PATH
FW=$((P + 7)); FH=$((P + 2))
OUT="out_p${P}_M${M}"
cslc --arch=wse3 ./src/layout.csl --fabric-dims="${FW}","${FH}" --fabric-offsets=4,1 \
    --params=P:"$P",M:"$M" -o "$OUT" --memcpy --channels 1 --width-west-buf=0 --width-east-buf=0
cs_python "$DIR/harness.py" --P "$P" --M "$M" --name "$DIR/$OUT"
