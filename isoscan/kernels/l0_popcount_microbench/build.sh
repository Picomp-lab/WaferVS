#!/bin/bash
# Build L0 bench. Usage: ./build.sh <N> <REP>
set -e
N=${1:-448}
REP=${2:-1}
MODE=${3:-0}
DIR=/home/caesar/.tmp/popcount_eval/l0
cd "$DIR"
export PATH=/home/caesar/workspace/cs_sdk:$PATH
OUT="out_N${N}_R${REP}_M${MODE}"
cslc --arch=wse3 ./src/layout.csl \
    --fabric-dims=8,3 --fabric-offsets=4,1 \
    --params=N:"$N",REP:"$REP",MODE:"$MODE" \
    -o "$OUT" --memcpy --channels=1 --width-west-buf=0 --width-east-buf=0
echo "BUILD_OK $OUT"
