#!/bin/bash
# Build+run L0 sweep. N in {112,224,448}, MODE in {0,1,2}, plus REP check.
set -e
DIR=/home/caesar/.tmp/popcount_eval/l0
cd "$DIR"
export PATH=/home/caesar/workspace/cs_sdk:$PATH
for MODE in 0 1 2; do
  for N in 56 112 224 448; do
    OUT="out_N${N}_R1_M${MODE}"
    cslc --arch=wse3 ./src/layout.csl --fabric-dims=8,3 --fabric-offsets=4,1 \
        --params=N:"$N",REP:1,MODE:"$MODE" -o "$OUT" \
        --memcpy --channels=1 --width-west-buf=0 --width-east-buf=0 >/dev/null 2>&1
    cs_python harness.py --N "$N" --REP 1 --MODE "$MODE" --name "$OUT" 2>/dev/null | grep '^L0'
  done
done
