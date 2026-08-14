#!/bin/bash
set -e
P=${1:-4}; N=${2:-256}; M=${3:-8}
KDIR=/home/caesar/.tmp/realhw_eval/kernel
cd "$KDIR"
export PATH=/software/cerebras/cs_sdk-2.10:$PATH
FABRIC_W=$((P + 7)); FABRIC_H=$((P + 2))
OUT="out_p${P}_N${N}_M${M}"
echo "=== 2.10 build P=$P N=$N M=$M ==="
cslc --arch=wse3 ./src/layout.csl \
    --fabric-dims="${FABRIC_W}","${FABRIC_H}" --fabric-offsets=4,1 \
    --params=P:"$P",N:"$N",M:"$M" \
    -o "$OUT" --memcpy --channels 1 --width-west-buf=0 --width-east-buf=0
echo "=== build done: $KDIR/$OUT ==="
