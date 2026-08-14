#!/bin/bash
set -e
DIR=/home/caesar/.tmp/cascade_eval/cascade_magic2
cd "$DIR"
export PATH=/home/caesar/workspace/cs_sdk:$PATH
N=448
F="--fabric-dims=8,3 --fabric-offsets=4,1 --memcpy --channels=1 --width-west-buf=0 --width-east-buf=0"
echo "=== COMPILE isolation ==="
cslc --arch=wse3 ./src_o1/layout.csl $F --params=N:$N,DO_REDUCE:1 -o out_o1 >/dev/null 2>&1
cslc --arch=wse3 ./src_o2/layout.csl $F --params=N:$N,DO_REDUCE:1 -o out_o2 >/dev/null 2>&1
echo "build ok"
echo "=== baseline (pristine cascade_magic) ==="
cd /home/caesar/.tmp/cascade_eval/cascade_magic
cslc --arch=wse3 ./src/layout.csl $F --params=N:$N,DO_REDUCE:1 -o outA_full >/dev/null 2>&1
cs_python harness.py --N $N --stage Afull --name outA_full 2>/dev/null | grep '^RESULT'
cd "$DIR"
echo "=== OPT1-only ==="
cs_python harness.py --N $N --stage Afull --name out_o1 2>/dev/null | grep '^RESULT'
echo "=== OPT2-only ==="
cs_python harness.py --N $N --stage Afull --name out_o2 2>/dev/null | grep '^RESULT'
echo "=== BOTH (cascade_magic2) ==="
cs_python harness.py --N $N --stage Afull --name outA_full 2>/dev/null | grep '^RESULT'
