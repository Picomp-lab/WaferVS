#!/bin/bash
# Compile kernels A (full+core) and B, run each in its own process, print RESULT lines.
set -e
DIR=/home/caesar/.tmp/cascade_eval/cascade_magic3
cd "$DIR"
export PATH=/home/caesar/workspace/cs_sdk:$PATH
N=${N:-448}
F="--fabric-dims=8,3 --fabric-offsets=4,1 --memcpy --channels=1 --width-west-buf=0 --width-east-buf=0"

if [ "${SKIP_BUILD:-0}" != "1" ]; then
  echo "=== COMPILE ==="
  cslc --arch=wse3 ./src/layout.csl    $F --params=N:"$N",DO_REDUCE:1 -o outA_full >/dev/null 2>&1
  cslc --arch=wse3 ./src/layout.csl    $F --params=N:"$N",DO_REDUCE:0 -o outA_core >/dev/null 2>&1
  cslc --arch=wse3 ./src_l1/layout.csl $F --params=N:"$N"             -o outB      >/dev/null 2>&1
  echo "build ok"
fi
echo "=== RUN ==="
cs_python harness.py --N "$N" --stage Acore --name outA_core 2>/dev/null | grep '^RESULT'
cs_python harness.py --N "$N" --stage Afull --name outA_full 2>/dev/null | grep '^RESULT'
cs_python harness.py --N "$N" --stage B     --name outB      2>/dev/null | grep '^RESULT'
