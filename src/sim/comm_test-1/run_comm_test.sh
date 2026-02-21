#!/usr/bin/env bash
set -euo pipefail

WIDTH=${WIDTH:-4}
HEIGHT=${HEIGHT:-1}
NUM_ELEMS=${NUM_ELEMS:-2}

FABRIC_W=$((WIDTH + 7))
FABRIC_H=$((HEIGHT + 2))

OUT_DIR=${OUT_DIR:-out_comm_test}

cslc --arch=wse3 ./src/sim/comm_test/layout.csl \
  --fabric-dims="${FABRIC_W},${FABRIC_H}" \
  --fabric-offsets=4,1 \
  --params="width:${WIDTH},num_elems:${NUM_ELEMS}" \
  -o ${OUT_DIR} --memcpy --channels 1 --max-inlined-iterations 256

cs_python ./src/sim/comm_test/run.py --name ${OUT_DIR}
