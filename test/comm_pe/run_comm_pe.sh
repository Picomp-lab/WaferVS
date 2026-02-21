#!/usr/bin/env bash
set -euo pipefail

WIDTH=${WIDTH:-4}
HEIGHT=${HEIGHT:-1}
PAYLOAD_LEN=${PAYLOAD_LEN:-64}
ROUNDS=${ROUNDS:-3}

FABRIC_W=$((WIDTH + 7))
FABRIC_H=$((HEIGHT + 2))

OUT_DIR=${OUT_DIR:-out_comm_pe}

cslc --arch=wse3 ./test/comm_pe/layout.csl \
  --fabric-dims="${FABRIC_W},${FABRIC_H}" \
  --fabric-offsets=4,1 \
  --params="width:${WIDTH},height:${HEIGHT},payload_len:${PAYLOAD_LEN},rounds:${ROUNDS}" \
  -o ${OUT_DIR} --memcpy --channels 1 --max-inlined-iterations 256

cs_python ./test/comm_pe/run.py --name ${OUT_DIR}
