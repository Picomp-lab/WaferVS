#!/bin/bash
# Usage: run_appliance.sh <sim|hw> [P] [N] [M] [qidx] [artifact_id]
set -e
MODE=${1:-sim}; P=${2:-4}; N=${3:-256}; M=${4:-8}; QIDX=${5:-0}; ARTIFACT=${6:-}
DIR=/home/caesar/.tmp/realhw_eval
REPO=/home/caesar/workspace/MAESTRO-CS/isoscan/kernels/realhw_port_sdk210
PY=/home/caesar/workspace/venv/cs_appliance_sdk_210/bin/python
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
RUN_DIR="$DIR/appliance_runs/${MODE}_p${P}_N${N}_M${M}_q${QIDX}_${STAMP}"
mkdir -p "$RUN_DIR"
if [ "$MODE" = "sim" ]; then
  SIMFLAG="--simulator"
else
  SIMFLAG=""
fi
if [ -n "$ARTIFACT" ]; then
  ARTIFACT_ARGS=(--name "$ARTIFACT")
else
  ARTIFACT_ARGS=(--compile --compile-out "$RUN_DIR/compile")
fi
"$PY" "$REPO/sift_appliance.py" --P "$P" --N "$N" --M "$M" --qidx "$QIDX" \
  "${ARTIFACT_ARGS[@]}" $SIMFLAG --out "$RUN_DIR/result.json" \
  2>&1 | tee "$RUN_DIR/run.log"
