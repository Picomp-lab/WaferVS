#!/bin/bash
# Build + run the end-to-end multi-PE cascade eval on cer-usn-01.
# Usage: ./run.sh <P> <N> <M>
set -e
P=${1:-4}
N=${2:-256}
M=${3:-8}
DIR=/home/caesar/.tmp/e2e_cascade_eval
KDIR=$DIR/kernel
cd "$DIR"
source /home/caesar/workspace/venv/cerebras/bin/activate
export PATH=/home/caesar/workspace/cs_sdk:$PATH
bash "$DIR/build.sh" "$P" "$N" "$M" "$KDIR"
OUT="out_p${P}_N${N}_M${M}"
cs_python "$DIR/harness.py" --P "$P" --N "$N" --M "$M" --name "$KDIR/$OUT"
