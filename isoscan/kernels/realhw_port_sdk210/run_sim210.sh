#!/bin/bash
set -e
P=${1:-4}; N=${2:-256}; M=${3:-8}; QIDX=${4:-0}
DIR=/home/caesar/.tmp/realhw_eval
KDIR=$DIR/kernel
export PATH=/software/cerebras/cs_sdk-2.10:$PATH
OUT="out_p${P}_N${N}_M${M}"
cd /home/caesar/.tmp   # so singularity bind covers kernel out + sift data
cs_python "$DIR/sift_harness.py" --P "$P" --N "$N" --M "$M" --qidx "$QIDX" --name "$KDIR/$OUT"
