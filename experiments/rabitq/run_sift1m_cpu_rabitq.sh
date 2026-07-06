#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

RABITQ_ROOT="${RABITQ_ROOT:-/home/caesar/workspace/MAESTRO-CS/external/RaBitQ-Library}"
INDEX="${INDEX:-/home/caesar/workspace/MAESTRO-CS/src/sim/retrieval/baselines/ivf_rabitq_cpu/sift1m/sift_ivf4096_rabitq_b8_l2.index}"
QUERY="${QUERY:-/home/caesar/workspace/MAESTRO-CS/data/sift1m/sift/sift_query.fvecs}"
GT="${GT:-/home/caesar/workspace/MAESTRO-CS/data/sift1m/sift/sift_groundtruth.ivecs}"

TOPK="${TOPK:-10}"
ROUNDS="${ROUNDS:-3}"
NPROBE="${NPROBE:-40,50,60,70,80,90,100,120,140,160}"
USE_HACC="${USE_HACC:-true}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/results/baselines/rabitq_cpu_sift1m}"

BIN="${RABITQ_ROOT}/bin/ivf_rabitq_querying_config"

for path in "$BIN" "$INDEX" "$QUERY" "$GT"; do
  if [[ ! -e "$path" ]]; then
    echo "Missing required path: $path" >&2
    exit 1
  fi
done

mkdir -p "$OUT_DIR"
timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
out_file="${OUT_DIR}/query_ivf4096_b8_l2_top${TOPK}_rounds${ROUNDS}_${timestamp}.tsv"

echo "RABITQ_ROOT=${RABITQ_ROOT}"
echo "INDEX=${INDEX}"
echo "QUERY=${QUERY}"
echo "GT=${GT}"
echo "TOPK=${TOPK}"
echo "ROUNDS=${ROUNDS}"
echo "NPROBE=${NPROBE}"
echo "USE_HACC=${USE_HACC}"
echo "OUT=${out_file}"

"$BIN" "$INDEX" "$QUERY" "$GT" "$TOPK" "$ROUNDS" "$NPROBE" "$USE_HACC" | tee "$out_file"
