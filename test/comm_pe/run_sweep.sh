#!/usr/bin/env bash
set -euo pipefail

WIDTH=${WIDTH:-4}
HEIGHT=${HEIGHT:-1}
MAX_LEN=${MAX_LEN:-2048}
OUT_DIR=${OUT_DIR:-out_comm_pe}

# Exponential search to find an upper bound that fails
len=1
last_ok=0

while [ $len -le $MAX_LEN ]; do
  echo "== try payload_len=$len =="
  if PAYLOAD_LEN=$len WIDTH=$WIDTH HEIGHT=$HEIGHT OUT_DIR=$OUT_DIR ./test/comm_pe/run_comm_pe.sh; then
    last_ok=$len
    len=$((len * 2))
  else
    break
  fi
done

if [ $last_ok -eq 0 ]; then
  echo "No successful payload length found."
  exit 1
fi

# If we didn't fail yet, report last_ok
if [ $len -gt $MAX_LEN ]; then
  echo "Max tested payload_len (<=MAX_LEN) succeeded: $last_ok"
  exit 0
fi

# Binary search between last_ok and len-1
low=$last_ok
high=$((len - 1))

while [ $low -lt $high ]; do
  mid=$(((low + high + 1) / 2))
  echo "== try payload_len=$mid =="
  if PAYLOAD_LEN=$mid WIDTH=$WIDTH HEIGHT=$HEIGHT OUT_DIR=$OUT_DIR ./test/comm_pe/run_comm_pe.sh; then
    low=$mid
  else
    high=$((mid - 1))
  fi
done

echo "Max successful payload_len: $low"
