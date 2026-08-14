# Replicated IsoScan kernel

This kernel places `RX * RY` independent `P * P` retrieval engines in one
device rectangle. Routes terminate at every submesh boundary. Each engine owns
one resident copy of the index, receives a distinct query, and produces its
top-`M` result at the engine-local southeast PE.

`replica_appliance.py` compiles and runs the layout. It verifies distinct
queries against the NumPy algorithm reference and reports the measured
makespan and aggregate throughput:

```bash
python replica_appliance.py \
  --dataset sift --P 63 --N 252 --M 100 --planes 3 \
  --RX 2 --RY 1 --verify-engines 2 \
  --compile --out result.json
```

The current replicated kernel uses the serial row/column top-`M` merge. Its
results validate spatial isolation and concurrent execution; they are not the
final radix-plus-streaming merge performance numbers.
