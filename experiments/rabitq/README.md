# CPU RaBitQ Baseline

This directory contains the runnable CPU IVF-RaBitQ baseline used to compare
against the WSE retrieval designs.

## What This Is

RaBitQ is a compact-code ANN method. The current baseline uses the official
RaBitQ-Library IVF path:

1. IVF selects coarse lists.
2. RaBitQ compact codes estimate distances inside the selected lists.
3. The CPU runner reports QPS, latency per query, and Recall@10.

This is a CPU baseline. It is separate from the main WSE IVF-PQ implementation
under `src/sim/retrieval/`.

## Required Inputs

The runner expects:

- a built RaBitQ-Library tree with `bin/ivf_rabitq_querying_config`;
- SIFT query and ground-truth files in `.fvecs` / `.ivecs` format;
- a prebuilt IVF-RaBitQ index.

The current local machine has these at:

```text
/home/caesar/workspace/MAESTRO-CS/external/RaBitQ-Library
/home/caesar/workspace/MAESTRO-CS/data/sift1m/sift/sift_query.fvecs
/home/caesar/workspace/MAESTRO-CS/data/sift1m/sift/sift_groundtruth.ivecs
/home/caesar/workspace/MAESTRO-CS/src/sim/retrieval/baselines/ivf_rabitq_cpu/sift1m/sift_ivf4096_rabitq_b8_l2.index
```

The index and dataset are intentionally not committed to this repository.

## Run SIFT1M

```bash
cd /home/caesar/workspace/MAESTRO-CS-upstream
bash experiments/rabitq/run_sift1m_cpu_rabitq.sh
```

Optional overrides:

```bash
RABITQ_ROOT=/path/to/RaBitQ-Library \
INDEX=/path/to/sift_ivf4096_rabitq_b8_l2.index \
QUERY=/path/to/sift_query.fvecs \
GT=/path/to/sift_groundtruth.ivecs \
NPROBE=40,50,60,80,100 \
ROUNDS=3 \
bash experiments/rabitq/run_sift1m_cpu_rabitq.sh
```

Results are written under:

```text
results/baselines/rabitq_cpu_sift1m/
```

## Current Verified Local Result

The latest loaded-node run is:

```text
results/baselines/rabitq_cpu_sift1m/query_ivf4096_b8_l2_top10_rounds3_20260703T220436Z.tsv
```

Key point:

```text
nprobe=50, Recall@10=0.94901, latency=0.247 ms/query
```

An earlier lower-load run with the same index and recall measured about
`0.123 ms/query` at `nprobe=50`. Use a clean CPU node for publication-quality
latency.
