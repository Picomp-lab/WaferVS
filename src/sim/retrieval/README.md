# IVF-PQ WSE Retrieval Baseline

This directory contains the current PE-side IVF-PQ retrieval path used for the
group-wave baseline. It is the main Cerebras WSE implementation in this
repository.

RaBitQ experiments are not implemented in this directory. The CPU IVF-RaBitQ
baseline lives under `experiments/rabitq/`, and the precision-cascade algorithm
exploration lives under `experiments/precision_cascade/`.

Current baseline:

- `ivf_select.csl` computes the coarse top-nprobe list sequence on PE.
- `centroid_store.csl` owns selected centroid/residual state for PE-side
  residual generation.
- `sync_start.csl` receives the selected sequence, builds per-scan-group wave
  queues, and drives group-wave LUT production.
- `lut_build.csl` computes LUT chunks on LUT PEs.
- `lut_stage.csl` provides the staged LUT path used by the current static
  spatial layout.
- `pq_scan.csl` stores resident PQ codes, receives LUT chunks through static
  staging/fanout, scans local codes, and sends group topk.
- `pq_reduce.csl` merges group topk and sends reduce completion back to the
  scheduler.

The current complete correctness/performance baseline is burst group-wave with
an x0 staging FIFO:

```bash
source /home/caesar/workspace/venv/cerebras/bin/activate
cd /home/caesar/workspace/MAESTRO-CS-upstream

OUT_DIR=out_retrieval_groupwave_baseline \
SIM_LOG_SNAPSHOT=sim_retrieval_groupwave_baseline.log \
bash scripts/run_retrieval_groupwave_baseline.sh
```

For a compile-only check:

```bash
COMPILE_ONLY=1 OUT_DIR=out_retrieval_groupwave_baseline_compile \
bash scripts/run_retrieval_groupwave_baseline.sh
```

Useful knobs:

- `RETRIEVAL_GROUP_WAVE_FAKE_MAX_WAVES=0`: run full depth. Use `1` or `2` for
  shorter focused regressions.
- `DEVICE_RESIDUAL_SEQUENCE=1`: do not preload `residual_sequence`; let the
  centroid-store PEs generate selected residuals and send them to LUT PEs.
- `QUERY_LIST_ID=54`: query centroid used by the current SIFT/FAISS verifier.
- `CONFIG=config/config_nprobe16_w16.json`: nprobe16 16-wide layout.
- `PAYLOAD_NPZ=out/scan_group_shards_data_g4_w16_r4.npz`: resident PQ code
  payload and list-to-group mapping.

Latest verified full baseline:

- Experiment: E93 in `docs/retrieval_static_spatialization_plan.md`.
- Command: `scripts/run_retrieval_groupwave_baseline.sh` with full depth.
- Result: full coarse top16 retrieval completed on real FAISS/SIFT index data.
- Simulator: `cycles=9398186`, `SYNC_LUT_ROW_PENDING_DROP=0`,
  `REDUCE_SEQ_DONE_SEND=16`, `SUCCESS verify_ivf_select_coarse_sequence`.

Latest PE-side residual integration:

- Experiment: E97.
- Command shape: `DEVICE_RESIDUAL_SEQUENCE=1
  RETRIEVAL_GROUP_WAVE_FAKE_MAX_WAVES=0
  bash scripts/run_retrieval_groupwave_baseline.sh`.
- Result: full top16 completed selected residual generation, LUT, PQ scan, and
  reduce on PE.
- Simulator: `cycles=9369266`, residual slots `[0..15]`,
  `SYNC_LUT_ROW_PENDING_DROP=0`, `SUCCESS verify_ivf_select_coarse_sequence`.

WSE-3 appliance smoke/performance check:

- Script: `scripts/run_retrieval_groupwave_wse3.sh`.
- Path used: local full-fabric `cslc` compile, package as a local tarball, then
  run with `cerebras.sdk.client.SdkRuntime`.
- Server-side `SdkCompiler` was not used for this check because the current
  client/server SDK versions report an incompatible compiler error in SDK
  `comm_layout_subgrid.csl`.
- Wave0 (`RETRIEVAL_GROUP_WAVE_FAKE_MAX_WAVES=1`): WSE end-to-end host wall
  `101s`; device reduce polling after launch `0.254s`; simulator reference
  `1022.92s`.
- Full top16 (`RETRIEVAL_GROUP_WAVE_FAKE_MAX_WAVES=0`): WSE end-to-end host wall
  `91s`; device reduce polling after launch `0.254s`; simulator reference
  `3849.48s`.

Important caveat:

The strongest full-depth correctness baseline no longer preloads
`residual_sequence` when `DEVICE_RESIDUAL_SEQUENCE=1` is set. The verifier still
preloads FAISS codebook chunks, resident PQ code shards, and `list_to_group`
mapping.
