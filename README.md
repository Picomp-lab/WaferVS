# MAESTRO-CS

MAESTRO-CS is an experimental retrieval pipeline for Cerebras wafer-scale systems. The repository combines FAISS IVFPQ data preparation, CSL kernels, simulator launch scripts, WSE-3 launch scripts, and microbenchmarks used to study communication and compute bottlenecks in retrieval-augmented workloads.

The current mainline focuses on an IVF/PQ retrieval flow:

1. build or load FAISS IVF/PQ artifacts;
2. map embedding, IVF selection, LUT build, PQ scan, and top-k reduction onto PE row bands;
3. run the pipeline on the Cerebras simulator or WSE-3 runtime;
4. collect logs, timeline plots, cycle counts, and microbenchmark JSON outputs.

## Repository Layout

| Path | Purpose |
| --- | --- |
| `config/` | Runtime and FAISS configuration files. `config/config.json` is the default PE layout/runtime config; `config/faiss_config.json` describes the active IVFPQ dataset/index. |
| `scripts/` | Data preparation, layout planning, plotting, and environment helper scripts. |
| `data/` | Prepared SIFT/GIST/Deep artifacts, FAISS indexes, query arrays, centroids, and data benchmark scripts. Large binary artifacts live here. |
| `data_full/` | Full-text metadata shards and a FAISS index used by `src/sim/launch_sim.py` to map retrieved IDs back to text. |
| `src/sim/` | Main simulator implementation. `run_sim.sh` compiles/runs the CSL pipeline through `launch_sim.py`. |
| `src/sim/retrieval/` | Core retrieval CSL stages: `embedding_pe.csl`, `ivf_select.csl`, `lut_build.csl`, `pq_scan.csl`, `reduce.csl`, and `topk_merge.csl`. Design notes and experiment logs are also kept here. |
| `src/wse3/` | WSE-3 compile and launch path for the same high-level pipeline. |
| `src/sim/microbench/` | Standalone microbenchmarks for coarse selection, IVF/PQ scan variants, multicast/fanout, LSH/SPR filtering, reduction, and fabric overlap experiments. |
| `src/sim_*_debug/` | Focused CSL communication/debug experiments, such as ring routing and message-passing link checks. |
| `test/` | Small FAISS, LUT, retrieval, and environment checks. |
| `logs/` | Long-running experiment logs, mainly GIST runtime/debug sweeps. |
| `out*/`, `simfab_traces/`, `wio_flows_tmpdir.*` | Generated compiler/runtime/simulator outputs. These can be regenerated and are usually not edited manually. |
| `docs/EXPERIMENT_RESULTS.md` | Curated map of result files, key measured results, and how to interpret the experiment outputs. |

## Environment

Required system/runtime pieces:

- Cerebras SDK with `cs_python`, `SdkRuntime`, `SdkCompiler`, and CSL toolchain available.
- `jq` for shell scripts that read JSON configs.
- Python packages used by the host scripts: `numpy`, `faiss`, `torch`, `transformers`, `matplotlib`, `pandas`, `tqdm`, `huggingface_hub`, `pyarrow`, and `h5py` depending on the data path.

This repository currently does not include a pinned `requirements.txt`. On the local machine, scripts also assume a Cerebras virtualenv at `/home/caesar/workspace/venv/cerebras` in some entry points, so update those paths if running elsewhere.

## Data Preparation

Prepare SIFT1M:

```bash
cd /home/caesar/workspace/MAESTRO-CS
python3 scripts/prepare_sift1m.py --repo .
```

Prepare GIST1M:

```bash
cd /home/caesar/workspace/MAESTRO-CS
python3 scripts/prepare_gist1m.py --repo .
```

The preparation scripts write FAISS indexes, centroid arrays, query arrays, ground-truth arrays, and FAISS config files under `data/` and `config/`.

## Main Simulator Run

Default simulator-style run:

```bash
cd /home/caesar/workspace/MAESTRO-CS
bash src/sim/run_sim.sh config/config.json config/faiss_config.json
```

The first argument is the runtime layout/config. The second argument is optional and defaults to `config/faiss_config.json`.

Useful runtime config fields:

| Config field | Meaning |
| --- | --- |
| `hardware_layout.width`, `hardware_layout.height` | PE grid dimensions used by the layout. |
| `rows_embedding` | Row band for embedding/query processing. |
| `rows_selection` | Row band for IVF centroid selection. |
| `rows_lut` | Row band for PQ LUT construction. |
| `rows_retrieval` | Row band for PQ scan/top-k work. |
| `faiss_retrieval.nprobe` | Number of IVF lists probed. |
| `faiss_retrieval.topk` | Number of final results retained. |
| `selection_config.num_centroids` | IVF centroid count loaded by selector PEs. |
| `selection_config.column_reduce` | Selector reduction-column setting. |

The current default `config/config.json` uses an `8 x 88` PE layout with row bands `2 / 8 / 8 / 4` for embedding, selection, LUT, and retrieval. The default `config/faiss_config.json` describes SIFT1M with `nlist=4096`, `m=8`, `sub_dim=16`, and query `0`.

## WSE-3 Run

Compile and run the WSE-3 path:

```bash
cd /home/caesar/workspace/MAESTRO-CS
bash src/wse3/run_wse3.sh config/config.json false
```

Use `true` as the second argument to route through the simulator artifact path:

```bash
bash src/wse3/run_wse3.sh config/config.json true
```

## Microbenchmarks

Microbenchmarks live under `src/sim/microbench/<benchmark>/`. Most directories follow this structure:

- `run.py` or `run_wse3.py`: host-side compile/run script;
- `layout.csl`: PE layout;
- `pe.csl`: kernel under test;
- `*.json`, `*.log`, `compile_out*/`: recorded outputs and compiled artifacts.

Examples:

```bash
cd /home/caesar/workspace/MAESTRO-CS
cs_python src/sim/microbench/ivf_pq_resident_scan/run.py
cs_python src/sim/microbench/adaptive_spr_lsh_pipeline/run_wse3.py --help
```

See `docs/EXPERIMENT_RESULTS.md` for a result inventory, including CPU baselines and generated figures for the adaptive SPR/LSH experiments.

## Experiment Results

Important result locations:

- `src/sim/retrieval/EXPERIMENT_RECORDS.md`: chronological notes for the main IVF/PQ retrieval optimization path.
- `src/sim/retrieval/PERFORMANCE_BREAKDOWN.md`: stage-level timing tables and plot references.
- `logs/gist_runtime/`: GIST runtime/debug logs from April-May 2026.
- `src/sim/microbench/*/*.json`: structured microbenchmark outputs.
- Root `timeline*.csv` and `timeline*.png`: generated timeline views for selected simulator runs.
- Root `sim_stats.json`, `sim.log`, and `out/out.json`: latest generated simulator/compiler outputs in the repository root.

Key recorded mainline result from the retrieval notes:

| Experiment | Runtime |
| --- | ---: |
| `4tile_probe_sharded_8x22` baseline | `565799 cycles ~= 0.666 ms` |
| `4tile_4x27_retrieval1` reduced PQ fanout | `213925 cycles ~= 0.252 ms` |
| Simple PQ row-ring LUT delivery | `172617 cycles ~= 0.203 ms` |

The current documented target is `0.155 ms/query` at `850 MHz`, or `131750 cycles`.

## Cleanup

Generated simulator traces and job metadata can be removed with:

```bash
bash clean.sh
```

The cleanup script removes `simfab_traces`, `wio_flows_tmpdir.*`, `wsjob-*.json`, and `run_meta.json` from the current working directory.

## Development Notes

- Keep generated outputs in `out*/`, `simfab_traces/`, `wio_flows_tmpdir.*`, `logs/`, or the owning microbenchmark directory.
- Keep design decisions for the main retrieval kernels in `src/sim/retrieval/DESIGN.md`.
- Add new experiment entries to `src/sim/retrieval/EXPERIMENT_RECORDS.md` or `docs/EXPERIMENT_RESULTS.md` with the config path, command, measured cycles/ms, and correctness signal.
- Avoid high-frequency `simprint` inside CSL hot paths unless the experiment is explicitly about instrumentation; prior notes show that logging can perturb message-passing timing.
