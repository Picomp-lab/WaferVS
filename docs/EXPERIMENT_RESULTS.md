# Experiment Results

This document organizes the experiment artifacts. It is an index and summary; raw logs, JSON, simulator output, and plots remain in their original directories so existing scripts and paths continue to work.

## Result Locations

| Location | Contents | Notes |
| --- | --- | --- |
| `src/sim/retrieval/EXPERIMENT_RECORDS.md` | Chronological mainline IVF/PQ retrieval optimization log. | Best place to understand why the current pipeline evolved. |
| `src/sim/retrieval/PERFORMANCE_BREAKDOWN.md` | Stage-level timing breakdown and plot references. | Use with `scripts/plot_retrieval_performance.py`. |
| `logs/gist_runtime/` | 56 GIST runtime/debug logs from 2026-04-29 through 2026-05-01. | Includes compile-only, host-only stop/drive, multicast/fabric, LUT, and PQ debug runs. |
| `src/sim/microbench/` | Standalone microbenchmark code and recorded outputs. | JSON/log/artifact files are stored under each benchmark directory. |
| `src/sim/retrieval/figures/` | Generated figures for retrieval and adaptive SPR/LSH comparisons. | PNG and PDF versions are kept together. |
| `timeline*.csv`, `timeline*.png` | Root-level timeline exports for selected simulator runs. | Generated visualizations of stage timing. |
| `sim_stats.json`, `sim.log`, `out/out.json` | Latest root-level simulator/compiler output snapshot. | Generated artifacts; use as a recent run snapshot, not as source code. |

## Main IVF/PQ Retrieval Results


| Date | Experiment | Config | Result | Correctness signal |
| --- | --- | --- | ---: | --- |
| 2026-04-28 | `4tile_probe_sharded_8x22` baseline | earlier 8x22 layout | `565799 cycles ~= 0.666 ms` | baseline timing reference |
| 2026-04-28 | `4tile_8x19_retrieval1` | `config/config_runtime_8x19_retrieval1_nprobe4.json` | `245273 cycles ~= 0.289 ms` | top1 `id=7649`, `dist=55522.6` |
| 2026-04-28 | `4tile_4x27_retrieval1` | `config/config_runtime_4x27_retrieval1_nprobe4.json` + `config/faiss_config_capacity128.json` | `213925 cycles ~= 0.252 ms` | top1 `id=7649`, `dist=55522.6` |
| 2026-04-28 | `4tile_2x43_retrieval1` | `config/config_runtime_2x43_retrieval1_nprobe4.json` + `config/faiss_config_capacity256.json` | `245011 cycles ~= 0.288 ms` | correct but slower |
| 2026-04-28 | `4tile_4x23_lut4_retrieval1` | `config/config_runtime_4x23_lut4_retrieval1_nprobe4.json` + `config/faiss_config_capacity128.json` | `238994 cycles ~= 0.281 ms` | correct but slower |
| 2026-04-28 | Simple PQ row-ring LUT delivery | row-ring version of the 4x27 layout | `172617 cycles ~= 0.203 ms` | top1 `id=7649`, `dist=55522.6` |

Documented target: `0.155 ms/query` at CPU, equal to `131750 cycles`. The best recorded valid mainline run is `0.203 ms`, leaving about `40867 cycles` or `0.048 ms` to the target.

The table above is the older simulator-side IVF/PQ pipeline optimization path. A newer resident IVFPQ WSE-3 path has direct CPU FAISS/ADC comparisons and figures. Its source files are:

- raw sweep CSV: `src/sim/retrieval/resident_ivfpq_sift1m_multiquery_nprobe_sweep.csv`
- summary CSV: `src/sim/retrieval/resident_ivfpq_sift1m_sweep_summary.csv`
- implementation comparison CSV: `src/sim/retrieval/ai_memory_module_resident_ivfpq_wse3_comparison.csv`
- logs: `src/sim/retrieval/resident_ivfpq_sift1m_multiquery_logs/`

Resident IVFPQ SIFT1M nprobe sweep:

| nprobe | Queries | WSE device mean | WSE device max | CPU FAISS/ADC mean | WSE / CPU | Top-10 match vs CPU ADC |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | `0.043747 ms` | `0.043747 ms` | `0.055526 ms` | `1.27x` | `1.00` |
| 2 | 1 | `0.043748 ms` | `0.043748 ms` | `0.045218 ms` | `1.03x` | `1.00` |
| 4 | 4 | `0.054796 ms` | `0.087515 ms` | `0.057180 ms` | `1.04x` | `1.00` |
| 8 | 1 | `0.087326 ms` | `0.087326 ms` | `0.061576 ms` | `0.71x` | `1.00` |
| 16 | 1 | `0.087709 ms` | `0.087709 ms` | `0.079882 ms` | `0.91x` | `1.00` |

Resident IVFPQ implementation comparison:

| Variant | WSE measured | CPU FAISS/ADC | WSE / CPU | Top-10 match |
| --- | ---: | ---: | ---: | ---: |
| resident IVFPQ chunked packed | `0.043951 ms` | `0.054740 ms` | `1.25x` | `1.00` |
| resident IVFPQ subspace DSD | `0.107734 ms` | `0.054740 ms` | `0.51x` | `1.00` |

Generated figures:

![Resident IVFPQ q0 nprobe sweep](../src/sim/retrieval/figures/resident_ivfpq_sift1m_q0_nprobe_sweep.png)

![Resident IVFPQ nprobe=4 multi-query latency](../src/sim/retrieval/figures/resident_ivfpq_sift1m_np4_multiquery_latency.png)

![Resident IVFPQ implementation comparison](../src/sim/retrieval/figures/ai_memory_module_resident_ivfpq_wse3_comparison.png)

Regeneration commands:

```bash
cd /home/caesar/workspace/MAESTRO-CS
python3 src/sim/retrieval/scripts/run_resident_ivfpq_sweep.py --reuse-logs --skip-missing-logs
python3 src/sim/retrieval/scripts/plot_resident_ivfpq_results.py
```

## Adaptive SPR/LSH vs Full Packed-u8 Scan Results

Structured WSE-3 outputs are stored in `src/sim/microbench/adaptive_spr_lsh_pipeline/`. The `*_full_q0.json` files are full-scan references for query 0:

| Dataset | File | Layout | Candidates | Runtime |
| --- | --- | --- | ---: | ---: |
| Deep10M 100k slice | `adaptive_spr_lsh_pipeline_real_wse3_deep10m100k_w2_h782_d48_v128_full_q0.json` | `w=2`, `h=782`, `chunk_dim=48`, `vecs_per_pe=128` | `100096` | `1964819 cycles`, `2.312 ms` |
| GIST 100k slice | `adaptive_spr_lsh_pipeline_real_wse3_gist100k_w8_h782_d120_v128_full_q0.json` | `w=8`, `h=782`, `chunk_dim=120`, `vecs_per_pe=128` | `100096` | `2451684 cycles`, `2.884 ms` |
| SIFT 100k slice | `adaptive_spr_lsh_pipeline_real_wse3_sift100k_w2_h782_d64_v128_full_q0.json` | `w=2`, `h=782`, `chunk_dim=64`, `vecs_per_pe=128` | `100096` | `2060550 cycles`, `2.424 ms` |

The corresponding CPU comparison data is stored in `src/sim/retrieval/adaptive_spr_lsh_sweep_all_q20_mv100k_venv.csv`. The summary used for plotting is regenerated as `src/sim/retrieval/adaptive_spr_lsh_plot_comparison_np16.csv`.

Algorithm terminology used in the tables and figures:

- `WSE-3 adaptive SPR/LSH`: the real WSE-3 adaptive SPR/LSH run. It first uses SPR buckets and LSH filtering to form an active candidate set, then performs the on-device packed-uint8 L2 rerank on that active set. The `nprobe`-equivalent value is the number of SPR buckets used by this candidate-selection stage.
- `WSE-3 full packed-u8 scan`: the real WSE-3 full-scan reference using the same packed-uint8 vector representation and device-side L2 rerank, but with no adaptive pruning; all `100096` vectors are active. This is a WSE device baseline, not a float32 exact CPU baseline.

The two algorithms differ in where they spend work. Adaptive SPR/LSH pays extra work to build an approximate active set, then reranks only that active set. Full packed-u8 scan skips candidate selection and streams through every vector with a simple packed-u8 distance kernel. In this current WSE-3 implementation, full packed-u8 scan can be slightly faster on DEEP10M100k and GIST100k because the linear-row kernel keeps most rows on the critical path even after pruning, while SPR/LSH adds filtering and candidate-management overhead. In other words, the current adaptive kernel improves candidate count but does not always convert that reduction into lower device latency.

Important comparison caveat: the WSE-3 rows are real single-query appliance measurements on query `0` and `100096` vectors. The CPU rows report mean per-query exact-rerank latency over `20` queries at the same 100k scale, selected at `nprobe`-equivalent `16`; they are not the total time for all `20` queries.

| Dataset | CPU exact | WSE adaptive SPR/LSH | WSE full packed-u8 scan | CPU / WSE adaptive | Device R@10 | Active-set f32 R@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SIFT100k | `21.599 ms` | `2.309 ms` | `2.424 ms` | `9.35x` | `0.70` | `1.00` |
| DEEP10M100k | `16.429 ms` | `2.332 ms` | `2.312 ms` | `7.05x` | `0.90` | `1.00` |
| GIST100k | `149.389 ms` | `2.910 ms` | `2.884 ms` | `51.33x` | `0.80` | `1.00` |

Best quality-preserving WSE variants versus the same CPU exact baseline:

| Dataset | CPU exact | WSE baseline | Best WSE variant | Best WSE | CPU / best WSE |
| --- | ---: | ---: | --- | ---: | ---: |
| SIFT100k | `21.599 ms` | `2.309 ms` | `spr_only`, `nprobe=128` | `1.889 ms` | `11.43x` |
| DEEP10M100k | `16.429 ms` | `2.332 ms` | `or_lsh_radius0`, `nprobe=4` | `2.206 ms` | `7.45x` |
| GIST100k | `149.389 ms` | `2.910 ms` | baseline OR r=1, `nprobe=4` | `2.910 ms` | `51.33x` |

Generated figures:

![Adaptive SPR/LSH latency comparison](../src/sim/retrieval/figures/adaptive_spr_lsh_latency_comparison_real_wse3.png)

![Adaptive SPR/LSH nprobe sweep](../src/sim/retrieval/figures/adaptive_spr_lsh_nprobe_sweep_real_wse3.png)

![Adaptive SPR/LSH recall comparison](../src/sim/retrieval/figures/adaptive_spr_lsh_recall_comparison_real_wse3.png)

![Adaptive SPR/LSH best WSE vs CPU](../src/sim/retrieval/figures/adaptive_spr_lsh_best_wse_vs_cpu_real_wse3.png)

![Adaptive SPR/LSH variant improvements](../src/sim/retrieval/figures/adaptive_spr_lsh_variant_improvements_real_wse3.png)

Regeneration commands:

```bash
cd /home/caesar/workspace/MAESTRO-CS
python3 src/sim/retrieval/scripts/plot_adaptive_spr_lsh_wse_comparison.py
python3 src/sim/retrieval/scripts/summarize_adaptive_spr_lsh_improvements.py
```

Sweep-style files record several modes per JSON:

| Family | Example files | What it measures |
| --- | --- | --- |
| `*_np_sweep_q0.json` | SIFT/GIST/Deep variants | Non-prefilter or near-full candidate sweep behavior. |
| `*_spronly_sweep_q0.json` | SIFT/GIST/Deep variants | SPR-only candidate filtering behavior. First recorded modes use `512` active candidates. |
| `*_lshr0_sweep_q0.json` | SIFT/GIST/Deep variants | LSH radius-0 filtering behavior. First recorded modes show active candidates from roughly `9k` to `19k` depending on dataset. |
| `*_np16_q0.json` | SIFT/GIST/Deep variants | Fixed `np16` experiments. |

Representative first-mode sweep results:

| Dataset | Family | Candidates | Runtime |
| --- | --- | ---: | ---: |
| SIFT | `np_sweep` | `40234` | `1962607 cycles`, `2.309 ms` |
| SIFT | `spronly_sweep` | `512` | `1496562 cycles`, `1.761 ms` |
| SIFT | `lshr0_sweep` | `9079` | `1738093 cycles`, `2.045 ms` |
| GIST | `np_sweep` | `48659` | `2473918 cycles`, `2.910 ms` |
| GIST | `spronly_sweep` | `512` | `2252047 cycles`, `2.649 ms` |
| GIST | `lshr0_sweep` | `19136` | `2481691 cycles`, `2.920 ms` |
| Deep10M | `np_sweep` | `46309` | `1981955 cycles`, `2.332 ms` |
| Deep10M | `spronly_sweep` | `512` | `1784775 cycles`, `2.100 ms` |
| Deep10M | `lshr0_sweep` | `8518` | `1875463 cycles`, `2.206 ms` |

## Microbenchmark Inventory

| Benchmark directory | Main purpose |
| --- | --- |
| `adaptive_spr_lsh_pipeline/` | End-to-end adaptive SPR/LSH prefilter pipeline on WSE-3-scale layouts. |
| `coarse_select_device/` | Device-side coarse centroid selection. |
| `coarse_select_dim_split/` | Dimension-sharded coarse selection and grouped top-k variants. |
| `compute_task_parallel/` | Compute task parallelism smoke/throughput experiments. |
| `dsd_vs_loop_l2/` | DSD versus loop-based L2 distance implementation comparison. |
| `ivf_flat_*` | IVF-flat scan variants, including chunked 2D layouts, hierarchical layouts, and H2D scan. |
| `ivf_pq_resident_scan/` | Resident IVF/PQ scan implementation and WSE-3 compile/run path. |
| `lane_local_reduce/`, `tree_reduce_top1/` | Local and tree reduction strategies. |
| `lut_residual_bcast/` | LUT/residual broadcast path experiments. |
| `neighbor_fabric_p2p/` | Neighbor fabric point-to-point communication. |
| `overlap_fabric_compute/`, `overlap_fabric_send_compute/` | Fabric/compute overlap measurements. |
| `pq_lut_above_fabric_fanout/`, `pq_mp_ingress_fabric_fanout/`, `pq_rect_fabric_bcast/` | PQ LUT/fabric fanout and rectangle broadcast experiments. |
| `query_centroid_bcast/`, `selected_id_bcast/` | Broadcast of query/centroid or selected ID data. |
| `roofline_overlap_model/` | Analytical/CSL overlap model experiments. |
| `spr_lsh_prefilter/` | SPR/LSH prefilter kernels, including u8/u16 scan variants. |
| `streaming_memcpy_cycle/` | Streaming memcpy cycle measurements. |
| `sync_vs_async_compute/` | Synchronous versus asynchronous compute comparison. |

## How To Add New Results

When adding a new experiment, record:

- command and working directory;
- config file path and FAISS config path;
- dataset/query ID;
- PE layout and important derived parameters;
- cycle count and ms conversion;
- correctness signal, such as top-k IDs/distances, recall, or exact match;
- raw output file path.

For the main retrieval pipeline, append chronological notes to `src/sim/retrieval/EXPERIMENT_RECORDS.md`. For broad result indexing, update this file.
