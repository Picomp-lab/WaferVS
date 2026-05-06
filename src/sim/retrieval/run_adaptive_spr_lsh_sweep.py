#!/usr/bin/env python3
"""Run adaptive SPR+LSH sweeps and collect a flat CSV table."""

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import explore_wse_algorithms as explore


SCRIPT_DIR = Path(__file__).resolve().parent

REAL_WSE3_CALIBRATION = {
    "target": "wse3",
    "pipeline": "adaptive_spr_lsh_packed_u8_dim_sharded",
    "calib_dim": 960,
    "calib_scan_fraction": 0.125,
    "calib_adaptive_ms": 0.14254705882352942,
    "calib_full_ms": 0.5108858823529412,
}


def real_wse3_960d_equiv_ms(scan_fraction):
    frac0 = REAL_WSE3_CALIBRATION["calib_scan_fraction"]
    adaptive = REAL_WSE3_CALIBRATION["calib_adaptive_ms"]
    full = REAL_WSE3_CALIBRATION["calib_full_ms"]
    slope = (full - adaptive) / max(1.0e-9, 1.0 - frac0)
    intercept = adaptive - slope * frac0
    return max(0.0, intercept + slope * float(scan_fraction))


def dataset_available(dataset):
    cfg = explore.DATASETS[dataset]
    return bool(cfg.get("base")) and os.path.exists(cfg["base"]) and bool(cfg.get("queries")) and os.path.exists(cfg["queries"])


def run_one(args, dataset, nprobe, rerank):
    budget = min(int(args.max_vectors), int(nprobe) * int(args.bucket_size) * int(args.budget_multiplier))
    out_json = args.out_dir / (
        f"adaptive_{dataset}_mv{args.max_vectors}_q{args.queries}"
        f"_np{nprobe}_budget{budget}_{rerank}.json"
    )
    cmd = [
        sys.executable,
        str(SCRIPT_DIR / "explore_wse_algorithms.py"),
        "--mode",
        "adaptive-hybrid",
        "--dataset",
        dataset,
        "--max-vectors",
        str(args.max_vectors),
        "--queries",
        str(args.queries),
        "--query-start",
        str(args.query_start),
        "--topk",
        str(args.topk),
        "--bucket-size",
        str(args.bucket_size),
        "--spr-dims",
        str(args.spr_dims),
        "--morton-bits",
        str(args.morton_bits),
        "--spr-probe-buckets",
        str(nprobe),
        "--lsh-tables",
        str(args.lsh_tables),
        "--lsh-bits",
        str(args.lsh_bits),
        "--lsh-radius",
        str(args.lsh_radius),
        "--candidate-budget",
        str(budget),
        "--rerank",
        rerank,
        "--quant-bits",
        str(args.quant_bits),
        "--target-vectors",
        str(args.target_vectors),
        "--seed",
        str(args.seed),
        "--examples",
        "0",
        "--out",
        str(out_json),
    ]
    print("[sweep]", " ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=SCRIPT_DIR)
    with open(out_json, "r", encoding="utf-8") as f:
        result = json.load(f)
    return result, out_json


def flatten_result(result, json_path, nprobe_equiv, budget_multiplier):
    avg = result["averages"]
    wse = result.get("wse_estimate", {})
    scan_fraction = float(avg.get("scan_fraction", 0.0))
    return {
        "status": "ok",
        "dataset": result.get("dataset", ""),
        "mode": result.get("mode", ""),
        "rerank": result.get("rerank", ""),
        "quant_bits": result.get("quant_bits", ""),
        "max_vectors": result.get("max_vectors", ""),
        "target_vectors": result.get("target_vectors", ""),
        "queries": result.get("queries", ""),
        "topk": result.get("topk", ""),
        "nprobe_equiv_spr_probe_buckets": nprobe_equiv,
        "bucket_size": result.get("bucket_size", ""),
        "budget_multiplier": budget_multiplier,
        "candidate_budget": result.get("candidate_budget", ""),
        "spr_dims": result.get("spr_dims", ""),
        "lsh_tables": result.get("lsh_tables", ""),
        "lsh_bits": result.get("lsh_bits", ""),
        "lsh_radius": result.get("lsh_radius", ""),
        "recall_at_1": avg.get("recall_at_1", ""),
        "recall_at_10": avg.get("recall_at_10", ""),
        "selected_exact_recall_at_1": avg.get("selected_exact_recall_at_1", ""),
        "selected_exact_recall_at_10": avg.get("selected_exact_recall_at_10", ""),
        "scan_fraction": scan_fraction,
        "selected_candidates": avg.get("selected_candidates", ""),
        "spr_candidates": avg.get("spr_candidates", ""),
        "lsh_candidates": avg.get("lsh_candidates", ""),
        "union_candidates": avg.get("union_candidates", ""),
        "union_scan_fraction": avg.get("union_scan_fraction", ""),
        "wall_exact_ms": avg.get("wall_exact_ms", ""),
        "wall_hybrid_ms": avg.get("wall_hybrid_ms", ""),
        "cpu_exact_projected_target_ms": avg.get("cpu_exact_projected_target_ms", ""),
        "cpu_hybrid_projected_target_ms": avg.get("cpu_hybrid_projected_target_ms", ""),
        "wse_model_ms": wse.get("parallel_dim_split_ms", ""),
        "wse_model_name": wse.get("model", ""),
        "wse3_real_960d_equiv_ms": real_wse3_960d_equiv_ms(scan_fraction),
        "json_path": str(json_path),
        "note": "",
    }


def skipped_row(dataset, note):
    return {
        "status": "skipped",
        "dataset": dataset,
        "mode": "adaptive-hybrid",
        "rerank": "",
        "quant_bits": "",
        "max_vectors": "",
        "target_vectors": "",
        "queries": "",
        "topk": "",
        "nprobe_equiv_spr_probe_buckets": "",
        "bucket_size": "",
        "budget_multiplier": "",
        "candidate_budget": "",
        "spr_dims": "",
        "lsh_tables": "",
        "lsh_bits": "",
        "lsh_radius": "",
        "recall_at_1": "",
        "recall_at_10": "",
        "selected_exact_recall_at_1": "",
        "selected_exact_recall_at_10": "",
        "scan_fraction": "",
        "selected_candidates": "",
        "spr_candidates": "",
        "lsh_candidates": "",
        "union_candidates": "",
        "union_scan_fraction": "",
        "wall_exact_ms": "",
        "wall_hybrid_ms": "",
        "cpu_exact_projected_target_ms": "",
        "cpu_hybrid_projected_target_ms": "",
        "wse_model_ms": "",
        "wse_model_name": "",
        "wse3_real_960d_equiv_ms": "",
        "json_path": "",
        "note": note,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["sift", "gist", "deep10m", "deep1b"])
    parser.add_argument("--nprobe-values", type=int, nargs="+", default=[4, 8, 16, 24, 32])
    parser.add_argument("--reranks", nargs="+", choices=["exact", "quant"], default=["exact", "quant"])
    parser.add_argument("--max-vectors", type=int, default=100000)
    parser.add_argument("--target-vectors", type=int, default=1000000)
    parser.add_argument("--queries", type=int, default=20)
    parser.add_argument("--query-start", type=int, default=0)
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--bucket-size", type=int, default=256)
    parser.add_argument("--budget-multiplier", type=int, default=3)
    parser.add_argument("--spr-dims", type=int, default=4)
    parser.add_argument("--morton-bits", type=int, default=15)
    parser.add_argument("--lsh-tables", type=int, default=16)
    parser.add_argument("--lsh-bits", type=int, default=8)
    parser.add_argument("--lsh-radius", type=int, default=1)
    parser.add_argument("--quant-bits", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out-dir", type=Path, default=SCRIPT_DIR / "adaptive_spr_lsh_sweep")
    parser.add_argument("--out-csv", type=Path, default=SCRIPT_DIR / "adaptive_spr_lsh_sweep_results.csv")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for dataset in args.datasets:
        if dataset not in explore.DATASETS:
            rows.append(skipped_row(dataset, "dataset is not registered"))
            continue
        if not dataset_available(dataset):
            cfg = explore.DATASETS[dataset]
            rows.append(skipped_row(dataset, f"missing base or query file: base={cfg.get('base')} queries={cfg.get('queries')}"))
            continue
        for nprobe in args.nprobe_values:
            for rerank in args.reranks:
                result, json_path = run_one(args, dataset, nprobe, rerank)
                rows.append(flatten_result(result, json_path, nprobe, args.budget_multiplier))

    fieldnames = list(rows[0].keys()) if rows else list(skipped_row("", "").keys())
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[sweep] wrote {args.out_csv} rows={len(rows)}", flush=True)


if __name__ == "__main__":
    main()
