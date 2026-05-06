#!/usr/bin/env python3
"""Summarize real WSE-3 adaptive SPR+LSH implementation variants."""

import csv
import json
import os

import matplotlib.pyplot as plt
import numpy as np

from plot_style import COLORS as PAPER_COLORS
from plot_style import EDGE, bar_edge_kwargs, setup_paper_style, style_axes


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RETRIEVAL_DIR = os.path.dirname(SCRIPT_DIR)
REPO_ROOT = os.path.abspath(os.path.join(RETRIEVAL_DIR, "../../.."))
MICRO_DIR = os.path.join(REPO_ROOT, "src/sim/microbench/adaptive_spr_lsh_pipeline")
FIGURE_DIR = os.path.join(RETRIEVAL_DIR, "figures")
OUT_CSV = os.path.join(RETRIEVAL_DIR, "adaptive_spr_lsh_real_wse3_improvement_summary.csv")
CPU_SWEEP_CSV = os.path.join(RETRIEVAL_DIR, "adaptive_spr_lsh_sweep_all_q20_mv100k_venv.csv")

SOURCES = [
    ("sift", "baseline_or_r1", "adaptive_spr_lsh_pipeline_real_wse3_sift100k_w2_h782_d64_v128_np_sweep_q0.json"),
    ("deep10m", "baseline_or_r1", "adaptive_spr_lsh_pipeline_real_wse3_deep10m100k_w2_h782_d48_v128_np_sweep_q0.json"),
    ("gist", "baseline_or_r1", "adaptive_spr_lsh_pipeline_real_wse3_gist100k_w8_h782_d120_v128_np_sweep_q0.json"),
    ("sift", "spr_only", "adaptive_spr_lsh_pipeline_real_wse3_sift100k_w2_h782_d64_v128_spronly_sweep_q0.json"),
    ("deep10m", "spr_only", "adaptive_spr_lsh_pipeline_real_wse3_deep10m100k_w2_h782_d48_v128_spronly_sweep_q0.json"),
    ("gist", "spr_only", "adaptive_spr_lsh_pipeline_real_wse3_gist100k_w8_h782_d120_v128_spronly_sweep_q0.json"),
    ("sift", "or_lsh_radius0", "adaptive_spr_lsh_pipeline_real_wse3_sift100k_w2_h782_d64_v128_lshr0_sweep_q0.json"),
    ("deep10m", "or_lsh_radius0", "adaptive_spr_lsh_pipeline_real_wse3_deep10m100k_w2_h782_d48_v128_lshr0_sweep_q0.json"),
    ("gist", "or_lsh_radius0", "adaptive_spr_lsh_pipeline_real_wse3_gist100k_w8_h782_d120_v128_lshr0_sweep_q0.json"),
    ("sift", "width1_or_r1", "adaptive_spr_lsh_pipeline_real_wse3_sift100k_w1_h782_d128_v128_np_sweep_q0.json"),
]

DATASET_LABELS = {
    "sift": "SIFT100k",
    "deep10m": "DEEP10M100k",
    "gist": "GIST100k",
}

VARIANT_LABELS = {
    "baseline_or_r1": "OR r=1 baseline",
    "spr_only": "SPR only",
    "or_lsh_radius0": "OR r=0",
    "width1_or_r1": "width=1 OR r=1",
}

COLORS = {
    "baseline_or_r1": PAPER_COLORS["variant_baseline"],
    "spr_only": PAPER_COLORS["variant_spr"],
    "or_lsh_radius0": PAPER_COLORS["variant_lsh"],
    "width1_or_r1": PAPER_COLORS["variant_width"],
}


def read_json(name):
    path = os.path.join(MICRO_DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        return path, json.load(f)


def collect_rows():
    rows = []
    for dataset, variant, name in SOURCES:
        path, payload = read_json(name)
        cfg = payload["config"]
        for result in payload["results"]:
            rows.append(
                {
                    "dataset": dataset,
                    "dataset_label": DATASET_LABELS[dataset],
                    "variant": variant,
                    "variant_label": VARIANT_LABELS[variant],
                    "mode": int(result["mode"]),
                    "spr_probe_buckets": int(result["spr_probe_buckets"]),
                    "active_candidates": int(result["active_candidates"]),
                    "active_fraction": float(result["active_fraction"]),
                    "cycles_max": int(result["cycles_max"]),
                    "ms_max": float(result["ms_max"]),
                    "device_recall_at_10_vs_float_exact": float(result.get("device_recall_at_10_vs_float_exact", 0.0)),
                    "active_float_recall_at_10_vs_float_exact": float(result.get("active_float_recall_at_10_vs_float_exact", 0.0)),
                    "width": int(cfg["width"]),
                    "height": int(cfg["height"]),
                    "chunk_dim": int(cfg["chunk_dim"]),
                    "vecs_per_pe": int(cfg["vecs_per_pe"]),
                    "lsh_radius": int(cfg["lsh_radius"]),
                    "json_path": os.path.relpath(path, REPO_ROOT),
                }
            )
    baseline = {}
    for row in rows:
        if row["variant"] == "baseline_or_r1" and row["spr_probe_buckets"] == 16:
            baseline[row["dataset"]] = row["ms_max"]
    for row in rows:
        row["baseline_or_r1_np16_ms"] = baseline.get(row["dataset"], "")
        row["speedup_vs_baseline_or_r1_np16"] = (
            baseline[row["dataset"]] / row["ms_max"] if row["dataset"] in baseline else ""
        )
    return rows


def write_csv(rows):
    fields = [
        "dataset",
        "variant",
        "mode",
        "spr_probe_buckets",
        "active_candidates",
        "active_fraction",
        "cycles_max",
        "ms_max",
        "baseline_or_r1_np16_ms",
        "speedup_vs_baseline_or_r1_np16",
        "device_recall_at_10_vs_float_exact",
        "active_float_recall_at_10_vs_float_exact",
        "width",
        "height",
        "chunk_dim",
        "vecs_per_pe",
        "lsh_radius",
        "json_path",
    ]
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row[field] for field in fields})
    print(OUT_CSV)


def read_cpu_exact_np16():
    out = {}
    with open(CPU_SWEEP_CSV, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if (
                row["status"] == "ok"
                and row["rerank"] == "exact"
                and int(row["nprobe_equiv_spr_probe_buckets"]) == 16
            ):
                out[row["dataset"]] = float(row["wall_exact_ms"])
    return out


def best_quality_rows(rows):
    out = {}
    for dataset in DATASET_LABELS:
        base = [
            row
            for row in rows
            if row["dataset"] == dataset and row["variant"] == "baseline_or_r1" and row["spr_probe_buckets"] == 16
        ][0]
        required_device = base["device_recall_at_10_vs_float_exact"]
        candidates = [
            row
            for row in rows
            if row["dataset"] == dataset
            and row["active_float_recall_at_10_vs_float_exact"] >= 1.0
            and row["device_recall_at_10_vs_float_exact"] >= required_device
        ]
        out[dataset] = min(candidates, key=lambda row: row["ms_max"])
    return out


def plot(rows):
    os.makedirs(FIGURE_DIR, exist_ok=True)
    setup_paper_style()
    best = best_quality_rows(rows)
    datasets = list(DATASET_LABELS)
    labels = [DATASET_LABELS[d] for d in datasets]
    x = np.arange(len(datasets), dtype=float)
    width = 0.18
    variants = ["baseline_or_r1", "spr_only", "or_lsh_radius0", "width1_or_r1"]

    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    for i, variant in enumerate(variants):
        values = []
        for dataset in datasets:
            candidates = [
                row
                for row in rows
                if row["dataset"] == dataset
                and row["variant"] == variant
                and row["active_float_recall_at_10_vs_float_exact"] >= 1.0
                and row["device_recall_at_10_vs_float_exact"]
                >= [b for b in rows if b["dataset"] == dataset and b["variant"] == "baseline_or_r1" and b["spr_probe_buckets"] == 16][0]["device_recall_at_10_vs_float_exact"]
            ]
            if candidates:
                selected = min(candidates, key=lambda row: row["ms_max"])
                values.append(selected["ms_max"])
            else:
                values.append(np.nan)
        ax.bar(
            x + (i - 1.5) * width,
            values,
            width,
            label=VARIANT_LABELS[variant],
            color=COLORS[variant],
            **bar_edge_kwargs(),
        )

    ax.set_ylabel("Real WSE-3 latency (ms)")
    ax.set_ylim(0.0, 3.25)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    style_axes(ax)
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.24), frameon=False)
    ax.set_title("Quality-preserving adaptive SPR+LSH implementation variants")
    for dataset_index, dataset in enumerate(datasets):
        row = best[dataset]
        ax.text(dataset_index, row["ms_max"] + 0.06, f"best: {VARIANT_LABELS[row['variant']]}", ha="center", fontsize=7, color=EDGE)
    for ext in ("png", "pdf"):
        path = os.path.join(FIGURE_DIR, f"adaptive_spr_lsh_variant_improvements_real_wse3.{ext}")
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(path)
    plt.close(fig)


def plot_best_vs_cpu(rows):
    cpu = read_cpu_exact_np16()
    best = best_quality_rows(rows)
    datasets = list(DATASET_LABELS)
    labels = [DATASET_LABELS[d] for d in datasets]
    x = np.arange(len(datasets), dtype=float)
    width = 0.22

    baseline = [
        [row for row in rows if row["dataset"] == dataset and row["variant"] == "baseline_or_r1" and row["spr_probe_buckets"] == 16][0]
        for dataset in datasets
    ]
    best_rows = [best[dataset] for dataset in datasets]

    palette = {
        "cpu": PAPER_COLORS["cpu"],
        "baseline": PAPER_COLORS["variant_baseline"],
        "best": PAPER_COLORS["variant_spr"],
    }

    fig, ax = plt.subplots(figsize=(7.2, 3.45))
    cpu_vals = [cpu[d] for d in datasets]
    baseline_vals = [row["ms_max"] for row in baseline]
    best_vals = [row["ms_max"] for row in best_rows]

    cpu_bars = ax.bar(
        x - width,
        cpu_vals,
        width,
        label="CPU exact",
        color=palette["cpu"],
        **bar_edge_kwargs(),
    )
    baseline_bars = ax.bar(
        x,
        baseline_vals,
        width,
        label="WSE baseline",
        color=palette["baseline"],
        **bar_edge_kwargs(),
    )
    best_bars = ax.bar(
        x + width,
        best_vals,
        width,
        label="WSE best variant",
        color=palette["best"],
        **bar_edge_kwargs(),
    )
    ax.set_yscale("log")
    ax.set_ylabel("Latency per query (ms, log scale)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(1.25, 260.0)
    style_axes(ax)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.20), frameon=False)
    ax.set_title("Best Real WSE-3 Variant vs CPU Exact", pad=14)

    def fmt_ms(value):
        return f"{value:.2f} ms" if value >= 10 else f"{value:.3f} ms"

    for bars, values in ((cpu_bars, cpu_vals), (baseline_bars, baseline_vals), (best_bars, best_vals)):
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                value * 1.09,
                fmt_ms(value),
                ha="center",
                va="bottom",
                fontsize=7,
                color=EDGE,
            )

    for i, row in enumerate(best_rows):
        speedup = cpu[row["dataset"]] / row["ms_max"]
        ax.text(
            x[i] + width,
            row["ms_max"] * 1.55,
            f"{speedup:.1f}x",
            ha="center",
            va="bottom",
            fontsize=7,
            fontweight="bold",
            color=palette["best"],
        )
    fig.text(
        0.01,
        -0.04,
        "CPU: 20-query exact CPU average at 100k scale. WSE: single-query WSE-3 appliance measurement on query 0 and 100096-vector slices.",
        fontsize=7,
    )
    for ext in ("png", "pdf"):
        path = os.path.join(FIGURE_DIR, f"adaptive_spr_lsh_best_wse_vs_cpu_real_wse3.{ext}")
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(path)
    plt.close(fig)


def main():
    rows = collect_rows()
    write_csv(rows)
    plot(rows)
    plot_best_vs_cpu(rows)


if __name__ == "__main__":
    main()
