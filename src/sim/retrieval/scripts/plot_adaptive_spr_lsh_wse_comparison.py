#!/usr/bin/env python3
"""Plot real WSE-3 and CPU exact comparisons.

The real WSE rows are single-query WSE-3 appliance measurements on 100096-vector
dataset slices. The CPU rows are the existing 20-query CPU exploration averages
at the same 100k scale.
"""

import csv
import os

import matplotlib.pyplot as plt
import numpy as np

from plot_style import COLORS, EDGE, bar_edge_kwargs, setup_paper_style, style_axes


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RETRIEVAL_DIR = os.path.dirname(SCRIPT_DIR)
FIGURE_DIR = os.path.join(RETRIEVAL_DIR, "figures")
REAL_WSE_CSV = os.path.join(RETRIEVAL_DIR, "adaptive_spr_lsh_real_wse3_dataset100k_nprobe_summary.csv")
CPU_SWEEP_CSV = os.path.join(RETRIEVAL_DIR, "adaptive_spr_lsh_sweep_all_q20_mv100k_venv.csv")

DATASETS = [
    ("sift", "SIFT100k"),
    ("deep10m", "DEEP10M100k"),
    ("gist", "GIST100k"),
]
NP_MAIN = 16

def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def f(row, key):
    return float(row[key])


def select_real(rows, dataset, mode, nprobe=None):
    out = [r for r in rows if r["dataset"] == dataset and int(r["mode"]) == mode]
    if nprobe is not None:
        out = [r for r in out if int(r["spr_probe_buckets"]) == nprobe]
    if len(out) != 1:
        raise RuntimeError(f"expected one real WSE row for {dataset=} {mode=} {nprobe=}, got {len(out)}")
    return out[0]


def select_cpu(rows, dataset, nprobe=NP_MAIN):
    out = [
        r
        for r in rows
        if r["status"] == "ok"
        and r["dataset"] == dataset
        and r["rerank"] == "exact"
        and int(r["nprobe_equiv_spr_probe_buckets"]) == nprobe
    ]
    if len(out) != 1:
        raise RuntimeError(f"expected one CPU row for {dataset=} {nprobe=}, got {len(out)}")
    return out[0]


def load_comparison():
    real_rows = read_csv(REAL_WSE_CSV)
    cpu_rows = read_csv(CPU_SWEEP_CSV)
    records = []
    for dataset, label in DATASETS:
        wse = select_real(real_rows, dataset, 3, NP_MAIN)
        full = select_real(real_rows, dataset, 0)
        cpu = select_cpu(cpu_rows, dataset, NP_MAIN)
        records.append(
            {
                "dataset": dataset,
                "label": label,
                "cpu_exact_ms": f(cpu, "wall_exact_ms"),
                "cpu_exact_target_ms": f(cpu, "cpu_exact_projected_target_ms"),
                "wse_adaptive_ms": f(wse, "ms_max"),
                "wse_full_ms": f(full, "ms_max"),
                "device_recall10": f(wse, "device_recall_at_10_vs_float_exact"),
                "active_recall10": f(wse, "active_float_recall_at_10_vs_float_exact"),
                "cpu_sweep_recall10": f(cpu, "recall_at_10"),
                "active_fraction": f(wse, "active_fraction"),
            }
        )
    return records, real_rows


def save_current(name):
    for ext in ("png", "pdf"):
        path = os.path.join(FIGURE_DIR, f"{name}.{ext}")
        plt.savefig(path, dpi=300, bbox_inches="tight")
        print(path)


def setup_style():
    setup_paper_style()


def plot_latency_comparison(records):
    labels = [r["label"] for r in records]
    x = np.arange(len(labels), dtype=float)
    width = 0.22
    series = [
        ("CPU exact", "cpu_exact_ms", COLORS["cpu"]),
        ("WSE-3 adaptive SPR/LSH", "wse_adaptive_ms", COLORS["wse"]),
        ("WSE-3 full packed-u8 scan", "wse_full_ms", COLORS["wse_full"]),
    ]

    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for i, (name, key, color) in enumerate(series):
        values = [r[key] for r in records]
        ax.bar(x + (i - 1) * width, values, width, label=name, color=color, **bar_edge_kwargs())

    ax.set_yscale("log")
    ax.set_ylabel("Latency per query (ms, log scale)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    style_axes(ax)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.24), frameon=False)
    ax.set_title(f"Adaptive SPR/LSH vs full packed-u8 scan on real WSE-3 (nprobe-equiv {NP_MAIN})")

    for i, r in enumerate(records):
        ax.text(x[i], r["wse_adaptive_ms"] * 1.12, f"R@10={r['device_recall10']:.2f}", ha="center", va="bottom", fontsize=7)

    fig.text(
        0.01,
        -0.08,
        "WSE-3 adaptive SPR/LSH: active-set selection + packed-u8 device rerank. "
        "WSE-3 full packed-u8 scan: no pruning, all vectors active. "
        "CPU: mean per-query exact CPU latency over 20 queries.",
        fontsize=7,
    )
    save_current("adaptive_spr_lsh_latency_comparison_real_wse3")
    plt.close(fig)


def plot_nprobe_sweep(real_rows, records):
    fig, axes = plt.subplots(1, 3, figsize=(8.2, 2.8), sharey=True)
    for ax, (dataset, label), rec in zip(axes, DATASETS, records):
        rows = sorted(
            [r for r in real_rows if r["dataset"] == dataset and int(r["mode"]) == 3],
            key=lambda r: int(r["spr_probe_buckets"]),
        )
        nprobe = np.array([int(r["spr_probe_buckets"]) for r in rows])
        wse_ms = np.array([f(r, "ms_max") for r in rows])

        ax.plot(
            nprobe,
            wse_ms,
            marker="o",
            markersize=4.2,
            markerfacecolor="white",
            markeredgewidth=1.0,
            linewidth=1.7,
            color=COLORS["wse"],
            label="WSE-3 adaptive SPR/LSH",
        )
        cpu_x = NP_MAIN
        ax.scatter(
            [cpu_x],
            [rec["cpu_exact_ms"]],
            marker="D",
            s=28,
            color=COLORS["cpu"],
            label="CPU exact",
            zorder=3,
        )
        ax.annotate(
            f"CPU exact, np={NP_MAIN}",
            xy=(cpu_x, rec["cpu_exact_ms"]),
            xytext=(4, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=7,
            color=COLORS["cpu"],
        )
        ax.set_yscale("log")
        ax.set_title(label)
        ax.set_xlabel("nprobe-equivalent SPR buckets")
        ax.set_xticks(nprobe)
        ax.set_xlim(nprobe[0] - 1.5, nprobe[-1] + 1.5)
        style_axes(ax)
    axes[0].set_ylabel("Latency per query (ms, log scale)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.12), frameon=False)
    fig.suptitle("Adaptive SPR/LSH nprobe sweep on real WSE-3 vs CPU exact", y=1.03, fontsize=10)
    save_current("adaptive_spr_lsh_nprobe_sweep_real_wse3")
    plt.close(fig)


def plot_recall(records):
    labels = [r["label"] for r in records]
    x = np.arange(len(labels), dtype=float)
    width = 0.22
    fig, ax = plt.subplots(figsize=(6.8, 2.8))
    ax.bar(x - width, [r["device_recall10"] for r in records], width, label="WSE packed-u8 output", color=COLORS["device"], **bar_edge_kwargs())
    ax.bar(x, [r["active_recall10"] for r in records], width, label="Adaptive active set, f32 rerank", color=COLORS["active"], **bar_edge_kwargs())
    ax.bar(x + width, [r["cpu_sweep_recall10"] for r in records], width, label="CPU exploration exact rerank", color=COLORS["cpu"], **bar_edge_kwargs())
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Recall@10 vs f32 exact")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    style_axes(ax)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.22), frameon=False)
    ax.set_title(f"Recall decomposition at nprobe-equivalent {NP_MAIN}")
    for i, r in enumerate(records):
        ax.text(x[i] - width, r["device_recall10"] + 0.025, f"{r['device_recall10']:.2f}", ha="center", fontsize=7, color=EDGE)
        ax.text(x[i], r["active_recall10"] + 0.025, f"{r['active_recall10']:.2f}", ha="center", fontsize=7, color=EDGE)
    save_current("adaptive_spr_lsh_recall_comparison_real_wse3")
    plt.close(fig)


def write_plot_table(records):
    path = os.path.join(RETRIEVAL_DIR, "adaptive_spr_lsh_plot_comparison_np16.csv")
    fields = [
        "dataset",
        "cpu_exact_ms",
        "wse_adaptive_ms",
        "wse_full_ms",
        "device_recall10",
        "active_recall10",
        "cpu_sweep_recall10",
        "active_fraction",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in records:
            w.writerow({k: r[k] for k in fields})
    print(path)


def main():
    os.makedirs(FIGURE_DIR, exist_ok=True)
    setup_style()
    records, real_rows = load_comparison()
    write_plot_table(records)
    plot_latency_comparison(records)
    plot_nprobe_sweep(real_rows, records)
    plot_recall(records)


if __name__ == "__main__":
    main()
