#!/usr/bin/env python3
"""Plot resident IVFPQ WSE-3 vs CPU comparison figures from recorded CSVs."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from plot_style import COLORS, EDGE, bar_edge_kwargs, setup_paper_style, style_axes


SCRIPT_DIR = Path(__file__).resolve().parent
RETRIEVAL_DIR = SCRIPT_DIR.parent
FIGURE_DIR = RETRIEVAL_DIR / "figures"
SWEEP_CSV = RETRIEVAL_DIR / "resident_ivfpq_sift1m_multiquery_nprobe_sweep.csv"
COMPARISON_CSV = RETRIEVAL_DIR / "ai_memory_module_resident_ivfpq_wse3_comparison.csv"


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        path = FIGURE_DIR / f"{name}.{ext}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(path)
    plt.close(fig)


def setup_style():
    setup_paper_style()


def plot_q0_nprobe_sweep(rows):
    q0 = sorted(
        [r for r in rows if int(float(r["query_index"])) == 0],
        key=lambda r: int(float(r["nprobe"])),
    )
    nprobe = np.array([int(float(r["nprobe"])) for r in q0])
    wse = np.array([float(r["wse_device_ms"]) for r in q0])
    cpu = np.array([float(r["cpu_faiss_ms"]) for r in q0])

    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.plot(
        nprobe,
        wse,
        marker="o",
        markersize=4.2,
        markerfacecolor="white",
        markeredgewidth=1.0,
        linewidth=1.7,
        color=COLORS["wse"],
        label="WSE-3 resident IVFPQ",
    )
    ax.plot(
        nprobe,
        cpu,
        marker="s",
        markersize=4.0,
        markerfacecolor="white",
        markeredgewidth=1.0,
        linewidth=1.7,
        color=COLORS["cpu"],
        label="CPU FAISS/ADC",
    )
    ax.set_xlabel("nprobe")
    ax.set_ylabel("Latency per query (ms)")
    ax.set_title("SIFT1M resident IVFPQ q0 nprobe sweep")
    ax.set_xticks(nprobe)
    style_axes(ax)
    ax.legend(frameon=False)
    save(fig, "resident_ivfpq_sift1m_q0_nprobe_sweep")


def plot_np4_multiquery(rows):
    subset = sorted(
        [r for r in rows if int(float(r["nprobe"])) == 4],
        key=lambda r: int(float(r["query_index"])),
    )
    labels = [f"q{int(float(r['query_index']))}" for r in subset]
    x = np.arange(len(labels), dtype=float)
    width = 0.34
    wse = np.array([float(r["wse_device_ms"]) for r in subset])
    cpu = np.array([float(r["cpu_faiss_ms"]) for r in subset])

    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.bar(x - width / 2, wse, width, label="WSE-3 resident IVFPQ", color=COLORS["wse"], **bar_edge_kwargs())
    ax.bar(x + width / 2, cpu, width, label="CPU FAISS/ADC", color=COLORS["cpu"], **bar_edge_kwargs())
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Latency per query (ms)")
    ax.set_title("SIFT1M resident IVFPQ nprobe=4 multi-query latency")
    style_axes(ax)
    ax.legend(frameon=False)
    ymax = max(wse.max(), cpu.max())
    for xpos, value in zip(x - width / 2, wse):
        ax.text(xpos, value + ymax * 0.035, f"{value:.3f}", ha="center", va="bottom", fontsize=7, color=EDGE)
    for xpos, value in zip(x + width / 2, cpu):
        ax.text(xpos, value + ymax * 0.035, f"{value:.3f}", ha="center", va="bottom", fontsize=7, color=EDGE)
    save(fig, "resident_ivfpq_sift1m_np4_multiquery_latency")


def plot_variant_comparison(rows):
    labels = [r["variant"].replace("resident_ivfpq_", "").replace("_", "\n") for r in rows]
    x = np.arange(len(labels), dtype=float)
    width = 0.28
    wse = np.array([float(r["wse_device_ms_real"]) for r in rows])
    cpu = np.array([float(r["cpu_faiss_ms_real"]) for r in rows])

    fig, ax = plt.subplots(figsize=(6.8, 3.3))
    ax.bar(x - width / 2, wse, width, label="WSE-3 measured", color=COLORS["wse"], **bar_edge_kwargs())
    ax.bar(x + width / 2, cpu, width, label="CPU FAISS/ADC", color=COLORS["cpu"], **bar_edge_kwargs())
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Latency per query (ms)")
    ax.set_title("SIFT1M resident IVFPQ implementation comparison")
    style_axes(ax)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    ymax = max(wse.max(), cpu.max())
    for series_x, values in ((x - width / 2, wse), (x + width / 2, cpu)):
        for xpos, value in zip(series_x, values):
            ax.text(xpos, value + ymax * 0.035, f"{value:.3f}", ha="center", va="bottom", fontsize=7, color=EDGE)
    save(fig, "ai_memory_module_resident_ivfpq_wse3_comparison")


def main():
    setup_style()
    sweep_rows = read_csv(SWEEP_CSV)
    comparison_rows = read_csv(COMPARISON_CSV)
    plot_q0_nprobe_sweep(sweep_rows)
    plot_np4_multiquery(sweep_rows)
    plot_variant_comparison(comparison_rows)


if __name__ == "__main__":
    main()
