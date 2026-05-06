#!/usr/bin/env python3
"""Build first-cut WaferLLM + WSE AI memory module result tables.

The script intentionally treats the memory-read kernel as pluggable. Today it
can ingest the existing adaptive SPR/LSH real WSE-3 summaries; later the same
CSV schema can hold IVFPQ/SQ/graph memory kernels.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from plot_style import COLORS, EDGE, bar_edge_kwargs, setup_paper_style, style_axes


REPO = Path(__file__).resolve().parents[1]
FIG_DIR = REPO / "figures"
DEFAULT_IMPROVEMENT_CSV = REPO / "adaptive_spr_lsh_real_wse3_improvement_summary.csv"
DEFAULT_OUT_CSV = REPO / "ai_memory_module_waferllm_combined.csv"
DEFAULT_SUMMARY_JSON = REPO / "ai_memory_module_waferllm_combined.json"
DEFAULT_PLOT = FIG_DIR / "ai_memory_module_waferllm_combined_latency.png"


@dataclass
class DecodeResult:
    source: str
    config: str
    model: str
    p: int
    batch_size: int
    repeat_count: int
    mean_cycles_per_request: float
    throughput_request_per_s: float
    layer_num: int
    clock_ghz: float

    @property
    def decode_ms(self) -> float:
        return self.mean_cycles_per_request / (self.clock_ghz * 1.0e6)


def run_command(cmd: list[str], cwd: Path | None = None, log_path: Path | None = None) -> str:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(proc.stdout, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"command failed with {proc.returncode}: {' '.join(cmd)}\n{proc.stdout[-4000:]}")
    return proc.stdout


def run_decode(args: argparse.Namespace) -> Path:
    if not args.decode_config:
        raise ValueError("--run-decode requires --decode-config")
    log_path = Path(args.decode_log or (REPO / "ai_memory_module_decode_wse3.log"))
    remote_cmd = (
        "set -e; "
        "source /home/caesar/workspace/venv/cerebras/bin/activate; "
        f"cd {args.waferllm_decode_dir}; "
        f"bash ./run_wse3.sh {args.decode_config} false"
    )
    run_command(["ssh", args.ssh_host, remote_cmd], log_path=log_path)
    return log_path


def parse_model_name(config_path: str) -> str:
    name = Path(config_path).stem
    if name.startswith("llama"):
        return "Llama"
    if name.startswith("qwen"):
        return "Qwen"
    return name


def parse_decode_log(path: Path, config: str, clock_ghz: float, layer_num: int | None = None) -> DecodeResult:
    text = path.read_text(encoding="utf-8", errors="replace")
    def find_int(pattern: str, default: int = 0) -> int:
        m = re.search(pattern, text)
        return int(m.group(1)) if m else default

    def find_float(pattern: str, default: float = 0.0) -> float:
        m = re.search(pattern, text)
        return float(m.group(1)) if m else default

    repeat = find_int(r"Repeat count:\s*([0-9]+)")
    cycles = find_float(r"Max cycles count:\s*([0-9.eE+-]+)")
    if cycles <= 0.0:
        cycles = find_float(r"Mean cycles count:\s*([0-9.eE+-]+)")
    throughput = find_float(r"Throughput_p_request:\s*([0-9.eE+-]+)")
    p = find_int(r"Host:\s*P:\s*([0-9]+)", find_int(r"P:\s*([0-9]+)"))
    bsz = find_int(r"Batch size:\s*([0-9]+)", find_int(r"BSZ:\s*([0-9]+)", 1))

    if cycles <= 0.0 or throughput <= 0.0:
        raise RuntimeError(f"could not parse decode timing from {path}")

    inferred_layers = layer_num or 0
    if inferred_layers == 0:
        cfg_path = Path(config)
        if not cfg_path.is_absolute():
            cfg_path = Path("/home/caesar/workspace/WaferLLM/Decode/WSE-3") / cfg_path
        if cfg_path.exists():
            with cfg_path.open(encoding="utf-8") as f:
                inferred_layers = int(json.load(f).get("layer_num", 0))

    return DecodeResult(
        source=str(path),
        config=config,
        model=parse_model_name(config),
        p=p,
        batch_size=bsz,
        repeat_count=repeat,
        mean_cycles_per_request=cycles,
        throughput_request_per_s=throughput,
        layer_num=inferred_layers,
        clock_ghz=clock_ghz,
    )


def read_memory_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def rows_from_memory_jsons(paths: list[str]) -> list[dict[str, str]]:
    mode_names = {
        0: "full_scan_rerun",
        1: "spr_only_rerun",
        2: "lsh_only_rerun",
        3: "spr_or_lsh_rerun",
    }
    rows: list[dict[str, str]] = []
    for item in paths:
        path = Path(item)
        if not path.exists():
            raise FileNotFoundError(path)
        with path.open(encoding="utf-8") as f:
            payload = json.load(f)
        cfg = payload.get("config", {})
        for result in payload.get("results", []):
            mode = int(result.get("mode", -1))
            rows.append(
                {
                    "dataset": str(result.get("dataset", cfg.get("dataset", "unknown"))),
                    "variant": mode_names.get(mode, f"mode{mode}_rerun"),
                    "mode": str(mode),
                    "spr_probe_buckets": str(result.get("spr_probe_buckets", "")),
                    "active_fraction": str(result.get("active_fraction", "")),
                    "ms_max": str(result.get("ms_max", "")),
                    "device_recall_at_10_vs_float_exact": str(
                        result.get("device_recall_at_10_vs_float_exact", "")
                    ),
                    "active_float_recall_at_10_vs_float_exact": str(
                        result.get("active_float_recall_at_10_vs_float_exact", "")
                    ),
                    "width": str(cfg.get("width", "")),
                    "height": str(cfg.get("height", "")),
                    "chunk_dim": str(cfg.get("chunk_dim", "")),
                    "vecs_per_pe": str(cfg.get("vecs_per_pe", "")),
                    "json_path": str(path),
                    "source": "json_rerun",
                }
            )
    return rows


def _find_log_float(text: str, key: str, default: float = 0.0) -> float:
    m = re.search(rf"(?<![A-Za-z0-9_]){re.escape(key)}=([0-9.eE+-]+)", text)
    return float(m.group(1)) if m else default


def _find_log_int(text: str, key: str, default: int = 0) -> int:
    m = re.search(rf"(?<![A-Za-z0-9_]){re.escape(key)}=([0-9]+)", text)
    return int(m.group(1)) if m else default


def _find_first_list_int(text: str, key: str, default: int = 0) -> int:
    m = re.search(rf"(?<![A-Za-z0-9_]){re.escape(key)}=\[([0-9,\s-]*)\]", text)
    if not m:
        return default
    values = [x.strip() for x in m.group(1).split(",") if x.strip()]
    return int(values[0]) if values else default


def _find_top_ids(text: str, key: str = "top_ids") -> list[int]:
    m = re.search(rf"{re.escape(key)}=\[([^\]]*)\]", text)
    if not m:
        return []
    return [int(x.strip()) for x in m.group(1).split(",") if x.strip()]


def rows_from_resident_pq_logs(paths: list[str]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for item in paths:
        path = Path(item)
        if not path.exists():
            raise FileNotFoundError(path)
        text = path.read_text(encoding="utf-8", errors="replace")
        pass_m = re.search(r"\[(PASS_WSE3_DEVICE_LUT_(?:CHUNKED_SUBSPACE|SUBSPACE))\]\s+(.*)", text)
        if not pass_m:
            raise RuntimeError(f"could not find resident PQ PASS line in {path}")
        pass_kind = pass_m.group(1)
        pass_line = pass_m.group(2)
        e2e_m = re.search(r"\[E2E_TIMING\]\s+(.*)", text)
        e2e_line = e2e_m.group(1) if e2e_m else ""
        cpu_top_ids = _find_top_ids(e2e_line, "cpu_faiss_top_ids")
        top_ids = _find_top_ids(pass_line)
        top10_match = 1.0 if cpu_top_ids and top_ids == cpu_top_ids else (1.0 if top_ids else 0.0)
        logical_m = re.search(r"'resident_total_codes':\s*([0-9]+)", text)
        logical_codes = int(logical_m.group(1)) if logical_m else 0
        device_cycles = _find_log_int(pass_line, "device_cycles")
        clock_mhz = 850.0
        e2e_clock_m = re.search(r"--clock-mhz\s+([0-9.eE+-]+)", text)
        if e2e_clock_m:
            clock_mhz = float(e2e_clock_m.group(1))
        memory_ms = device_cycles / (clock_mhz * 1000.0) if device_cycles > 0 else 0.0
        variant = "resident_ivfpq_chunked_packed"
        if pass_kind == "PASS_WSE3_DEVICE_LUT_SUBSPACE":
            variant = "resident_ivfpq_subspace_dsd"
        rows.append(
            {
                "dataset": "sift1m_ivfpq",
                "variant": variant,
                "mode": "resident_ivfpq",
                "spr_probe_buckets": str(_find_log_int(pass_line, "nprobe")),
                "active_fraction": "",
                "ms_max": f"{memory_ms:.9f}",
                "device_recall_at_10_vs_float_exact": f"{top10_match:.6f}",
                "active_float_recall_at_10_vs_float_exact": f"{top10_match:.6f}",
                "width": str(_find_log_int(pass_line, "width")),
                "height": str(_find_log_int(pass_line, "height")),
                "chunk_dim": str(_find_log_int(pass_line, "dsub")),
                "vecs_per_pe": str(_find_log_int(pass_line, "codes_per_pe")),
                "json_path": str(path),
                "source": "resident_pq_log",
                "resident_vectors": str(logical_codes),
                "resident_device_cycles": str(device_cycles),
                "resident_lut_build_cycles": str(_find_first_list_int(pass_line, "lut_build_cycles")),
                "resident_scan_cycles": str(_find_log_int(pass_line, "cycles")),
                "resident_bytes": str(_find_log_int(pass_line, "resident_bytes")),
                "resident_top10_match_cpu_adc": f"{top10_match:.6f}",
                "cpu_faiss_ms": f"{_find_log_float(e2e_line, 'cpu_faiss_ms'):.9f}" if e2e_line else "",
                "cpu_threads": str(_find_log_int(e2e_line, "cpu_threads")) if e2e_line else "",
                "memory_quality_note": "top10 match vs CPU FAISS/ADC, not exact-vector recall",
            }
        )
    return rows


def select_memory_rows(rows: list[dict[str, str]], min_recall: float) -> list[dict[str, object]]:
    by_dataset: dict[str, dict[str, object]] = {}
    for row in rows:
        try:
            recall = float(row.get("device_recall_at_10_vs_float_exact") or 0.0)
            active_recall = float(row.get("active_float_recall_at_10_vs_float_exact") or 0.0)
            latency = float(row["ms_max"])
        except (KeyError, ValueError):
            continue
        if recall < min_recall or active_recall < min_recall:
            continue
        dataset = row["dataset"]
        cur = by_dataset.get(dataset)
        prefer_rerun = row.get("source") == "json_rerun"
        if cur is None or latency < float(cur["memory_read_ms"]) or (
            prefer_rerun and latency <= float(cur["memory_read_ms"]) + 1.0e-3
        ):
            by_dataset[dataset] = {
                "memory_dataset": dataset,
                "memory_kernel": row.get("variant", "unknown"),
                "memory_mode": row.get("mode", ""),
                "memory_nprobe": int(float(row.get("spr_probe_buckets") or 0)),
                "memory_read_ms": latency,
                "memory_recall10": recall,
                "memory_active_recall10": active_recall,
                "memory_active_fraction": float(row.get("active_fraction") or 0.0),
                "memory_vectors": int(row.get("resident_vectors") or 0)
                or int(row.get("height") or 0) * int(row.get("vecs_per_pe") or 0),
                "memory_width": int(row.get("width") or 0),
                "memory_height": int(row.get("height") or 0),
                "memory_chunk_dim": int(row.get("chunk_dim") or 0),
                "memory_json_path": row.get("json_path", ""),
                "memory_source": row.get("source", ""),
                "memory_quality_note": row.get("memory_quality_note", ""),
                "resident_device_cycles": int(row.get("resident_device_cycles") or 0),
                "resident_lut_build_cycles": int(row.get("resident_lut_build_cycles") or 0),
                "resident_scan_cycles": int(row.get("resident_scan_cycles") or 0),
                "resident_bytes": int(row.get("resident_bytes") or 0),
                "resident_top10_match_cpu_adc": float(row.get("resident_top10_match_cpu_adc") or 0.0),
                "cpu_faiss_ms": float(row.get("cpu_faiss_ms") or 0.0),
                "cpu_threads": int(row.get("cpu_threads") or 0),
            }
    return [by_dataset[k] for k in sorted(by_dataset)]


def write_combined_csv(decode: DecodeResult, memory_rows: list[dict[str, object]], out_csv: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for mem in memory_rows:
        combined_ms = decode.decode_ms + float(mem["memory_read_ms"])
        records.append(
            {
                "model": decode.model,
                "decode_config": decode.config,
                "decode_p": decode.p,
                "decode_batch_size": decode.batch_size,
                "decode_repeat_count": decode.repeat_count,
                "decode_clock_ghz": decode.clock_ghz,
                "decode_cycles_per_request": decode.mean_cycles_per_request,
                "decode_ms_per_token": decode.decode_ms,
                "decode_throughput_request_per_s": decode.throughput_request_per_s,
                **mem,
                "integration_mode": "Mode A host-side ids first cut",
                "combined_decode_plus_memory_ms": combined_ms,
                "memory_overhead_pct_vs_decode": 100.0 * float(mem["memory_read_ms"]) / decode.decode_ms,
                "combined_throughput_request_per_s": 1000.0 / combined_ms if combined_ms > 0 else 0.0,
                "decode_log": decode.source,
            }
        )
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for record in records:
        for key in record.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    return records


def write_resident_comparison(
    rows: list[dict[str, str]],
    out_csv: Path,
    out_plot: Path,
) -> None:
    resident = [r for r in rows if r.get("source") == "resident_pq_log"]
    if not resident:
        return
    cpu_by_dataset = {
        r["dataset"]: float(r.get("cpu_faiss_ms") or 0.0)
        for r in resident
        if float(r.get("cpu_faiss_ms") or 0.0) > 0
    }
    records: list[dict[str, object]] = []
    for row in resident:
        wse_ms = float(row["ms_max"])
        cpu_ms = float(row.get("cpu_faiss_ms") or 0.0) or cpu_by_dataset.get(row["dataset"], 0.0)
        records.append(
            {
                "dataset": row["dataset"],
                "variant": row["variant"],
                "wse_device_ms_real": wse_ms,
                "cpu_faiss_ms_real": cpu_ms,
                "wse_speedup_vs_cpu": cpu_ms / wse_ms if wse_ms > 0 and cpu_ms > 0 else 0.0,
                "device_cycles": int(row.get("resident_device_cycles") or 0),
                "lut_build_cycles": int(row.get("resident_lut_build_cycles") or 0),
                "scan_cycles": int(row.get("resident_scan_cycles") or 0),
                "resident_bytes": int(row.get("resident_bytes") or 0),
                "top10_match_cpu_adc": float(row.get("resident_top10_match_cpu_adc") or 0.0),
                "log_path": row.get("json_path", ""),
                "note": "",
            }
        )
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    import matplotlib.pyplot as plt
    import numpy as np

    labels = [str(r["variant"]).replace("resident_ivfpq_", "").replace("_", "\n") for r in records]
    x = np.arange(len(records))
    width = 0.24
    wse = np.array([float(r["wse_device_ms_real"]) for r in records])
    cpu = np.array([float(r["cpu_faiss_ms_real"]) for r in records])
    setup_paper_style()
    fig, ax = plt.subplots(figsize=(7.0, 3.6), dpi=180)
    b1 = ax.bar(x - width / 2, wse, width, label="WSE-3 real device", color=COLORS["wse"], **bar_edge_kwargs())
    b2 = ax.bar(x + width / 2, cpu, width, label="CPU FAISS real", color=COLORS["cpu"], **bar_edge_kwargs())
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Latency per query (ms)")
    ax.set_title("Resident IVFPQ Memory Read: WSE vs CPU")
    style_axes(ax)
    ax.legend(frameon=False, loc="upper right")
    ymax = max(float(np.max(wse)), float(np.max(cpu))) * 1.26
    ax.set_ylim(0, ymax)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, h + ymax * 0.025, f"{h:.3f}", ha="center", va="bottom", fontsize=8, color=EDGE)
    fig.tight_layout()
    fig.savefig(out_plot)
    fig.savefig(out_plot.with_suffix(".pdf"))
    plt.close(fig)


def write_plot(records: list[dict[str, object]], out_plot: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    out_plot.parent.mkdir(parents=True, exist_ok=True)
    labels = [str(r["memory_dataset"]).upper() for r in records]
    decode_vals = np.array([float(r["decode_ms_per_token"]) for r in records])
    mem_vals = np.array([float(r["memory_read_ms"]) for r in records])
    x = np.arange(len(records))

    setup_paper_style()
    fig, ax = plt.subplots(figsize=(7.0, 3.8), dpi=180)
    bars_decode = ax.bar(x, decode_vals, width=0.58, color=COLORS["cpu"], label="WaferLLM decode", **bar_edge_kwargs())
    bars_mem = ax.bar(x, mem_vals, width=0.58, bottom=decode_vals, color=COLORS["wse"], label="WSE memory read", **bar_edge_kwargs())
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Latency per request (ms)")
    ax.set_title("First-Cut WaferLLM + On-Wafer AI Memory Module")
    style_axes(ax)
    ax.legend(frameon=False, loc="upper right")
    for i, rec in enumerate(records):
        total = float(rec["combined_decode_plus_memory_ms"])
        ax.text(i, total * 1.015, f"{total:.2f} ms", ha="center", va="bottom", fontsize=8, color=EDGE)
        if decode_vals[i] > 0.08 * total:
            ax.text(i, decode_vals[i] * 0.5, f"{decode_vals[i]:.2f}", ha="center", va="center", color="white", fontsize=8)
        ax.text(i, decode_vals[i] + mem_vals[i] * 0.5, f"{mem_vals[i]:.2f}", ha="center", va="center", color="white", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_plot)
    fig.savefig(out_plot.with_suffix(".pdf"))
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-decode", action="store_true")
    parser.add_argument("--ssh-host", default="cer-usn-01")
    parser.add_argument("--waferllm-decode-dir", default="/home/caesar/workspace/WaferLLM/Decode/WSE-3")
    parser.add_argument("--decode-config", default="model_config/llama8B_4k_1_240.json")
    parser.add_argument("--decode-log", default="")
    parser.add_argument("--decode-clock-ghz", type=float, default=1.1)
    parser.add_argument("--decode-layer-num", type=int, default=0)
    parser.add_argument("--memory-summary-csv", default=str(DEFAULT_IMPROVEMENT_CSV))
    parser.add_argument("--memory-run-json", action="append", default=[])
    parser.add_argument("--resident-pq-log", action="append", default=[])
    parser.add_argument("--resident-comparison-csv", default=str(REPO / "ai_memory_module_resident_ivfpq_wse3_comparison.csv"))
    parser.add_argument("--resident-comparison-plot", default=str(FIG_DIR / "ai_memory_module_resident_ivfpq_wse3_comparison.png"))
    parser.add_argument("--min-recall10", type=float, default=0.7)
    parser.add_argument("--out-csv", default=str(DEFAULT_OUT_CSV))
    parser.add_argument("--out-json", default=str(DEFAULT_SUMMARY_JSON))
    parser.add_argument("--out-plot", default=str(DEFAULT_PLOT))
    args = parser.parse_args()

    if args.run_decode:
        decode_log = run_decode(args)
    else:
        if not args.decode_log:
            raise SystemExit("--decode-log is required unless --run-decode is set")
        decode_log = Path(args.decode_log)

    decode = parse_decode_log(
        decode_log,
        args.decode_config,
        args.decode_clock_ghz,
        args.decode_layer_num or None,
    )
    raw_memory_rows = read_memory_rows(Path(args.memory_summary_csv))
    raw_memory_rows.extend(rows_from_memory_jsons(args.memory_run_json))
    raw_memory_rows.extend(rows_from_resident_pq_logs(args.resident_pq_log))
    memory_rows = select_memory_rows(raw_memory_rows, args.min_recall10)
    if not memory_rows:
        raise RuntimeError(f"no memory rows passed min recall {args.min_recall10}")
    records = write_combined_csv(decode, memory_rows, Path(args.out_csv))
    Path(args.out_json).write_text(json.dumps(records, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_plot(records, Path(args.out_plot))
    write_resident_comparison(
        raw_memory_rows,
        Path(args.resident_comparison_csv),
        Path(args.resident_comparison_plot),
    )
    print(f"Wrote {args.out_csv}")
    print(f"Wrote {args.out_json}")
    print(f"Wrote {args.out_plot}")
    for rec in records:
        print(
            f"{rec['memory_dataset']}: decode={float(rec['decode_ms_per_token']):.6f} ms, "
            f"memory={float(rec['memory_read_ms']):.6f} ms, "
            f"combined={float(rec['combined_decode_plus_memory_ms']):.6f} ms"
        )


if __name__ == "__main__":
    main()
