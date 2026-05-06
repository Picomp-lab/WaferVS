#!/usr/bin/env python3
import argparse
import csv
import os
import re
import subprocess
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
RETRIEVAL_DIR = SCRIPT_DIR.parent
REPO_ROOT = RETRIEVAL_DIR.parents[2]


PASS_RE = re.compile(
    r"\[PASS_WSE3_DEVICE_LUT_CHUNKED_SUBSPACE\].*?"
    r"nprobe=(?P<nprobe>\d+).*?"
    r"top_id=(?P<top_id>-?\d+).*?"
    r"top_ids=\[(?P<top_ids>[^\]]*)\].*?"
    r"cycles=(?P<cycles>\d+).*?"
    r"device_cycles=(?P<device_cycles>\d+).*?"
    r"lut_build_cycles=\[(?P<lut_build_cycles>[^\]]*)\].*?"
    r"probe_cycles=\[(?P<probe_cycles>[^\]]*)\].*?"
    r"runtime_h2d_bytes=(?P<runtime_h2d_bytes>\d+).*?"
    r"resident_bytes=(?P<resident_bytes>\d+)"
)
E2E_RE = re.compile(r"\[E2E_TIMING\]\s+(?P<body>.*)")
CASE_RE = re.compile(r"\[CASE\]\s+(?P<body>.*)")


def parse_kv_body(body):
    out = {}
    for match in re.finditer(r"(\w+)=((?:\[[^\]]*\])|(?:\S+))", body):
        key = match.group(1)
        value = match.group(2)
        out[key] = value
    return out


def parse_int_list(text):
    text = text.strip()
    if not text:
        return []
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def build_command(args, query_index, nprobe):
    artifact_json = args.artifact_json or str(
        RETRIEVAL_DIR
        / "compile_out"
        / (
            "artifact_retrieval_resident_pq_w65_h1024_m8_ks256_ds16_cpp1040_np1_tk10_"
            "device_chunked-subspace_packed_dc16_lanes1_staticgroups_scancfg_"
            "qcentroidbcast_selcache_toprowbcast.json"
        )
    )
    return [
        sys.executable,
        str(RETRIEVAL_DIR / "run_resident_pq_wse3.py"),
        "--dataset",
        "sift-faiss",
        "--query-index",
        str(query_index),
        "--width",
        "65",
        "--height",
        "1024",
        "--m",
        "8",
        "--ks",
        "256",
        "--dsub",
        "16",
        "--dsub-chunks",
        "16",
        "--codes-per-pe",
        "1040",
        "--nprobe",
        str(nprobe),
        "--serial-probes",
        str(nprobe),
        "--topk",
        "10",
        "--tolerance",
        str(args.tolerance),
        "--resident-mode",
        "striped-lists",
        "--lut-source",
        "device",
        "--device-lut-mode",
        "chunked-subspace",
        "--producer-width",
        "64",
        "--scan-width",
        "1",
        "--parallel-probe-lanes",
        "1",
        "--row-parallel-probes",
        "--row-parallel-compact-selected",
        "--chunked-reduce-mode",
        "packed",
        "--static-lut-groups",
        "--packed-scan-config",
        "--device-residual-bcast",
        "--residual-bcast-cache-selected-centroids",
        "--artifact-json",
        artifact_json,
        "--e2e-timing",
        "--e2e-fast-io",
        "--clock-mhz",
        str(args.clock_mhz),
        "--cpu-threads",
        str(args.cpu_threads),
        "--cpu-warmup",
        str(args.cpu_warmup),
        "--cpu-iters",
        str(args.cpu_iters),
    ]


def parse_run_output(text):
    pass_match = PASS_RE.search(text)
    if not pass_match:
        raise RuntimeError("missing PASS_WSE3_DEVICE_LUT_CHUNKED_SUBSPACE line")
    e2e_match = E2E_RE.search(text)
    if not e2e_match:
        raise RuntimeError("missing E2E_TIMING line")
    pass_data = pass_match.groupdict()
    e2e = parse_kv_body(e2e_match.group("body"))
    top_ids = parse_int_list(pass_data["top_ids"])
    cpu_ids = parse_int_list(e2e.get("cpu_faiss_top_ids", "[]").strip("[]"))
    top10_match = 1.0 if top_ids == cpu_ids else 0.0
    row = {
        "nprobe": int(pass_data["nprobe"]),
        "top_id": int(pass_data["top_id"]),
        "top_ids": ";".join(str(x) for x in top_ids),
        "cpu_faiss_top_ids": ";".join(str(x) for x in cpu_ids),
        "top10_match_cpu_adc": top10_match,
        "cycles": int(pass_data["cycles"]),
        "device_cycles": int(pass_data["device_cycles"]),
        "lut_build_cycles": sum(parse_int_list(pass_data["lut_build_cycles"])),
        "scan_cycles": sum(parse_int_list(pass_data["probe_cycles"])),
        "runtime_h2d_bytes": int(pass_data["runtime_h2d_bytes"]),
        "resident_bytes": int(pass_data["resident_bytes"]),
    }
    for key, value in e2e.items():
        if key in {"dataset", "cpu_faiss_top_ids", "cpu_coarse_selected"}:
            continue
        try:
            row[key] = float(value)
        except ValueError:
            row[key] = value
    return row


def main():
    parser = argparse.ArgumentParser(description="Run real WSE-3 SIFT1M resident IVFPQ query/nprobe sweep.")
    parser.add_argument("--queries", default="0,1,2,3", help="comma-separated query indices")
    parser.add_argument("--nprobes", default="1,2,4,8,16", help="comma-separated logical nprobe values")
    parser.add_argument("--out-csv", default=str(RETRIEVAL_DIR / "resident_ivfpq_sift1m_multiquery_nprobe_sweep.csv"))
    parser.add_argument("--log-dir", default=str(RETRIEVAL_DIR / "resident_ivfpq_sift1m_multiquery_logs"))
    parser.add_argument("--artifact-json", default="")
    parser.add_argument("--clock-mhz", type=float, default=850.0)
    parser.add_argument("--cpu-threads", type=int, default=16)
    parser.add_argument("--cpu-warmup", type=int, default=5)
    parser.add_argument("--cpu-iters", type=int, default=20)
    parser.add_argument("--tolerance", type=float, default=0.02)
    parser.add_argument("--reuse-logs", action="store_true", help="parse an existing per-case log instead of rerunning it")
    parser.add_argument("--skip-missing-logs", action="store_true", help="with --reuse-logs, skip cases whose logs do not exist")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    queries = [int(x) for x in args.queries.split(",") if x.strip()]
    nprobes = [int(x) for x in args.nprobes.split(",") if x.strip()]
    out_csv = Path(args.out_csv)
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for query_index in queries:
        for nprobe in nprobes:
            cmd = build_command(args, query_index, nprobe)
            log_path = log_dir / f"sift1m_q{query_index}_np{nprobe}.log"
            print(f"[SWEEP] query={query_index} nprobe={nprobe} log={log_path}", flush=True)
            if args.dry_run:
                print(" ".join(cmd), flush=True)
                continue
            if args.reuse_logs and log_path.exists():
                text = log_path.read_text(encoding="utf-8")
            elif args.reuse_logs and args.skip_missing_logs:
                print(f"[SKIP] missing log {log_path}", flush=True)
                continue
            else:
                proc = subprocess.run(cmd, cwd=RETRIEVAL_DIR, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                log_path.write_text(proc.stdout, encoding="utf-8")
                if proc.returncode != 0:
                    raise RuntimeError(f"run failed query={query_index} nprobe={nprobe}; see {log_path}")
                text = proc.stdout
            row = parse_run_output(text)
            row.update(
                {
                    "dataset": "sift1m_ivfpq",
                    "query_index": query_index,
                    "log_path": str(log_path.resolve().relative_to(REPO_ROOT)),
                }
            )
            rows.append(row)
            print(
                f"[RESULT] query={query_index} nprobe={nprobe} "
                f"device_ms={row.get('wse_device_ms', 0.0):.6f} "
                f"cpu_ms={row.get('cpu_faiss_ms', 0.0):.6f} "
                f"match={row['top10_match_cpu_adc']:.0f}",
                flush=True,
            )
            fieldnames = sorted({key for item in rows for key in item.keys()})
            with out_csv.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)

    if rows:
        print(f"[DONE] wrote {out_csv}", flush=True)


if __name__ == "__main__":
    main()
