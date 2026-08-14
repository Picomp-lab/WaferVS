#!/usr/bin/env python3
"""Measure single-thread FAISS HNSW latency on the LLM-mem paper workload."""

import argparse
import json
import platform
import time
from pathlib import Path

import faiss
import numpy as np


DEFAULT_INDEX = Path(
    "/home/caesar/workspace/MAESTRO-CS-ivf-pq-partition/data/ivf_pq_index.faiss"
)
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "results/33_hnsw_cpu_llmmem.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--query-centroid", type=int, default=54)
    parser.add_argument("--k", type=int, default=100)
    parser.add_argument("--m", type=int, default=32)
    parser.add_argument("--ef-construction", type=int, default=200)
    parser.add_argument("--ef-search", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--iterations", type=int, default=3000)
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()

    faiss.omp_set_num_threads(1)
    source = faiss.read_index(str(args.index))
    base = np.ascontiguousarray(source.reconstruct_n(0, source.ntotal), dtype=np.float32)
    query = np.asarray(
        source.quantizer.reconstruct(args.query_centroid), dtype=np.float32
    ).reshape(1, -1)

    exact = faiss.IndexFlatL2(source.d)
    exact.add(base)
    _, ground_truth = exact.search(query, args.k)

    hnsw = faiss.IndexHNSWFlat(source.d, args.m)
    hnsw.hnsw.efConstruction = args.ef_construction
    hnsw.add(base)
    hnsw.hnsw.efSearch = args.ef_search

    for _ in range(args.warmup):
        hnsw.search(query, args.k)

    rounds = []
    result_ids = None
    for _ in range(args.rounds):
        samples_us = np.empty(args.iterations, dtype=np.float64)
        for i in range(args.iterations):
            start_ns = time.perf_counter_ns()
            _, result_ids = hnsw.search(query, args.k)
            samples_us[i] = (time.perf_counter_ns() - start_ns) / 1000.0
        rounds.append(
            {
                "median_us": float(np.median(samples_us)),
                "p25_us": float(np.percentile(samples_us, 25)),
                "p75_us": float(np.percentile(samples_us, 75)),
                "min_us": float(np.min(samples_us)),
            }
        )

    recall = len(
        set(result_ids[0].tolist()) & set(ground_truth[0].tolist())
    ) / args.k
    round_medians = np.asarray([item["median_us"] for item in rounds])
    output = {
        "measurement": "HNSW CPU single-query latency for fig:breakdown",
        "index": str(args.index),
        "dataset": {"N": int(source.ntotal), "D": int(source.d)},
        "query": f"IVF coarse centroid {args.query_centroid}",
        "method": "faiss.IndexHNSWFlat",
        "params": {
            "threads": 1,
            "M": args.m,
            "efConstruction": args.ef_construction,
            "efSearch": args.ef_search,
            "k": args.k,
            "warmup": args.warmup,
            "iterations_per_round": args.iterations,
            "rounds": args.rounds,
        },
        "recall_at_100": recall,
        "median_us": float(np.median(round_medians)),
        "rounds": rounds,
        "environment": {
            "hostname": platform.node(),
            "processor": platform.processor(),
            "faiss_version": getattr(faiss, "__version__", "unknown"),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
