#!/usr/bin/env python
"""Run a resident SIFT corpus across a stream of real queries on one artifact."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

import sift_appliance as sa
from cerebras.sdk.client import SdkRuntime


def _stats(values):
    a = np.asarray(values, dtype=np.float64)
    return {
        "min": float(np.min(a)),
        "mean": float(np.mean(a)),
        "p50": float(np.percentile(a, 50)),
        "p95": float(np.percentile(a, 95)),
        "p99": float(np.percentile(a, 99)),
        "max": float(np.max(a)),
    }


def _per_pe(arr, p, n):
    return arr.reshape(p * p, n * arr.shape[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="existing appliance artifact ID")
    ap.add_argument("--P", type=int, required=True)
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--M", type=int, default=100)
    ap.add_argument("--optimized", action="store_true")
    ap.add_argument("--planes", type=int, default=3)
    ap.add_argument("--qidx", type=int, default=0)
    ap.add_argument("--queries", type=int, default=1000)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--verify-queries", type=int, default=3)
    ap.add_argument("--base-fvecs", default=sa.SIFT_BASE_FVECS)
    ap.add_argument("--valid-vectors", type=int, default=0)
    ap.add_argument("--resident-cache")
    ap.add_argument("--reference-cache",
                    help="directory for per-query algorithm-reference top-k")
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--simulator", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.queries <= 0 or a.warmup < 0:
        ap.error("--queries must be positive and --warmup must be nonnegative")

    p, n, m = a.P, a.N, a.M
    mtot = p * p * n
    prep_t0 = time.time()
    resident = sa.gen_real(
        mtot,
        a.qidx,
        a.base_fvecs,
        a.valid_vectors,
        a.resident_cache,
    )
    queries = np.load(f"{sa.STAGE_DIR}/query.npy")
    rotation = sa._rotation()
    qstates = [
        sa.gen_query(queries, (a.qidx + i) % len(queries), rotation)
        for i in range(a.queries)
    ]

    verify_count = min(a.verify_queries, a.queries)
    refs = []
    for i in range(verify_count):
        planes = a.planes if a.optimized else 4
        cache_file = None
        if a.reference_cache:
            cache_dir = Path(a.reference_cache)
            cache_dir.mkdir(parents=True, exist_ok=True)
            query_index = (a.qidx + i) % len(queries)
            cache_file = cache_dir / (
                f"q{query_index}_P{p}_N{n}_M{m}_planes{planes}.npz"
            )
        if cache_file and cache_file.exists():
            cached = np.load(cache_file, allow_pickle=False)
            refs.append((cached["dist"], cached["ids"]))
        else:
            ref_input = resident.copy()
            ref_input.update(qstates[i])
            ref_d, ref_id = sa.numpy_ref(ref_input, p, n, planes)
            refs.append((ref_d[:m], ref_id[:m]))
            if cache_file:
                np.savez(cache_file, dist=ref_d[:m], ids=ref_id[:m])
    prep_s = time.time() - prep_t0
    if a.prepare_only:
        out = {
            "mode": "prepare_only",
            "P": p,
            "N_pe": n,
            "M": m,
            "queries_prepared": a.queries,
            "references_prepared": verify_count,
            "prep_s": prep_s,
        }
        print("RESULT " + json.dumps(out), flush=True)
        if a.out:
            Path(a.out).write_text(json.dumps(out, indent=2))
        return

    if a.optimized:
        sign_g = (
            resident["sign"]
            .reshape(p * p, n, sa.W)
            .transpose(0, 2, 1)
            .reshape(p * p, n * sa.W)
        )
    else:
        sign_g = _per_pe(resident["sign"], p, n)
    int4_g = _per_pe(resident["int4"], p, n)
    gvec = (
        resident["norm"].astype(np.float32)
        * resident["inv_ip"].astype(np.float32)
    ).reshape(p * p, n)
    norm2 = (resident["norm"].astype(np.float32) ** 2).reshape(p * p, n)
    sqn_g = resident["sq_norm"].reshape(p * p, n)
    scale_g = resident["scale"].reshape(p * p, n)

    stage_cycles = {
        "multicast_fill": [],
        "per_PE_cascade": [],
        "row_merge": [],
        "col_merge_plus_drain": [],
    }
    total_cycles = []
    host_query_s = []
    verify_rows = []

    runtime_t0 = time.time()
    with SdkRuntime(
        a.name,
        simulator=a.simulator,
        disable_version_check=True,
    ) as runtime:
        load_done = time.time()
        sa.h2d_u16_grid(runtime, "sign", sign_g, p, n * sa.W)
        sa.h2d_u16_grid(runtime, "int4", int4_g, p, n * 32)
        sa.h2d_f32_grid(runtime, "gvec", gvec, p, n)
        sa.h2d_f32_grid(runtime, "norm2", norm2, p, n)
        sa.h2d_f16_grid(runtime, "sq_norm", sqn_g, p, n)
        sa.h2d_f16_grid(runtime, "scale", scale_g, p, n)
        resident_loaded = time.time()

        def run_one(qstate, measured_index=None):
            qpkt_col = np.tile(sa.make_qpkt(qstate), (p, 1))
            host_t0 = time.time()
            runtime.memcpy_h2d(
                runtime.get_id("qpkt"),
                qpkt_col.astype(np.float32).view(np.uint32).reshape(-1),
                0,
                0,
                1,
                p,
                sa.QW,
                streaming=False,
                data_type=sa.U32,
                order=sa.RM,
                nonblock=False,
            )
            runtime.call("compute", [], nonblock=False)
            if measured_index is None:
                return

            cx, cy = p - 1, p - 1
            t0 = sa.ts_pe(runtime, "ts0", cx, cy)
            tq = sa.ts_pe(runtime, "ts_q", cx, cy)
            tc = sa.ts_pe(runtime, "ts_casc", cx, cy)
            tr = sa.ts_pe(runtime, "ts_row", cx, cy)
            tcol = sa.ts_pe(runtime, "ts_col", cx, cy)
            host_query_s.append(time.time() - host_t0)

            points = [sa.u48(v) for v in (t0, tq, tc, tr, tcol)]
            deltas = [points[i + 1] - points[i] for i in range(4)]
            for key, value in zip(stage_cycles, deltas):
                stage_cycles[key].append(value)
            total_cycles.append(points[-1] - points[0])

            if measured_index < verify_count:
                cmbuf = sa.d2h_f32_pe(runtime, "cmbuf", cx, cy, 2 * m)
                dev_d = cmbuf[:m].astype(np.float64)
                dev_id = np.rint(cmbuf[m:2 * m]).astype(np.int64)
                order = np.argsort(dev_d, kind="stable")
                ref_d, ref_id = refs[measured_index]
                row = {
                    "query_index": (a.qidx + measured_index) % len(queries),
                    "ids_set_ok": bool(
                        set(dev_id.tolist()) == set(ref_id.tolist())
                    ),
                    "dists_close": bool(
                        np.allclose(
                            dev_d[order], ref_d, rtol=2e-3, atol=1e-2
                        )
                    ),
                    "id_sequence_ok": bool(
                        dev_id[order].tolist() == ref_id.tolist()
                    ),
                }
                row["PASS"] = row["ids_set_ok"] and row["dists_close"]
                verify_rows.append(row)

        for _ in range(a.warmup):
            run_one(qstates[0])
        for i, qstate in enumerate(qstates):
            run_one(qstate, i)

    runtime_s = time.time() - runtime_t0
    cycle_stats = _stats(total_cycles)
    out = {
        "mode": "simulator" if a.simulator else "REAL_CS3",
        "kernel": "optimized_cascade" if a.optimized else "baseline_cascade",
        "planes": a.planes if a.optimized else 4,
        "P": p,
        "N_pe": n,
        "M": m,
        "mesh": f"{p}x{p}",
        "queries": a.queries,
        "warmup": a.warmup,
        "verified_queries": verify_count,
        "Mtot_vectors": mtot,
        "valid_vectors": int(resident["valid_vectors"]),
        "padding_vectors": int(mtot - resident["valid_vectors"]),
        "PASS": bool(verify_rows) and all(row["PASS"] for row in verify_rows),
        "verification": verify_rows,
        "on_wafer_cycles": cycle_stats,
        "on_wafer_us_at_850MHz": {
            key: value / sa.WSE3_CLOCK_HZ * 1e6
            for key, value in cycle_stats.items()
        },
        "stage_cycle_stats": {
            key: _stats(values) for key, values in stage_cycles.items()
        },
        "host_query_s": _stats(host_query_s),
        "wall_clock_s": {
            "data_and_reference_prep": prep_s,
            "startup_load": load_done - runtime_t0,
            "resident_h2d": resident_loaded - load_done,
            "runtime_total": runtime_s,
        },
        "raw_query_cycles": total_cycles,
    }
    print("RESULT " + json.dumps(out), flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
