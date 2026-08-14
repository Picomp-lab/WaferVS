#!/usr/bin/env python
"""Run independent IsoScan engines concurrently on one WSE rectangle."""

import argparse
import json
import time
from pathlib import Path

import grpc
import numpy as np

import dataset_appliance as common
from cerebras.sdk.client import SdkCompiler, SdkRuntime
from cerebras.sdk.client.sdk_utils import memcpy_view


SRC = Path(__file__).resolve().parent / "kernel_opt_dim_replicated" / "src"
KEEPALIVE_OPTIONS = (
    ("grpc.keepalive_time_ms", 30_000),
    ("grpc.keepalive_timeout_ms", 20_000),
    ("grpc.keepalive_permit_without_calls", 1),
    ("grpc.http2.max_pings_without_data", 0),
)


def enable_grpc_keepalive():
    """Keep long synchronous appliance compile RPCs alive through the proxy."""
    original_secure = grpc.secure_channel
    original_insecure = grpc.insecure_channel

    def secure(target, credentials, options=None, compression=None):
        return original_secure(
            target,
            credentials,
            options=tuple(options or ()) + KEEPALIVE_OPTIONS,
            compression=compression,
        )

    def insecure(target, options=None, compression=None):
        return original_insecure(
            target,
            options=tuple(options or ()) + KEEPALIVE_OPTIONS,
            compression=compression,
        )

    grpc.secure_channel = secure
    grpc.insecure_channel = insecure


def h2d_engine(runtime, name, values, ex, ey, p, elements_per_pe, data_type):
    if data_type == common.U32:
        payload = values.astype(np.float32).view(np.uint32).reshape(-1)
    else:
        payload = values.astype(np.uint16).astype(np.uint32).reshape(-1)
    runtime.memcpy_h2d(
        runtime.get_id(name),
        payload,
        ex * p,
        ey * p,
        p,
        p,
        elements_per_pe,
        streaming=False,
        data_type=data_type,
        order=common.RM,
        nonblock=False,
    )


def h2d_replicated(
    runtime, name, values, rx, ry, p, elements_per_pe, data_type
):
    local = values.reshape(p, p, elements_per_pe)
    tiled = np.tile(local, (ry, rx, 1))
    if data_type == common.U32:
        payload = tiled.astype(np.float32, copy=False).view(np.uint32).reshape(-1)
    else:
        payload = tiled.astype(np.uint16, copy=False).astype(np.uint32).reshape(-1)
    runtime.memcpy_h2d(
        runtime.get_id(name),
        payload,
        0,
        0,
        p * rx,
        p * ry,
        elements_per_pe,
        streaming=False,
        data_type=data_type,
        order=common.RM,
        nonblock=False,
    )


def d2h(runtime, name, x, y, count, data_type, dtype):
    out = np.zeros((1, 1, count), np.uint32)
    runtime.memcpy_d2h(
        out,
        runtime.get_id(name),
        x,
        y,
        1,
        1,
        count,
        streaming=False,
        data_type=data_type,
        order=common.RM,
        nonblock=False,
    )
    return memcpy_view(out.reshape(-1), np.dtype(dtype))


def load_resident(args, base, dimension, chunks, rmat):
    slots = args.P * args.P * args.N
    valid = min(common.DATASETS[args.dataset]["vectors"], slots)
    cache_path = Path(args.resident_cache) if args.resident_cache else None
    if cache_path and cache_path.exists():
        cached = np.load(cache_path, allow_pickle=False)
        if {"slots", "dimension", "gvec", "norm2"} <= set(cached.files):
            if (
                int(cached["slots"]) != slots
                or int(cached["valid_vectors"]) != valid
                or int(cached["dimension"]) != dimension
            ):
                raise ValueError(f"resident cache metadata mismatch: {cache_path}")
            data = {
                key: cached[key]
                for key in ("sign", "int4", "gvec", "norm2", "sq_norm", "scale")
            }
        else:
            expected = {
                "sign": (slots, chunks * 8),
                "int4": (slots, dimension // 4),
                "norm": (slots,),
                "inv_ip": (slots,),
                "sq_norm": (slots,),
                "scale": (slots,),
            }
            if int(cached["valid_vectors"]) != valid or any(
                key not in cached.files or cached[key].shape != shape
                for key, shape in expected.items()
            ):
                raise ValueError(f"legacy resident cache shape mismatch: {cache_path}")
            norm = cached["norm"].astype(np.float32)
            data = {
                "sign": cached["sign"],
                "int4": cached["int4"],
                "gvec": norm * cached["inv_ip"].astype(np.float32),
                "norm2": norm * norm,
                "sq_norm": cached["sq_norm"],
                "scale": cached["scale"],
            }
        data["valid_vectors"] = valid
        return data, slots, valid
    data = common.preprocess(
        base,
        valid,
        slots,
        dimension,
        chunks,
        rmat,
        args.block_rows,
    )
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            cache_path,
            slots=np.int64(slots),
            valid_vectors=np.int64(valid),
            dimension=np.int64(dimension),
            **{
                key: data[key]
                for key in ("sign", "int4", "gvec", "norm2", "sq_norm", "scale")
            },
        )
    return data, slots, valid


def main():
    enable_grpc_keepalive()
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=sorted(common.DATASETS), required=True)
    parser.add_argument("--P", type=int, required=True)
    parser.add_argument("--N", type=int, required=True)
    parser.add_argument("--M", type=int, default=100)
    parser.add_argument("--planes", type=int, default=3)
    parser.add_argument("--RX", type=int, required=True)
    parser.add_argument("--RY", type=int, required=True)
    parser.add_argument("--qidx", type=int, default=0)
    parser.add_argument("--verify-engines", type=int, default=2)
    parser.add_argument(
        "--per-engine-load",
        action="store_true",
        help="use individual H2D calls instead of a full-rectangle resident load",
    )
    parser.add_argument("--block-rows", type=int, default=8192)
    parser.add_argument("--resident-cache")
    parser.add_argument("--name")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--compile-out", default="replica_compile")
    parser.add_argument("--simulator", action="store_true")
    parser.add_argument("--out")
    args = parser.parse_args()
    if args.N % 4:
        parser.error("N must be divisible by four")
    if args.RX < 1 or args.RY < 1:
        parser.error("RX and RY must be positive")

    config = common.DATASETS[args.dataset]
    dimension = config["dimension"]
    dpad = common.next_power_of_two(dimension)
    chunks = (dimension + 127) // 128
    width = args.P * args.RX
    height = args.P * args.RY
    artifact = args.name
    if args.compile:
        compile_out = Path(args.compile_out).resolve()
        compile_out.mkdir(parents=True, exist_ok=True)
        fabric = (width + 7, height + 2) if args.simulator else (762, 1172)
        # memcpy reserves three routing columns beyond the explicit west offset.
        if width + 7 > fabric[0] or height + 2 > fabric[1]:
            parser.error(
                f"{width}x{height} rectangle does not fit {fabric[0]}x{fabric[1]} fabric"
            )
        options = (
            f"--arch=wse3 --fabric-dims={fabric[0]},{fabric[1]} "
            "--fabric-offsets=4,1 "
            f"--params=P:{args.P},RX:{args.RX},RY:{args.RY},N:{args.N},"
            f"M:{args.M},D:{dimension},DPAD:{dpad},CHUNKS:{chunks},"
            f"PLANES:{args.planes},TOPT_MODE:4,BLK:4 "
            "-o out --memcpy --channels=1 "
            "--width-west-buf=0 --width-east-buf=0"
        )
        with SdkCompiler(
            resource_cpu=48000,
            resource_mem=64 << 30,
            disable_version_check=True,
        ) as compiler:
            artifact = compiler.compile(
                app_path=str(SRC),
                csl_main="layout.csl",
                options=options,
                out_path=str(compile_out),
            )
        print(f"COMPILED artifact={artifact}", flush=True)
    if args.compile_only:
        result = {
            "mode": "compile_only",
            "dataset": args.dataset,
            "artifact": artifact,
            "P": args.P,
            "N_pe": args.N,
            "M": args.M,
            "RX": args.RX,
            "RY": args.RY,
        }
        print("RESULT " + json.dumps(result), flush=True)
        if args.out:
            Path(args.out).write_text(json.dumps(result, indent=2))
        return
    if not artifact:
        parser.error("provide --name or --compile")

    prep_start = time.time()
    _, base, queries = common.load_dataset(args.dataset)
    rmat = common.rotation(dimension)
    data, slots, valid = load_resident(args, base, dimension, chunks, rmat)
    engine_count = args.RX * args.RY
    query_indices = [
        (args.qidx + engine) % len(queries) for engine in range(engine_count)
    ]
    states = [
        common.query_state(queries, query_index, rmat, chunks)
        for query_index in query_indices
    ]
    verify_count = min(args.verify_engines, engine_count)
    references = [
        common.algorithm_reference(
            data, states[engine], args.P, args.N, args.planes, args.M
        )
        for engine in range(verify_count)
    ]
    prep_seconds = time.time() - prep_start

    pe_count = args.P * args.P
    sign = (
        data["sign"]
        .reshape(pe_count, args.N, chunks, 8)
        .transpose(0, 2, 3, 1)
        .reshape(pe_count, -1)
    )
    int4 = data["int4"].reshape(pe_count, -1)
    resident = (
        ("sign", sign, args.N * chunks * 8, common.U16),
        ("int4", int4, args.N * (dimension // 4), common.U16),
        ("gvec", data["gvec"].reshape(pe_count, args.N), args.N, common.U32),
        ("norm2", data["norm2"].reshape(pe_count, args.N), args.N, common.U32),
        (
            "sq_norm",
            data["sq_norm"].view(np.uint16).reshape(pe_count, args.N),
            args.N,
            common.U16,
        ),
        (
            "scale",
            data["scale"].view(np.uint16).reshape(pe_count, args.N),
            args.N,
            common.U16,
        ),
    )

    runtime_start = time.time()
    outputs = []
    totals = []
    all_stamps = []
    with SdkRuntime(
        artifact,
        simulator=args.simulator,
        disable_version_check=True,
    ) as runtime:
        if args.per_engine_load:
            for ey in range(args.RY):
                for ex in range(args.RX):
                    for name, values, elements, dtype in resident:
                        h2d_engine(
                            runtime, name, values, ex, ey, args.P, elements, dtype
                        )
        else:
            for name, values, elements, dtype in resident:
                h2d_replicated(
                    runtime,
                    name,
                    values,
                    args.RX,
                    args.RY,
                    args.P,
                    elements,
                    dtype,
                )

        if args.per_engine_load:
            for ey in range(args.RY):
                for ex in range(args.RX):
                    engine = ey * args.RX + ex
                    qpkt = np.tile(common.make_qpkt(states[engine]), (args.P, 1))
                    runtime.memcpy_h2d(
                        runtime.get_id("qpkt"),
                        qpkt.astype(np.float32).view(np.uint32).reshape(-1),
                        ex * args.P,
                        ey * args.P,
                        1,
                        args.P,
                        qpkt.shape[1],
                        streaming=False,
                        data_type=common.U32,
                        order=common.RM,
                        nonblock=False,
                    )
        else:
            engine_queries = np.asarray(
                [
                    [common.make_qpkt(states[ey * args.RX + ex])
                     for ex in range(args.RX)]
                    for ey in range(args.RY)
                ],
                dtype=np.float32,
            )
            qpkt_grid = np.repeat(
                np.repeat(engine_queries, args.P, axis=0),
                args.P,
                axis=1,
            )
            runtime.memcpy_h2d(
                runtime.get_id("qpkt"),
                qpkt_grid.view(np.uint32).reshape(-1),
                0,
                0,
                args.P * args.RX,
                args.P * args.RY,
                qpkt_grid.shape[2],
                streaming=False,
                data_type=common.U32,
                order=common.RM,
                nonblock=False,
            )
        runtime.call("compute", [], nonblock=False)
        for ey in range(args.RY):
            for ex in range(args.RX):
                x = (ex + 1) * args.P - 1
                y = (ey + 1) * args.P - 1
                merged = d2h(
                    runtime, "cmbuf", x, y, 2 * args.M, common.U32, np.float32
                )
                stamps = [
                    common.u48(
                        d2h(runtime, name, x, y, 3, common.U16, np.uint16)
                    )
                    for name in ("ts0", "ts_q", "ts_casc", "ts_row", "ts_col")
                ]
                outputs.append(merged)
                all_stamps.append(stamps)
                totals.append(stamps[-1] - stamps[0])
    runtime_seconds = time.time() - runtime_start

    verified = []
    for engine in range(verify_count):
        merged = outputs[engine]
        dev_d = merged[: args.M].astype(np.float64)
        dev_id = np.rint(merged[args.M : 2 * args.M]).astype(np.int64)
        order = np.argsort(dev_d, kind="stable")
        dev_d = dev_d[order]
        dev_id = dev_id[order]
        ref_d, ref_id = references[engine]
        verified.append(
            {
                "engine": engine,
                "query_index": query_indices[engine],
                "ids_ok": dev_id.tolist() == ref_id.tolist(),
                "dists_close": bool(
                    np.allclose(dev_d, ref_d, rtol=2e-3, atol=1e-2)
                ),
            }
        )
    pass_all = all(item["ids_ok"] and item["dists_close"] for item in verified)
    makespan_cycles = max(totals)
    result = {
        "mode": "simulator" if args.simulator else "REAL_CS3",
        "kernel": "replicated_optimized_dimension_cascade_serial_merge",
        "dataset": args.dataset,
        "D": dimension,
        "P": args.P,
        "N_pe": args.N,
        "M": args.M,
        "planes": args.planes,
        "RX": args.RX,
        "RY": args.RY,
        "engine_count": engine_count,
        "slots_per_engine": slots,
        "valid_vectors_per_engine": valid,
        "PASS": pass_all,
        "verified": verified,
        "engine_cycles": totals,
        "makespan_cycles": makespan_cycles,
        "latency_us_at_850MHz": makespan_cycles / common.CLOCK_HZ * 1e6,
        "throughput_qps_at_850MHz": (
            engine_count * common.CLOCK_HZ / makespan_cycles
        ),
        "stage_cycles_per_engine": [
            {
                "multicast_fill": stamps[1] - stamps[0],
                "per_PE_cascade": stamps[2] - stamps[1],
                "row_merge": stamps[3] - stamps[2],
                "col_merge_plus_drain": stamps[4] - stamps[3],
            }
            for stamps in all_stamps
        ],
        "wall_clock_s": {
            "preprocess_and_reference": prep_seconds,
            "runtime": runtime_seconds,
        },
    }
    print("RESULT " + json.dumps(result), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
