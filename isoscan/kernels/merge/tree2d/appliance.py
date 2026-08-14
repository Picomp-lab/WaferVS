#!/usr/bin/env python
"""Compile and run the grouped two-dimensional tree merge."""

import argparse
import json
from pathlib import Path

import numpy as np

from cerebras.appliance.pb.sdk.sdk_common_pb2 import (
    MemcpyDataType,
    MemcpyOrder,
)
from cerebras.sdk.client import SdkCompiler, SdkRuntime
from cerebras.sdk.client.sdk_utils import memcpy_view


RM = MemcpyOrder.ROW_MAJOR
U16 = MemcpyDataType.MEMCPY_16BIT
U32 = MemcpyDataType.MEMCPY_32BIT
S = 2
BASE = Path(
    "/home/caesar/workspace/MAESTRO-CS/data/sift1m/sift/sift_base.fvecs"
)
QUERY = Path("/home/caesar/.tmp/sift_jitter_eval/query.npy")
SRC = Path(__file__).resolve().parent / "src"


def u48(words):
    return int(words[0]) + (int(words[1]) << 16) + (int(words[2]) << 32)


def read_sift(count):
    raw = np.memmap(BASE, dtype=np.int32, mode="r", shape=(1_000_000, 129))
    if not np.all(raw[:count, 0] == 128):
        raise ValueError("unexpected SIFT dimensions")
    return raw[:count, 1:].view(np.float32).copy()


def h2d_grid(runtime, name, array, x, width, height, elements_per_pe):
    runtime.memcpy_h2d(
        runtime.get_id(name),
        array.astype(np.float32).view(np.uint32).reshape(-1),
        x,
        0,
        width,
        height,
        elements_per_pe,
        streaming=False,
        data_type=U32,
        order=RM,
        nonblock=False,
    )


def d2h_f32_pe(runtime, name, x, y, count):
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
        data_type=U32,
        order=RM,
        nonblock=False,
    )
    return memcpy_view(out.reshape(-1), np.dtype(np.float32))


def timestamp(runtime, name, x, y):
    out = np.zeros((1, 1, 3), np.uint32)
    runtime.memcpy_d2h(
        out,
        runtime.get_id(name),
        x,
        y,
        1,
        1,
        3,
        streaming=False,
        data_type=U16,
        order=RM,
        nonblock=False,
    )
    return memcpy_view(out.reshape(-1), np.dtype(np.uint16))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--P", type=int, default=63)
    parser.add_argument("--M", type=int, default=100)
    parser.add_argument("--qidx", type=int, default=0)
    parser.add_argument("--name")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--compile-out", default="appliance_compile")
    parser.add_argument("--simulator", action="store_true")
    parser.add_argument("--out")
    args = parser.parse_args()
    if args.P < 2 or args.P > 64:
        parser.error("tree2d supports 2 <= P <= 64")
    if args.M < 1:
        parser.error("M must be positive")

    logp = int(np.ceil(np.log2(args.P)))
    artifact = args.name
    if args.compile:
        compile_out = Path(args.compile_out).resolve()
        compile_out.mkdir(parents=True, exist_ok=True)
        fabric_w, fabric_h = (
            (args.P + 9, args.P + 8)
            if args.simulator
            else (762, 1172)
        )
        options = (
            f"--arch=wse3 --fabric-dims={fabric_w},{fabric_h} "
            f"--fabric-offsets=4,4 --params=P:{args.P},LOGP:{logp},M:{args.M} "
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
    if not artifact:
        parser.error("provide --name or --compile")
    if args.compile_only:
        result = {
            "mode": "compile_only",
            "kernel": "tree_two_dimensional_grouped",
            "P": args.P,
            "M": args.M,
            "artifact": artifact,
        }
        print("RESULT " + json.dumps(result), flush=True)
        if args.out:
            Path(args.out).write_text(json.dumps(result, indent=2))
        return

    total = args.P * args.P * S
    base = read_sift(total)
    query = np.load(QUERY, mmap_mode="r")[args.qidx]
    delta = base - query
    dist = np.einsum("ij,ij->i", delta, delta).astype(np.float32)
    ids = np.arange(total, dtype=np.float32)
    out_d = dist.reshape(args.P * args.P, S)
    out_id = ids.reshape(args.P * args.P, S)
    order = np.argsort(dist, kind="stable")
    count = min(args.M, total)
    ref_d = dist[order[:count]]
    ref_id = ids[order[:count]].astype(np.int64)

    with SdkRuntime(
        artifact,
        simulator=args.simulator,
        disable_version_check=True,
    ) as runtime:
        h2d_grid(runtime, "out_d", out_d, 2, args.P, args.P, S)
        h2d_grid(runtime, "out_id", out_id, 2, args.P, args.P, S)
        runtime.call("compute", [], nonblock=False)
        merged = d2h_f32_pe(runtime, "rmbuf", 0, 0, 2 * args.M)
        start = timestamp(runtime, "ts0", 0, 0)
        end = timestamp(runtime, "ts_root", 0, 0)

    dev_d = merged[:args.M].astype(np.float64)
    dev_id = np.rint(merged[args.M:2 * args.M]).astype(np.int64)
    dev_order = np.argsort(dev_d, kind="stable")[:count]
    dev_d = dev_d[dev_order]
    dev_id = dev_id[dev_order]
    ids_ok = dev_id.tolist() == ref_id.tolist()
    dists_ok = np.allclose(dev_d, ref_d, rtol=1e-4, atol=1e-2)
    result = {
        "mode": "simulator" if args.simulator else "REAL_CS3",
        "kernel": "tree_two_dimensional_grouped",
        "dataset": "SIFT1M",
        "P": args.P,
        "M": args.M,
        "qidx": args.qidx,
        "row_levels": logp,
        "column_groups": int(np.ceil(args.P / 32)),
        "real_candidates": total,
        "PASS": bool(ids_ok and dists_ok),
        "id_sequence_ok": bool(ids_ok),
        "dists_close": bool(dists_ok),
        "tree_2d_cycles": u48(end) - u48(start),
        "tree_2d_us_at_850MHz": (u48(end) - u48(start)) / 850.0,
        "dev_top6": [
            [round(float(dev_d[i]), 4), int(dev_id[i])]
            for i in range(min(6, count))
        ],
        "ref_top6": [
            [round(float(ref_d[i]), 4), int(ref_id[i])]
            for i in range(min(6, count))
        ],
    }
    print("RESULT " + json.dumps(result), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
