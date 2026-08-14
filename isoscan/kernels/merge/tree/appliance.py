#!/usr/bin/env python
"""Run the one-axis tree top-k merge on appliance simulator or CS-3."""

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
    row_words = 129
    raw = np.memmap(BASE, dtype=np.int32, mode="r", shape=(1_000_000, row_words))
    if not np.all(raw[:count, 0] == 128):
        raise ValueError("unexpected SIFT dimensions")
    return raw[:count, 1:].view(np.float32).copy()


def h2d_f32_row(runtime, name, array, width, elements_per_pe):
    runtime.memcpy_h2d(
        runtime.get_id(name),
        array.astype(np.float32).view(np.uint32).reshape(-1),
        0,
        0,
        width,
        1,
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--P", type=int, default=63)
    ap.add_argument("--M", type=int, default=100)
    ap.add_argument("--qidx", type=int, default=0)
    ap.add_argument("--name")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--compile-out", default="appliance_compile")
    ap.add_argument("--simulator", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.P < 2 or a.P > 64:
        ap.error("this six-level tree supports 2 <= P <= 64")
    logp = int(np.ceil(np.log2(a.P)))

    artifact = a.name
    if a.compile:
        compile_out = Path(a.compile_out).resolve()
        compile_out.mkdir(parents=True, exist_ok=True)
        fabric_w, fabric_h = (
            (a.P + 7, 9) if a.simulator else (762, 1172)
        )
        options = (
            f"--arch=wse3 --fabric-dims={fabric_w},{fabric_h} "
            f"--fabric-offsets=4,4 --params=P:{a.P},LOGP:{logp},M:{a.M} "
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
        ap.error("provide --name or --compile")

    base = read_sift(a.P * S)
    query = np.load(QUERY, mmap_mode="r")[a.qidx]
    dist = np.einsum("ij,ij->i", base - query, base - query).astype(np.float32)
    ids = np.arange(a.P * S, dtype=np.float32)
    out_d = dist.reshape(a.P, S)
    out_id = ids.reshape(a.P, S)
    order = np.argsort(dist, kind="stable")
    count = min(a.M, a.P * S)
    ref_d = dist[order[:count]]
    ref_id = ids[order[:count]].astype(np.int64)

    with SdkRuntime(
        artifact,
        simulator=a.simulator,
        disable_version_check=True,
    ) as runtime:
        h2d_f32_row(runtime, "out_d", out_d, a.P, S)
        h2d_f32_row(runtime, "out_id", out_id, a.P, S)
        runtime.call("compute", [], nonblock=False)
        rmbuf = d2h_f32_pe(runtime, "rmbuf", 0, 0, 2 * a.M)
        t0 = timestamp(runtime, "ts0", 0, 0)
        troot = timestamp(runtime, "ts_root", 0, 0)

    dev_d = rmbuf[:a.M].astype(np.float64)
    dev_id = np.rint(rmbuf[a.M:2 * a.M]).astype(np.int64)
    dev_order = np.argsort(dev_d, kind="stable")[:count]
    dev_d = dev_d[dev_order]
    dev_id = dev_id[dev_order]
    out = {
        "mode": "simulator" if a.simulator else "REAL_CS3",
        "kernel": "tree_one_axis",
        "dataset": "SIFT1M",
        "P": a.P,
        "M": a.M,
        "qidx": a.qidx,
        "levels": logp,
        "real_candidates": a.P * S,
        "PASS": bool(
            dev_id.tolist() == ref_id.tolist()
            and np.allclose(dev_d, ref_d, rtol=1e-4, atol=1e-2)
        ),
        "id_sequence_ok": bool(dev_id.tolist() == ref_id.tolist()),
        "dists_close": bool(
            np.allclose(dev_d, ref_d, rtol=1e-4, atol=1e-2)
        ),
        "tree_drain_cyc": u48(troot) - u48(t0),
        "dev_top6": [
            [round(float(dev_d[i]), 4), int(dev_id[i])]
            for i in range(min(6, count))
        ],
        "ref_top6": [
            [round(float(ref_d[i]), 4), int(ref_id[i])]
            for i in range(min(6, count))
        ],
    }
    print("RESULT " + json.dumps(out), flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
