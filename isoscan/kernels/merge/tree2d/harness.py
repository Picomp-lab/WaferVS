#!/usr/bin/env cs_python
"""Local cycle-simulator harness for the grouped two-dimensional tree."""

import argparse
import json

import numpy as np
from cerebras.sdk.runtime.sdkruntimepybind import (
    MemcpyDataType,
    MemcpyOrder,
    SdkRuntime,
)
from cerebras.sdk.sdk_utils import memcpy_view


RM = MemcpyOrder.ROW_MAJOR
U16 = MemcpyDataType.MEMCPY_16BIT
U32 = MemcpyDataType.MEMCPY_32BIT
S = 2


def u48(words):
    return int(words[0]) + (int(words[1]) << 16) + (int(words[2]) << 32)


def h2d_grid(runtime, name, array, x, p):
    runtime.memcpy_h2d(
        runtime.get_id(name),
        array.astype(np.float32).view(np.uint32).reshape(-1),
        x,
        0,
        p,
        p,
        S,
        streaming=False,
        data_type=U32,
        order=RM,
        nonblock=False,
    )


def d2h(runtime, name, x, y, count, data_type, dtype):
    out = np.zeros(count, np.uint32)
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
        order=RM,
        nonblock=False,
    )
    return memcpy_view(out, np.dtype(dtype))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--P", type=int, required=True)
    parser.add_argument("--M", type=int, required=True)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()

    total = args.P * args.P * S
    rng = np.random.default_rng(81721 + args.P * 131 + args.M)
    dist = rng.uniform(0.0, 1000.0, total).astype(np.float32)
    dist += np.arange(total, dtype=np.float32) * np.float32(1e-4)
    ids = np.arange(total, dtype=np.float32)
    order = np.argsort(dist, kind="stable")
    count = min(args.M, total)
    ref_d = dist[order[:count]]
    ref_id = ids[order[:count]].astype(np.int64)

    runtime = SdkRuntime(args.name)
    runtime.load()
    runtime.run()
    h2d_grid(runtime, "out_d", dist.reshape(-1, S), 2, args.P)
    h2d_grid(runtime, "out_id", ids.reshape(-1, S), 2, args.P)
    runtime.launch("compute", nonblock=False)
    merged = d2h(runtime, "rmbuf", 0, 0, 2 * args.M, U32, np.float32)
    start = d2h(runtime, "ts0", 0, 0, 3, U16, np.uint16)
    end = d2h(runtime, "ts_root", 0, 0, 3, U16, np.uint16)
    runtime.stop()

    dev_d = merged[:args.M].astype(np.float64)
    dev_id = np.rint(merged[args.M:2 * args.M]).astype(np.int64)
    dev_order = np.argsort(dev_d, kind="stable")[:count]
    dev_d = dev_d[dev_order]
    dev_id = dev_id[dev_order]
    ids_ok = dev_id.tolist() == ref_id.tolist()
    dists_ok = np.allclose(dev_d, ref_d, rtol=1e-4, atol=1e-2)
    result = {
        "mode": "cycle_simulator",
        "kernel": "tree_two_dimensional_grouped",
        "P": args.P,
        "M": args.M,
        "input": "deterministic_synthetic_distances",
        "candidate_count": total,
        "PASS": bool(ids_ok and dists_ok),
        "id_sequence_ok": bool(ids_ok),
        "dists_close": bool(dists_ok),
        "tree_2d_cycles": u48(end) - u48(start),
        "dev_top6": [
            [round(float(dev_d[i]), 4), int(dev_id[i])]
            for i in range(min(6, count))
        ],
        "ref_top6": [
            [round(float(ref_d[i]), 4), int(ref_id[i])]
            for i in range(min(6, count))
        ],
    }
    print("RESULT " + json.dumps(result))


if __name__ == "__main__":
    main()
