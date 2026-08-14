#!/usr/bin/env cs_python
"""Isolated TREE (recursive-halving) row top-M merge eval.
Single row of width P (height 1), S=2 synthetic candidates/PE. log2(P) merge
levels reduce to root px=0. Verifies root top-M vs numpy top-M of all P*S
candidates; reports tree-merge drain latency (root ts_root - ts0).
"""
import argparse, json
import numpy as np
from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType, MemcpyOrder
from cerebras.sdk.sdk_utils import memcpy_view

RM = MemcpyOrder.ROW_MAJOR
U16 = MemcpyDataType.MEMCPY_16BIT
U32 = MemcpyDataType.MEMCPY_32BIT
S = 2


def u48(w): return int(w[0]) + (int(w[1]) << 16) + (int(w[2]) << 32)


def h2d_f32_row(r, name, arr, w, epe):
    r.memcpy_h2d(r.get_id(name), arr.astype(np.float32).view(np.uint32).reshape(-1),
                 0, 0, w, 1, epe, streaming=False, data_type=U32, order=RM, nonblock=False)
def d2h_f32_pe(r, name, x, y, n):
    o = np.zeros(n, np.uint32)
    r.memcpy_d2h(o, r.get_id(name), x, y, 1, 1, n, streaming=False, data_type=U32, order=RM, nonblock=False)
    return memcpy_view(o, np.dtype(np.float32))
def ts_pe(r, name, x, y):
    o = np.zeros(3, np.uint32)
    r.memcpy_d2h(o, r.get_id(name), x, y, 1, 1, 3, streaming=False, data_type=U16, order=RM, nonblock=False)
    return memcpy_view(o, np.dtype(np.uint16))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--P", type=int, required=True)
    ap.add_argument("--M", type=int, required=True)
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    P, M = a.P, a.M
    total = P * S

    rng = np.random.default_rng(80808 + P * 131 + M)
    dist = rng.uniform(0.0, 1000.0, size=total).astype(np.float32)
    dist = dist + np.arange(total, dtype=np.float32) * np.float32(1e-4)
    ids = np.arange(total, dtype=np.float32)

    out_d = dist.reshape(P, S)
    out_id = ids.reshape(P, S)

    order = np.argsort(dist, kind="stable")
    ref_d = dist[order]; ref_id = ids[order].astype(np.int64)
    kk = min(M, total)

    r = SdkRuntime(a.name)
    r.load(); r.run()
    h2d_f32_row(r, "out_d", out_d, P, S)
    h2d_f32_row(r, "out_id", out_id, P, S)
    r.launch("compute", nonblock=False)

    rmbuf = d2h_f32_pe(r, "rmbuf", 0, 0, 2 * M).astype(np.float64)
    t0 = ts_pe(r, "ts0", 0, 0); troot = ts_pe(r, "ts_root", 0, 0)
    r.stop()

    dev_d = rmbuf[:M]; dev_id = np.rint(rmbuf[M:2 * M]).astype(np.int64)
    dord = np.argsort(dev_d, kind="stable")
    dev_d_s = dev_d[dord][:kk]; dev_id_s = dev_id[dord][:kk]
    ref_d_k = ref_d[:kk]; ref_id_k = ref_id[:kk]
    ids_ok = bool(set(dev_id_s.tolist()) == set(ref_id_k.tolist()))
    id_seq_ok = bool(dev_id_s.tolist() == ref_id_k.tolist())
    d_close = bool(np.allclose(dev_d_s, ref_d_k, rtol=1e-4, atol=1e-2))
    PASS = bool(ids_ok and id_seq_ok and d_close)

    drain = u48(troot) - u48(t0)
    import math
    out = {
        "kernel": "tree", "P": P, "M": M, "width": P, "levels": int(math.ceil(math.log2(P))), "total_candidates": total,
        "PASS": PASS, "ids_set_ok": ids_ok, "id_sequence_ok": id_seq_ok, "dists_close": d_close,
        "tree_drain_cyc": drain,
        "dev_top6": [[round(float(dev_d_s[i]), 4), int(dev_id_s[i])] for i in range(min(kk, 6))],
        "ref_top6": [[round(float(ref_d_k[i]), 4), int(ref_id_k[i])] for i in range(min(kk, 6))],
    }
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main()
