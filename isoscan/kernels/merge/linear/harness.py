#!/usr/bin/env cs_python
"""Isolated LINEAR systolic top-M merge eval.
Feeds synthetic per-PE top-S=2 (dist,id), runs row(EAST)+col(SOUTH) insert-based
merge, reads global top-M at SE corner, verifies vs numpy top-M of all P*P*S
candidates, and reports merge-drain latency (row / col / total) at the corner PE.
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


def h2d_f32_grid(r, name, arr, w, h, epe):
    r.memcpy_h2d(r.get_id(name), arr.astype(np.float32).view(np.uint32).reshape(-1),
                 0, 0, w, h, epe, streaming=False, data_type=U32, order=RM, nonblock=False)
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
    total = P * P * S

    rng = np.random.default_rng(70707 + P * 131 + M)
    dist = rng.uniform(0.0, 1000.0, size=total).astype(np.float32)
    # ensure uniqueness to avoid tie ambiguity
    dist = dist + np.arange(total, dtype=np.float32) * np.float32(1e-4)
    ids = np.arange(total, dtype=np.float32)   # global id = pool index

    # per-PE arrays grouped by L = py*P+px
    out_d = dist.reshape(P * P, S)
    out_id = ids.reshape(P * P, S)

    # numpy reference: global top-M of all candidates
    order = np.argsort(dist, kind="stable")
    ref_d = dist[order]; ref_id = ids[order].astype(np.int64)
    kk = min(M, total)

    r = SdkRuntime(a.name)
    r.load(); r.run()
    h2d_f32_grid(r, "out_d", out_d, P, P, S)
    h2d_f32_grid(r, "out_id", out_id, P, P, S)
    r.launch("compute", nonblock=False)

    cx, cy = P - 1, P - 1
    cmbuf = d2h_f32_pe(r, "cmbuf", cx, cy, 2 * M).astype(np.float64)
    t0 = ts_pe(r, "ts0", cx, cy); tr = ts_pe(r, "ts_row", cx, cy); tcol = ts_pe(r, "ts_col", cx, cy)
    r.stop()

    dev_d = cmbuf[:M]; dev_id = np.rint(cmbuf[M:2 * M]).astype(np.int64)
    dord = np.argsort(dev_d, kind="stable")
    dev_d_s = dev_d[dord][:kk]; dev_id_s = dev_id[dord][:kk]
    ref_d_k = ref_d[:kk]; ref_id_k = ref_id[:kk]
    ids_ok = bool(set(dev_id_s.tolist()) == set(ref_id_k.tolist()))
    id_seq_ok = bool(dev_id_s.tolist() == ref_id_k.tolist())
    d_close = bool(np.allclose(dev_d_s, ref_d_k, rtol=1e-4, atol=1e-2))
    PASS = bool(ids_ok and id_seq_ok and d_close)

    row = u48(tr) - u48(t0)
    col = u48(tcol) - u48(tr)
    tot = u48(tcol) - u48(t0)
    out = {
        "kernel": "linear", "P": P, "M": M, "mesh": f"{P}x{P}", "total_candidates": total,
        "PASS": PASS, "ids_set_ok": ids_ok, "id_sequence_ok": id_seq_ok, "dists_close": d_close,
        "row_drain_cyc": row, "col_drain_cyc": col, "total_drain_cyc": tot,
        "dev_top6": [[round(float(dev_d_s[i]), 4), int(dev_id_s[i])] for i in range(min(kk, 6))],
        "ref_top6": [[round(float(ref_d_k[i]), 4), int(ref_id_k[i])] for i in range(min(kk, 6))],
    }
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main()
