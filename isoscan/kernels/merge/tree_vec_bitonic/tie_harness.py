#!/usr/bin/env cs_python
"""Tie/duplicate-dist correctness test for the VECTORIZED bitonic tree merge.
Crafts candidates with MANY exact duplicate dist values (and duplicate across PEs)
so tie-breaking is exercised. Verifies root top-M ids+dists EXACTLY match numpy
top-k with stable (lower-id-first) tie-break.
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

    rng = np.random.default_rng(1234 + P * 17 + M)
    # HEAVY ties: draw dist from a SMALL set of exact values -> many exact duplicates,
    # including duplicates that span different PEs (so the tree merge must tie-break).
    pool = np.array([10.0, 10.0, 25.5, 25.5, 25.5, 100.0, 100.0, 7.0, 7.0, 512.0, 3.0, 3.0],
                    dtype=np.float32)
    dist = rng.choice(pool, size=total).astype(np.float32)
    ids = np.arange(total, dtype=np.float32)

    out_d = dist.reshape(P, S)
    out_id = ids.reshape(P, S)

    # numpy reference: stable sort by dist -> ties broken by original index (== id)
    order = np.argsort(dist, kind="stable")
    ref_d = dist[order]; ref_id = ids[order].astype(np.int64)
    kk = min(M, total)

    r = SdkRuntime(a.name)
    r.load(); r.run()
    h2d_f32_row(r, "out_d", out_d, P, S)
    h2d_f32_row(r, "out_id", out_id, P, S)
    r.launch("compute", nonblock=False)
    rmbuf = d2h_f32_pe(r, "rmbuf", 0, 0, 2 * M).astype(np.float64)
    r.stop()

    dev_d = rmbuf[:M]; dev_id = np.rint(rmbuf[M:2 * M]).astype(np.int64)
    # stable resort (matches how numpy ref is built)
    dord = np.argsort(dev_d, kind="stable")
    dev_d_s = dev_d[dord][:kk]; dev_id_s = dev_id[dord][:kk]
    ref_d_k = ref_d[:kk]; ref_id_k = ref_id[:kk]

    ids_set_ok = bool(set(dev_id_s.tolist()) == set(ref_id_k.tolist()))
    id_seq_ok = bool(dev_id_s.tolist() == ref_id_k.tolist())
    d_close = bool(np.allclose(dev_d_s, ref_d_k, rtol=0, atol=0))  # EXACT dists
    n_ties = int(total - len(np.unique(dist)))
    PASS = bool(ids_set_ok and id_seq_ok and d_close)

    out = {
        "test": "TIE", "P": P, "M": M, "total": total, "n_duplicate_dists": n_ties,
        "PASS": PASS, "ids_set_ok": ids_set_ok, "id_sequence_ok_EXACT": id_seq_ok,
        "dists_exact": d_close,
        "dev_top": [[float(dev_d_s[i]), int(dev_id_s[i])] for i in range(min(kk, 12))],
        "ref_top": [[float(ref_d_k[i]), int(ref_id_k[i])] for i in range(min(kk, 12))],
    }
    print("TIE_RESULT " + json.dumps(out))


if __name__ == "__main__":
    main()
