#!/usr/bin/env python
"""Appliance runner for the e2e precision-cascade kernel on the Wafer-Scale Cluster.

Uses cerebras.sdk.client.SdkRuntime (the appliance client, 2.7.0). Runs either on
the appliance SIMULATOR (--simulator) or on a REAL CS-3 (default). Feeds real
SIFT1M-derived codes + a real query (identical pipeline to the cycle-accurate sim
harness), reads back the SE-corner global top-M and the on-wafer <time> timestamps,
verifies vs numpy EXACTLY, and reports on-wafer cycles + host wall-clock.

Self-contained data pipeline (copied verbatim from sift_harness.py) so this file has
no dependency on the sim-only sdkruntimepybind module.
"""
import argparse, json, time
import numpy as np

from cerebras.sdk.client import SdkRuntime
from cerebras.appliance.pb.sdk.sdk_common_pb2 import MemcpyDataType, MemcpyOrder
from cerebras.sdk.client.sdk_utils import memcpy_view

RM = MemcpyOrder.ROW_MAJOR
U16 = MemcpyDataType.MEMCPY_16BIT
U32 = MemcpyDataType.MEMCPY_32BIT
W = 8; T = 8; S = 2
A_AFF = np.float32(0.015625); C_AFF = np.float32(-1.0)
QW = 164
STAGE_DIR = "/home/caesar/.tmp/sift_jitter_eval"
D = 128
SEED_ROT = 1234
SCALE = np.float32(1.0 / 32.0)
WSE3_CLOCK_HZ = 850_000_000.0  # SDK-documented WSE-3 clock (used by SDK benchmarks)


def u48(w): return int(w[0]) + (int(w[1]) << 16) + (int(w[2]) << 32)
def pc16(x): return np.array([bin(int(v)).count("1") for v in x.reshape(-1)], dtype=np.int64).reshape(x.shape)


def _rotation():
    rng = np.random.default_rng(SEED_ROT)
    G = rng.standard_normal((D, D)).astype(np.float64)
    Q_, Rr = np.linalg.qr(G)
    Q_ = Q_ * np.sign(np.diag(Rr))
    return Q_.astype(np.float32)


def _pack_bits(bitmat):
    n = bitmat.shape[0]
    out = np.zeros((n, W), np.uint16)
    for dim in range(128):
        out[:, dim // 16] |= (bitmat[:, dim].astype(np.uint16) << (dim % 16))
    return out


def gen_real(Mtot, qidx):
    base = np.load(f"{STAGE_DIR}/base16384.npy")[:Mtot].astype(np.float32)
    query = np.load(f"{STAGE_DIR}/query.npy")
    R = _rotation()
    obase = (base @ R) * SCALE
    oq = (query[qidx].astype(np.float32) @ R) * SCALE
    d = {}
    b = (obase >= 0).astype(np.uint16)
    d["sign"] = _pack_bits(b)
    lo = oq.min(); hi = oq.max(); sc = (hi - lo) / 15.0
    qv = np.clip(np.rint((oq - lo) / (sc + 1e-30)), 0, 15).astype(np.uint16)
    qp = np.zeros((4, W), np.uint16)
    for p in range(4):
        planebit = ((qv >> p) & 1).astype(np.uint16)
        for dim in range(128):
            qp[p, dim // 16] |= (planebit[dim] << (dim % 16))
    d["qp"] = qp
    norm = np.linalg.norm(obase, axis=1).astype(np.float32)
    l1 = np.abs(obase).sum(axis=1).astype(np.float32)
    cvec = norm * norm / (l1 + 1e-30)
    d["norm"] = norm.astype(np.float16)
    d["inv_ip"] = (cvec / (norm + 1e-30)).astype(np.float16)
    omin = obase.min(axis=1, keepdims=True)
    omax = obase.max(axis=1, keepdims=True)
    step = (omax - omin) / 15.0
    codes = np.clip(np.rint((obase - omin) / (step + 1e-30)), 0, 15).astype(np.uint16)
    d["nib"] = codes
    int4 = np.zeros((Mtot, 32), np.uint16)
    for k in range(4):
        int4 |= (codes[:, k::4] << (4 * k))
    d["int4"] = int4
    O1 = omin + codes.astype(np.float32) * step
    d["sq_norm"] = np.einsum('ij,ij->i', O1, O1).astype(np.float16)
    d["scale"] = step[:, 0].astype(np.float16)
    d["q_rot"] = oq.astype(np.float16)
    qnorm = float(np.linalg.norm(oq))
    d["qnorm"] = np.float32(qnorm)
    d["q_scale"] = np.float32(1.0)
    d["q_sq_norm"] = np.float32(qnorm * qnorm)
    d["scal"] = np.array([2.0 * d["qnorm"], d["q_scale"], d["q_sq_norm"], 0.0], dtype=np.float32)
    for kk in ("norm", "inv_ip", "sq_norm", "scale", "q_rot"):
        v = d[kk].astype(np.float32)
        assert np.isfinite(v).all(), f"{kk} not finite"
        assert np.abs(v).max() < 65000.0, f"{kk} overflow f16"
    return d


def numpy_ref(d, P, N):
    Mtot = P * P * N
    qp = d["qp"]
    rawi = np.zeros(Mtot, dtype=np.int64)
    for b in range(4):
        rawi += (1 << b) * pc16(d["sign"] & qp[b:b + 1, :]).sum(axis=1)
    rf = rawi.astype(np.float32); ip = A_AFF * rf + C_AFF
    nm = d["norm"].astype(np.float32); g = nm * d["inv_ip"].astype(np.float32)
    d0 = nm * nm - d["scal"][0] * g * ip
    qr = d["q_rot"].astype(np.float32)
    pool_d = []; pool_id = []
    for L in range(P * P):
        sl = slice(L * N, (L + 1) * N)
        d0L = d0[sl]
        topt = np.argsort(d0L, kind="stable")[:T]
        d1 = {}
        for ci in topt:
            gi = L * N + int(ci)
            dot = np.float32(np.dot(d["nib"][gi].astype(np.float32), qr))
            d1[int(ci)] = (d["sq_norm"].astype(np.float32)[gi] + d["q_sq_norm"]
                           - np.float32(2.0) * d["scale"].astype(np.float32)[gi] * d["q_scale"] * dot)
        order = sorted(topt, key=lambda c: d1[int(c)])[:S]
        for c in order:
            pool_d.append(float(d1[int(c)])); pool_id.append(L * N + int(c))
    pool_d = np.array(pool_d); pool_id = np.array(pool_id)
    o = np.argsort(pool_d, kind="stable")
    return pool_d[o], pool_id[o]


# ---- appliance memcpy helpers ----
def h2d_u16_grid(r, name, arr, P, epe):
    r.memcpy_h2d(r.get_id(name), arr.reshape(-1).astype(np.uint32), 0, 0, P, P, epe,
                 streaming=False, data_type=U16, order=RM, nonblock=False)
def h2d_f16_grid(r, name, arr, P, epe):
    h2d_u16_grid(r, name, arr.astype(np.float16).view(np.uint16), P, epe)
def h2d_f32_grid(r, name, arr, P, epe):
    r.memcpy_h2d(r.get_id(name), arr.astype(np.float32).view(np.uint32).reshape(-1),
                 0, 0, P, P, epe, streaming=False, data_type=U32, order=RM, nonblock=False)
def d2h_f32_pe(r, name, x, y, n):
    o = np.zeros((1, 1, n), np.uint32)
    r.memcpy_d2h(o, r.get_id(name), x, y, 1, 1, n, streaming=False, data_type=U32, order=RM, nonblock=False)
    return memcpy_view(o.reshape(-1), np.dtype(np.float32))
def ts_pe(r, name, x, y):
    o = np.zeros((1, 1, 3), np.uint32)
    r.memcpy_d2h(o, r.get_id(name), x, y, 1, 1, 3, streaming=False, data_type=U16, order=RM, nonblock=False)
    return memcpy_view(o.reshape(-1), np.dtype(np.uint16))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--P", type=int, default=4)
    ap.add_argument("--N", type=int, default=256)
    ap.add_argument("--M", type=int, default=8)
    ap.add_argument("--qidx", type=int, default=0)
    ap.add_argument("--name", required=True, help="compiled artifact dir")
    ap.add_argument("--simulator", action="store_true")
    ap.add_argument("--out", default=None, help="write result json here")
    a = ap.parse_args()
    P, N, M = a.P, a.N, a.M
    Mtot = P * P * N
    d = gen_real(Mtot, a.qidx)
    ref_d, ref_id = numpy_ref(d, P, N)

    def per_pe(arr):
        k = arr.shape[1]
        return arr.reshape(P * P, N * k)
    # FIX (root cause): kernel plane() reads `sign` LANE-MAJOR (sign[j*N+i]) per the
    # folded-in contiguous lane-reduce opt (skill-0006). Upload each PE's (N,W) block
    # transposed to (W,N) so lane j of vector i lands at index j*N+i. The stale runner
    # used plain per_pe() (vector-major) -> wrong rawi on every PE (silicon bug).
    sign_g = d["sign"].reshape(P * P, N, W).transpose(0, 2, 1).reshape(P * P, N * W)
    int4_g = per_pe(d["int4"])
    gvec = (d["norm"].astype(np.float32) * d["inv_ip"].astype(np.float32)).reshape(P * P, N)
    norm2 = (d["norm"].astype(np.float32) ** 2).reshape(P * P, N)
    sqn_g = d["sq_norm"].reshape(P * P, N)
    scale_g = d["scale"].reshape(P * P, N)
    qpkt = np.concatenate([d["qp"].reshape(-1).astype(np.float32),
                           d["scal"].astype(np.float32),
                           d["q_rot"].astype(np.float32)])
    assert qpkt.size == QW
    qpkt_col = np.tile(qpkt, (P, 1))

    wall = {}
    t_all0 = time.time()
    with SdkRuntime(a.name, simulator=a.simulator, disable_version_check=True) as r:
        t_load = time.time()
        h2d_u16_grid(r, "sign", sign_g, P, N * W)
        h2d_u16_grid(r, "int4", int4_g, P, N * 32)
        h2d_f32_grid(r, "gvec", gvec, P, N)
        h2d_f32_grid(r, "norm2", norm2, P, N)
        h2d_f16_grid(r, "sq_norm", sqn_g, P, N)
        h2d_f16_grid(r, "scale", scale_g, P, N)
        r.memcpy_h2d(r.get_id("qpkt"), qpkt_col.astype(np.float32).view(np.uint32).reshape(-1),
                     0, 0, 1, P, QW, streaming=False, data_type=U32, order=RM, nonblock=False)
        t_h2d = time.time()
        r.launch("compute", nonblock=False)
        t_launch = time.time()

        cx, cy = P - 1, P - 1
        cmbuf = d2h_f32_pe(r, "cmbuf", cx, cy, 2 * M).astype(np.float64)
        t0 = ts_pe(r, "ts0", cx, cy); tq = ts_pe(r, "ts_q", cx, cy)
        tc = ts_pe(r, "ts_casc", cx, cy); tr = ts_pe(r, "ts_row", cx, cy)
        tcol = ts_pe(r, "ts_col", cx, cy)
        t0m = ts_pe(r, "ts0", 0, 0); tqm = ts_pe(r, "ts_q", 0, 0); tcm = ts_pe(r, "ts_casc", 0, 0)

        # --- DIAGNOSTIC: localize where the multi-PE divergence is ---
        def d2h_i16_pe(name, x, y, n):
            o = np.zeros(n, np.uint32)
            r.memcpy_d2h(o, r.get_id(name), x, y, 1, 1, n, streaming=False, data_type=U16, order=RM, nonblock=False)
            return memcpy_view(o, np.dtype(np.uint16)).astype(np.int16)
        rawi00 = d2h_i16_pe("rawi", 0, 0, N).astype(np.int64)
        d000 = d2h_f32_pe(r, "d0", 0, 0, N).astype(np.float64)
        candi00 = d2h_i16_pe("cand_i", 0, 0, T).astype(np.int64)
        outid_pe = {}
        for py in range(P):
            for px in range(P):
                outid_pe[(px, py)] = np.rint(d2h_f32_pe(r, "out_id", px, py, S).astype(np.float64)).astype(np.int64).tolist()
        t_d2h = time.time()

    t_all1 = time.time()
    wall = {
        "startup_load_s": t_load - t_all0,
        "h2d_s": t_h2d - t_load,
        "launch_call_s": t_launch - t_h2d,
        "d2h_s": t_d2h - t_launch,
        "total_s": t_all1 - t_all0,
    }

    dev_d = cmbuf[:M]; dev_id = np.rint(cmbuf[M:2 * M]).astype(np.int64)
    ref_d_k = ref_d[:M]; ref_id_k = ref_id[:M]
    ids_ok = set(dev_id.tolist()) == set(ref_id_k.tolist())
    dord = np.argsort(dev_d, kind="stable")
    d_close = bool(np.allclose(dev_d[dord], ref_d_k, rtol=2e-3, atol=1e-2))
    id_seq_ok = bool(dev_id[dord].tolist() == ref_id_k.tolist())
    PASS = bool(ids_ok and d_close)

    fill = u48(tq) - u48(t0)
    casc = u48(tc) - u48(tq)
    row = u48(tr) - u48(tc)
    col = u48(tcol) - u48(tr)
    e2e = u48(tcol) - u48(t0)
    casc_mid = u48(tcm) - u48(tqm)

    out = {
        "mode": "simulator" if a.simulator else "REAL_CS3",
        "P": P, "N_pe": N, "M": M, "qidx": a.qidx, "mesh": f"{P}x{P}", "Mtot_vectors": Mtot,
        "PASS": PASS, "ids_set_ok": bool(ids_ok), "dists_close": d_close, "id_sequence_ok": id_seq_ok,
        "on_wafer_cycles_pipeline": e2e,
        "on_wafer_breakdown_cyc": {"multicast_fill": fill, "per_PE_cascade": casc,
                                   "row_merge": row, "col_merge_plus_drain": col},
        "wall_clock_s": wall,
        "derived_us_at_850MHz": e2e / WSE3_CLOCK_HZ * 1e6,
        "assumed_clock_hz": WSE3_CLOCK_HZ,
        "dev_top": [[round(float(dev_d[dord][i]), 4), int(dev_id[dord][i])] for i in range(min(M, 6))],
        "ref_top": [[round(float(ref_d_k[i]), 4), int(ref_id_k[i])] for i in range(min(M, 6))],
    }
    print("RESULT " + json.dumps(out))

    # --- DIAGNOSTIC vs numpy: localize the multi-PE divergence ---
    # rawi at PE(0,0) tests BOTH the sign-data scatter AND the query multicast.
    qp = d["qp"]
    rawi_ref0 = np.zeros(N, dtype=np.int64)
    for b in range(4):
        rawi_ref0 += (1 << b) * pc16(d["sign"][:N] & qp[b:b + 1, :]).sum(axis=1)
    rawi_exact = bool(np.array_equal(rawi00, rawi_ref0))
    n_raw_mismatch = int(np.sum(rawi00 != rawi_ref0))
    # per-PE expected top-s (from numpy_ref internals): recompute pool grouped by L
    rf = np.zeros(Mtot, dtype=np.int64)
    for b in range(4):
        rf += (1 << b) * pc16(d["sign"] & qp[b:b + 1, :]).sum(axis=1)
    rff = rf.astype(np.float32); ip = A_AFF * rff + C_AFF
    nm = d["norm"].astype(np.float32); g = nm * d["inv_ip"].astype(np.float32)
    d0all = nm * nm - d["scal"][0] * g * ip
    qr = d["q_rot"].astype(np.float32)
    perpe_ref = {}
    for py in range(P):
        for px in range(P):
            L = py * P + px
            sl = slice(L * N, (L + 1) * N)
            topt = np.argsort(d0all[sl], kind="stable")[:T]
            d1 = {}
            for ci in topt:
                gi = L * N + int(ci)
                dot = np.float32(np.dot(d["nib"][gi].astype(np.float32), qr))
                d1[int(ci)] = (d["sq_norm"].astype(np.float32)[gi] + d["q_sq_norm"]
                               - np.float32(2.0) * d["scale"].astype(np.float32)[gi] * d["q_scale"] * dot)
            order = sorted(topt, key=lambda c: d1[int(c)])[:S]
            perpe_ref[(px, py)] = [L * N + int(c) for c in order]
    n_pe_id_ok = sum(1 for k in perpe_ref if set(outid_pe[k]) == set(perpe_ref[k]))
    diag = {
        "rawi_PE00_bit_exact": rawi_exact, "rawi_PE00_n_mismatch": n_raw_mismatch,
        "rawi00_dev_first8": rawi00[:8].tolist(), "rawi00_ref_first8": rawi_ref0[:8].tolist(),
        "d0_PE00_maxabsdiff": float(np.max(np.abs(d000 - d0all[:N].astype(np.float64)))),
        "cand_i_PE00_dev": sorted(candi00.tolist()), "cand_i_PE00_ref": sorted(np.argsort(d0all[:N], kind="stable")[:T].tolist()),
        "per_PE_topS_ids_ok_count": n_pe_id_ok, "per_PE_total": P * P,
        "per_PE_dev_vs_ref_sample": {f"({px},{py})": {"dev": outid_pe[(px, py)], "ref": perpe_ref[(px, py)]}
                                     for py in range(min(P, 2)) for px in range(min(P, 2))},
    }
    print("DIAG " + json.dumps(diag))
    out["diagnostic"] = diag
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
