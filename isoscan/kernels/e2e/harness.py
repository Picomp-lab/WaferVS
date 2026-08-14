#!/usr/bin/env cs_python
"""End-to-end multi-PE precision-cascade eval harness.

Scatters P*P*N vectors onto a P x P mesh (PE (px,py) owns global ids
[(py*P+px)*N : +N]), a single shared query is multicast in on the fabric, each PE
runs the full cascade (L0+L1), row+col systolic top-M merge yields the global
top-M at the SE corner. Validates vs a numpy reference of the SAME cascade and
reports the pipeline-latency breakdown measured at the corner (critical path).
"""
import argparse, json
import numpy as np
from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType, MemcpyOrder
from cerebras.sdk.sdk_utils import memcpy_view

RM = MemcpyOrder.ROW_MAJOR
U16 = MemcpyDataType.MEMCPY_16BIT
U32 = MemcpyDataType.MEMCPY_32BIT
W = 8; T = 8; S = 2
A_AFF = np.float32(0.015625); C_AFF = np.float32(-1.0)
QW = 164


def u48(w): return int(w[0]) + (int(w[1]) << 16) + (int(w[2]) << 32)
def pc16(x): return np.array([bin(int(v)).count("1") for v in x.reshape(-1)], dtype=np.int64).reshape(x.shape)


def h2d_u16_grid(r, name, arr, w, h, epe):
    r.memcpy_h2d(r.get_id(name), arr.reshape(-1).astype(np.uint32), 0, 0, w, h, epe,
                 streaming=False, data_type=U16, order=RM, nonblock=False)
def h2d_f16_grid(r, name, arr, w, h, epe):
    h2d_u16_grid(r, name, arr.astype(np.float16).view(np.uint16), w, h, epe)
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


def gen(Mtot):
    rng = np.random.default_rng(20260703)
    d = {}
    d["sign"] = rng.integers(0, 1 << 16, size=(Mtot, W), dtype=np.uint16)
    nib = rng.integers(0, 16, size=(Mtot, 128), dtype=np.uint16)
    int4 = np.zeros((Mtot, 32), dtype=np.uint16)
    for k in range(4): int4 |= (nib[:, k::4] << (4 * k))
    d["nib"] = nib; d["int4"] = int4
    d["norm"] = rng.uniform(0.5, 2.0, size=Mtot).astype(np.float16)
    d["inv_ip"] = rng.uniform(0.5, 1.5, size=Mtot).astype(np.float16)
    d["sq_norm"] = rng.uniform(0.5, 4.0, size=Mtot).astype(np.float16)
    d["scale"] = rng.uniform(0.05, 0.25, size=Mtot).astype(np.float16)
    # shared query
    d["qp"] = rng.integers(0, 1 << 16, size=(4, W), dtype=np.uint16)
    d["q_rot"] = rng.uniform(-1.0, 1.0, size=128).astype(np.float16)
    d["qnorm"] = np.float32(1.3); d["q_scale"] = np.float32(0.11); d["q_sq_norm"] = np.float32(60.0)
    d["scal"] = np.array([2.0 * d["qnorm"], d["q_scale"], d["q_sq_norm"], 0.0], dtype=np.float32)
    return d


def numpy_ref(d, P, N):
    """Replicate the exact multi-PE cascade -> pool of s=2 per PE -> global top-M."""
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
        topt = np.argsort(d0L, kind="stable")[:T]      # local indices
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--P", type=int, default=4)
    ap.add_argument("--N", type=int, default=256)
    ap.add_argument("--M", type=int, default=8)
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    P, N, M = a.P, a.N, a.M
    Mtot = P * P * N
    d = gen(Mtot)
    ref_d, ref_id = numpy_ref(d, P, N)   # sorted ascending pool

    # per-PE ordered arrays (L = py*P+px)
    def per_pe(arr):  # arr shape (Mtot, k) -> (P*P, N*k) grouped by L
        k = arr.shape[1]
        return arr.reshape(P * P, N * k)
    # sign uploaded LANE-MAJOR to match pe.csl's contiguous lane-reduce (sign[j*N+i]):
    # [L][vec][lane] -> [L][lane][vec].  (A stale vector-major upload here silently
    # breaks L0 — same class as the multi-PE silicon bug; kernel reads lane-major.)
    sign_g = d["sign"].reshape(P * P, N, W).transpose(0, 2, 1).reshape(P * P, N * W)
    int4_g = per_pe(d["int4"])
    gvec = (d["norm"].astype(np.float32) * d["inv_ip"].astype(np.float32)).reshape(P * P, N)
    norm2 = (d["norm"].astype(np.float32) ** 2).reshape(P * P, N)
    sqn_g = d["sq_norm"].reshape(P * P, N)
    scale_g = d["scale"].reshape(P * P, N)
    # query packet: 32 qp + 4 scal + 128 qrot, tiled to col px=0 (P rows)
    qpkt = np.concatenate([d["qp"].reshape(-1).astype(np.float32),
                           d["scal"].astype(np.float32),
                           d["q_rot"].astype(np.float32)])
    assert qpkt.size == QW
    qpkt_col = np.tile(qpkt, (P, 1))     # (P, QW) for w=1,h=P

    r = SdkRuntime(a.name)
    r.load(); r.run()
    h2d_u16_grid(r, "sign", sign_g, P, P, N * W)
    h2d_u16_grid(r, "int4", int4_g, P, P, N * 32)
    h2d_f32_grid(r, "gvec", gvec, P, P, N)
    h2d_f32_grid(r, "norm2", norm2, P, P, N)
    h2d_f16_grid(r, "sq_norm", sqn_g, P, P, N)
    h2d_f16_grid(r, "scale", scale_g, P, P, N)
    # qpkt -> column px=0 only (w=1, h=P)
    r.memcpy_h2d(r.get_id("qpkt"), qpkt_col.astype(np.float32).view(np.uint32).reshape(-1),
                 0, 0, 1, P, QW, streaming=False, data_type=U32, order=RM, nonblock=False)
    r.launch("compute", nonblock=False)

    cx, cy = P - 1, P - 1                 # SE corner
    # DEBUG: per-PE emitted top-s and row buffers
    dbg = {}
    for py in range(P):
        for px in range(P):
            L = py * P + px
            oi = d2h_f32_pe(r, "out_id", px, py, S).astype(np.float64)
            od = d2h_f32_pe(r, "out_d", px, py, S).astype(np.float64)
            dbg[L] = (np.rint(oi).astype(int).tolist(), [round(float(x), 4) for x in od])
    # deep debug for PE (0,0): rawi, d0, cand_i
    def d2h_i16_pe(name, x, y, n):
        o = np.zeros(n, np.uint32)
        r.memcpy_d2h(o, r.get_id(name), x, y, 1, 1, n, streaming=False, data_type=U16, order=RM, nonblock=False)
        return memcpy_view(o, np.dtype(np.uint16)).astype(np.int16)
    rawi00 = d2h_i16_pe("rawi", 0, 0, N).astype(np.int64)
    d000 = d2h_f32_pe(r, "d0", 0, 0, N).astype(np.float64)
    candi00 = d2h_i16_pe("cand_i", 0, 0, T).astype(np.int64)
    cmbuf = d2h_f32_pe(r, "cmbuf", cx, cy, 2 * M).astype(np.float64)
    t0 = ts_pe(r, "ts0", cx, cy); tq = ts_pe(r, "ts_q", cx, cy)
    tc = ts_pe(r, "ts_casc", cx, cy); tr = ts_pe(r, "ts_row", cx, cy)
    tcol = ts_pe(r, "ts_col", cx, cy)
    # also read a per-PE cascade sample from a mid PE for the isolated cascade cost
    t0m = ts_pe(r, "ts0", 0, 0); tqm = ts_pe(r, "ts_q", 0, 0); tcm = ts_pe(r, "ts_casc", 0, 0)
    r.stop()

    dev_d = cmbuf[:M]; dev_id = np.rint(cmbuf[M:2 * M]).astype(np.int64)

    ref_d_k = ref_d[:M]; ref_id_k = ref_id[:M]
    ids_ok = set(dev_id.tolist()) == set(ref_id_k.tolist())
    # sorted-by-dist comparison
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
        "P": P, "N_pe": N, "M": M, "k_demo": M, "mesh": f"{P}x{P}", "Mtot_vectors": Mtot,
        "PASS": PASS, "ids_set_ok": bool(ids_ok), "dists_close": d_close, "id_sequence_ok": id_seq_ok,
        "pipeline_latency_cyc": e2e,
        "breakdown_cyc": {
            "multicast_fill": fill, "per_PE_cascade": casc,
            "row_merge": row, "col_merge_plus_drain": col,
        },
        "per_PE_cascade_midPE_cyc": casc_mid,
        "dev_top": [[round(float(dev_d[dord][i]), 4), int(dev_id[dord][i])] for i in range(min(M, 6))],
        "ref_top": [[round(float(ref_d_k[i]), 4), int(ref_id_k[i])] for i in range(min(M, 6))],
    }
    print("RESULT " + json.dumps(out))
    # DEBUG per-PE emitted top-s vs numpy
    print("DEBUG per-PE emitted (id,dist):")
    for L in sorted(dbg):
        print(f"  L{L}: dev={dbg[L]}")
    # PE(0,0) rawi/d0/cand_i vs numpy
    rawi_ref0 = np.zeros(N, dtype=np.int64)
    for b in range(4):
        rawi_ref0 += (1 << b) * pc16(d["sign"][:N] & d["qp"][b:b + 1, :]).sum(axis=1)
    rf = rawi_ref0.astype(np.float32); ip = A_AFF * rf + C_AFF
    nm = d["norm"][:N].astype(np.float32); gg = nm * d["inv_ip"][:N].astype(np.float32)
    d0ref0 = (nm * nm - d["scal"][0] * gg * ip).astype(np.float64)
    print("PE00 rawi exact:", bool(np.array_equal(rawi00, rawi_ref0)),
          " first mismatch idx:", None if np.array_equal(rawi00, rawi_ref0) else int(np.argmax(rawi00 != rawi_ref0)))
    print("PE00 d0 maxabsdiff:", float(np.max(np.abs(d000 - d0ref0))))
    print("PE00 dev cand_i:", sorted(candi00.tolist()), " ref topt:", sorted(np.argsort(d0ref0, kind='stable')[:T].tolist()))
    print("PE00 dev d0[206]:", round(float(d000[206]), 5), " ref d0[206]:", round(float(d0ref0[206]), 5),
          " dev d0[179]:", round(float(d000[179]), 5), " ref d0[179]:", round(float(d0ref0[179]), 5))


if __name__ == "__main__":
    main()
