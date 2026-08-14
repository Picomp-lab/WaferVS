#!/usr/bin/env cs_python
"""SIFT1M real-data harness for the e2e precision-cascade kernel.

Reuses the ALREADY-COMPILED kernel binary (out_pP_N256_M8). Only the DATA is
swapped: instead of RNG (gen()), we derive real sign/int4/norm/scale codes from a
real SIFT1M base slice via the same rotation+quantization pipeline as pcvs_ref.py,
and a real SIFT1M query packet. numpy_ref MIRRORS the kernel arithmetic exactly, so
correctness = (kernel top-M == numpy_ref top-M) on the real slice. We also record
the pipeline latency (and per-PE cascade) to probe data-dependent jitter across
queries (the streaming top-t insertion is the only data-dependent branch).

Everything except gen_real() is copied verbatim from the measured harness.py.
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

SIFT_DIR = "/home/caesar/workspace/MAESTRO-CS/data/sift1m/sift"
STAGE_DIR = "/home/caesar/.tmp/sift_jitter_eval"   # bound inside SDK container
D = 128
SEED_ROT = 1234
SCALE = np.float32(1.0 / 32.0)   # global scale so all f16 codes stay in range


def u48(w): return int(w[0]) + (int(w[1]) << 16) + (int(w[2]) << 32)
def pc16(x): return np.array([bin(int(v)).count("1") for v in x.reshape(-1)], dtype=np.int64).reshape(x.shape)


def read_vecs(fn, dt):
    x = np.fromfile(fn, dtype=dt)
    d = x.view(np.int32)[0]
    return x.reshape(-1, d + 1)[:, 1:]


def _rotation():
    rng = np.random.default_rng(SEED_ROT)
    G = rng.standard_normal((D, D)).astype(np.float64)
    Q_, Rr = np.linalg.qr(G)
    Q_ = Q_ * np.sign(np.diag(Rr))
    return Q_.astype(np.float32)


def _pack_bits(bitmat):
    # bitmat: (n,128) uint16 in {0,1} -> (n,8) uint16, dim d at word d//16 bit d%16
    n = bitmat.shape[0]
    out = np.zeros((n, W), np.uint16)
    for dim in range(128):
        out[:, dim // 16] |= (bitmat[:, dim].astype(np.uint16) << (dim % 16))
    return out


def gen_real(Mtot, qidx):
    """Real SIFT1M-derived codes for the first Mtot base vectors + query qidx.
    Returns the SAME dict schema as harness.gen()."""
    base = np.load(f"{STAGE_DIR}/base16384.npy")[:Mtot].astype(np.float32)
    query = np.load(f"{STAGE_DIR}/query.npy")
    R = _rotation()
    obase = (base @ R) * SCALE                       # (Mtot,128) rotated+scaled base
    oq = (query[qidx].astype(np.float32) @ R) * SCALE  # (128,) rotated+scaled query
    d = {}

    # ---- L0 sign code (RaBitQ-style 1-bit): bit=1 where o'>=0 ----
    b = (obase >= 0).astype(np.uint16)               # (Mtot,128)
    d["sign"] = _pack_bits(b)

    # ---- L0 query bit-planes (B1=4 uniform quant, 0..15) ----
    lo = oq.min(); hi = oq.max(); sc = (hi - lo) / 15.0
    qv = np.clip(np.rint((oq - lo) / (sc + 1e-30)), 0, 15).astype(np.uint16)  # (128,)
    qp = np.zeros((4, W), np.uint16)
    for p in range(4):
        planebit = ((qv >> p) & 1).astype(np.uint16)   # (128,)
        for dim in range(128):
            qp[p, dim // 16] |= (planebit[dim] << (dim % 16))
    d["qp"] = qp

    # ---- L0 norms / affine coeff : gvec = norm*inv_ip = cvec = ||o'||^2/||o'||_1 ----
    norm = np.linalg.norm(obase, axis=1).astype(np.float32)      # ||o'||
    l1 = np.abs(obase).sum(axis=1).astype(np.float32)
    cvec = norm * norm / (l1 + 1e-30)
    d["norm"] = norm.astype(np.float16)
    d["inv_ip"] = (cvec / (norm + 1e-30)).astype(np.float16)     # -> gvec=norm*inv_ip=cvec

    # ---- L1 int4 refine codes (per-vector uniform, 16 levels) ----
    omin = obase.min(axis=1, keepdims=True)
    omax = obase.max(axis=1, keepdims=True)
    step = (omax - omin) / 15.0
    codes = np.clip(np.rint((obase - omin) / (step + 1e-30)), 0, 15).astype(np.uint16)  # (Mtot,128)
    d["nib"] = codes
    int4 = np.zeros((Mtot, 32), np.uint16)
    for k in range(4):
        int4 |= (codes[:, k::4] << (4 * k))
    d["int4"] = int4
    O1 = omin + codes.astype(np.float32) * step
    d["sq_norm"] = np.einsum('ij,ij->i', O1, O1).astype(np.float16)   # ||dequant||^2
    d["scale"] = step[:, 0].astype(np.float16)                        # int4 step

    # ---- query L1 fields ----
    d["q_rot"] = oq.astype(np.float16)                               # rotated query
    qnorm = float(np.linalg.norm(oq))
    d["qnorm"] = np.float32(qnorm)
    d["q_scale"] = np.float32(1.0)
    d["q_sq_norm"] = np.float32(qnorm * qnorm)
    d["scal"] = np.array([2.0 * d["qnorm"], d["q_scale"], d["q_sq_norm"], 0.0], dtype=np.float32)

    # sanity: no f16 overflow / nan
    for kk in ("norm", "inv_ip", "sq_norm", "scale", "q_rot"):
        v = d[kk].astype(np.float32)
        assert np.isfinite(v).all(), f"{kk} not finite"
        assert np.abs(v).max() < 65000.0, f"{kk} overflow f16: {np.abs(v).max()}"
    return d


# ===== everything below copied verbatim from harness.py =====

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


def numpy_ref(d, P, N, planes=4):
    Mtot = P * P * N
    qp = d["qp"]
    rawi = np.zeros(Mtot, dtype=np.int64)
    for b in range(planes):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--P", type=int, default=4)
    ap.add_argument("--N", type=int, default=256)
    ap.add_argument("--M", type=int, default=8)
    ap.add_argument("--qidx", type=int, default=0)
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    P, N, M = a.P, a.N, a.M
    Mtot = P * P * N
    d = gen_real(Mtot, a.qidx)
    ref_d, ref_id = numpy_ref(d, P, N)

    def per_pe(arr):
        k = arr.shape[1]
        return arr.reshape(P * P, N * k)
    sign_g = per_pe(d["sign"])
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

    r = SdkRuntime(a.name)
    r.load(); r.run()
    h2d_u16_grid(r, "sign", sign_g, P, P, N * W)
    h2d_u16_grid(r, "int4", int4_g, P, P, N * 32)
    h2d_f32_grid(r, "gvec", gvec, P, P, N)
    h2d_f32_grid(r, "norm2", norm2, P, P, N)
    h2d_f16_grid(r, "sq_norm", sqn_g, P, P, N)
    h2d_f16_grid(r, "scale", scale_g, P, P, N)
    r.memcpy_h2d(r.get_id("qpkt"), qpkt_col.astype(np.float32).view(np.uint32).reshape(-1),
                 0, 0, 1, P, QW, streaming=False, data_type=U32, order=RM, nonblock=False)
    r.launch("compute", nonblock=False)

    cx, cy = P - 1, P - 1
    cmbuf = d2h_f32_pe(r, "cmbuf", cx, cy, 2 * M).astype(np.float64)
    t0 = ts_pe(r, "ts0", cx, cy); tq = ts_pe(r, "ts_q", cx, cy)
    tc = ts_pe(r, "ts_casc", cx, cy); tr = ts_pe(r, "ts_row", cx, cy)
    tcol = ts_pe(r, "ts_col", cx, cy)
    t0m = ts_pe(r, "ts0", 0, 0); tqm = ts_pe(r, "ts_q", 0, 0); tcm = ts_pe(r, "ts_casc", 0, 0)
    r.stop()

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
        "P": P, "N_pe": N, "M": M, "qidx": a.qidx, "mesh": f"{P}x{P}", "Mtot_vectors": Mtot,
        "PASS": PASS, "ids_set_ok": bool(ids_ok), "dists_close": d_close, "id_sequence_ok": id_seq_ok,
        "pipeline_latency_cyc": e2e,
        "breakdown_cyc": {"multicast_fill": fill, "per_PE_cascade": casc,
                          "row_merge": row, "col_merge_plus_drain": col},
        "per_PE_cascade_corner_cyc": casc,
        "per_PE_cascade_midPE_cyc": casc_mid,
        "dev_top": [[round(float(dev_d[dord][i]), 4), int(dev_id[dord][i])] for i in range(min(M, 6))],
        "ref_top": [[round(float(ref_d_k[i]), 4), int(ref_id_k[i])] for i in range(min(M, 6))],
    }
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main()
