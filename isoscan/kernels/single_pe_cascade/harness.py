#!/usr/bin/env cs_python
"""One kernel per process (sim allows only one SdkRuntime/proc). --stage picks:
  Acore = L0 core only (and16+popcnt)
  Afull = full L0 path (scan+reduce -> affine -> top-t), verify rawi + top-t
  B     = L1 refine + top-s (candidates = deterministic numpy top-t), verify out
Shared deterministic data (seed). Prints one RESULT json line per stage."""
import argparse, json
import numpy as np
from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType, MemcpyOrder
from cerebras.sdk.sdk_utils import memcpy_view

RM = MemcpyOrder.ROW_MAJOR
U16 = MemcpyDataType.MEMCPY_16BIT
U32 = MemcpyDataType.MEMCPY_32BIT
W = 8; T = 8
A_AFF = np.float32(0.015625); C_AFF = np.float32(-1.0)


def u48(w): return int(w[0]) + (int(w[1]) << 16) + (int(w[2]) << 32)
def pc16(x): return np.array([bin(int(v)).count("1") for v in x.reshape(-1)], dtype=np.int64).reshape(x.shape)
def h2d_u16(r, name, arr):
    r.memcpy_h2d(r.get_id(name), arr.reshape(-1).astype(np.uint32), 0, 0, 1, 1, arr.size,
                 streaming=False, data_type=U16, order=RM, nonblock=False)
def h2d_f16(r, name, arr): h2d_u16(r, name, arr.astype(np.float16).view(np.uint16))
def h2d_i16(r, name, arr): h2d_u16(r, name, arr.astype(np.int16).view(np.uint16))
def h2d_f32(r, name, arr):
    r.memcpy_h2d(r.get_id(name), arr.astype(np.float32).view(np.uint32).reshape(-1), 0, 0, 1, 1,
                 arr.size, streaming=False, data_type=U32, order=RM, nonblock=False)
def d2h_u16(r, name, n):
    o = np.zeros(n, np.uint32); r.memcpy_d2h(o, r.get_id(name), 0, 0, 1, 1, n, streaming=False, data_type=U16, order=RM, nonblock=False)
    return memcpy_view(o, np.dtype(np.uint16))
def d2h_i16(r, name, n): return d2h_u16(r, name, n).astype(np.int16)
def d2h_f32(r, name, n):
    o = np.zeros(n, np.uint32); r.memcpy_d2h(o, r.get_id(name), 0, 0, 1, 1, n, streaming=False, data_type=U32, order=RM, nonblock=False)
    return memcpy_view(o, np.dtype(np.float32))
def ts(r, name):
    o = np.zeros(3, np.uint32); r.memcpy_d2h(o, r.get_id(name), 0, 0, 1, 1, 3, streaming=False, data_type=U16, order=RM, nonblock=False)
    return o
def dc(a, b): return u48(memcpy_view(a, np.dtype(np.uint16))) - u48(memcpy_view(b, np.dtype(np.uint16)))


def gen(N):
    rng = np.random.default_rng(20260703)
    d = {}
    d["sign"] = rng.integers(0, 1 << 16, size=(N, W), dtype=np.uint16)
    d["qp"] = rng.integers(0, 1 << 16, size=(4, W), dtype=np.uint16)
    nib = rng.integers(0, 16, size=(N, 128), dtype=np.uint16)
    int4 = np.zeros((N, 32), dtype=np.uint16)
    for k in range(4): int4 |= (nib[:, k::4] << (4 * k))
    d["nib"] = nib; d["int4"] = int4
    d["q_rot"] = rng.uniform(-1.0, 1.0, size=128).astype(np.float16)
    d["norm"] = rng.uniform(0.5, 2.0, size=N).astype(np.float16)
    d["inv_ip"] = rng.uniform(0.5, 1.5, size=N).astype(np.float16)
    d["sq_norm"] = rng.uniform(0.5, 4.0, size=N).astype(np.float16)
    d["scale"] = rng.uniform(0.05, 0.25, size=N).astype(np.float16)
    d["qnorm"] = np.float32(1.3); d["q_scale"] = np.float32(0.11); d["q_sq_norm"] = np.float32(60.0)
    d["scal"] = np.array([2.0 * d["qnorm"], d["q_scale"], d["q_sq_norm"], 0.0], dtype=np.float32)
    return d


def numpy_ref(d, N):
    rawi = np.zeros(N, dtype=np.int64)
    for b in range(4): rawi += (1 << b) * pc16(d["sign"] & d["qp"][b:b+1, :]).sum(axis=1)
    rf = rawi.astype(np.float32); ip = A_AFF * rf + C_AFF
    nm = d["norm"].astype(np.float32); g = nm * d["inv_ip"].astype(np.float32)
    d0 = nm * nm - d["scal"][0] * g * ip
    topt = np.argsort(d0, kind="stable")[:T]
    qr = d["q_rot"].astype(np.float32); d1 = {}
    for ci in topt:
        dot = np.float32(np.dot(d["nib"][ci].astype(np.float32), qr))
        d1[int(ci)] = (d["sq_norm"].astype(np.float32)[ci] + d["q_sq_norm"]
                       - np.float32(2.0) * d["scale"].astype(np.float32)[ci] * d["q_scale"] * dot)
    order = sorted(topt, key=lambda c: d1[int(c)])
    return rawi, topt, [int(order[0]), int(order[1])], [float(d1[int(order[0])]), float(d1[int(order[1])])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=448)
    ap.add_argument("--stage", required=True, choices=["Acore", "Afull", "B"])
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    N = a.N; d = gen(N)
    rawi_ref, topt, ref_oi, ref_od = numpy_ref(d, N)
    out = {"stage": a.stage, "N": N}

    r = SdkRuntime(a.name); r.load(); r.run()
    if a.stage in ("Acore", "Afull"):
        # LANE-MAJOR device layout: device sign[j*N+i] = host sign[i,j]  (transpose).
        h2d_u16(r, "sign", np.ascontiguousarray(d["sign"].T)); h2d_u16(r, "qp", d["qp"])
        gvec = d["norm"].astype(np.float32) * d["inv_ip"].astype(np.float32)
        norm2 = d["norm"].astype(np.float32) ** 2
        h2d_f32(r, "gvec", gvec); h2d_f32(r, "norm2", norm2)
        h2d_f32(r, "scal", d["scal"])
        r.launch("compute", nonblock=False)
        t0, t1, t2, t3 = ts(r, "t0"), ts(r, "t1"), ts(r, "t2"), ts(r, "t3")
        rawi = d2h_u16(r, "rawi", N).astype(np.int64)
        cand_i = d2h_i16(r, "cand_i", T).astype(np.int64)
        d0dev = d2h_f32(r, "d0", N).astype(np.float64)
        r.stop()
        out["L0_scan"] = dc(t1, t0)
        if a.stage == "Afull":
            # ref d0 (fp32)
            rf = rawi_ref.astype(np.float32); ip = A_AFF * rf + C_AFF
            nm = d["norm"].astype(np.float32); g = nm * d["inv_ip"].astype(np.float32)
            d0ref = (nm * nm - d["scal"][0] * g * ip).astype(np.float64)
            out["affine"] = dc(t2, t1); out["top_t"] = dc(t3, t2)
            out["rawi_exact"] = bool(np.array_equal(rawi, rawi_ref))
            out["topt_set"] = bool(set(cand_i.tolist()) == set(int(x) for x in topt))
            out["d0_maxabsdiff"] = float(np.max(np.abs(d0dev - d0ref)))
            out["d0_dev_head"] = [round(x, 3) for x in d0dev[:4].tolist()]
            out["d0_ref_head"] = [round(x, 3) for x in d0ref[:4].tolist()]
            out["device_topt"] = sorted(cand_i.tolist()); out["ref_topt"] = sorted(int(x) for x in topt)
    else:  # B
        h2d_u16(r, "int4", d["int4"])
        # plane-major q_rot as f32: qrotpm[k*32 + w] = q_rot[4*w + k]
        qr = d["q_rot"].astype(np.float32)
        qrotpm = np.zeros(128, dtype=np.float32)
        for k in range(4):
            for w in range(32):
                qrotpm[k*32 + w] = qr[4*w + k]
        h2d_f32(r, "q_rot", qrotpm)
        h2d_f16(r, "sq_norm", d["sq_norm"]); h2d_f16(r, "scale", d["scale"])
        h2d_f32(r, "scal", d["scal"])
        h2d_i16(r, "cand_i", topt.astype(np.int16))   # candidates = numpy top-t
        r.launch("compute", nonblock=False)
        t3, t4 = ts(r, "t3"), ts(r, "t4")
        out_i = d2h_i16(r, "out_i", 2).astype(np.int64)
        out_d = d2h_f32(r, "out_d", 2).astype(np.float64)
        r.stop()
        out["L1_tops"] = dc(t4, t3)
        out["out_i_ok"] = bool(out_i.tolist() == ref_oi)
        out["out_d_close"] = bool(np.allclose(out_d, ref_od, rtol=2e-3, atol=1e-2))
        out["device_out_i"] = out_i.tolist(); out["ref_out_i"] = ref_oi
        out["device_out_d"] = [round(x, 4) for x in out_d.tolist()]; out["ref_out_d"] = [round(x, 4) for x in ref_od]

    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main()
