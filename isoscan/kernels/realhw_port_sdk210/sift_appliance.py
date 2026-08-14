#!/usr/bin/env python
"""Appliance runner for the e2e precision-cascade kernel on the Wafer-Scale Cluster.

Uses the Cerebras SDK 2.10 appliance client. Runs either on the appliance
SIMULATOR (--simulator) or on a REAL CS-3 (default). Feeds real
SIFT1M-derived codes + a real query (identical pipeline to the cycle-accurate sim
harness), reads back the SE-corner global top-M and the on-wafer <time> timestamps,
verifies vs numpy EXACTLY, and reports on-wafer cycles + host wall-clock.

Self-contained data pipeline (copied verbatim from sift_harness.py) so this file has
no dependency on the sim-only sdkruntimepybind module.
"""
import argparse, json, time
from pathlib import Path
import numpy as np

from cerebras.sdk.client import SdkCompiler, SdkRuntime
from cerebras.appliance.pb.sdk.sdk_common_pb2 import MemcpyDataType, MemcpyOrder
from cerebras.sdk.client.sdk_utils import memcpy_view

RM = MemcpyOrder.ROW_MAJOR
U16 = MemcpyDataType.MEMCPY_16BIT
U32 = MemcpyDataType.MEMCPY_32BIT
W = 8; T = 8; S = 2
A_AFF = np.float32(0.015625); C_AFF = np.float32(-1.0)
QW = 164
STAGE_DIR = "/home/caesar/.tmp/sift_jitter_eval"
SIFT_BASE_FVECS = (
    "/home/caesar/workspace/MAESTRO-CS/data/sift1m/sift/sift_base.fvecs"
)
SIFT_GROUNDTRUTH_IVECS = (
    "/home/caesar/workspace/MAESTRO-CS/data/sift1m/sift/sift_groundtruth.ivecs"
)
D = 128
SEED_ROT = 1234
SCALE = np.float32(1.0 / 32.0)
WSE3_CLOCK_HZ = 850_000_000.0  # SDK-documented WSE-3 clock (used by SDK benchmarks)
KERNEL_SRC = Path(__file__).resolve().parent / "kernel" / "src"
KERNEL_OPT_SRC = Path(__file__).resolve().parent / "kernel_opt" / "src"
KERNEL_OPT_DIM_SRC = Path(__file__).resolve().parent / "kernel_opt_dim" / "src"
POPCOUNT8 = np.unpackbits(
    np.arange(256, dtype=np.uint8)[:, None], axis=1
).sum(axis=1).astype(np.uint16)


def u48(w): return int(w[0]) + (int(w[1]) << 16) + (int(w[2]) << 32)
def pc16(x):
    x = np.asarray(x, dtype=np.uint16)
    return (
        POPCOUNT8[x & 0xFF] + POPCOUNT8[x >> 8]
    ).astype(np.int64, copy=False)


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


def _read_fvecs(path, count):
    path = Path(path)
    row_words = D + 1
    available = path.stat().st_size // (4 * row_words)
    if count > available:
        raise ValueError(f"requested {count} vectors, but {path} has {available}")
    raw = np.memmap(path, dtype=np.int32, mode="r", shape=(available, row_words))
    dims = raw[:count, 0]
    if not np.all(dims == D):
        raise ValueError(f"{path} contains vectors with dimensions other than {D}")
    return raw[:count, 1:].view(np.float32).copy()


def _read_ivec_row(path, row):
    path = Path(path)
    with path.open("rb") as f:
        width = int(np.fromfile(f, dtype=np.int32, count=1)[0])
        row_bytes = 4 * (width + 1)
        f.seek(row * row_bytes)
        record = np.fromfile(f, dtype=np.int32, count=width + 1)
    if record.size != width + 1 or int(record[0]) != width:
        raise ValueError(f"invalid ivecs row {row} in {path}")
    return record[1:].astype(np.int64, copy=False)


def gen_query(query, qidx, rotation=None):
    if rotation is None:
        rotation = _rotation()
    oq = (query[qidx].astype(np.float32) @ rotation) * SCALE
    lo = oq.min()
    hi = oq.max()
    sc = (hi - lo) / 15.0
    qv = np.clip(np.rint((oq - lo) / (sc + 1e-30)), 0, 15).astype(np.uint16)
    qp = np.zeros((4, W), np.uint16)
    for p in range(4):
        planebit = ((qv >> p) & 1).astype(np.uint16)
        for dim in range(D):
            qp[p, dim // 16] |= planebit[dim] << (dim % 16)
    qnorm = float(np.linalg.norm(oq))
    return {
        "qp": qp,
        "q_rot": oq.astype(np.float16),
        "qnorm": np.float32(qnorm),
        "q_scale": np.float32(1.0),
        "q_sq_norm": np.float32(qnorm * qnorm),
        "scal": np.array(
            [2.0 * qnorm, 1.0, qnorm * qnorm, 0.0], dtype=np.float32
        ),
    }


def make_qpkt(query_state):
    qpkt = np.concatenate(
        [
            query_state["qp"].reshape(-1).astype(np.float32),
            query_state["scal"].astype(np.float32),
            query_state["q_rot"].astype(np.float32),
        ]
    )
    assert qpkt.size == QW
    return qpkt


def gen_real(
    Mtot,
    qidx,
    base_fvecs=SIFT_BASE_FVECS,
    valid_vectors=0,
    cache_path=None,
):
    available = Path(base_fvecs).stat().st_size // (4 * (D + 1))
    valid = min(Mtot, available) if valid_vectors <= 0 else valid_vectors
    if valid > Mtot:
        raise ValueError(f"valid vector count {valid} exceeds {Mtot} PE slots")
    query = np.load(f"{STAGE_DIR}/query.npy")
    R = _rotation()
    cache = Path(cache_path) if cache_path else None
    if cache and cache.exists():
        loaded = np.load(cache, allow_pickle=False)
        if (
            int(loaded["Mtot"]) != Mtot
            or int(loaded["valid_vectors"]) != valid
            or str(loaded["base_fvecs"]) != str(Path(base_fvecs).resolve())
        ):
            raise ValueError(f"resident cache metadata mismatch: {cache}")
        d = {
            key: loaded[key]
            for key in (
                "sign",
                "norm",
                "inv_ip",
                "nib",
                "int4",
                "sq_norm",
                "scale",
            )
        }
        d["valid_vectors"] = valid
        d.update(gen_query(query, qidx, R))
        return d

    base = _read_fvecs(base_fvecs, valid)
    obase = (base @ R) * SCALE
    del base
    d = {}
    b = (obase >= 0).astype(np.uint16)
    d["sign"] = _pack_bits(b)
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
    int4 = np.zeros((valid, 32), np.uint16)
    for k in range(4):
        int4 |= (codes[:, k::4] << (4 * k))
    d["int4"] = int4
    O1 = omin + codes.astype(np.float32) * step
    d["sq_norm"] = np.einsum('ij,ij->i', O1, O1).astype(np.float16)
    d["scale"] = step[:, 0].astype(np.float16)
    del O1

    pad = Mtot - valid
    if pad:
        d["sign"] = np.pad(d["sign"], ((0, pad), (0, 0)))
        d["norm"] = np.pad(
            d["norm"], (0, pad), constant_values=np.float16(60000.0)
        )
        d["inv_ip"] = np.pad(d["inv_ip"], (0, pad))
        d["nib"] = np.pad(d["nib"], ((0, pad), (0, 0)))
        d["int4"] = np.pad(d["int4"], ((0, pad), (0, 0)))
        d["sq_norm"] = np.pad(
            d["sq_norm"], (0, pad), constant_values=np.float16(60000.0)
        )
        d["scale"] = np.pad(d["scale"], (0, pad))

    d["valid_vectors"] = valid
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            cache,
            Mtot=np.int64(Mtot),
            valid_vectors=np.int64(valid),
            base_fvecs=np.asarray(str(Path(base_fvecs).resolve())),
            **{
                key: d[key]
                for key in (
                    "sign",
                    "norm",
                    "inv_ip",
                    "nib",
                    "int4",
                    "sq_norm",
                    "scale",
                )
            },
        )
    d.update(gen_query(query, qidx, R))
    for kk in ("norm", "inv_ip", "sq_norm", "scale", "q_rot"):
        v = d[kk].astype(np.float32)
        assert np.isfinite(v).all(), f"{kk} not finite"
        assert np.abs(v).max() < 65000.0, f"{kk} overflow f16"
    return d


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
    ap.add_argument("--optimized", action="store_true",
                    help="use the optimized 3-plane cascade kernel")
    ap.add_argument("--dimension-kernel", action="store_true",
                    help="use the dimension-parameterized optimized kernel")
    ap.add_argument("--planes", type=int, default=3)
    ap.add_argument("--topt-mode", type=int, default=4)
    ap.add_argument("--blk", type=int, default=4)
    ap.add_argument("--qidx", type=int, default=0)
    ap.add_argument("--base-fvecs", default=SIFT_BASE_FVECS)
    ap.add_argument("--valid-vectors", type=int, default=0,
                    help="real vectors to load; 0 uses min(PE slots, file size)")
    ap.add_argument("--resident-cache",
                    help="optional uncompressed NumPy cache for resident codes")
    ap.add_argument("--name", help="existing appliance artifact ID")
    ap.add_argument("--compile", action="store_true",
                    help="compile with SdkCompiler before running")
    ap.add_argument("--compile-only", action="store_true",
                    help="stop after compilation and record the artifact ID")
    ap.add_argument("--compile-out", default="appliance_compile",
                    help="directory for appliance compiler metadata")
    ap.add_argument("--simulator", action="store_true")
    ap.add_argument("--out", default=None, help="write result json here")
    a = ap.parse_args()
    if a.dimension_kernel and not a.optimized:
        ap.error("--dimension-kernel requires --optimized")
    P, N, M = a.P, a.N, a.M
    artifact = a.name
    if a.compile:
        compile_out = Path(a.compile_out).resolve()
        compile_out.mkdir(parents=True, exist_ok=True)
        if a.simulator:
            fabric_w, fabric_h = P + 7, P + 2
        else:
            fabric_w, fabric_h = 762, 1172
        extra_params = ""
        if a.optimized:
            extra_params = (
                f",PLANES:{a.planes},TOPT_MODE:{a.topt_mode},BLK:{a.blk}"
            )
        if a.dimension_kernel:
            extra_params += ",D:128,DPAD:128,CHUNKS:1"
        options = (
            f"--arch=wse3 --fabric-dims={fabric_w},{fabric_h} "
            f"--fabric-offsets=4,1 "
            f"--params=P:{P},N:{N},M:{M}{extra_params} "
            "-o out --memcpy --channels=1 "
            "--width-west-buf=0 --width-east-buf=0"
        )
        with SdkCompiler(
            resource_cpu=48000,
            resource_mem=64 << 30,
            disable_version_check=True,
        ) as compiler:
            artifact = compiler.compile(
                app_path=str(
                    KERNEL_OPT_DIM_SRC
                    if a.dimension_kernel
                    else (KERNEL_OPT_SRC if a.optimized else KERNEL_SRC)
                ),
                csl_main="layout.csl",
                options=options,
                out_path=str(compile_out),
            )
        print(f"COMPILED artifact={artifact}", flush=True)
    if a.compile_only:
        if not a.compile:
            ap.error("--compile-only requires --compile")
        out = {
            "artifact": artifact,
            "P": P,
            "N_pe": N,
            "M": M,
            "optimized": a.optimized,
            "dimension_kernel": a.dimension_kernel,
            "planes": a.planes if a.optimized else 4,
        }
        print("RESULT " + json.dumps(out), flush=True)
        if a.out:
            with open(a.out, "w") as f:
                json.dump(out, f, indent=2)
        return
    if not artifact:
        ap.error("provide --name or use --compile")

    Mtot = P * P * N
    data_t0 = time.time()
    d = gen_real(
        Mtot,
        a.qidx,
        a.base_fvecs,
        a.valid_vectors,
        a.resident_cache,
    )
    ref_d, ref_id = numpy_ref(d, P, N, a.planes if a.optimized else 4)
    data_prep_s = time.time() - data_t0

    def per_pe(arr):
        k = arr.shape[1]
        return arr.reshape(P * P, N * k)
    if a.optimized:
        sign_g = (
            d["sign"]
            .reshape(P * P, N, W)
            .transpose(0, 2, 1)
            .reshape(P * P, N * W)
        )
    else:
        sign_g = per_pe(d["sign"])
    int4_g = per_pe(d["int4"])
    gvec = (d["norm"].astype(np.float32) * d["inv_ip"].astype(np.float32)).reshape(P * P, N)
    norm2 = (d["norm"].astype(np.float32) ** 2).reshape(P * P, N)
    sqn_g = d["sq_norm"].reshape(P * P, N)
    scale_g = d["scale"].reshape(P * P, N)
    qpkt = make_qpkt(d)
    qpkt_col = np.tile(qpkt, (P, 1))

    wall = {}
    t_all0 = time.time()
    with SdkRuntime(
        artifact,
        simulator=a.simulator,
        disable_version_check=True,
    ) as r:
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
        r.call("compute", [], nonblock=False)
        t_launch = time.time()

        cx, cy = P - 1, P - 1
        cmbuf = d2h_f32_pe(r, "cmbuf", cx, cy, 2 * M).astype(np.float64)
        t0 = ts_pe(r, "ts0", cx, cy); tq = ts_pe(r, "ts_q", cx, cy)
        tc = ts_pe(r, "ts_casc", cx, cy); tr = ts_pe(r, "ts_row", cx, cy)
        tcol = ts_pe(r, "ts_col", cx, cy)
        t0m = ts_pe(r, "ts0", 0, 0); tqm = ts_pe(r, "ts_q", 0, 0); tcm = ts_pe(r, "ts_casc", 0, 0)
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
    dev_id_sorted = dev_id[dord]
    dev_d_sorted = dev_d[dord]
    gt = _read_ivec_row(SIFT_GROUNDTRUTH_IVECS, a.qidx)
    recall10 = (
        len(set(dev_id_sorted[:10]).intersection(gt[:10])) / 10.0
        if M >= 10 and gt.size >= 10
        else None
    )
    recall_m = (
        len(set(dev_id_sorted[:M]).intersection(gt[:M])) / float(M)
        if gt.size >= M
        else None
    )

    fill = u48(tq) - u48(t0)
    casc = u48(tc) - u48(tq)
    row = u48(tr) - u48(tc)
    col = u48(tcol) - u48(tr)
    e2e = u48(tcol) - u48(t0)
    casc_mid = u48(tcm) - u48(tqm)

    out = {
        "mode": "simulator" if a.simulator else "REAL_CS3",
        "kernel": (
            "optimized_dimension_cascade"
            if a.dimension_kernel
            else ("optimized_cascade" if a.optimized else "baseline_cascade")
        ),
        "planes": a.planes if a.optimized else 4,
        "P": P, "N_pe": N, "M": M, "qidx": a.qidx, "mesh": f"{P}x{P}",
        "Mtot_vectors": Mtot, "valid_vectors": int(d["valid_vectors"]),
        "padding_vectors": int(Mtot - d["valid_vectors"]),
        "PASS": PASS, "ids_set_ok": bool(ids_ok), "dists_close": d_close, "id_sequence_ok": id_seq_ok,
        "exact_recall_at_10": recall10,
        "exact_recall_at_M": recall_m,
        "on_wafer_cycles_pipeline": e2e,
        "on_wafer_breakdown_cyc": {"multicast_fill": fill, "per_PE_cascade": casc,
                                   "row_merge": row, "col_merge_plus_drain": col},
        "wall_clock_s": {"data_prep": data_prep_s, **wall},
        "derived_us_at_850MHz": e2e / WSE3_CLOCK_HZ * 1e6,
        "assumed_clock_hz": WSE3_CLOCK_HZ,
        "dev_top": [[round(float(dev_d[dord][i]), 4), int(dev_id[dord][i])] for i in range(min(M, 6))],
        "ref_top": [[round(float(ref_d_k[i]), 4), int(ref_id_k[i])] for i in range(min(M, 6))],
        "dev_top_ids": dev_id_sorted.tolist(),
        "dev_top_dists": [float(x) for x in dev_d_sorted],
        "algorithm_ref_top_ids": ref_id_k.tolist(),
    }
    print("RESULT " + json.dumps(out))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
