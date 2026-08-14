#!/usr/bin/env cs_python
"""Cycle-simulator regression for repeated queries on one resident corpus."""

import argparse
import json

import numpy as np

import sift_harness as h
from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--P", type=int, default=4)
    ap.add_argument("--N", type=int, default=256)
    ap.add_argument("--M", type=int, default=8)
    ap.add_argument("--optimized", action="store_true")
    ap.add_argument("--planes", type=int, default=3)
    ap.add_argument("--name", required=True)
    ap.add_argument("--qidx", type=int, nargs="+", default=[0, 1])
    a = ap.parse_args()
    p, n, m = a.P, a.N, a.M

    datasets = [h.gen_real(p * p * n, qidx) for qidx in a.qidx]
    planes = a.planes if a.optimized else 4
    references = [h.numpy_ref(d, p, n, planes) for d in datasets]
    resident = datasets[0]

    def per_pe(arr):
        return arr.reshape(p * p, n * arr.shape[1])

    if a.optimized:
        sign_g = (
            resident["sign"]
            .reshape(p * p, n, h.W)
            .transpose(0, 2, 1)
            .reshape(p * p, n * h.W)
        )
    else:
        sign_g = per_pe(resident["sign"])
    int4_g = per_pe(resident["int4"])
    gvec = (
        resident["norm"].astype(np.float32)
        * resident["inv_ip"].astype(np.float32)
    ).reshape(p * p, n)
    norm2 = (resident["norm"].astype(np.float32) ** 2).reshape(p * p, n)
    sqn_g = resident["sq_norm"].reshape(p * p, n)
    scale_g = resident["scale"].reshape(p * p, n)

    runtime = SdkRuntime(a.name)
    runtime.load()
    runtime.run()
    h.h2d_u16_grid(runtime, "sign", sign_g, p, p, n * h.W)
    h.h2d_u16_grid(runtime, "int4", int4_g, p, p, n * 32)
    h.h2d_f32_grid(runtime, "gvec", gvec, p, p, n)
    h.h2d_f32_grid(runtime, "norm2", norm2, p, p, n)
    h.h2d_f16_grid(runtime, "sq_norm", sqn_g, p, p, n)
    h.h2d_f16_grid(runtime, "scale", scale_g, p, p, n)

    rows = []
    for qidx, data, reference in zip(a.qidx, datasets, references):
        qpkt = np.concatenate(
            [
                data["qp"].reshape(-1).astype(np.float32),
                data["scal"].astype(np.float32),
                data["q_rot"].astype(np.float32),
            ]
        )
        qpkt_col = np.tile(qpkt, (p, 1))
        runtime.memcpy_h2d(
            runtime.get_id("qpkt"),
            qpkt_col.astype(np.float32).view(np.uint32).reshape(-1),
            0,
            0,
            1,
            p,
            h.QW,
            streaming=False,
            data_type=h.U32,
            order=h.RM,
            nonblock=False,
        )
        runtime.launch("compute", nonblock=False)

        cx, cy = p - 1, p - 1
        cmbuf = h.d2h_f32_pe(runtime, "cmbuf", cx, cy, 2 * m).astype(
            np.float64
        )
        t0 = h.ts_pe(runtime, "ts0", cx, cy)
        tcol = h.ts_pe(runtime, "ts_col", cx, cy)
        dev_d = cmbuf[:m]
        dev_id = np.rint(cmbuf[m:2 * m]).astype(np.int64)
        order = np.argsort(dev_d, kind="stable")
        ref_d, ref_id = reference
        row = {
            "qidx": qidx,
            "cycles": h.u48(tcol) - h.u48(t0),
            "ids_set_ok": bool(
                set(dev_id.tolist()) == set(ref_id[:m].tolist())
            ),
            "dists_close": bool(
                np.allclose(
                    dev_d[order], ref_d[:m], rtol=2e-3, atol=1e-2
                )
            ),
            "id_sequence_ok": bool(
                dev_id[order].tolist() == ref_id[:m].tolist()
            ),
        }
        row["PASS"] = row["ids_set_ok"] and row["dists_close"]
        rows.append(row)

    runtime.stop()
    out = {"PASS": all(row["PASS"] for row in rows), "queries": rows}
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main()
