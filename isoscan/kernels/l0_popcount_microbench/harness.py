#!/usr/bin/env cs_python
"""L0 scan harness: write random sign bits + query planes, run, read cycles + verify."""
import argparse
import numpy as np
from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType, MemcpyOrder
from cerebras.sdk.sdk_utils import memcpy_view

RM = MemcpyOrder.ROW_MAJOR
U16 = MemcpyDataType.MEMCPY_16BIT
U32 = MemcpyDataType.MEMCPY_32BIT
W = 8


def u48(w):
    return int(w[0]) + (int(w[1]) << 16) + (int(w[2]) << 32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--REP", type=int, default=1)
    ap.add_argument("--MODE", type=int, default=0)
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    N = a.N

    rng = np.random.default_rng(1234)
    sign = rng.integers(0, 1 << 16, size=(N, W), dtype=np.uint16)
    qp = rng.integers(0, 1 << 16, size=(4, W), dtype=np.uint16)

    r = SdkRuntime(a.name)
    r.load(); r.run()

    # write sign (N*8) and qp (32)
    r.memcpy_h2d(r.get_id("sign"), sign.reshape(-1).astype(np.uint32), 0, 0, 1, 1, N * W,
                 streaming=False, data_type=U16, order=RM, nonblock=False)
    r.memcpy_h2d(r.get_id("qp"), qp.reshape(-1).astype(np.uint32), 0, 0, 1, 1, 4 * W,
                 streaming=False, data_type=U16, order=RM, nonblock=False)

    r.launch("compute", nonblock=False)

    cs = np.zeros(3, np.uint32); cf = np.zeros(3, np.uint32)
    ts = np.zeros(3, np.uint32); tf = np.zeros(3, np.uint32)
    r.memcpy_d2h(cs, r.get_id("core_start"), 0, 0, 1, 1, 3, streaming=False, data_type=U16, order=RM, nonblock=False)
    r.memcpy_d2h(cf, r.get_id("core_finish"), 0, 0, 1, 1, 3, streaming=False, data_type=U16, order=RM, nonblock=False)
    r.memcpy_d2h(ts, r.get_id("tail_start"), 0, 0, 1, 1, 3, streaming=False, data_type=U16, order=RM, nonblock=False)
    r.memcpy_d2h(tf, r.get_id("tail_finish"), 0, 0, 1, 1, 3, streaming=False, data_type=U16, order=RM, nonblock=False)

    dist = np.zeros(N, np.uint32)
    r.memcpy_d2h(dist, r.get_id("dist"), 0, 0, 1, 1, N, streaming=False, data_type=U16, order=RM, nonblock=False)
    r.stop()

    core = u48(memcpy_view(cf, np.dtype(np.uint16))) - u48(memcpy_view(cs, np.dtype(np.uint16)))
    tail = u48(memcpy_view(tf, np.dtype(np.uint16))) - u48(memcpy_view(ts, np.dtype(np.uint16)))
    distv = memcpy_view(dist, np.dtype(np.uint16)).astype(np.int64)

    # reference: weighted L0 = sum_b (1<<b) * popcount(sign & qp[b]) over full 128-bit vector
    def pc16(x):
        return np.array([bin(int(v)).count("1") for v in x.reshape(-1)], dtype=np.int64).reshape(x.shape)
    ref = np.zeros(N, dtype=np.int64)
    for b in range(4):
        anded = sign & qp[b:b + 1, :]          # (N,8)
        pcs = pc16(anded).sum(axis=1)           # popcount over 128 bits
        ref += (1 << b) * pcs
    ok = bool(np.array_equal(distv, ref)) if a.MODE == 0 else None
    ops = N * 4  # (vector*plane) per single scan
    total_ops = ops * a.REP
    vs = "PASS" if ok else ("FAIL" if ok is False else "SKIP")
    print(f"L0 N={N} REP={a.REP} MODE={a.MODE} CORE_CYC={core} TAIL_CYC={tail} "
          f"OPS={total_ops} CYC_PER_OP={core/total_ops:.4f} "
          f"VERIFY={vs} dist0={int(distv[0])} ref0={int(ref[0])}")


if __name__ == "__main__":
    main()
