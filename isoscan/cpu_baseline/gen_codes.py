#!/usr/bin/env python3
"""Generate the SAME L0/L1 codes & constants as the numpy reference
(/home/caesar/.tmp/pcvs_ref/pcvs_ref_full.py), seed=1234, and dump them as
raw binary for the C benchmark. Proves the C kernel runs the identical algorithm.
"""
import numpy as np, os, struct, time

SIFT_DIR = "/home/caesar/workspace/MAESTRO-CS/data/sift1m/sift"
OUT = "/home/caesar/.tmp/cpu_bench/data"
D = 128
SEED = 1234
B1 = 4
os.makedirs(OUT, exist_ok=True)

def read_vecs(fn, dt):
    x = np.fromfile(fn, dtype=dt)
    d = x.view(np.int32)[0]
    return x.reshape(-1, d + 1)[:, 1:]

t0 = time.time()
print("loading...", flush=True)
base = read_vecs(f"{SIFT_DIR}/sift_base.fvecs", np.float32)
query = read_vecs(f"{SIFT_DIR}/sift_query.fvecs", np.float32)
gt = read_vecs(f"{SIFT_DIR}/sift_groundtruth.ivecs", np.int32)
N = base.shape[0]; Nq = query.shape[0]
print(f"  base {base.shape} query {query.shape} gt {gt.shape}", flush=True)

rng = np.random.default_rng(SEED)
G = rng.standard_normal((D, D)).astype(np.float64)
Q_, Rr = np.linalg.qr(G)
Q_ = Q_ * np.sign(np.diag(Rr))
R = Q_.astype(np.float32)

print("rotating...", flush=True)
obase = base @ R          # (N,128)
oquery = query @ R        # (Nq,128)
del base, query

# ---- L0 sign codes (bit d set iff obase[d] >= 0, matching A[A==0]=1 -> +1) ----
signbit = (obase >= 0.0)                       # (N,128) bool ; 0 -> True(+1)
# pack dim d -> byte d//8, bit d%8   (LSB-first within byte)
packed = np.packbits(signbit, axis=1, bitorder='little')   # (N,16) uint8
packed.tofile(f"{OUT}/l0_codes.u8")            # N*16 bytes
Pi = signbit.sum(axis=1).astype(np.uint16)     # popcount of full code per vector
Pi.tofile(f"{OUT}/l0_popfull.u16")

norm_sq = np.einsum('ij,ij->i', obase, obase).astype(np.float64)
l1 = np.abs(obase).sum(axis=1).astype(np.float64)
cvec = (norm_sq / (l1 + 1e-30))
norm_sq.astype(np.float32).tofile(f"{OUT}/norm_sq.f32")
cvec.astype(np.float32).tofile(f"{OUT}/cvec.f32")

# ---- L1 int4 per-vector uniform (16 levels), store dequantized O1 + O1norm ----
print("int4...", flush=True)
omin = obase.min(axis=1, keepdims=True)
omax = obase.max(axis=1, keepdims=True)
step = (omax - omin) / 15.0
codes = np.clip(np.rint((obase - omin) / (step + 1e-30)), 0, 15).astype(np.uint8)
O1 = (omin + codes.astype(np.float32) * step).astype(np.float32)  # (N,128) dequant
O1.tofile(f"{OUT}/l1_O1.f32")                  # N*128*4 = 512MB
O1norm = np.einsum('ij,ij->i', O1, O1).astype(np.float32)
O1norm.tofile(f"{OUT}/l1_O1norm.f32")
del codes, omin, omax, step, O1, signbit, obase

# ---- Query-side: 4 bit-planes + affine constants (exact reference proxy) ----
print("query planes...", flush=True)
lo = oquery.min(axis=1, keepdims=True)         # (Nq,1)
hi = oquery.max(axis=1, keepdims=True)
sc = (hi - lo) / (2 ** B1 - 1)
c = np.clip(np.rint((oquery - lo) / (sc + 1e-30)), 0, 15).astype(np.uint8)  # (Nq,128) 0..15
# plane_b[q,d] = bit b of c[q,d]
planes = np.zeros((Nq, B1, D), dtype=bool)
for b in range(B1):
    planes[:, b, :] = ((c >> b) & 1).astype(bool)
planes_packed = np.packbits(planes.reshape(Nq * B1, D), axis=1, bitorder='little').reshape(Nq, B1, 16)
planes_packed.tofile(f"{OUT}/q_planes.u8")     # Nq*4*16 bytes

lo = lo[:, 0].astype(np.float64); sc = sc[:, 0].astype(np.float64)
# Kq = sum_b 2^b popcount(plane_b)
Kq = np.zeros(Nq)
for b in range(B1):
    Kq += (2 ** b) * planes[:, b, :].sum(axis=1)
Aq = (2.0 * sc)                # coeff of rawi
Bq = (2.0 * lo)                # coeff of Pi (full popcount)
Cq = (-128.0 * lo - sc * Kq)   # constant
qnorm = np.einsum('ij,ij->i', oquery, oquery).astype(np.float64)   # ||q||^2 for L1
Sq = oquery.sum(axis=1).astype(np.float64)                        # not needed (O1 stored explicitly)
np.stack([Aq, Bq, Cq, qnorm], axis=1).astype(np.float32).tofile(f"{OUT}/q_affine.f32")  # Nq*4
oquery.astype(np.float32).tofile(f"{OUT}/oquery.f32")             # Nq*128 (for L1 dot)
gt.astype(np.int32).tofile(f"{OUT}/gt.i32")                       # Nq*100

meta = dict(N=N, Nq=Nq, D=D, B1=B1, K=100)
with open(f"{OUT}/meta.txt", "w") as f:
    for k, v in meta.items():
        f.write(f"{k} {v}\n")
print("meta:", meta)
print(f"done in {time.time()-t0:.1f}s", flush=True)
