#!/usr/bin/env python3
"""Fit vectorized (bitonic) tree per-level cost, extrapolate to SIFT1M + full wafer,
compare to scalar 2-pointer tree and the compute floor. Write RESULTS_tree_vec.json."""
import json, math

CLK = 850e6
def us(c): return round(c / CLK * 1e6, 1)

# ---- MEASURED native-f32 bitonic tree_vec drains (cyc), keyed (M)->{P:drain} ----
vec = {
  8:   {4:3301, 8:4836, 16:6388, 32:7972},
  32:  {4:15921, 8:22687, 16:29486, 32:36305},
  100: {4:59630, 8:84694, 16:109781, 32:134879},
}
# @map-based bitonic (first attempt, per-element callback) — for the record
vmap = {
  8:   {4:3830, 8:5630, 16:7446, 32:9294},
  32:  {4:20983, 8:30296, 16:39614, 32:48971},
  100: {4:88738, 8:128361, 16:168002, 32:207656},
}
# scalar 2-pointer tree (baseline, from RESULTS.json)
scal = {
  8:   {4:2177, 8:3151, 16:4150, 32:5172},
  32:  {4:9611, 8:13242, 16:16913, 32:20616},
  100: {4:31677, 8:42788, 16:53939, 32:65151},
}

# levels: P -> log2(P)
def L(P): return int(math.log2(P))

def perlevel(tbl, M):
    # marginal between P=16 (L=4) and P=32 (L=5): buffer-full regime, matches analyze.py
    s = (tbl[M][32] - tbl[M][16]) / (L(32) - L(16))
    b = tbl[M][32] - s * L(32)
    return s, b

W_FULL, H_FULL = 770, 1000
SIFT = 62  # 62x62 mesh ~ 3844 PEs ~ SIFT1M (1M vectors / ~260 per PE)
COMPUTE_US = 36.0            # task-stated compute floor (optimized cascade)
COMPUTE_CYC = COMPUTE_US * CLK / 1e6
CASCADE_US = 65.0            # unoptimized cascade reference (55k cyc)

rep = {"clock_hz": CLK, "note": "cycles clock-independent; us @850MHz",
       "kernel": "tree_vec (vectorized BITONIC per-level merge, native f32 DSD ops)",
       "correctness": "BIT-EXACT vs numpy top-k incl tie-break; PASS all P{4,8,16,32} x M{8,32,100}; "
                      "tie tests (up to 58 duplicate dists) PASS exact id-sequence.",
       "compute_floor_us": COMPUTE_US, "cascade_ref_us": CASCADE_US,
       "per_level_cyc": {}, "raw_drains": {}, "extrapolation": {}, "verdict": {}}

for M in (8, 32, 100):
    sv, bv = perlevel(vec, M)
    ss, bs = perlevel(scal, M)
    smp, bmp = perlevel(vmap, M)
    rep["per_level_cyc"][str(M)] = {
        "bitonic_native_f32": round(sv, 1), "bitonic_native_intercept": round(bv, 1),
        "bitonic_at_map_callback": round(smp, 1),
        "scalar_2pointer": round(ss, 1), "scalar_intercept": round(bs, 1),
        "bitonic_vs_scalar_ratio": round(sv / ss, 2),
    }
    rep["raw_drains"][str(M)] = {
        "bitonic_native": vec[M], "bitonic_map": vmap[M], "scalar": scal[M],
    }

def tree2d(sl, ic, w, h):
    return (ic + sl * math.log2(w)) + (ic + sl * math.log2(h))

for M in (8, 32, 100):
    sv, bv = perlevel(vec, M)
    ss, bs = perlevel(scal, M)
    vs = tree2d(sv, bv, SIFT, SIFT);  vw = tree2d(sv, bv, W_FULL, H_FULL)
    ssift = tree2d(ss, bs, SIFT, SIFT); sw = tree2d(ss, bs, W_FULL, H_FULL)
    rep["extrapolation"][str(M)] = {
        "SIFT1M_62x62_levels": round(2 * math.log2(SIFT), 1),
        "wafer_770x1000_levels": round(math.log2(W_FULL) + math.log2(H_FULL), 1),
        "bitonic_SIFT_cyc": round(vs), "bitonic_SIFT_us": us(vs),
        "bitonic_wafer_cyc": round(vw), "bitonic_wafer_us": us(vw),
        "scalar_SIFT_us": us(ssift), "scalar_wafer_us": us(sw),
        "bitonic_vs_scalar_SIFT": round(vs / ssift, 2),
        "bitonic_vs_scalar_wafer": round(vw / sw, 2),
        "bitonic_SIFT_vs_compute": round(us(vs) / COMPUTE_US, 1),
        "scalar_SIFT_vs_compute": round(us(ssift) / COMPUTE_US, 1),
        "bitonic_wafer_vs_compute": round(us(vw) / COMPUTE_US, 1),
        "scalar_wafer_vs_compute": round(us(sw) / COMPUTE_US, 1),
    }

e = rep["extrapolation"]["100"]
best_sift = e["scalar_SIFT_us"]; best_wafer = e["scalar_wafer_us"]
rep["final_isoscan_single_query_latency_us"] = {
    "note": "compute floor + BEST merge (scalar 2-pointer tree wins; bitonic loses).",
    "SIFT1M_best_scalar_merge": round(COMPUTE_US + best_sift, 1),
    "wafer_best_scalar_merge": round(COMPUTE_US + best_wafer, 1),
    "SIFT1M_if_bitonic": round(COMPUTE_US + e["bitonic_SIFT_us"], 1),
    "wafer_if_bitonic": round(COMPUTE_US + e["bitonic_wafer_us"], 1),
}
rep["verdict"] = {
    "restores_compute_dominance": False,
    "headline": (
        "Vectorizing the per-level merge as a BITONIC network does NOT restore compute-dominance; "
        f"it REGRESSES the merge ~{rep['per_level_cyc']['100']['bitonic_vs_scalar_ratio']}x vs the scalar "
        f"2-pointer merge at M=100 (per-level {rep['per_level_cyc']['100']['bitonic_native_f32']} cyc "
        f"vs scalar {rep['per_level_cyc']['100']['scalar_2pointer']} cyc)."),
    "why": (
        "WSE-3 has no vector select/compare/shift and no @fmins, so a compare-exchange needs ~18 native f32 "
        "ops/pair (combined-key indicator + min-via-negation + multiply-add id-select). Worse, the bitonic "
        "operands are STRIDED (stride s per stage) so the DSD ops run at ~0.8-1 elem/cyc, NOT the 4 lanes/cyc "
        "of contiguous SIMD. Total O(M log M) x 18 strided ops > the scalar O(M) 2-pointer merge (~112 cyc/out "
        "element, single simple branch). The @map-callback variant is worse still (per-element dispatch)."),
    "scale_numbers": (
        f"M=k=100: bitonic SIFT {e['bitonic_SIFT_us']} us / wafer {e['bitonic_wafer_us']} us "
        f"vs scalar {e['scalar_SIFT_us']} us / {e['scalar_wafer_us']} us; compute floor {COMPUTE_US} us. "
        f"Bitonic is {e['bitonic_wafer_vs_compute']}x compute at wafer, scalar {e['scalar_wafer_vs_compute']}x."),
    "conclusion": (
        "The tree DEPTH (O(log P)) already removed the O(W+H) wall; the per-LEVEL primitive is NOT improvable "
        "by bitonic on this ISA. The scalar 2-pointer merge remains the best per-node primitive (confirms "
        "skill-0008's 'insert/2-pointer merge is a fine per-node primitive'). IsoScan stays MERGE-bound at "
        "full scale: best single-query latency = compute + scalar-tree merge ~= "
        f"{rep['final_isoscan_single_query_latency_us']['wafer_best_scalar_merge']} us (wafer) / "
        f"{rep['final_isoscan_single_query_latency_us']['SIFT1M_best_scalar_merge']} us (SIFT1M); "
        "vectorizing the merge does NOT close the gap to the ~36 us compute floor."),
}

print(json.dumps(rep, indent=2))
with open("/home/caesar/.tmp/merge_eval/RESULTS_tree_vec.json", "w") as fh:
    json.dump(rep, fh, indent=2)
