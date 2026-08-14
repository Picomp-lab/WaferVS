#!/usr/bin/env python3
"""Fit linear-merge and tree-merge scaling, extrapolate to full wafer, write RESULTS.json."""
import json, math
import numpy as np

CLK = 850e6  # Hz
def us(cyc): return cyc / CLK * 1e6

# ---- MEASURED DATA (cycles) ----
# linear 2D P x P: row_drain, col_drain, total_drain  (keyed (P,M))
linear = {
 (4,8):   (613, 1536, 2149),
 (4,32):  (9750, 23429, 33179),
 (4,100): (34067, 91705, 125772),
 (8,8):   (1211, 2602, 3813),
 (8,32):  (17729, 37490, 55219),
 (8,100): (66289, 256688, 322977),
 (16,8):  (1780, 5101, 6881),
 (16,32): (32289, 58180, 90469),
 (16,100):(125440, 440903, 566343),
 # (32,*) filled from P32 run below
}
# tree 1D row (width P), tree_drain keyed (P,M)
tree = {
 (4,8):2177,(4,32):9611,(4,100):31677,
 (8,8):3151,(8,32):13242,(8,100):42788,
 (16,8):4150,(16,32):16913,(16,100):53939,
 (32,8):5172,(32,32):20616,(32,100):65151,
}
# P=32 linear filled in by caller before running fits
LIN32 = None  # dict M-> (row,col,total)

def run(lin32):
    for M,(rw,cl,to) in lin32.items():
        linear[(32,M)] = (rw,cl,to)

    Ms = [8,32,100]
    Ps_lin = [4,8,16,32]
    Ps_tree = [4,8,16,32]

    # full-wafer dims (WSE-3): row width W ~ 770, col height H ~ 1000
    W_FULL, H_FULL = 770, 1000

    report = {"clock_hz": CLK, "note":"cycles clock-independent; us @850MHz",
              "full_wafer_dims": {"row_width_W": W_FULL, "col_height_H": H_FULL},
              "linear": {}, "tree": {}, "fits": {}, "extrapolation": {}, "crossover": {}}

    # ---- record raw tables ----
    for M in Ms:
        report["linear"][str(M)] = {str(P):{"row":linear[(P,M)][0],"col":linear[(P,M)][1],
                                            "total":linear[(P,M)][2]} for P in Ps_lin}
        report["tree"][str(M)] = {str(P):{"drain":tree[(P,M)],"levels":int(math.log2(P))} for P in Ps_tree}

    # ---- fits ----
    # Use the ASYMPTOTIC MARGINAL between the two largest measured sizes (P=16,32):
    # this is the buffer-full regime (>=512 candidates >> M), the defensible slope for
    # full-wafer extrapolation. A 4-point polyfit is kept as a sanity check.
    for M in Ms:
        # marginal per-hop (linear row/col) between P=16 and P=32
        r1 = (linear[(32,M)][0]-linear[(16,M)][0])/(32-16)
        r0 = linear[(32,M)][0] - r1*32
        c1 = (linear[(32,M)][1]-linear[(16,M)][1])/(32-16)
        c0 = linear[(32,M)][1] - c1*32
        # tree per-level between L=4 (P16) and L=5 (P32)
        tb = (tree[(32,M)]-tree[(16,M)])/(5-4)
        ta = tree[(32,M)] - tb*5
        # polyfit sanity (all points)
        Pv = np.array(Ps_lin, float)
        r1p,_ = np.polyfit(Pv, np.array([linear[(P,M)][0] for P in Ps_lin],float),1)
        c1p,_ = np.polyfit(Pv, np.array([linear[(P,M)][1] for P in Ps_lin],float),1)
        Lv = np.array([math.log2(P) for P in Ps_tree],float)
        tbp,_ = np.polyfit(Lv, np.array([tree[(P,M)] for P in Ps_tree],float),1)
        report["fits"][str(M)] = {
            "linear_row_per_hop_cyc": round(r1,1), "linear_row_intercept": round(r0,1),
            "linear_col_per_hop_cyc": round(c1,1), "linear_col_intercept": round(c0,1),
            "tree_per_level_cyc": round(tb,1), "tree_intercept": round(ta,1),
            "_polyfit_check": {"row_slope":round(r1p,1),"col_slope":round(c1p,1),"tree_slope":round(tbp,1)},
        }

    # per-hop growth with M (col) -> confirm ~O(M^2); tree per-level -> ~O(M)
    col_hop = {M:report["fits"][str(M)]["linear_col_per_hop_cyc"] for M in Ms}
    tree_lvl = {M:report["fits"][str(M)]["tree_per_level_cyc"] for M in Ms}
    report["fits"]["M_scaling"] = {
        "col_per_hop": col_hop,
        "col_per_hop_ratio_M8toM100": round(col_hop[100]/col_hop[8],2),
        "col_exponent_est": round(math.log(col_hop[100]/col_hop[8])/math.log(100/8),2),
        "tree_per_level": tree_lvl,
        "tree_per_level_ratio_M8toM100": round(tree_lvl[100]/tree_lvl[8],2),
        "tree_exponent_est": round(math.log(tree_lvl[100]/tree_lvl[8])/math.log(100/8),2),
    }

    # ---- full-wafer extrapolation (M=100=k) ----
    for M in Ms:
        f = report["fits"][str(M)]
        # linear 2D full = row_drain(W) + col_drain(H)
        lin_row = f["linear_row_intercept"] + f["linear_row_per_hop_cyc"]*W_FULL
        lin_col = f["linear_col_intercept"] + f["linear_col_per_hop_cyc"]*H_FULL
        lin_tot = lin_row + lin_col
        # tree 2D full = tree_1d(W) + tree_1d(H)
        tr_w = f["tree_intercept"] + f["tree_per_level_cyc"]*math.log2(W_FULL)
        tr_h = f["tree_intercept"] + f["tree_per_level_cyc"]*math.log2(H_FULL)
        tr_tot = tr_w + tr_h
        report["extrapolation"][str(M)] = {
            "linear_full_row_cyc": round(lin_row), "linear_full_col_cyc": round(lin_col),
            "linear_full_total_cyc": round(lin_tot), "linear_full_total_us": round(us(lin_tot),1),
            "tree_full_rowtree_cyc": round(tr_w), "tree_full_coltree_cyc": round(tr_h),
            "tree_full_total_cyc": round(tr_tot), "tree_full_total_us": round(us(tr_tot),2),
            "speedup_linear_over_tree": round(lin_tot/tr_tot,1),
        }

    # ---- total-drain marginal cross-check (critical-path node model) ----
    # total_drain ~ base + per_node*(W+H); square PxP has W+H=2P. Use P16->P32 marginal.
    COMPUTE_CYC = 55000  # per-PE cascade (e2e RESULTS: ~55k cyc ~= 65us @850MHz)
    report["compute_ref"] = {"cascade_cyc": COMPUTE_CYC, "cascade_us": round(us(COMPUTE_CYC),1)}
    for M in Ms:
        per_node = (linear[(32,M)][2]-linear[(16,M)][2])/(2*(32-16))   # per unit of (W+H)
        base = linear[(32,M)][2] - per_node*(2*32)
        lin_tot_total = base + per_node*(W_FULL+H_FULL)
        report["extrapolation"][str(M)]["_xcheck_total_marginal"] = {
            "per_node_cyc": round(per_node,1),
            "linear_full_total_cyc": round(lin_tot_total),
            "linear_full_total_us": round(us(lin_tot_total),1),
        }
        # tree 2D full vs compute
        trf = report["extrapolation"][str(M)]["tree_full_total_cyc"]
        report["extrapolation"][str(M)]["tree_vs_compute_ratio"] = round(trf/COMPUTE_CYC,2)
        report["extrapolation"][str(M)]["linear_vs_compute_ratio"] = round(
            report["extrapolation"][str(M)]["linear_full_total_cyc"]/COMPUTE_CYC,1)

    # ---- 2D crossover: linear total vs tree-2D (= 2x tree_1d for square P) ----
    report["crossover_2d"] = {}
    for M in Ms:
        winners = {}
        for P in Ps_tree:
            tree2d = 2*tree[(P,M)]
            lin = linear[(P,M)][2]
            winners[str(P)] = {"linear_total": lin, "tree2d_est": tree2d,
                               "winner": ("tree" if tree2d < lin else "linear"),
                               "tree_speedup": round(lin/tree2d,2)}
        report["crossover_2d"][str(M)] = winners

    # ---- 1D row crossover: linear row vs tree row, per M ----
    for M in Ms:
        f = report["fits"][str(M)]
        # linear row(P)=r0+r1*P ; tree(P)=ta+tb*log2 P ; find P where equal
        r0=f["linear_row_intercept"]; r1=f["linear_row_per_hop_cyc"]
        ta=f["tree_intercept"]; tb=f["tree_per_level_cyc"]
        # scan
        xover=None
        for P in range(2, 4000):
            lin = r0 + r1*P
            tr  = ta + tb*math.log2(P)
            if tr < lin:
                xover=P; break
        # measured winner at each tested P
        winners = {str(P): ("tree" if tree[(P,M)] < linear[(P,M)][0] else "linear")
                   for P in Ps_tree}
        report["crossover"][str(M)] = {
            "row_crossover_P_tree_wins_beyond": xover,
            "measured_row_winner_by_P": winners,
        }

    e100 = report["extrapolation"]["100"]
    report["verdict"] = {
      "part1_linear_scaling": (
        "Per-hop merge cost is ~constant in mesh width W (critical path is O(W+H) sequential "
        "merge nodes) but grows steeply with M: col insert-merge per-hop ~O(M^1.44) measured "
        "(209/2119/7883 cyc at M=8/32/100), row ~O(M). Confirms drain = O(W+H)*f(M)."),
      "part1_full_wafer_wall": (
        f"LINEAR full wafer (W=770,H=1000), M=k=100: ~{e100['linear_full_total_cyc']} cyc "
        f"= ~{e100['linear_full_total_us']} us (~15.9 ms). Two independent extrapolations agree "
        f"(row+col split vs total-node marginal ~{e100['_xcheck_total_marginal']['linear_full_total_us']} us). "
        "This is ~32x WORSE than the old ~500us hand-estimate, because that used the M=8 per-hop "
        "(~240 cyc); at real k=100 the per-hop is ~7360 cyc/node. The wall is REAL and bigger than feared."),
      "part2_tree_scaling": (
        "TREE (recursive-halving) drain is LINEAR IN log2(P) levels, per-level ~O(M) (2-pointer "
        "merge, 1022/3703/11212 cyc/level at M=8/32/100). Merge-compute nodes drop O(W)->O(log W) "
        "as predicted (~20 levels vs 1770 hops at full wafer). All runs bit-exact vs numpy top-k."),
      "part2_full_wafer_fix": (
        f"TREE 2D full wafer, M=100: ~{e100['tree_full_total_cyc']} cyc = ~{e100['tree_full_total_us']} us. "
        f"Speedup over linear ~{e100['speedup_linear_over_tree']}x (15.9 ms -> 0.28 ms)."),
      "compute_dominance": (
        f"Compute (cascade) ~{report['compute_ref']['cascade_cyc']} cyc (~{report['compute_ref']['cascade_us']} us). "
        f"Linear merge was ~{e100['linear_vs_compute_ratio']}x compute (catastrophic). Tree merge is "
        f"~{e100['tree_vs_compute_ratio']}x compute (~279 us vs ~65 us) — the wall is REMOVED (from 245x to 4.3x) "
        "but not fully compute-dominant at k=100; the tree per-level is scalar-merge-bound (~11k cyc), so a "
        "vectorized (DSD) 2-pointer merge would push it toward the compute floor. At M<=32 the tree merge is "
        "already <=~1.4x compute."),
      "essential_lever": (
        "The wall is the O(W+H) critical-path NODE COUNT, not the per-node primitive: even linear-with-2-pointer "
        "would still pay H~1000 sequential col nodes. Only the tree's O(log) DEPTH fixes it. (Insert-merge is "
        "actually a fine per-node primitive — it early-terminates/skips, ~7.4k/node vs the 2-pointer's constant 11k.)"),
      "crossover": (
        "Row-1D: tree wins beyond P~78 at M=8, but from P>=4 at M=32 and M=100. "
        "Full-2D: tree wins beyond P~16-32 at M=8, and from P=4 at M=32/100. Crossover P shrinks as M (k) grows."),
    }
    print(json.dumps(report, indent=2))
    with open("/home/caesar/.tmp/merge_eval/RESULTS.json","w") as fh:
        json.dump(report, fh, indent=2)

if __name__=="__main__":
    import sys
    # LIN32 passed as json on argv[1]
    lin32 = json.loads(sys.argv[1])
    lin32 = {int(k):tuple(v) for k,v in lin32.items()}
    run(lin32)
