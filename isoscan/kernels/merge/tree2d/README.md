# Grouped 2-D Tree Merge

This microbenchmark replaces the projected two-dimensional tree point with an
executable merge for widths up to 64.

The layout has a `P x P` scan region, one staging column, and one final-reducer
column. Scan rows reduce westward in `ceil(log2(P))` levels. Each row root sends
one sorted top-`M` list to staging. Staging rows are split into groups of at most
32, so one ingress queue plus five column-tree queues fits the six WSE-3 input
queues. The final PE merges the one or two group-root lists.

Validated results:

- `P=4, M=8`: cycle simulator PASS, 5,152 cycles.
- `P=33, M=8`: cycle simulator PASS, 11,956 cycles; exercises two groups.
- `P=63, M=100`: cycle simulator PASS, 156,423 cycles.

`harness.py` uses deterministic synthetic distances to verify the complete
top-`M` sequence. `appliance.py` uses distances computed from real SIFT vectors
and can run on the appliance simulator or CS-3.
