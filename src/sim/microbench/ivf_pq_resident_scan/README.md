# IVF-PQ Resident Scan Microbench

Small fabric-only resident IVF-PQ scan prototype.

- PQ codes, vector ids, and code list ids are resident on PE before timing.
- Runtime inputs are a query-derived LUT and selected list ids.
- Each PE scans local resident PQ codes for the selected lists.
- A row-chain fabric reduce returns global top1 to the rightmost PE.

This is a first correctness/performance probe for replacing raw f32 selected-list loading with resident PQ codes.
