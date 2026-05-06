#!/usr/bin/env python
"""Small CPU-side probes for WSE-friendly retrieval layouts.

This script is intentionally separate from the executable CSL retrieval path.
It tests algorithm/layout ideas on small slices before we spend long WSE
compile/run cycles.
"""

import argparse
import json
import os
import time

import numpy as np


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "../../.."))


DATASETS = {
    "sift": {
        "index": os.path.join(REPO_ROOT, "data/ivf_pq_index.faiss"),
        "centroids": os.path.join(REPO_ROOT, "data/ivf_centroids.npy"),
        "queries": os.path.join(REPO_ROOT, "data/sift_queries.npy"),
        "groundtruth": os.path.join(REPO_ROOT, "data/sift_groundtruth.npy"),
        "base": os.path.join(REPO_ROOT, "data/sift1m/sift/sift_base.fvecs"),
    },
    "gist": {
        "index": os.path.join(REPO_ROOT, "data/gist_ivf_pq_index.faiss"),
        "centroids": os.path.join(REPO_ROOT, "data/gist_ivf_centroids.npy"),
        "queries": os.path.join(REPO_ROOT, "data/gist_queries.npy"),
        "groundtruth": os.path.join(REPO_ROOT, "data/gist_groundtruth.npy"),
        "base": os.path.join(REPO_ROOT, "data/gist/gist_base.npy"),
    },
    "deep1b": {
        "index": "",
        "centroids": "",
        "queries": os.path.join(REPO_ROOT, "data/deep1b/query.public.10K.fbin"),
        "groundtruth": os.path.join(REPO_ROOT, "data/deep1b/groundtruth.public.10K.bin"),
        "base": os.path.join(REPO_ROOT, "data/deep1b/base.1B.fbin"),
    },
    "deep10m": {
        "index": "",
        "centroids": "",
        "queries": os.path.join(REPO_ROOT, "data/deep1b/deep-image-96-angular.hdf5"),
        "groundtruth": os.path.join(REPO_ROOT, "data/deep1b/deep-image-96-angular.hdf5"),
        "base": os.path.join(REPO_ROOT, "data/deep1b/deep-image-96-angular.hdf5"),
        "base_key": "train",
        "query_key": "test",
    },
}


def load_list(index, lid):
    import faiss

    size = int(index.invlists.list_size(int(lid)))
    if size == 0:
        return (
            np.empty((0, index.pq.M), dtype=np.uint8),
            np.empty((0,), dtype=np.int64),
        )
    codes_ptr = index.invlists.get_codes(int(lid))
    codes = faiss.rev_swig_ptr(codes_ptr, size * index.pq.M)
    codes = np.frombuffer(codes, dtype=np.uint8).reshape(size, index.pq.M).copy()
    ids_ptr = index.invlists.get_ids(int(lid))
    ids = np.array(faiss.rev_swig_ptr(ids_ptr, size), dtype=np.int64)
    return codes, ids


def coarse_select(centroids, query, nprobe):
    diff = centroids - query.reshape(1, -1)
    dist = np.einsum("ij,ij->i", diff, diff, dtype=np.float32)
    order = np.argpartition(dist, nprobe - 1)[:nprobe]
    order = order[np.argsort(dist[order], kind="stable")]
    return order.astype(np.int32), dist


def build_lut(query, centroids, codebooks, selected, by_residual):
    m, ks, dsub = codebooks.shape
    lut = np.empty((len(selected), m, ks), dtype=np.float32)
    for p, lid in enumerate(selected):
        residual = query - centroids[int(lid)] if by_residual else query
        for sub in range(m):
            lo = sub * dsub
            hi = lo + dsub
            diff = codebooks[sub] - residual[lo:hi].reshape(1, dsub)
            lut[p, sub] = np.einsum("ij,ij->i", diff, diff, dtype=np.float32)
    return lut


def adc_search(index, centroids, codebooks, query, selected, topk, list_cache):
    by_residual = bool(getattr(index, "by_residual", True))
    lut = build_lut(query, centroids, codebooks, selected, by_residual)
    cand_dists = []
    cand_ids = []
    for p, lid in enumerate(selected):
        lid = int(lid)
        if lid not in list_cache:
            list_cache[lid] = load_list(index, lid)
        codes, ids = list_cache[lid]
        if codes.shape[0] == 0:
            continue
        dist = np.zeros(codes.shape[0], dtype=np.float32)
        for sub in range(index.pq.M):
            dist += lut[p, sub, codes[:, sub]]
        cand_dists.append(dist)
        cand_ids.append(ids)
    if not cand_dists:
        return np.full(topk, np.inf, dtype=np.float32), np.full(topk, -1, dtype=np.int64)
    dist = np.concatenate(cand_dists)
    ids = np.concatenate(cand_ids)
    keep = min(topk, dist.shape[0])
    order = np.argpartition(dist, keep - 1)[:keep]
    order = order[np.lexsort((ids[order], dist[order]))]
    out_d = np.full(topk, np.inf, dtype=np.float32)
    out_i = np.full(topk, -1, dtype=np.int64)
    out_d[:keep] = dist[order[:keep]]
    out_i[:keep] = ids[order[:keep]]
    return out_d, out_i


def recall_at_k(found, gt, k):
    gt_set = set(int(x) for x in gt[:k])
    if not gt_set:
        return 0.0
    return sum(1 for x in found[:k] if int(x) in gt_set) / float(k)


def list_size_stats(index):
    sizes = np.array([int(index.invlists.list_size(i)) for i in range(index.nlist)], dtype=np.int32)
    return {
        "nlist": int(index.nlist),
        "total_vectors": int(sizes.sum()),
        "min": int(sizes.min()),
        "max": int(sizes.max()),
        "mean": float(sizes.mean()),
        "std": float(sizes.std()),
        "p50": float(np.percentile(sizes, 50)),
        "p90": float(np.percentile(sizes, 90)),
        "p99": float(np.percentile(sizes, 99)),
    }, sizes


def run_bucketed_pq(args):
    import faiss

    cfg = DATASETS[args.dataset]
    index = faiss.read_index(cfg["index"])
    centroids = np.load(cfg["centroids"]).astype(np.float32)
    queries = np.load(cfg["queries"], mmap_mode="r")
    gt = np.load(cfg["groundtruth"], mmap_mode="r")
    pq = index.pq
    codebooks = faiss.vector_to_array(pq.centroids).reshape(pq.M, pq.ksub, pq.dsub).astype(np.float32)
    list_stats, sizes = list_size_stats(index)

    per_list_chunks = np.ceil(sizes.astype(np.float64) / float(args.bucket_size)).astype(np.int32)
    nonempty = sizes > 0
    chunk_fill = sizes[nonempty] / np.maximum(per_list_chunks[nonempty], 1) / float(args.bucket_size)
    chunk_stats = {
        "bucket_size": int(args.bucket_size),
        "total_chunks": int(per_list_chunks.sum()),
        "max_chunks_per_list": int(per_list_chunks.max()),
        "mean_chunks_per_nonempty_list": float(per_list_chunks[nonempty].mean()),
        "mean_chunk_fill": float(chunk_fill.mean()),
        "min_chunk_fill": float(chunk_fill.min()),
        "p10_chunk_fill": float(np.percentile(chunk_fill, 10)),
    }

    list_cache = {}
    query_records = []
    recall1 = 0.0
    recall10 = 0.0
    scanned_sum = 0
    chunks_sum = 0
    wall_adc_ms = 0.0
    wall_coarse_ms = 0.0
    for qi in range(args.query_start, args.query_start + args.queries):
        query = np.asarray(queries[qi], dtype=np.float32)
        t0 = time.perf_counter()
        selected, _ = coarse_select(centroids, query, args.nprobe)
        wall_coarse_ms += (time.perf_counter() - t0) * 1000.0
        selected_sizes = sizes[selected]
        selected_chunks = per_list_chunks[selected]
        t1 = time.perf_counter()
        _, ids = adc_search(index, centroids, codebooks, query, selected, args.topk, list_cache)
        wall_adc_ms += (time.perf_counter() - t1) * 1000.0
        recall1 += recall_at_k(ids, gt[qi], 1)
        recall10 += recall_at_k(ids, gt[qi], min(args.topk, 10))
        scanned = int(selected_sizes.sum())
        chunks = int(selected_chunks.sum())
        scanned_sum += scanned
        chunks_sum += chunks
        if len(query_records) < args.examples:
            query_records.append(
                {
                    "query": int(qi),
                    "selected": [int(x) for x in selected.tolist()],
                    "selected_list_sizes": [int(x) for x in selected_sizes.tolist()],
                    "selected_chunks": [int(x) for x in selected_chunks.tolist()],
                    "selected_vectors": scanned,
                    "selected_chunk_slots": int(chunks * args.bucket_size),
                    "slot_utilization": float(scanned / max(1, chunks * args.bucket_size)),
                    "top_ids": [int(x) for x in ids[: args.topk].tolist()],
                }
            )

    qn = float(args.queries)
    avg_chunks = chunks_sum / qn
    avg_scanned = scanned_sum / qn
    return {
        "mode": "bucketed-pq",
        "dataset": args.dataset,
        "query_start": int(args.query_start),
        "queries": int(args.queries),
        "nprobe": int(args.nprobe),
        "topk": int(args.topk),
        "list_stats": list_stats,
        "chunk_stats": chunk_stats,
        "averages": {
            "selected_vectors": float(avg_scanned),
            "selected_chunks": float(avg_chunks),
            "chunk_slots": float(avg_chunks * args.bucket_size),
            "slot_utilization": float(avg_scanned / max(1.0, avg_chunks * args.bucket_size)),
            "recall_at_1": float(recall1 / qn),
            "recall_at_10": float(recall10 / qn),
            "wall_coarse_ms": float(wall_coarse_ms / qn),
            "wall_adc_ms": float(wall_adc_ms / qn),
        },
        "examples": query_records,
    }


def morton_codes(points, bits):
    dims = points.shape[1]
    if dims < 1 or dims * bits > 64:
        raise ValueError("morton projection requires 1 <= dims and dims * bits <= 64")
    lo = points.min(axis=0)
    hi = points.max(axis=0)
    span = np.maximum(hi - lo, 1e-6)
    scale = float((1 << bits) - 1)
    q = np.clip((points - lo) / span * scale, 0.0, scale).astype(np.uint64)
    codes = np.zeros(points.shape[0], dtype=np.uint64)
    for bit in range(bits):
        for dim in range(dims):
            codes |= ((q[:, dim] >> bit) & 1) << (bit * dims + dim)
    return codes, lo.astype(np.float32), span.astype(np.float32)


def morton_query_code(point, lo, span, bits):
    dims = point.shape[0]
    if dims < 1 or dims * bits > 64:
        raise ValueError("morton projection requires 1 <= dims and dims * bits <= 64")
    scale = float((1 << bits) - 1)
    q = np.clip((point - lo) / span * scale, 0.0, scale).astype(np.uint64)
    code = np.uint64(0)
    for bit in range(bits):
        for dim in range(dims):
            qdim = int(q[dim])
            code |= np.uint64(((qdim >> bit) & 1) << (bit * dims + dim))
    return code


def exact_l2_topk(base, query, topk):
    diff = base - query.reshape(1, -1)
    dist = np.einsum("ij,ij->i", diff, diff, dtype=np.float32)
    keep = min(topk, dist.shape[0])
    order = np.argpartition(dist, keep - 1)[:keep]
    order = order[np.argsort(dist[order], kind="stable")]
    return order.astype(np.int64), dist[order].astype(np.float32)


def read_fvecs_slice(path, start=0, limit=None):
    raw = np.memmap(path, dtype=np.int32, mode="r")
    if raw.size == 0:
        raise ValueError(f"empty fvecs file: {path}")
    dim = int(raw[0])
    row_words = dim + 1
    nvec = raw.size // row_words
    if raw.size % row_words:
        raise ValueError(f"bad fvecs shape in {path}: dim={dim} words={raw.size}")
    stop = nvec if limit is None else min(nvec, int(start) + int(limit))
    rows = raw.reshape(nvec, row_words)[int(start) : stop, 1:]
    return rows.view(np.float32).copy()


def read_fbin_header(path):
    raw = np.fromfile(path, dtype=np.uint32, count=2)
    if raw.size != 2:
        raise ValueError(f"bad fbin header: {path}")
    return int(raw[0]), int(raw[1])


def read_fbin_slice(path, start=0, limit=None):
    nvec, dim = read_fbin_header(path)
    stop = nvec if limit is None else min(nvec, int(start) + int(limit))
    mmap = np.memmap(path, dtype=np.float32, mode="r", offset=8, shape=(nvec, dim))
    return np.asarray(mmap[int(start) : stop], dtype=np.float32)


def read_hdf5_shape(path, key):
    import h5py

    with h5py.File(path, "r") as f:
        return tuple(f[key].shape)


def read_hdf5_slice(path, key, start=0, limit=None):
    import h5py

    with h5py.File(path, "r") as f:
        ds = f[key]
        stop = ds.shape[0] if limit is None else min(ds.shape[0], int(start) + int(limit))
        return np.asarray(ds[int(start) : stop], dtype=np.float32)


def load_vector_slice(path, start=0, limit=None, key=None):
    if path.endswith(".npy"):
        mmap = np.load(path, mmap_mode="r")
        stop = mmap.shape[0] if limit is None else min(mmap.shape[0], int(start) + int(limit))
        return np.asarray(mmap[int(start) : stop], dtype=np.float32)
    if path.endswith(".fvecs"):
        return read_fvecs_slice(path, start, limit)
    if path.endswith(".fbin"):
        return read_fbin_slice(path, start, limit)
    if path.endswith(".hdf5") or path.endswith(".h5"):
        if key is None:
            raise ValueError(f"hdf5 vector path requires a dataset key: {path}")
        return read_hdf5_slice(path, key, start, limit)
    raise ValueError(f"unsupported vector file format: {path}")


def run_spr_morton(args):
    cfg = DATASETS[args.dataset]
    if not cfg["base"] or not os.path.exists(cfg["base"]):
        raise RuntimeError(f"{args.dataset} raw base vectors are not available for SPR")
    base, query_batch, max_vectors = load_raw_subset(args)

    rng = np.random.default_rng(args.seed)
    mean = np.zeros((base.shape[1],), dtype=np.float32)
    if args.projection == "pca":
        mean = base.mean(axis=0, dtype=np.float64).astype(np.float32)
        centered = base - mean.reshape(1, -1)
        centered64 = centered.astype(np.float64, copy=False)
        with np.errstate(invalid="ignore"):
            cov = (centered64.T @ centered64) / float(max(1, base.shape[0] - 1))
        if not np.isfinite(cov).all():
            raise ValueError("PCA covariance contains non-finite values")
        _, vecs = np.linalg.eigh(cov)
        proj0 = vecs[:, -args.spr_dims :].astype(np.float32)
        projections = [proj0]
    else:
        projections = []
        for _ in range(args.spr_tables):
            proj = rng.normal(size=(base.shape[1], args.spr_dims)).astype(np.float32)
            proj /= np.maximum(np.linalg.norm(proj, axis=0, keepdims=True), 1e-6)
            projections.append(proj)
    t0 = time.perf_counter()
    tables = []
    for proj in projections:
        base_proj = (base - mean.reshape(1, -1)) @ proj
        codes, lo, span = morton_codes(base_proj, args.morton_bits)
        order = np.argsort(codes, kind="stable")
        tables.append(
            {
                "proj": proj,
                "codes": codes,
                "lo": lo,
                "span": span,
                "order": order,
                "sorted_codes": codes[order],
            }
        )
    build_ms = (time.perf_counter() - t0) * 1000.0

    bucket_size = int(args.bucket_size)
    num_buckets = int(np.ceil(max_vectors / float(bucket_size)))
    recall1 = 0.0
    recall10 = 0.0
    random_recall1 = 0.0
    random_recall10 = 0.0
    records = []
    wall_exact_ms = 0.0
    wall_spr_ms = 0.0
    expected_scanned = min(max_vectors, int(args.spr_probe_buckets) * bucket_size * len(tables))
    half = args.spr_probe_buckets // 2
    scanned_sum = 0
    for local_qi, query in enumerate(query_batch):
        qi = args.query_start + local_qi
        t1 = time.perf_counter()
        exact_ids, _ = exact_l2_topk(base, query, args.topk)
        wall_exact_ms += (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        cand_parts = []
        bucket_ranges = []
        center_buckets = []
        for table in tables:
            qproj = (query - mean) @ table["proj"]
            qcode = morton_query_code(qproj, table["lo"], table["span"], args.morton_bits)
            pos = int(np.searchsorted(table["sorted_codes"], qcode, side="left"))
            center_bucket = min(num_buckets - 1, max(0, pos // bucket_size))
            first_bucket = max(0, center_bucket - half)
            last_bucket = min(num_buckets, first_bucket + args.spr_probe_buckets)
            first_bucket = max(0, last_bucket - args.spr_probe_buckets)
            cand_parts.append(table["order"][first_bucket * bucket_size : min(max_vectors, last_bucket * bucket_size)])
            center_buckets.append(int(center_bucket))
            bucket_ranges.append([int(first_bucket), int(last_bucket)])
        cand_sorted = np.unique(np.concatenate(cand_parts)) if cand_parts else np.empty((0,), dtype=np.int64)
        cand_ids, _ = exact_l2_topk(base[cand_sorted], query, args.topk)
        found = cand_sorted[cand_ids]
        wall_spr_ms += (time.perf_counter() - t2) * 1000.0
        scanned_sum += int(cand_sorted.shape[0])

        rand_cand = rng.choice(max_vectors, size=min(int(cand_sorted.shape[0]), max_vectors), replace=False)
        rand_ids, _ = exact_l2_topk(base[rand_cand], query, args.topk)
        rand_found = rand_cand[rand_ids]

        recall1 += recall_at_k(found, exact_ids, 1)
        recall10 += recall_at_k(found, exact_ids, min(args.topk, 10))
        random_recall1 += recall_at_k(rand_found, exact_ids, 1)
        random_recall10 += recall_at_k(rand_found, exact_ids, min(args.topk, 10))
        if len(records) < args.examples:
            records.append(
                {
                    "query": int(qi),
                    "center_bucket": center_buckets[0] if len(center_buckets) == 1 else center_buckets,
                    "bucket_range": bucket_ranges[0] if len(bucket_ranges) == 1 else bucket_ranges,
                    "scanned_vectors": int(cand_sorted.shape[0]),
                    "exact_top_ids": [int(x) for x in exact_ids[: args.topk].tolist()],
                    "spr_top_ids": [int(x) for x in found[: args.topk].tolist()],
                    "random_top_ids": [int(x) for x in rand_found[: args.topk].tolist()],
                }
            )

    qn = float(args.queries)
    return {
        "mode": "spr-morton",
        "dataset": args.dataset,
        "query_start": int(args.query_start),
        "queries": int(args.queries),
        "topk": int(args.topk),
        "max_vectors": int(max_vectors),
        "bucket_size": int(bucket_size),
        "num_buckets": int(num_buckets),
        "spr_dims": int(args.spr_dims),
        "projection": args.projection,
        "spr_tables": int(len(tables)),
        "morton_bits": int(args.morton_bits),
        "spr_probe_buckets": int(args.spr_probe_buckets),
        "build_ms": float(build_ms),
        "averages": {
            "expected_scanned_vectors_without_overlap": float(expected_scanned),
            "scanned_vectors": float(scanned_sum / qn),
            "scan_fraction": float((scanned_sum / qn) / max(1, max_vectors)),
            "recall_at_1": float(recall1 / qn),
            "recall_at_10": float(recall10 / qn),
            "random_recall_at_1": float(random_recall1 / qn),
            "random_recall_at_10": float(random_recall10 / qn),
            "wall_exact_ms": float(wall_exact_ms / qn),
            "wall_spr_ms": float(wall_spr_ms / qn),
        },
        "examples": records,
    }


def load_raw_subset(args):
    cfg = DATASETS[args.dataset]
    if not cfg["base"] or not os.path.exists(cfg["base"]):
        raise RuntimeError(f"{args.dataset} raw base vectors are not available")
    if not cfg["queries"] or not os.path.exists(cfg["queries"]):
        raise RuntimeError(f"{args.dataset} query vectors are not available")
    if cfg["base"].endswith(".fbin"):
        total_vectors, _ = read_fbin_header(cfg["base"])
    elif cfg["base"].endswith(".fvecs"):
        raw = np.memmap(cfg["base"], dtype=np.int32, mode="r")
        total_vectors = raw.size // (int(raw[0]) + 1)
    elif cfg["base"].endswith(".hdf5") or cfg["base"].endswith(".h5"):
        total_vectors = int(read_hdf5_shape(cfg["base"], cfg.get("base_key", "train"))[0])
    else:
        total_vectors = int(np.load(cfg["base"], mmap_mode="r").shape[0])
    max_vectors = min(int(args.max_vectors), int(total_vectors))
    base = load_vector_slice(cfg["base"], 0, max_vectors, cfg.get("base_key"))
    query_batch = load_vector_slice(cfg["queries"], int(args.query_start), int(args.queries), cfg.get("query_key"))
    return base, query_batch, max_vectors


def quantized_l2_topk(qbase, scale_sq, query, lo, scale, bits, topk, block):
    qmax = float((1 << bits) - 1)
    qquery = np.clip(np.rint((query - lo) / scale), 0, qmax).astype(np.int16)
    best_dist = np.full((0,), np.inf, dtype=np.float32)
    best_ids = np.full((0,), -1, dtype=np.int64)
    for start in range(0, qbase.shape[0], block):
        stop = min(qbase.shape[0], start + block)
        diff = qbase[start:stop].astype(np.int16) - qquery.reshape(1, -1)
        dist = np.einsum("ij,j->i", diff.astype(np.float32) * diff.astype(np.float32), scale_sq, dtype=np.float32)
        ids = np.arange(start, stop, dtype=np.int64)
        if best_dist.shape[0]:
            dist = np.concatenate([best_dist, dist])
            ids = np.concatenate([best_ids, ids])
        keep = min(topk, dist.shape[0])
        order = np.argpartition(dist, keep - 1)[:keep]
        order = order[np.argsort(dist[order], kind="stable")]
        best_dist = dist[order]
        best_ids = ids[order]
    return best_ids, best_dist


def quantize_scalar(base, bits):
    lo = base.min(axis=0)
    hi = base.max(axis=0)
    qmax = float((1 << bits) - 1)
    scale = np.maximum((hi - lo) / max(1.0, qmax), 1e-6).astype(np.float32)
    qbase = np.clip(np.rint((base - lo.reshape(1, -1)) / scale.reshape(1, -1)), 0, qmax).astype(np.uint8)
    return qbase, lo.astype(np.float32), scale, (scale * scale).astype(np.float32)


def quantized_l2_topk_indices(qbase, scale_sq, query, lo, scale, bits, indices, topk):
    if indices.shape[0] == 0:
        return np.full(topk, -1, dtype=np.int64), np.full(topk, np.inf, dtype=np.float32)
    qmax = float((1 << bits) - 1)
    qquery = np.clip(np.rint((query - lo) / scale), 0, qmax).astype(np.int16)
    diff = qbase[indices].astype(np.int16) - qquery.reshape(1, -1)
    diff_f = diff.astype(np.float32)
    dist = np.einsum("ij,j->i", diff_f * diff_f, scale_sq, dtype=np.float32)
    keep = min(topk, dist.shape[0])
    order = np.argpartition(dist, keep - 1)[:keep]
    order = order[np.lexsort((indices[order], dist[order]))]
    out_i = np.full(topk, -1, dtype=np.int64)
    out_d = np.full(topk, np.inf, dtype=np.float32)
    out_i[:keep] = indices[order[:keep]]
    out_d[:keep] = dist[order[:keep]]
    return out_i, out_d


def run_quantized_scan(args):
    base, query_batch, max_vectors = load_raw_subset(args)
    qbase, lo, scale, scale_sq = quantize_scalar(base, args.quant_bits)
    recall1 = 0.0
    recall10 = 0.0
    wall_exact_ms = 0.0
    wall_quant_ms = 0.0
    records = []
    for local_qi, query in enumerate(query_batch):
        qi = args.query_start + local_qi
        t0 = time.perf_counter()
        exact_ids, _ = exact_l2_topk(base, query, args.topk)
        wall_exact_ms += (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        quant_ids, _ = quantized_l2_topk(qbase, scale_sq, query, lo, scale, args.quant_bits, args.topk, args.block_size)
        wall_quant_ms += (time.perf_counter() - t1) * 1000.0
        recall1 += recall_at_k(quant_ids, exact_ids, 1)
        recall10 += recall_at_k(quant_ids, exact_ids, min(args.topk, 10))
        if len(records) < args.examples:
            records.append(
                {
                    "query": int(qi),
                    "exact_top_ids": [int(x) for x in exact_ids[: args.topk].tolist()],
                    "quant_top_ids": [int(x) for x in quant_ids[: args.topk].tolist()],
                }
            )
    qn = float(args.queries)
    return {
        "mode": "quantized-scan",
        "dataset": args.dataset,
        "query_start": int(args.query_start),
        "queries": int(args.queries),
        "topk": int(args.topk),
        "max_vectors": int(max_vectors),
        "dim": int(base.shape[1]),
        "quant_bits": int(args.quant_bits),
        "storage_bytes": int((max_vectors * base.shape[1] * args.quant_bits + 7) // 8),
        "averages": {
            "scanned_vectors": float(max_vectors),
            "scan_fraction": 1.0,
            "recall_at_1": float(recall1 / qn),
            "recall_at_10": float(recall10 / qn),
            "wall_exact_ms": float(wall_exact_ms / qn),
            "wall_quant_ms": float(wall_quant_ms / qn),
        },
        "examples": records,
    }


def pack_sign_codes(values):
    signs = values > 0
    codes = np.zeros(signs.shape[0], dtype=np.uint64)
    for bit in range(signs.shape[1]):
        codes |= signs[:, bit].astype(np.uint64) << bit
    return codes


def run_lsh(args):
    base, query_batch, max_vectors = load_raw_subset(args)
    rng = np.random.default_rng(args.seed)
    mean = base.mean(axis=0, dtype=np.float64).astype(np.float32)
    centered = base - mean.reshape(1, -1)
    tables = []
    t0 = time.perf_counter()
    for _ in range(args.lsh_tables):
        proj = rng.normal(size=(base.shape[1], args.lsh_bits)).astype(np.float32)
        proj /= np.maximum(np.linalg.norm(proj, axis=0, keepdims=True), 1e-6)
        codes = pack_sign_codes(centered @ proj)
        buckets = {}
        for idx, code in enumerate(codes.tolist()):
            buckets.setdefault(int(code), []).append(idx)
        tables.append({"proj": proj, "buckets": buckets})
    build_ms = (time.perf_counter() - t0) * 1000.0

    recall1 = 0.0
    recall10 = 0.0
    random_recall1 = 0.0
    random_recall10 = 0.0
    cand_sum = 0
    empty = 0
    wall_exact_ms = 0.0
    wall_lsh_ms = 0.0
    records = []
    for local_qi, query in enumerate(query_batch):
        qi = args.query_start + local_qi
        t1 = time.perf_counter()
        exact_ids, _ = exact_l2_topk(base, query, args.topk)
        wall_exact_ms += (time.perf_counter() - t1) * 1000.0
        t2 = time.perf_counter()
        cand = []
        qcentered = query - mean
        for table in tables:
            qcode = int(pack_sign_codes((qcentered.reshape(1, -1) @ table["proj"]).reshape(1, -1))[0])
            cand.extend(table["buckets"].get(qcode, []))
        if cand:
            cand = np.array(sorted(set(cand)), dtype=np.int64)
            cand_ids, _ = exact_l2_topk(base[cand], query, args.topk)
            found = cand[cand_ids]
        else:
            empty += 1
            cand = np.empty((0,), dtype=np.int64)
            found = np.full(args.topk, -1, dtype=np.int64)
        wall_lsh_ms += (time.perf_counter() - t2) * 1000.0
        cand_sum += int(cand.shape[0])
        rand_size = max(1, int(cand.shape[0]))
        rand_cand = rng.choice(max_vectors, size=min(rand_size, max_vectors), replace=False)
        rand_ids, _ = exact_l2_topk(base[rand_cand], query, args.topk)
        rand_found = rand_cand[rand_ids]
        recall1 += recall_at_k(found, exact_ids, 1)
        recall10 += recall_at_k(found, exact_ids, min(args.topk, 10))
        random_recall1 += recall_at_k(rand_found, exact_ids, 1)
        random_recall10 += recall_at_k(rand_found, exact_ids, min(args.topk, 10))
        if len(records) < args.examples:
            records.append(
                {
                    "query": int(qi),
                    "candidates": int(cand.shape[0]),
                    "exact_top_ids": [int(x) for x in exact_ids[: args.topk].tolist()],
                    "lsh_top_ids": [int(x) for x in found[: args.topk].tolist()],
                    "random_top_ids": [int(x) for x in rand_found[: args.topk].tolist()],
                }
            )
    qn = float(args.queries)
    return {
        "mode": "lsh",
        "dataset": args.dataset,
        "query_start": int(args.query_start),
        "queries": int(args.queries),
        "topk": int(args.topk),
        "max_vectors": int(max_vectors),
        "lsh_tables": int(args.lsh_tables),
        "lsh_bits": int(args.lsh_bits),
        "build_ms": float(build_ms),
        "averages": {
            "candidates": float(cand_sum / qn),
            "scan_fraction": float((cand_sum / qn) / max(1, max_vectors)),
            "empty_queries": float(empty / qn),
            "recall_at_1": float(recall1 / qn),
            "recall_at_10": float(recall10 / qn),
            "random_recall_at_1": float(random_recall1 / qn),
            "random_recall_at_10": float(random_recall10 / qn),
            "wall_exact_ms": float(wall_exact_ms / qn),
            "wall_lsh_ms": float(wall_lsh_ms / qn),
        },
        "examples": records,
    }


def run_local_graph(args):
    base, query_batch, max_vectors = load_raw_subset(args)
    mean = base.mean(axis=0, dtype=np.float64).astype(np.float32)
    centered = base - mean.reshape(1, -1)
    t0 = time.perf_counter()
    centered64 = centered.astype(np.float64, copy=False)
    with np.errstate(invalid="ignore"):
        cov = (centered64.T @ centered64) / float(max(1, base.shape[0] - 1))
    if not np.isfinite(cov).all():
        raise ValueError("PCA covariance contains non-finite values")
    _, vecs = np.linalg.eigh(cov)
    proj = vecs[:, -args.spr_dims :].astype(np.float32)
    base_proj = centered @ proj
    codes, lo, span = morton_codes(base_proj, args.morton_bits)
    order = np.argsort(codes, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(order.shape[0], dtype=order.dtype)
    build_ms = (time.perf_counter() - t0) * 1000.0

    def neighbors(node):
        pos = int(rank[int(node)])
        half = max(args.graph_degree // 2, 1)
        lo_pos = max(0, pos - args.graph_window)
        hi_pos = min(max_vectors, pos + args.graph_window + 1)
        if hi_pos - lo_pos <= args.graph_degree + 1:
            neigh_pos = np.arange(lo_pos, hi_pos, dtype=np.int64)
        else:
            left = np.linspace(lo_pos, max(lo_pos, pos - 1), half, dtype=np.int64)
            right = np.linspace(min(hi_pos - 1, pos + 1), hi_pos - 1, args.graph_degree - half, dtype=np.int64)
            neigh_pos = np.unique(np.concatenate([left, right]))
        neigh = order[neigh_pos]
        return neigh[neigh != int(node)]

    recall1 = 0.0
    recall10 = 0.0
    eval_sum = 0
    wall_exact_ms = 0.0
    wall_graph_ms = 0.0
    records = []
    for local_qi, query in enumerate(query_batch):
        qi = args.query_start + local_qi
        t1 = time.perf_counter()
        exact_ids, _ = exact_l2_topk(base, query, args.topk)
        wall_exact_ms += (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        qproj = (query - mean) @ proj
        qcode = morton_query_code(qproj, lo, span, args.morton_bits)
        insert_pos = int(np.searchsorted(codes[order], qcode, side="left"))
        insert_pos = min(max_vectors - 1, max(0, insert_pos))
        frontier = set(int(x) for x in order[max(0, insert_pos - args.beam_size // 2) : min(max_vectors, insert_pos + args.beam_size // 2 + 1)])
        visited = set(frontier)
        best_ids = np.array(sorted(frontier), dtype=np.int64)
        for _ in range(args.graph_rounds):
            expand = []
            for node in best_ids[: args.beam_size]:
                for nb in neighbors(int(node)):
                    nb = int(nb)
                    if nb not in visited:
                        visited.add(nb)
                        expand.append(nb)
            if expand:
                merged = np.unique(np.concatenate([best_ids, np.array(expand, dtype=np.int64)]))
            else:
                merged = best_ids
            cand_ids, _ = exact_l2_topk(base[merged], query, min(args.beam_size, merged.shape[0]))
            best_ids = merged[cand_ids]
        final_ids, _ = exact_l2_topk(base[best_ids], query, min(args.topk, best_ids.shape[0]))
        found = best_ids[final_ids]
        wall_graph_ms += (time.perf_counter() - t2) * 1000.0
        eval_sum += len(visited)
        recall1 += recall_at_k(found, exact_ids, 1)
        recall10 += recall_at_k(found, exact_ids, min(args.topk, 10))
        if len(records) < args.examples:
            records.append(
                {
                    "query": int(qi),
                    "visited": int(len(visited)),
                    "exact_top_ids": [int(x) for x in exact_ids[: args.topk].tolist()],
                    "graph_top_ids": [int(x) for x in found[: args.topk].tolist()],
                }
            )
    qn = float(args.queries)
    return {
        "mode": "local-graph",
        "dataset": args.dataset,
        "query_start": int(args.query_start),
        "queries": int(args.queries),
        "topk": int(args.topk),
        "max_vectors": int(max_vectors),
        "projection": "pca",
        "spr_dims": int(args.spr_dims),
        "morton_bits": int(args.morton_bits),
        "graph_degree": int(args.graph_degree),
        "graph_window": int(args.graph_window),
        "graph_rounds": int(args.graph_rounds),
        "beam_size": int(args.beam_size),
        "build_ms": float(build_ms),
        "averages": {
            "visited": float(eval_sum / qn),
            "scan_fraction": float((eval_sum / qn) / max(1, max_vectors)),
            "recall_at_1": float(recall1 / qn),
            "recall_at_10": float(recall10 / qn),
            "wall_exact_ms": float(wall_exact_ms / qn),
            "wall_graph_ms": float(wall_graph_ms / qn),
        },
        "examples": records,
    }


def build_pca_morton_table(base, dims, bits):
    mean = base.mean(axis=0, dtype=np.float64).astype(np.float32)
    centered = base - mean.reshape(1, -1)
    centered64 = centered.astype(np.float64, copy=False)
    with np.errstate(invalid="ignore"):
        cov = (centered64.T @ centered64) / float(max(1, base.shape[0] - 1))
    if not np.isfinite(cov).all():
        raise ValueError("PCA covariance contains non-finite values")
    _, vecs = np.linalg.eigh(cov)
    proj = vecs[:, -dims:].astype(np.float32)
    base_proj = centered @ proj
    codes, lo, span = morton_codes(base_proj, bits)
    order = np.argsort(codes, kind="stable")
    return {
        "mean": mean,
        "proj": proj,
        "base_proj": base_proj,
        "codes": codes,
        "lo": lo,
        "span": span,
        "order": order,
        "sorted_codes": codes[order],
    }


def spr_candidates_for_query(table, query, max_vectors, bucket_size, probe_buckets, bits):
    num_buckets = int(np.ceil(max_vectors / float(bucket_size)))
    half = probe_buckets // 2
    qproj = (query - table["mean"]) @ table["proj"]
    qcode = morton_query_code(qproj, table["lo"], table["span"], bits)
    pos = int(np.searchsorted(table["sorted_codes"], qcode, side="left"))
    center_bucket = min(num_buckets - 1, max(0, pos // bucket_size))
    first_bucket = max(0, center_bucket - half)
    last_bucket = min(num_buckets, first_bucket + probe_buckets)
    first_bucket = max(0, last_bucket - probe_buckets)
    return table["order"][first_bucket * bucket_size : min(max_vectors, last_bucket * bucket_size)]


def build_lsh_tables(base, table_count, bit_count, seed):
    rng = np.random.default_rng(seed)
    mean = base.mean(axis=0, dtype=np.float64).astype(np.float32)
    centered = base - mean.reshape(1, -1)
    tables = []
    for _ in range(table_count):
        proj = rng.normal(size=(base.shape[1], bit_count)).astype(np.float32)
        proj /= np.maximum(np.linalg.norm(proj, axis=0, keepdims=True), 1e-6)
        codes = pack_sign_codes(centered @ proj)
        buckets = {}
        for idx, code in enumerate(codes.tolist()):
            buckets.setdefault(int(code), []).append(idx)
        tables.append({"proj": proj, "buckets": buckets})
    return mean, tables


def lsh_candidates_for_query(mean, tables, query):
    qcentered = query - mean
    cand = []
    for table in tables:
        qcode = int(pack_sign_codes((qcentered.reshape(1, -1) @ table["proj"]).reshape(1, -1))[0])
        cand.extend(table["buckets"].get(qcode, []))
    if not cand:
        return np.empty((0,), dtype=np.int64)
    return np.array(sorted(set(cand)), dtype=np.int64)


def hamming_probe_codes(code, bits, radius):
    codes = [int(code)]
    if radius >= 1:
        for bit in range(bits):
            codes.append(int(code) ^ (1 << bit))
    if radius >= 2:
        for lo_bit in range(bits):
            for hi_bit in range(lo_bit + 1, bits):
                codes.append(int(code) ^ (1 << lo_bit) ^ (1 << hi_bit))
    if radius > 2:
        raise ValueError("LSH multi-probe radius > 2 is intentionally not supported")
    return codes


def lsh_candidates_for_query_with_counts(mean, tables, query, bit_count, radius, exact_weight, near_weight):
    qcentered = query - mean
    hits = {}
    for table in tables:
        qcode = int(pack_sign_codes((qcentered.reshape(1, -1) @ table["proj"]).reshape(1, -1))[0])
        for code in hamming_probe_codes(qcode, bit_count, radius):
            weight = exact_weight if code == qcode else near_weight
            for idx in table["buckets"].get(code, []):
                hits[int(idx)] = hits.get(int(idx), 0.0) + float(weight)
    if not hits:
        return np.empty((0,), dtype=np.int64), np.empty((0,), dtype=np.float32)
    items = sorted(hits.items())
    ids = np.fromiter((item[0] for item in items), dtype=np.int64, count=len(items))
    counts = np.fromiter((item[1] for item in items), dtype=np.float32, count=len(items))
    return ids, counts


def choose_adaptive_candidates(spr_table, query, spr_cand, lsh_cand, lsh_counts, budget, lsh_weight, spr_bonus):
    if lsh_cand.shape[0]:
        union = np.unique(np.concatenate([spr_cand, lsh_cand]))
    else:
        union = np.unique(spr_cand)
    if union.shape[0] == 0 or budget <= 0 or union.shape[0] <= budget:
        return union, union

    spr_mask = np.isin(union, spr_cand, assume_unique=True)
    count_map = {int(idx): float(cnt) for idx, cnt in zip(lsh_cand.tolist(), lsh_counts.tolist())}
    count = np.array([count_map.get(int(idx), 0.0) for idx in union], dtype=np.float32)
    qproj = (query - spr_table["mean"]) @ spr_table["proj"]
    delta = spr_table["base_proj"][union] - qproj.reshape(1, -1)
    proj_dist = np.einsum("ij,ij->i", delta, delta, dtype=np.float32)
    norm = float(np.percentile(proj_dist, 75)) if proj_dist.shape[0] else 1.0
    norm = max(norm, 1e-6)
    score = (proj_dist / norm) - float(lsh_weight) * count - float(spr_bonus) * spr_mask.astype(np.float32)
    keep = min(int(budget), score.shape[0])
    order = np.argpartition(score, keep - 1)[:keep]
    order = order[np.lexsort((union[order], score[order]))]
    return union[order].astype(np.int64), union


def estimate_wse_prefilter_ms(scan_fraction, dim, target_vectors, wse_pes, vecs_per_pe):
    # Calibrated from spr_lsh_prefilter_sim_w8_h8_d120_v64.json on WSE-3:
    # mode 0 full scan: 0.249958 ms; mode 3 SPR|LSH: 0.098039 ms at 11.46875/64 active vectors.
    dim_chunk = 120
    dim_chunks = int(np.ceil(float(dim) / float(dim_chunk)))
    full_ms = 0.24995882352941176
    hybrid_ms = 0.09803882352941176
    hybrid_frac = 11.46875 / 64.0
    slope = (full_ms - hybrid_ms) / max(1e-6, 1.0 - hybrid_frac)
    intercept = max(0.0, hybrid_ms - slope * hybrid_frac)
    d120_ms = intercept + slope * max(0.0, min(1.0, float(scan_fraction)))
    tile_capacity = 64 * max(1, int(vecs_per_pe))
    tiles_needed = int(np.ceil(max(1, int(target_vectors)) / float(tile_capacity)))
    tiles_available = max(1, int(wse_pes) // max(1, 64 * dim_chunks))
    waves = int(np.ceil(tiles_needed / float(tiles_available)))
    reduce_ms = 0.03 if dim_chunks > 1 else 0.01
    return {
        "model": "calibrated_8x8_d120_v64_prefilter",
        "scan_fraction": float(scan_fraction),
        "target_vectors": int(target_vectors),
        "dim": int(dim),
        "dim_chunks_120": int(dim_chunks),
        "vecs_per_pe": int(vecs_per_pe),
        "wse_pes": int(wse_pes),
        "tiles_needed": int(tiles_needed),
        "tiles_available": int(tiles_available),
        "waves": int(waves),
        "parallel_dim_split_ms": float(d120_ms * waves + reduce_ms),
        "serial_dim_chunks_ms": float(d120_ms * dim_chunks * waves),
    }


def run_adaptive_hybrid(args):
    base, query_batch, max_vectors = load_raw_subset(args)
    t0 = time.perf_counter()
    spr_table = build_pca_morton_table(base, args.spr_dims, args.morton_bits)
    lsh_mean, lsh_tables = build_lsh_tables(base, args.lsh_tables, args.lsh_bits, args.seed)
    qbase = lo = scale = scale_sq = None
    if args.rerank == "quant":
        qbase, lo, scale, scale_sq = quantize_scalar(base, args.quant_bits)
    build_ms = (time.perf_counter() - t0) * 1000.0

    recall1 = 0.0
    recall10 = 0.0
    selected_exact_recall1 = 0.0
    selected_exact_recall10 = 0.0
    spr_sum = 0
    lsh_sum = 0
    union_sum = 0
    selected_sum = 0
    wall_exact_ms = 0.0
    wall_hybrid_ms = 0.0
    records = []
    for local_qi, query in enumerate(query_batch):
        qi = args.query_start + local_qi
        t1 = time.perf_counter()
        exact_ids, _ = exact_l2_topk(base, query, args.topk)
        wall_exact_ms += (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        spr_cand = spr_candidates_for_query(
            spr_table, query, max_vectors, args.bucket_size, args.spr_probe_buckets, args.morton_bits
        )
        lsh_cand, lsh_counts = lsh_candidates_for_query_with_counts(
            lsh_mean,
            lsh_tables,
            query,
            args.lsh_bits,
            args.lsh_radius,
            args.lsh_exact_weight,
            args.lsh_near_weight,
        )
        selected, union = choose_adaptive_candidates(
            spr_table,
            query,
            spr_cand,
            lsh_cand,
            lsh_counts,
            args.candidate_budget,
            args.lsh_weight,
            args.spr_bonus,
        )
        if selected.shape[0]:
            exact_sel_ids, _ = exact_l2_topk(base[selected], query, args.topk)
            exact_sel_found = selected[exact_sel_ids]
            if args.rerank == "quant":
                found, _ = quantized_l2_topk_indices(
                    qbase, scale_sq, query, lo, scale, args.quant_bits, selected, args.topk
                )
            else:
                found = exact_sel_found
        else:
            exact_sel_found = np.full(args.topk, -1, dtype=np.int64)
            found = np.full(args.topk, -1, dtype=np.int64)
        wall_hybrid_ms += (time.perf_counter() - t2) * 1000.0

        recall1 += recall_at_k(found, exact_ids, 1)
        recall10 += recall_at_k(found, exact_ids, min(args.topk, 10))
        selected_exact_recall1 += recall_at_k(exact_sel_found, exact_ids, 1)
        selected_exact_recall10 += recall_at_k(exact_sel_found, exact_ids, min(args.topk, 10))
        spr_sum += int(spr_cand.shape[0])
        lsh_sum += int(lsh_cand.shape[0])
        union_sum += int(union.shape[0])
        selected_sum += int(selected.shape[0])
        if len(records) < args.examples:
            records.append(
                {
                    "query": int(qi),
                    "spr_candidates": int(spr_cand.shape[0]),
                    "lsh_candidates": int(lsh_cand.shape[0]),
                    "union_candidates": int(union.shape[0]),
                    "selected_candidates": int(selected.shape[0]),
                    "exact_top_ids": [int(x) for x in exact_ids[: args.topk].tolist()],
                    "selected_exact_top_ids": [int(x) for x in exact_sel_found[: args.topk].tolist()],
                    "final_top_ids": [int(x) for x in found[: args.topk].tolist()],
                }
            )

    qn = float(args.queries)
    selected_fraction = (selected_sum / qn) / max(1, max_vectors)
    target_vectors = int(args.target_vectors) if int(args.target_vectors) > 0 else max_vectors
    return {
        "mode": "adaptive-hybrid",
        "dataset": args.dataset,
        "query_start": int(args.query_start),
        "queries": int(args.queries),
        "topk": int(args.topk),
        "max_vectors": int(max_vectors),
        "target_vectors": int(target_vectors),
        "spr_projection": "pca",
        "spr_dims": int(args.spr_dims),
        "spr_probe_buckets": int(args.spr_probe_buckets),
        "bucket_size": int(args.bucket_size),
        "lsh_tables": int(args.lsh_tables),
        "lsh_bits": int(args.lsh_bits),
        "lsh_radius": int(args.lsh_radius),
        "candidate_budget": int(args.candidate_budget),
        "rerank": args.rerank,
        "quant_bits": int(args.quant_bits),
        "build_ms": float(build_ms),
        "averages": {
            "spr_candidates": float(spr_sum / qn),
            "lsh_candidates": float(lsh_sum / qn),
            "union_candidates": float(union_sum / qn),
            "selected_candidates": float(selected_sum / qn),
            "union_scan_fraction": float((union_sum / qn) / max(1, max_vectors)),
            "scan_fraction": float(selected_fraction),
            "recall_at_1": float(recall1 / qn),
            "recall_at_10": float(recall10 / qn),
            "selected_exact_recall_at_1": float(selected_exact_recall1 / qn),
            "selected_exact_recall_at_10": float(selected_exact_recall10 / qn),
            "wall_exact_ms": float(wall_exact_ms / qn),
            "wall_hybrid_ms": float(wall_hybrid_ms / qn),
            "cpu_exact_projected_target_ms": float((wall_exact_ms / qn) * target_vectors / max(1, max_vectors)),
            "cpu_hybrid_projected_target_ms": float((wall_hybrid_ms / qn) * target_vectors / max(1, max_vectors)),
        },
        "wse_estimate": estimate_wse_prefilter_ms(
            selected_fraction, base.shape[1], target_vectors, args.wse_pes, args.wse_vecs_per_pe
        ),
        "examples": records,
    }


def run_hybrid_prefilter(args):
    base, query_batch, max_vectors = load_raw_subset(args)
    t0 = time.perf_counter()
    spr_table = build_pca_morton_table(base, args.spr_dims, args.morton_bits)
    lsh_mean, lsh_tables = build_lsh_tables(base, args.lsh_tables, args.lsh_bits, args.seed)
    build_ms = (time.perf_counter() - t0) * 1000.0

    recall1 = 0.0
    recall10 = 0.0
    spr_recall10 = 0.0
    lsh_recall10 = 0.0
    spr_sum = 0
    lsh_sum = 0
    union_sum = 0
    wall_exact_ms = 0.0
    wall_hybrid_ms = 0.0
    records = []
    for local_qi, query in enumerate(query_batch):
        qi = args.query_start + local_qi
        t1 = time.perf_counter()
        exact_ids, _ = exact_l2_topk(base, query, args.topk)
        wall_exact_ms += (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        spr_cand = spr_candidates_for_query(
            spr_table, query, max_vectors, args.bucket_size, args.spr_probe_buckets, args.morton_bits
        )
        lsh_cand = lsh_candidates_for_query(lsh_mean, lsh_tables, query)
        union = np.unique(np.concatenate([spr_cand, lsh_cand])) if lsh_cand.shape[0] else np.unique(spr_cand)
        found_ids, _ = exact_l2_topk(base[union], query, args.topk)
        found = union[found_ids]
        wall_hybrid_ms += (time.perf_counter() - t2) * 1000.0

        spr_ids, _ = exact_l2_topk(base[spr_cand], query, args.topk)
        lsh_ids, _ = exact_l2_topk(base[lsh_cand], query, args.topk) if lsh_cand.shape[0] else (np.full(args.topk, -1), None)
        spr_found = spr_cand[spr_ids]
        lsh_found = lsh_cand[lsh_ids] if lsh_cand.shape[0] else np.full(args.topk, -1)

        recall1 += recall_at_k(found, exact_ids, 1)
        recall10 += recall_at_k(found, exact_ids, min(args.topk, 10))
        spr_recall10 += recall_at_k(spr_found, exact_ids, min(args.topk, 10))
        lsh_recall10 += recall_at_k(lsh_found, exact_ids, min(args.topk, 10))
        spr_sum += int(spr_cand.shape[0])
        lsh_sum += int(lsh_cand.shape[0])
        union_sum += int(union.shape[0])
        if len(records) < args.examples:
            records.append(
                {
                    "query": int(qi),
                    "spr_candidates": int(spr_cand.shape[0]),
                    "lsh_candidates": int(lsh_cand.shape[0]),
                    "union_candidates": int(union.shape[0]),
                    "exact_top_ids": [int(x) for x in exact_ids[: args.topk].tolist()],
                    "hybrid_top_ids": [int(x) for x in found[: args.topk].tolist()],
                }
            )
    qn = float(args.queries)
    return {
        "mode": "hybrid-prefilter",
        "dataset": args.dataset,
        "query_start": int(args.query_start),
        "queries": int(args.queries),
        "topk": int(args.topk),
        "max_vectors": int(max_vectors),
        "spr_projection": "pca",
        "spr_dims": int(args.spr_dims),
        "spr_probe_buckets": int(args.spr_probe_buckets),
        "bucket_size": int(args.bucket_size),
        "lsh_tables": int(args.lsh_tables),
        "lsh_bits": int(args.lsh_bits),
        "build_ms": float(build_ms),
        "averages": {
            "spr_candidates": float(spr_sum / qn),
            "lsh_candidates": float(lsh_sum / qn),
            "union_candidates": float(union_sum / qn),
            "scan_fraction": float((union_sum / qn) / max(1, max_vectors)),
            "recall_at_1": float(recall1 / qn),
            "recall_at_10": float(recall10 / qn),
            "spr_only_recall_at_10": float(spr_recall10 / qn),
            "lsh_only_recall_at_10": float(lsh_recall10 / qn),
            "wall_exact_ms": float(wall_exact_ms / qn),
            "wall_hybrid_ms": float(wall_hybrid_ms / qn),
        },
        "examples": records,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=[
            "bucketed-pq",
            "spr-morton",
            "quantized-scan",
            "lsh",
            "local-graph",
            "hybrid-prefilter",
            "adaptive-hybrid",
        ],
        required=True,
    )
    parser.add_argument("--dataset", choices=sorted(DATASETS), default="sift")
    parser.add_argument("--queries", type=int, default=20)
    parser.add_argument("--query-start", type=int, default=0)
    parser.add_argument("--nprobe", type=int, default=4)
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--bucket-size", type=int, default=256)
    parser.add_argument("--examples", type=int, default=3)
    parser.add_argument("--max-vectors", type=int, default=50000)
    parser.add_argument("--spr-dims", type=int, default=4)
    parser.add_argument("--spr-tables", type=int, default=1)
    parser.add_argument("--projection", choices=["random", "pca"], default="random")
    parser.add_argument("--morton-bits", type=int, default=15)
    parser.add_argument("--spr-probe-buckets", type=int, default=16)
    parser.add_argument("--quant-bits", type=int, default=4)
    parser.add_argument("--block-size", type=int, default=8192)
    parser.add_argument("--lsh-tables", type=int, default=8)
    parser.add_argument("--lsh-bits", type=int, default=12)
    parser.add_argument("--lsh-radius", type=int, default=0)
    parser.add_argument("--lsh-exact-weight", type=float, default=1.0)
    parser.add_argument("--lsh-near-weight", type=float, default=0.35)
    parser.add_argument("--candidate-budget", type=int, default=4096)
    parser.add_argument("--lsh-weight", type=float, default=0.20)
    parser.add_argument("--spr-bonus", type=float, default=0.05)
    parser.add_argument("--rerank", choices=["exact", "quant"], default="exact")
    parser.add_argument("--target-vectors", type=int, default=1000000)
    parser.add_argument("--wse-pes", type=int, default=850000)
    parser.add_argument("--wse-vecs-per-pe", type=int, default=64)
    parser.add_argument("--graph-degree", type=int, default=16)
    parser.add_argument("--graph-window", type=int, default=64)
    parser.add_argument("--graph-rounds", type=int, default=8)
    parser.add_argument("--beam-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    if args.mode == "bucketed-pq":
        result = run_bucketed_pq(args)
    elif args.mode == "spr-morton":
        result = run_spr_morton(args)
    elif args.mode == "quantized-scan":
        result = run_quantized_scan(args)
    elif args.mode == "lsh":
        result = run_lsh(args)
    elif args.mode == "local-graph":
        result = run_local_graph(args)
    elif args.mode == "hybrid-prefilter":
        result = run_hybrid_prefilter(args)
    else:
        result = run_adaptive_hybrid(args)

    text = json.dumps(result, indent=2, sort_keys=True)
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
            f.write("\n")


if __name__ == "__main__":
    main()
