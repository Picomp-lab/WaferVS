import os
import struct
from dataclasses import dataclass

import numpy as np


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "../../../.."))


@dataclass
class ScanCase:
    selected: np.ndarray
    code_list: np.ndarray
    ids: np.ndarray
    codes: np.ndarray
    packed_codes: np.ndarray
    lut: np.ndarray
    ref_dist: float
    ref_id: int
    ref_dists: np.ndarray
    ref_ids: np.ndarray
    meta: dict
    codebooks: np.ndarray | None = None
    residuals: np.ndarray | None = None


def float_to_u32(value):
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def make_u48(words):
    return int(words[0]) | (int(words[1]) << 16) | (int(words[2]) << 32)


def decode_time(raw, pes):
    vals = raw.reshape(pes, 3)
    starts = np.zeros(pes, dtype=np.int64)
    ends = np.zeros(pes, dtype=np.int64)
    for pe in range(pes):
        t0 = float_to_u32(vals[pe, 0])
        t1 = float_to_u32(vals[pe, 1])
        t2 = float_to_u32(vals[pe, 2])
        starts[pe] = make_u48([t0 & 0xFFFF, (t0 >> 16) & 0xFFFF, t1 & 0xFFFF])
        ends[pe] = make_u48([(t1 >> 16) & 0xFFFF, t2 & 0xFFFF, (t2 >> 16) & 0xFFFF])
    return starts, ends


def total_pes(args):
    return args.width * args.height


def code_words_per_vec(m):
    return (int(m) + 3) // 4


def pack_codes_u8_to_u32(codes, m):
    words_per_vec = code_words_per_vec(m)
    packed = np.zeros((codes.shape[0], words_per_vec), dtype=np.uint32)
    for sub in range(m):
        word = sub // 4
        shift = (sub % 4) * 8
        packed[:, word] |= (codes[:, sub].astype(np.uint32) & np.uint32(0xFF)) << np.uint32(shift)
    return packed


def load_fvecs(path, max_rows=None):
    raw = np.fromfile(path, dtype=np.int32)
    if raw.size == 0:
        return np.empty((0, 0), dtype=np.float32)
    dim = int(raw[0])
    row_words = dim + 1
    rows = raw.size // row_words
    if max_rows is not None:
        rows = min(rows, max_rows)
    raw = raw[: rows * row_words].reshape(rows, row_words)
    if not np.all(raw[:, 0] == dim):
        raise ValueError(f"bad fvecs dimension header in {path}")
    return raw[:, 1:].view(np.float32)


def load_ivecs(path, max_rows=None):
    raw = np.fromfile(path, dtype=np.int32)
    if raw.size == 0:
        return np.empty((0, 0), dtype=np.int32)
    dim = int(raw[0])
    row_words = dim + 1
    rows = raw.size // row_words
    if max_rows is not None:
        rows = min(rows, max_rows)
    raw = raw[: rows * row_words].reshape(rows, row_words)
    if not np.all(raw[:, 0] == dim):
        raise ValueError(f"bad ivecs dimension header in {path}")
    return raw[:, 1:].copy()


def load_queries(path, query_index):
    if path.endswith(".npy"):
        return np.load(path, mmap_mode="r")[query_index].astype(np.float32)
    return load_fvecs(path, max_rows=query_index + 1)[query_index].astype(np.float32)


def load_groundtruth(path, query_index):
    if not path:
        return None
    if path.endswith(".npy"):
        return np.load(path, mmap_mode="r")[query_index]
    return load_ivecs(path, max_rows=query_index + 1)[query_index]


def select_topk(candidates, topk):
    candidates.sort(key=lambda x: (float(x[0]), int(x[1])))
    keep = candidates[:topk]
    while len(keep) < topk:
        keep.append((np.float32(1.0e9), -1))
    return (
        np.array([float(x[0]) for x in keep], dtype=np.float32),
        np.array([int(x[1]) for x in keep], dtype=np.int64),
    )


def make_synthetic_case(args):
    rng = np.random.default_rng(args.seed)
    total_codes = total_pes(args) * args.codes_per_pe
    logical_nprobe = args.serial_probes if args.serial_probes > 0 else args.nprobe
    selected = np.arange(1, logical_nprobe + 1, dtype=np.uint32)
    list_choices = np.arange(0, logical_nprobe + 1, dtype=np.uint32)
    code_list = rng.choice(list_choices, size=total_codes).astype(np.uint32)
    code_list[: logical_nprobe] = selected
    ids = np.arange(total_codes, dtype=np.uint32) + 1000
    codes = rng.integers(0, args.ks, size=(total_codes, args.m), dtype=np.uint32)
    dsub = int(getattr(args, "dsub", 4))
    args.dsub = dsub
    codebooks = rng.uniform(-1.0, 1.0, size=(args.m, args.ks, dsub)).astype(np.float32)
    residuals = rng.uniform(-1.0, 1.0, size=(logical_nprobe, args.m, dsub)).astype(np.float32)
    lut = np.empty((logical_nprobe, args.m, args.ks), dtype=np.float32)
    for p in range(logical_nprobe):
        for sub in range(args.m):
            diff = codebooks[sub] - residuals[p, sub].reshape(1, dsub)
            lut[p, sub] = np.sum(diff * diff, axis=1)

    candidates = []
    for i in range(total_codes):
        for p, lid in enumerate(selected):
            if code_list[i] == lid:
                dist = np.float32(0.0)
                for sub in range(args.m):
                    dist = np.float32(dist + lut[p, sub, codes[i, sub]])
                candidates.append((dist, int(ids[i])))
    ref_dists, ref_ids = select_topk(candidates, args.topk)

    return ScanCase(
        selected=selected,
        code_list=code_list,
        ids=ids,
        codes=codes,
        packed_codes=pack_codes_u8_to_u32(codes, args.m),
        lut=lut,
        ref_dist=float(ref_dists[0]),
        ref_id=int(ref_ids[0]),
        ref_dists=ref_dists,
        ref_ids=ref_ids,
        meta={"dataset": "synthetic", "logical_codes": int(total_codes)},
        codebooks=codebooks,
        residuals=residuals,
    )


def faiss_selected_lists(index, centroids, query, nprobe):
    coarse_dist = np.sum((centroids.astype(np.float32) - query.reshape(1, -1)) ** 2, axis=1)
    return np.argsort(coarse_dist)[:nprobe].astype(np.uint32), coarse_dist


def load_pqcodes_for_lists(index, list_ids):
    import faiss

    pq = index.pq
    invlists = index.invlists
    all_codes = []
    all_ids = []
    code_list = []
    list_sizes = []
    offsets = {}
    cursor = 0
    for lid in list_ids:
        lid_int = int(lid)
        size = int(invlists.list_size(lid_int))
        list_sizes.append(size)
        offsets[lid_int] = (cursor, cursor + size)
        if size == 0:
            continue
        codes_ptr = invlists.get_codes(lid_int)
        codes = faiss.rev_swig_ptr(codes_ptr, size * pq.M)
        codes = np.frombuffer(codes, dtype=np.uint8).reshape(size, pq.M).copy()
        ids_ptr = invlists.get_ids(lid_int)
        ids = faiss.rev_swig_ptr(ids_ptr, size)
        ids = np.array(ids, dtype=np.int64)
        all_codes.append(codes)
        all_ids.append(ids)
        code_list.append(np.full(size, lid_int, dtype=np.uint32))
        cursor += size

    if not all_codes:
        return (
            np.empty((0, pq.M), dtype=np.uint8),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.uint32),
            list_sizes,
            offsets,
        )
    return (
        np.vstack(all_codes),
        np.concatenate(all_ids),
        np.concatenate(code_list),
        list_sizes,
        offsets,
    )


def resident_list_ids(args, index, selected):
    if args.resident_mode == "selected":
        return [int(x) for x in selected.tolist()]
    if args.resident_list_limit > 0:
        base = list(range(min(args.resident_list_limit, index.nlist)))
    else:
        base = list(range(index.nlist))
    seen = set(base)
    for lid in selected.tolist():
        lid = int(lid)
        if lid not in seen:
            base.append(lid)
            seen.add(lid)
    return base


def compute_adc_ref_from_offsets(codes, ids, offsets, selected, lut, m, topk):
    candidates = []
    for p, lid in enumerate(selected.tolist()):
        start, end = offsets[int(lid)]
        for i in range(start, end):
            dist = np.float32(0.0)
            for sub in range(m):
                dist = np.float32(dist + lut[p, sub, codes[i, sub]])
            candidates.append((dist, int(ids[i])))
    return select_topk(candidates, topk)


def compute_adc_ref_from_windows(codes, ids, windows, selected, lut, m, topk):
    candidates = []
    for p, lid in enumerate(selected.tolist()):
        win = windows[int(lid)]
        starts = win["starts"]
        lens = win["lens"]
        for pe in range(len(starts)):
            base = pe * win["codes_per_pe"] + int(starts[pe])
            for off in range(int(lens[pe])):
                i = base + off
                dist = np.float32(0.0)
                for sub in range(m):
                    dist = np.float32(dist + lut[p, sub, codes[i, sub]])
                candidates.append((dist, int(ids[i])))
    return select_topk(candidates, topk)


def make_striped_resident(index, list_ids, selected, args):
    import faiss

    pq = index.pq
    pes = total_pes(args)
    chunk = max(1, int(args.resident_chunk_size))
    local_codes = [[] for _ in range(pes)]
    local_ids = [[] for _ in range(pes)]
    local_lids = [[] for _ in range(pes)]
    local_counts = [0 for _ in range(pes)]
    selected_set = {int(x) for x in selected.tolist()}
    selected_windows = {}
    list_sizes = []
    next_pe = 0

    for lid in list_ids:
        lid = int(lid)
        size = int(index.invlists.list_size(lid))
        list_sizes.append(size)
        if size == 0:
            if lid in selected_set:
                selected_windows[lid] = {
                    "starts": np.zeros(pes, dtype=np.uint32),
                    "lens": np.zeros(pes, dtype=np.uint32),
                }
            continue
        codes_ptr = index.invlists.get_codes(lid)
        list_codes = faiss.rev_swig_ptr(codes_ptr, size * pq.M)
        list_codes = np.frombuffer(list_codes, dtype=np.uint8).reshape(size, pq.M).copy()
        ids_ptr = index.invlists.get_ids(lid)
        list_ids_arr = np.array(faiss.rev_swig_ptr(ids_ptr, size), dtype=np.int64)
        if lid in selected_set:
            selected_windows[lid] = {
                "starts": np.zeros(pes, dtype=np.uint32),
                "lens": np.zeros(pes, dtype=np.uint32),
            }
        for start in range(0, size, chunk):
            end = min(size, start + chunk)
            pe = next_pe % pes
            next_pe += 1
            local_start = local_counts[pe]
            local_codes[pe].append(list_codes[start:end])
            local_ids[pe].append(list_ids_arr[start:end])
            local_lids[pe].append(np.full(end - start, lid, dtype=np.uint32))
            local_counts[pe] += end - start
            if lid in selected_set:
                win = selected_windows[lid]
                if int(win["lens"][pe]) == 0:
                    win["starts"][pe] = local_start
                win["lens"][pe] += end - start

    local_lens = [sum(part.shape[0] for part in parts) for parts in local_codes]
    required_cpp = max(local_lens) if local_lens else 0
    if args.codes_per_pe < required_cpp:
        print(
            f"[case] raising codes_per_pe from {args.codes_per_pe} to {required_cpp} "
            f"for striped resident PQ codes across {pes} PEs",
            flush=True,
        )
        args.codes_per_pe = required_cpp

    total_capacity = pes * args.codes_per_pe
    codes = np.zeros((total_capacity, args.m), dtype=np.uint32)
    ids = np.zeros(total_capacity, dtype=np.uint32)
    code_list = np.zeros(total_capacity, dtype=np.uint32)
    for pe in range(pes):
        if local_codes[pe]:
            c = np.vstack(local_codes[pe]).astype(np.uint32)
            i = np.concatenate(local_ids[pe])
            l = np.concatenate(local_lids[pe])
            if np.max(i) > np.iinfo(np.uint32).max:
                raise ValueError("id does not fit in u32")
            base = pe * args.codes_per_pe
            codes[base : base + c.shape[0]] = c
            ids[base : base + i.shape[0]] = i.astype(np.uint32)
            code_list[base : base + l.shape[0]] = l

    for win in selected_windows.values():
        win["codes_per_pe"] = args.codes_per_pe
    for lid, win in selected_windows.items():
        for pe in range(pes):
            start = int(win["starts"][pe])
            length = int(win["lens"][pe])
            if length == 0:
                continue
            base = pe * args.codes_per_pe + start
            segment = code_list[base : base + length]
            if not np.all(segment == np.uint32(lid)):
                raise RuntimeError(
                    f"striped window for list {lid} pe {pe} is not contiguous; "
                    f"start={start} len={length}"
                )
    return codes, ids, code_list, list_sizes, selected_windows, sum(local_lens), local_lens


def make_faiss_case(args):
    import faiss

    index = faiss.read_index(args.index_path)
    pq = index.pq
    args.m = int(pq.M)
    args.ks = int(1 << pq.nbits)
    args.dsub = int(pq.dsub)
    if pq.dsub * pq.M != index.d:
        raise ValueError(f"unexpected PQ shape: M={pq.M} dsub={pq.dsub} d={index.d}")

    query = load_queries(args.query_path, args.query_index)
    centroids = np.load(args.centroids_path).astype(np.float32)
    if centroids.shape != (index.nlist, index.d):
        raise ValueError(f"bad centroid shape {centroids.shape}, expected {(index.nlist, index.d)}")

    logical_nprobe = args.serial_probes if args.serial_probes > 0 else args.nprobe
    if args.selected_list_ids:
        selected = np.array([int(x) for x in args.selected_list_ids.split(",")], dtype=np.uint32)
        if selected.size != logical_nprobe:
            raise ValueError(f"--selected-list-ids has {selected.size} ids, expected {logical_nprobe}")
        coarse_dist = np.sum((centroids - query.reshape(1, -1)) ** 2, axis=1)
    else:
        selected, coarse_dist = faiss_selected_lists(index, centroids, query, logical_nprobe)

    resident_ids = resident_list_ids(args, index, selected)
    selected_windows = None
    local_lens = None
    offsets = {}
    if args.resident_mode == "striped-lists":
        codes, ids, code_list, list_sizes, selected_windows, total_codes, local_lens = make_striped_resident(
            index, resident_ids, selected, args
        )
    else:
        raw_codes, raw_ids, raw_code_list, list_sizes, offsets = load_pqcodes_for_lists(index, resident_ids)
        total_codes = int(raw_codes.shape[0])
        if total_codes == 0:
            raise ValueError(f"resident lists are empty: {resident_ids[:16]}")
        required_cpp = (total_codes + total_pes(args) - 1) // total_pes(args)
        if args.codes_per_pe < required_cpp:
            print(
                f"[case] raising codes_per_pe from {args.codes_per_pe} to {required_cpp} "
                f"for {total_codes} resident PQ codes across {total_pes(args)} PEs",
                flush=True,
            )
            args.codes_per_pe = required_cpp

        total_capacity = total_pes(args) * args.codes_per_pe
        codes = np.zeros((total_capacity, args.m), dtype=np.uint32)
        ids = np.zeros(total_capacity, dtype=np.uint32)
        code_list = np.zeros(total_capacity, dtype=np.uint32)
        codes[:total_codes] = raw_codes.astype(np.uint32)
        if np.max(raw_ids) > np.iinfo(np.uint32).max:
            raise ValueError("id does not fit in u32")
        ids[:total_codes] = raw_ids.astype(np.uint32)
        code_list[:total_codes] = raw_code_list

    codebooks = faiss.vector_to_array(pq.centroids).reshape(args.m, args.ks, pq.dsub).astype(np.float32)
    residuals = np.empty((logical_nprobe, args.m, pq.dsub), dtype=np.float32)
    lut = np.empty((logical_nprobe, args.m, args.ks), dtype=np.float32)
    by_residual = bool(getattr(index, "by_residual", True))
    for p, lid in enumerate(selected):
        residual = query - centroids[int(lid)] if by_residual else query
        for sub in range(args.m):
            lo = sub * pq.dsub
            hi = lo + pq.dsub
            residuals[p, sub] = residual[lo:hi]
            diff = codebooks[sub] - residual[lo:hi].reshape(1, pq.dsub)
            lut[p, sub] = np.sum(diff * diff, axis=1)

    if selected_windows is not None:
        ref_dists, ref_ids = compute_adc_ref_from_windows(
            codes, ids, selected_windows, selected, lut, args.m, args.topk
        )
    else:
        ref_dists, ref_ids = compute_adc_ref_from_offsets(
            codes, ids, offsets, selected, lut, args.m, args.topk
        )

    gt = load_groundtruth(args.groundtruth_path, args.query_index)
    index.nprobe = logical_nprobe
    faiss_dist, faiss_ids = index.search(query.reshape(1, -1), max(1, args.topk))
    meta = {
        "dataset": args.dataset,
        "query_index": int(args.query_index),
        "index_path": args.index_path,
        "selected": selected.astype(int).tolist(),
        "resident_mode": args.resident_mode,
        "resident_list_count": len(resident_ids),
        "resident_list_limit": int(args.resident_list_limit),
        "resident_total_codes": int(total_codes),
        "selected_list_sizes": [int(index.invlists.list_size(int(x))) for x in selected.tolist()],
        "resident_list_sizes": [int(x) for x in list_sizes[: min(len(list_sizes), 16)]],
        "list_offsets": {int(k): (int(v[0]), int(v[1])) for k, v in offsets.items()},
        "selected_windows": (
            {
                int(k): {
                    "starts": [int(x) for x in v["starts"].tolist()],
                    "lens": [int(x) for x in v["lens"].tolist()],
                    "codes_per_pe": int(v["codes_per_pe"]),
                }
                for k, v in selected_windows.items()
            }
            if selected_windows is not None
            else None
        ),
        "local_len_minmax": (
            [int(min(local_lens)), int(max(local_lens))]
            if local_lens is not None and len(local_lens)
            else None
        ),
        "local_lens": ([int(x) for x in local_lens] if local_lens is not None else None),
        "logical_codes": total_codes,
        "by_residual": by_residual,
        "groundtruth_top1": int(gt[0]) if gt is not None and len(gt) else None,
        "faiss_top1": int(faiss_ids[0, 0]),
        "faiss_dist_top1": float(faiss_dist[0, 0]),
        "adc_ref_top_ids": [int(x) for x in ref_ids.tolist()],
        "coarse_dist_selected": [float(coarse_dist[int(lid)]) for lid in selected],
    }
    return ScanCase(
        selected=selected,
        code_list=code_list,
        ids=ids,
        codes=codes,
        packed_codes=pack_codes_u8_to_u32(codes, args.m),
        lut=lut,
        ref_dist=float(ref_dists[0]),
        ref_id=int(ref_ids[0]),
        ref_dists=ref_dists,
        ref_ids=ref_ids,
        meta=meta,
        codebooks=codebooks,
        residuals=residuals,
    )


def make_case(args):
    if args.dataset == "synthetic":
        return make_synthetic_case(args)
    if args.dataset in ("sift-faiss", "gist-faiss"):
        return make_faiss_case(args)
    raise ValueError(f"unsupported dataset: {args.dataset}")


def merge_host_topk(dst_dists, dst_ids, cand_dists, cand_ids, topk):
    candidates = []
    for i in range(topk):
        if int(dst_ids[i]) >= 0:
            candidates.append((np.float32(dst_dists[i]), int(dst_ids[i])))
        if int(cand_ids[i]) >= 0:
            candidates.append((np.float32(cand_dists[i]), int(cand_ids[i])))
    return select_topk(candidates, topk)


def full_scan_window(args, logical_codes):
    pes = total_pes(args)
    starts = np.zeros(pes, dtype=np.uint32)
    lens = np.zeros(pes, dtype=np.uint32)
    for pe in range(pes):
        pe_start = pe * args.codes_per_pe
        lens[pe] = max(0, min(args.codes_per_pe, logical_codes - pe_start))
    return starts, lens, np.zeros(pes, dtype=np.uint32)


def list_scan_window(args, case, list_id):
    selected_windows = case.meta.get("selected_windows")
    if selected_windows and int(list_id) in selected_windows:
        win = selected_windows[int(list_id)]
        return (
            np.array(win["starts"], dtype=np.uint32),
            np.array(win["lens"], dtype=np.uint32),
            np.ones(total_pes(args), dtype=np.uint32),
        )
    offsets = case.meta.get("list_offsets")
    if not offsets or int(list_id) not in offsets:
        return full_scan_window(args, int(case.meta.get("logical_codes", total_pes(args) * args.codes_per_pe)))
    list_start, list_end = offsets[int(list_id)]
    pes = total_pes(args)
    starts = np.zeros(pes, dtype=np.uint32)
    lens = np.zeros(pes, dtype=np.uint32)
    for pe in range(pes):
        pe_start = pe * args.codes_per_pe
        pe_end = pe_start + args.codes_per_pe
        begin = max(pe_start, list_start)
        end = min(pe_end, list_end)
        if begin < end:
            starts[pe] = begin - pe_start
            lens[pe] = end - begin
    return starts, lens, np.ones(pes, dtype=np.uint32)


def add_common_args(parser):
    parser.add_argument("--width", type=int, default=4)
    parser.add_argument("--height", type=int, default=1)
    parser.add_argument("--m", type=int, default=8)
    parser.add_argument("--ks", type=int, default=16)
    parser.add_argument("--dsub", type=int, default=4)
    parser.add_argument("--codes-per-pe", type=int, default=32)
    parser.add_argument("--nprobe", type=int, default=2)
    parser.add_argument("--serial-probes", type=int, default=0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--tolerance", type=float, default=1e-4)
    parser.add_argument("--out", default=None)
    parser.add_argument("--dataset", choices=["synthetic", "sift-faiss", "gist-faiss"], default="synthetic")
    parser.add_argument("--index-path", default=os.path.join(REPO_ROOT, "data/ivf_pq_index.faiss"))
    parser.add_argument("--centroids-path", default=os.path.join(REPO_ROOT, "data/ivf_centroids.npy"))
    parser.add_argument("--query-path", default=os.path.join(REPO_ROOT, "data/sift_queries.npy"))
    parser.add_argument("--groundtruth-path", default=os.path.join(REPO_ROOT, "data/sift_groundtruth.npy"))
    parser.add_argument("--query-index", type=int, default=0)
    parser.add_argument("--selected-list-ids", default="")
    parser.add_argument("--resident-mode", choices=["selected", "all-lists", "striped-lists"], default="selected")
    parser.add_argument("--resident-list-limit", type=int, default=0)
    parser.add_argument("--resident-chunk-size", type=int, default=20)
    parser.add_argument("--lut-distribution", choices=["host-all", "row-bcast"], default="host-all")
    parser.add_argument("--topk", type=int, default=10)
    return parser
