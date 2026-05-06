#!/usr/bin/env python
import argparse
import copy
import json
import os
import sys
import time

import numpy as np
from cerebras.sdk.client import SdkCompiler
from cerebras.appliance.pb.sdk.sdk_common_pb2 import MemcpyDataType, MemcpyOrder
from cerebras.sdk.client import SdkRuntime


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "../../.."))
MICROBENCH_DIR = os.path.join(SCRIPT_DIR, "../microbench/ivf_pq_resident_scan")
sys.path.insert(0, os.path.abspath(MICROBENCH_DIR))

from case_data import (  # noqa: E402
    add_common_args,
    code_words_per_vec,
    decode_time,
    full_scan_window,
    list_scan_window,
    make_case,
    merge_host_topk,
    pack_codes_u8_to_u32,
    select_topk,
    total_pes,
)
from run_wse3 import d2h, h2d, h2d_rect, run_case  # noqa: E402


def d2h_rect(runner, sym, x, y, width, height, words, dtype, np_dtype):
    out = np.zeros(width * height * words, dtype=np_dtype)
    runner.memcpy_d2h(
        out,
        sym,
        x,
        y,
        width,
        height,
        words,
        streaming=False,
        data_type=dtype,
        order=MemcpyOrder.ROW_MAJOR,
        nonblock=False,
    )
    return out


def h2d_rect_runtime(runner, sym, data, x, y, width, height, words, dtype, nonblock=False):
    runner.memcpy_h2d(
        sym,
        data,
        x,
        y,
        width,
        height,
        words,
        streaming=False,
        data_type=dtype,
        order=MemcpyOrder.ROW_MAJOR,
        nonblock=nonblock,
    )


def compiled_nprobe_for(args):
    if args.serial_probes > 0:
        return args.parallel_probe_lanes if args.unified_sharded_residual else 1
    return args.nprobe


def artifact_json_path(args):
    compiled_nprobe = compiled_nprobe_for(args)
    mode = f"{args.lut_source}_{args.device_lut_mode}"
    if args.lut_source == "device" and args.device_lut_mode == "subspace":
        mode = f"{mode}_{args.subspace_lut_kernel}_{args.subspace_recv_mode}_lanes{args.parallel_probe_lanes}"
    if args.lut_source == "device" and args.device_lut_mode == "chunked-subspace":
        mode = f"{mode}_{args.chunked_reduce_mode}_dc{args.dsub_chunks}_lanes{args.parallel_probe_lanes}"
        if args.static_lut_groups:
            mode = f"{mode}_staticgroups"
        if args.packed_scan_config:
            mode = f"{mode}_scancfg"
        if args.device_residual_bcast:
            cache = "selcache_toprowbcast" if args.residual_bcast_cache_selected_centroids else f"nl{args.nlist}"
            mode = f"{mode}_qcentroidbcast_{cache}"
        unified_coarse_cycles = 0
        if args.unified_device_coarse:
            mode = (
                f"{mode}_unifiedcoarse"
                f"_cd{args.coarse_dim_chunks}x{args.coarse_chunk_dim}"
                f"_grp{args.coarse_groups_per_row}x{args.coarse_centroids_per_row}"
            )
        if args.unified_sharded_residual:
            mode = f"{mode}_shardedresidual"
    name = (
        f"artifact_retrieval_resident_pq_w{args.width}_h{args.height}"
        f"_m{args.m}_ks{args.ks}_ds{args.dsub}_cpp{args.codes_per_pe}"
        f"_np{compiled_nprobe}_tk{args.topk}_{mode}.json"
    )
    return os.path.join(args.compile_out, name)


def compile_layout(args):
    compiled_nprobe = compiled_nprobe_for(args)
    os.makedirs(args.compile_out, exist_ok=True)
    if args.simulator:
        fabric_dims = f"{args.width + 7},{args.height + 2}"
        channels = max(1, min(args.channels, args.height))
    else:
        fabric_dims = args.fabric_dims
        channels = args.channels

    if args.lut_source == "device" and args.device_lut_mode == "chunked-subspace":
        if args.m != 8:
            raise ValueError("--device-lut-mode chunked-subspace currently requires M=8")
        if args.scan_width != 1:
            raise ValueError("--device-lut-mode chunked-subspace currently requires --scan-width 1")
        if args.dsub % args.dsub_chunks != 0:
            raise ValueError("--dsub must be divisible by --dsub-chunks")
        expected_producers = 4 * args.dsub_chunks
        if args.producer_width != expected_producers:
            raise ValueError(f"chunked-subspace requires --producer-width {expected_producers}")
        if args.width != args.parallel_probe_lanes * (args.producer_width + args.scan_width):
            raise ValueError("chunked-subspace requires width == parallel_probe_lanes * (producer_width + scan_width)")
        params = ",".join(
            [
                f"WIDTH:{args.width}",
                f"HEIGHT:{args.height}",
                f"PRODUCER_WIDTH:{args.producer_width}",
                f"SCAN_WIDTH:{args.scan_width}",
                f"M:{args.m}",
                f"KS:{args.ks}",
                f"DSUB:{args.dsub}",
                f"DSUB_CHUNKS:{args.dsub_chunks}",
                f"CODES_PER_PE:{args.codes_per_pe}",
                f"CODE_WORDS_PER_VEC:{code_words_per_vec(args.m)}",
                f"NLIST:{args.serial_probes if args.residual_bcast_cache_selected_centroids else args.nlist}",
                f"DEVICE_RESIDUAL_BCAST:{1 if args.device_residual_bcast else 0}",
                f"NPROBE:{compiled_nprobe}",
                f"TOPK:{args.topk}",
                f"CHUNKED_REDUCE_STREAM:{1 if args.chunked_reduce_mode == 'stream' else 0}",
                f"CHUNKED_REDUCE_PACKED:{1 if args.chunked_reduce_mode == 'packed' else 0}",
                "SLOT0_COLOR_ID:6",
                "SLOT1_COLOR_ID:7",
                "SLOT2_COLOR_ID:8",
                "SLOT3_COLOR_ID:9",
                "SLOT0_QID:4",
                "SLOT1_QID:5",
                "SLOT2_QID:6",
                "SLOT3_QID:7",
                f"UNIFIED_COARSE:{1 if args.unified_device_coarse else 0}",
                f"COARSE_DIM_CHUNKS:{args.coarse_dim_chunks}",
                f"COARSE_GROUPS_PER_ROW:{args.coarse_groups_per_row}",
                f"COARSE_CHUNK_DIM:{args.coarse_chunk_dim}",
                f"COARSE_CENTROIDS_PER_ROW:{args.coarse_centroids_per_row}",
                f"COARSE_NLIST:{args.nlist}",
                f"COARSE_TOPK:{args.serial_probes if args.serial_probes > 0 else args.nprobe}",
                f"COARSE_ROOT_X:{args.coarse_root_x}",
                f"SHARDED_RESIDUAL:{1 if args.unified_sharded_residual else 0}",
            ]
        )
        csl_main = "resident_pq_chunked_lut_layout.csl"
    elif args.lut_source == "device" and args.device_lut_mode == "subspace":
        if args.m != 8:
            raise ValueError("--device-lut-mode subspace currently requires M=8")
        if args.producer_width != 4:
            raise ValueError("--device-lut-mode subspace currently requires --producer-width 4")
        if args.scan_width != 1:
            raise ValueError("--device-lut-mode subspace currently requires --scan-width 1")
        if args.parallel_probe_lanes < 1:
            raise ValueError("--parallel-probe-lanes must be >= 1")
        if args.width != args.parallel_probe_lanes * (args.producer_width + args.scan_width):
            raise ValueError("subspace mode requires width == parallel_probe_lanes * (producer_width + scan_width)")
        params = ",".join(
            [
                f"WIDTH:{args.width}",
                f"HEIGHT:{args.height}",
                f"PRODUCER_WIDTH:{args.producer_width}",
                f"SCAN_WIDTH:{args.scan_width}",
                f"M:{args.m}",
                f"KS:{args.ks}",
                f"DSUB:{args.dsub}",
                f"CODES_PER_PE:{args.codes_per_pe}",
                f"CODE_WORDS_PER_VEC:{code_words_per_vec(args.m)}",
                f"NPROBE:{compiled_nprobe}",
                f"TOPK:{args.topk}",
                "PAIR0_COLOR_ID:3",
                "PAIR1_COLOR_ID:4",
                "PAIR2_COLOR_ID:5",
                "PAIR3_COLOR_ID:6",
                "PAIR0_QID:4",
                "PAIR1_QID:5",
                "PAIR2_QID:6",
                "PAIR3_QID:7",
                f"SUBSPACE_LUT_KERNEL_DSD:{1 if args.subspace_lut_kernel == 'dsd' else 0}",
                f"SUBSPACE_DIRECT_RECV:{1 if args.subspace_recv_mode == 'direct' else 0}",
            ]
        )
        csl_main = "resident_pq_subspace_lut_layout.csl"
    else:
        params = ",".join(
            [
                f"WIDTH:{args.width}",
                f"HEIGHT:{args.height}",
                f"M:{args.m}",
                f"KS:{args.ks}",
                f"DSUB:{args.dsub}",
                f"DEVICE_LUT:{1 if args.lut_source == 'device' else 0}",
                f"CODEBOOK_CHUNK_LEN:{args.codebook_chunk_len}",
                f"CODES_PER_PE:{args.codes_per_pe}",
                f"CODE_WORDS_PER_VEC:{code_words_per_vec(args.m)}",
                f"NPROBE:{compiled_nprobe}",
                f"TOPK:{args.topk}",
                "ROW_COLOR_ID:3",
                "ROW_QID:4",
            ]
        )
        csl_main = "resident_pq_layout.csl"
    options = (
        f"--arch=wse3 --fabric-dims={fabric_dims} --fabric-offsets={args.fabric_offsets} "
        f"-o out --memcpy --channels={channels} --width-west-buf=0 --width-east-buf=0 "
        f"--params={params}"
    )
    print("Start compiling: " + time.strftime("%Y-%m-%d %H:%M:%S"), flush=True)
    print(f"[retrieval_resident_pq_compile] {options}", flush=True)
    with SdkCompiler(
        resource_cpu=args.resource_cpu,
        resource_mem=args.resource_mem_gb << 30,
        disable_version_check=True,
    ) as compiler:
        artifact_id = compiler.compile(
            app_path=SCRIPT_DIR,
            csl_main=csl_main,
            options=options,
            out_path=args.compile_out,
        )

    path = artifact_json_path(args)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "artifact_id": artifact_id,
                "width": args.width,
                "height": args.height,
                "m": args.m,
                "ks": args.ks,
                "dsub": args.dsub,
                "codes_per_pe": args.codes_per_pe,
                "compiled_nprobe": compiled_nprobe,
                "topk": args.topk,
                "simulator": bool(args.simulator),
                "fabric_dims": fabric_dims,
                "fabric_offsets": args.fabric_offsets,
                "channels": channels,
                "source": f"src/sim/retrieval/{csl_main}",
                "lut_source": args.lut_source,
                "device_lut_mode": args.device_lut_mode,
                "subspace_lut_kernel": args.subspace_lut_kernel,
                "subspace_recv_mode": args.subspace_recv_mode,
                "parallel_probe_lanes": args.parallel_probe_lanes,
                "dsub_chunks": args.dsub_chunks,
                "chunked_reduce_mode": args.chunked_reduce_mode,
                "nlist": args.nlist,
                "device_residual_bcast": bool(args.device_residual_bcast),
                "residual_bcast_cache_selected_centroids": bool(args.residual_bcast_cache_selected_centroids),
                "unified_device_coarse": bool(args.unified_device_coarse),
                "coarse_dim_chunks": args.coarse_dim_chunks,
                "coarse_chunk_dim": args.coarse_chunk_dim,
                "coarse_groups_per_row": args.coarse_groups_per_row,
                "coarse_centroids_per_row": args.coarse_centroids_per_row,
                "coarse_root_x": args.coarse_root_x,
                "unified_sharded_residual": bool(args.unified_sharded_residual),
            },
            f,
            indent=2,
            sort_keys=True,
        )
        f.write("\n")
    print(f"[retrieval_resident_pq_compile] artifact_json={path}", flush=True)
    print("End compiling: " + time.strftime("%Y-%m-%d %H:%M:%S"), flush=True)
    return path


def make_runtime_case(args):
    if args.lut_source == "device" and args.device_lut_mode in ("subspace", "chunked-subspace"):
        case_args = copy.copy(args)
        case_args.width = args.scan_width
        case_args.height = args.height
        case = make_case(case_args)
        args.m = case_args.m
        args.ks = case_args.ks
        args.dsub = case_args.dsub
        args.codes_per_pe = case_args.codes_per_pe
        if args.device_lut_mode == "chunked-subspace":
            args.producer_width = 4 * args.dsub_chunks
        return case
    return make_case(args)


def load_artifact_path(args):
    with open(args.artifact_json, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return payload["artifact_id"]


def ms_since(start):
    return (time.perf_counter() - start) * 1000.0


def load_query(args):
    return np.load(args.query_path, mmap_mode="r")[args.query_index].astype(np.float32)


def make_unified_coarse_payload(args, query):
    centroids = np.load(args.centroids_path, mmap_mode="r").astype(np.float32)
    coarse_dim = args.coarse_dim_chunks * args.coarse_chunk_dim
    if query.shape[0] != coarse_dim:
        raise ValueError(
            "--unified-device-coarse currently uses exact coarse dimensions; "
            f"query dim {query.shape[0]} != coarse_dim_chunks*coarse_chunk_dim {coarse_dim}"
        )
    if centroids.shape[0] < args.nlist:
        raise ValueError(f"--nlist {args.nlist} exceeds centroid rows {centroids.shape[0]}")
    if centroids.shape[1] != coarse_dim:
        raise ValueError(
            "--unified-device-coarse centroid dim mismatch: "
            f"{centroids.shape[1]} != {coarse_dim}"
        )
    active_width = args.coarse_dim_chunks * args.coarse_groups_per_row
    if active_width > args.width:
        raise ValueError(f"coarse active width {active_width} exceeds layout width {args.width}")
    if args.coarse_root_x != active_width - 1:
        raise ValueError("--unified-device-coarse requires coarse_root_x == coarse_dim_chunks*coarse_groups_per_row-1")
    row_centroids = args.coarse_groups_per_row * args.coarse_centroids_per_row
    if args.height * row_centroids < args.nlist:
        raise ValueError(
            f"coarse layout covers {args.height * row_centroids} centroids but nlist={args.nlist}; "
            "increase height, groups_per_row, or centroids_per_row"
        )

    query_grid = np.zeros((1, args.width, args.coarse_chunk_dim), dtype=np.float32)
    centroid_words = args.coarse_centroids_per_row * args.coarse_chunk_dim
    centroid_grid = np.zeros((args.height, args.width, centroid_words), dtype=np.float32)
    if args.unified_sharded_residual:
        if args.coarse_groups_per_row != 1:
            raise ValueError("--unified-sharded-residual requires --coarse-groups-per-row 1")
        if args.coarse_dim_chunks != args.producer_width:
            raise ValueError("--unified-sharded-residual requires coarse_dim_chunks == producer_width")
        if args.coarse_chunk_dim != 2 or query.shape[0] != args.producer_width * 2:
            raise ValueError("--unified-sharded-residual currently requires paired SIFT layout: coarse_chunk_dim=2 and dim=2*producer_width")
        for lane in range(args.parallel_probe_lanes):
            lane_base = lane * (args.producer_width + args.scan_width)
            for x in range(args.producer_width):
                gx = lane_base + x
                query_grid[0, gx, 0] = query[x]
                query_grid[0, gx, 1] = query[x + args.producer_width]
    else:
        for group in range(args.coarse_groups_per_row):
            for chunk in range(args.coarse_dim_chunks):
                x = group * args.coarse_dim_chunks + chunk
                lo = chunk * args.coarse_chunk_dim
                hi = lo + args.coarse_chunk_dim
                query_grid[0, x, :] = query[lo:hi]

    centroid_rows = centroids[: args.nlist]
    for cid in range(args.nlist):
        y = cid // row_centroids
        row_c = cid % row_centroids
        group = row_c // args.coarse_centroids_per_row
        c = row_c % args.coarse_centroids_per_row
        word_base = c * args.coarse_chunk_dim
        if args.unified_sharded_residual:
            for lane in range(args.parallel_probe_lanes):
                lane_base = lane * (args.producer_width + args.scan_width)
                for x in range(args.producer_width):
                    gx = lane_base + x
                    centroid_grid[y, gx, word_base] = centroid_rows[cid, x]
                    centroid_grid[y, gx, word_base + 1] = centroid_rows[cid, x + args.producer_width]
        else:
            for chunk in range(args.coarse_dim_chunks):
                x = group * args.coarse_dim_chunks + chunk
                lo = chunk * args.coarse_chunk_dim
                hi = lo + args.coarse_chunk_dim
                centroid_grid[y, x, word_base : word_base + args.coarse_chunk_dim] = centroid_rows[cid, lo:hi]
    return query_grid.ravel(), centroid_grid.ravel()


def measure_cpu_coarse(args):
    if not args.e2e_timing:
        return None
    import faiss

    faiss.omp_set_num_threads(args.cpu_threads)
    index = faiss.read_index(args.index_path)
    query = np.load(args.query_path, mmap_mode="r")[args.query_index : args.query_index + 1].astype(np.float32)
    logical_nprobe = args.serial_probes if args.serial_probes > 0 else args.nprobe
    for _ in range(args.cpu_warmup):
        index.quantizer.search(query, logical_nprobe)
    t0 = time.perf_counter()
    selected = None
    for _ in range(args.cpu_iters):
        _dist, selected = index.quantizer.search(query, logical_nprobe)
    avg_ms = ms_since(t0) / args.cpu_iters
    return {
        "cpu_coarse_ms": avg_ms,
        "cpu_coarse_selected": [int(x) for x in selected.reshape(-1).tolist()],
        "cpu_threads": int(args.cpu_threads),
    }


def measure_cpu_faiss_search(args):
    if not args.e2e_timing:
        return None
    import faiss

    faiss.omp_set_num_threads(args.cpu_threads)
    index = faiss.read_index(args.index_path)
    index.nprobe = args.serial_probes if args.serial_probes > 0 else args.nprobe
    query = np.load(args.query_path, mmap_mode="r")[args.query_index : args.query_index + 1].astype(np.float32)
    for _ in range(args.cpu_warmup):
        index.search(query, args.topk)
    t0 = time.perf_counter()
    ids = None
    for _ in range(args.cpu_iters):
        _dist, ids = index.search(query, args.topk)
    avg_ms = ms_since(t0) / args.cpu_iters
    return {
        "cpu_faiss_ms": avg_ms,
        "cpu_faiss_top_ids": [int(x) for x in ids[0].tolist()],
        "cpu_threads": int(args.cpu_threads),
    }


def run_case_device_lut(args, case):
    if args.serial_probes <= 0:
        raise ValueError("--lut-source device currently requires --serial-probes > 0")
    if case.codebooks is None or case.residuals is None:
        raise ValueError("device LUT generation requires case.codebooks and case.residuals")

    width = args.width
    height = args.height
    pes = total_pes(args)
    code_words = code_words_per_vec(args.m)
    chunk_len = max(1, min(args.codebook_chunk_len, args.ks))
    codebook_words = args.m * chunk_len * args.dsub
    residual_words = args.m * args.dsub
    artifact_path = load_artifact_path(args)
    query = load_query(args) if args.device_residual_bcast else None
    centroids = np.load(args.centroids_path, mmap_mode="r").astype(np.float32) if args.device_residual_bcast else None
    centroid_count = args.serial_probes if args.residual_bcast_cache_selected_centroids else args.nlist
    if args.device_residual_bcast and not args.residual_bcast_cache_selected_centroids and centroids.shape[0] < args.nlist:
        raise ValueError(f"--nlist {args.nlist} exceeds centroid rows {centroids.shape[0]}")
    if args.device_residual_bcast and args.residual_bcast_cache_selected_centroids:
        centroid_ids = case.selected.astype(np.int64)
        centroid_subspaces = centroids[centroid_ids].reshape(centroid_count, args.m, args.dsub)
    elif args.device_residual_bcast:
        centroid_subspaces = centroids[: args.nlist].reshape(centroid_count, args.m, args.dsub)
    else:
        centroid_subspaces = None
    print(f"[run_resident_pq_wse3] artifact_json={args.artifact_json}", flush=True)
    print(f"[run_resident_pq_wse3] artifact_path={artifact_path}", flush=True)

    with SdkRuntime(artifact_path, simulator=args.simulator, disable_version_check=True) as runner:
        sym = {
            name: runner.get_id(name)
            for name in (
                "lut",
                "codebook",
                "residual",
                "active_codebook_base",
                "selected_lists",
                "codes",
                "code_list_id",
                "id_map",
                "valid_len",
                "scan_start",
                "scan_len",
                "scan_filter",
                "top",
                "done",
                "time_buf",
            )
        }

        h2d(
            runner,
            sym["codes"],
            case.packed_codes.reshape(height, width, args.codes_per_pe * code_words).ravel(),
            width,
            height,
            args.codes_per_pe * code_words,
            MemcpyDataType.MEMCPY_32BIT,
        )
        h2d(
            runner,
            sym["code_list_id"],
            case.code_list.reshape(height, width, args.codes_per_pe).ravel(),
            width,
            height,
            args.codes_per_pe,
            MemcpyDataType.MEMCPY_32BIT,
        )
        h2d(
            runner,
            sym["id_map"],
            case.ids.reshape(height, width, args.codes_per_pe).ravel(),
            width,
            height,
            args.codes_per_pe,
            MemcpyDataType.MEMCPY_32BIT,
        )

        valid = np.zeros(pes, dtype=np.uint32)
        logical_codes = int(case.meta.get("logical_codes", pes * args.codes_per_pe))
        local_lens = case.meta.get("local_lens")
        if local_lens is not None:
            valid[:] = np.array(local_lens, dtype=np.uint32)
        else:
            for pe in range(pes):
                start = pe * args.codes_per_pe
                valid[pe] = max(0, min(args.codes_per_pe, logical_codes - start))
        h2d(runner, sym["valid_len"], valid, width, height, 1, MemcpyDataType.MEMCPY_32BIT)

        scan_start, scan_len, scan_filter = full_scan_window(args, logical_codes)
        h2d(runner, sym["scan_start"], scan_start, width, height, 1, MemcpyDataType.MEMCPY_32BIT)
        h2d(runner, sym["scan_len"], scan_len, width, height, 1, MemcpyDataType.MEMCPY_32BIT)
        h2d(runner, sym["scan_filter"], scan_filter, width, height, 1, MemcpyDataType.MEMCPY_32BIT)

        merged_dists = np.full(args.topk, np.float32(1.0e9), dtype=np.float32)
        merged_ids = np.full(args.topk, -1, dtype=np.int64)
        probe_cycles = []
        lut_build_cycles = []
        lut_bcast_cycles = []

        for p in range(args.serial_probes):
            runner.launch("init", nonblock=False)
            residual_rows = (
                case.residuals[p].astype("float32").reshape(1, residual_words).repeat(height, axis=0).ravel()
            )
            selected_tiled = np.full(pes, case.selected[p], dtype=np.uint32)
            scan_start, scan_len, scan_filter = list_scan_window(args, case, int(case.selected[p]))
            h2d_rect(
                runner,
                sym["residual"],
                residual_rows,
                0,
                0,
                1,
                height,
                residual_words,
                MemcpyDataType.MEMCPY_32BIT,
            )
            h2d(runner, sym["selected_lists"], selected_tiled, width, height, 1, MemcpyDataType.MEMCPY_32BIT)
            h2d(runner, sym["scan_start"], scan_start, width, height, 1, MemcpyDataType.MEMCPY_32BIT)
            h2d(runner, sym["scan_len"], scan_len, width, height, 1, MemcpyDataType.MEMCPY_32BIT)
            h2d(runner, sym["scan_filter"], scan_filter, width, height, 1, MemcpyDataType.MEMCPY_32BIT)

            chunk_cycles = []
            for base_k in range(0, args.ks, chunk_len):
                k1 = min(args.ks, base_k + chunk_len)
                chunk = np.zeros((args.m, chunk_len, args.dsub), dtype=np.float32)
                chunk[:, : k1 - base_k, :] = case.codebooks[:, base_k:k1, :]
                codebook_rows = chunk.reshape(1, codebook_words).repeat(height, axis=0).ravel()
                active_base = np.full(height, base_k, dtype=np.uint32)
                h2d_rect(
                    runner,
                    sym["codebook"],
                    codebook_rows,
                    0,
                    0,
                    1,
                    height,
                    codebook_words,
                    MemcpyDataType.MEMCPY_32BIT,
                )
                h2d_rect(
                    runner,
                    sym["active_codebook_base"],
                    active_base,
                    0,
                    0,
                    1,
                    height,
                    1,
                    MemcpyDataType.MEMCPY_32BIT,
                )
                runner.launch("build_lut", nonblock=False)
                time_raw = d2h(runner, sym["time_buf"], width, height, 3, MemcpyDataType.MEMCPY_32BIT, np.float32)
                starts, ends = decode_time(time_raw.reshape(height, width, 3)[:, 0, :].reshape(height, 3), height)
                chunk_cycles.append(int(np.max(ends - starts)))
            lut_build_cycles.append(int(sum(chunk_cycles)))

            if args.lut_distribution == "row-bcast":
                runner.launch("distribute_lut_row", nonblock=False)
                time_raw = d2h(runner, sym["time_buf"], width, height, 3, MemcpyDataType.MEMCPY_32BIT, np.float32)
                starts, ends = decode_time(time_raw, pes)
                lut_bcast_cycles.append(int(np.max(ends - starts)))

            runner.launch("run_scan", nonblock=False)
            top = d2h(
                runner,
                sym["top"],
                width,
                height,
                2 * args.topk,
                MemcpyDataType.MEMCPY_32BIT,
                np.float32,
            ).reshape(height, width, args.topk, 2)
            done = d2h(runner, sym["done"], width, height, 1, MemcpyDataType.MEMCPY_32BIT, np.uint32)
            time_raw = d2h(runner, sym["time_buf"], width, height, 3, MemcpyDataType.MEMCPY_32BIT, np.float32)
            if not np.all(done == 1):
                raise RuntimeError(f"probe {p}: not all PEs done: {done.tolist()}")
            starts, ends = decode_time(time_raw, pes)
            probe_cycles.append(int(np.max(ends - starts)))
            for y in range(height):
                cand_dists = top[y, width - 1, :, 0].astype(np.float32)
                cand_ids = np.rint(top[y, width - 1, :, 1]).astype(np.int64)
                merged_dists, merged_ids = merge_host_topk(
                    merged_dists, merged_ids, cand_dists, cand_ids, args.topk
                )

    if (
        not np.array_equal(merged_ids, case.ref_ids)
        or np.max(np.abs(merged_dists.astype(np.float32) - case.ref_dists.astype(np.float32))) > args.tolerance
    ):
        raise RuntimeError(
            f"mismatch got ids={merged_ids.tolist()} dists={merged_dists.tolist()}, "
            f"ref ids={case.ref_ids.tolist()} dists={case.ref_dists.tolist()}"
        )

    cycles = int(sum(probe_cycles))
    lut_build_total = int(sum(lut_build_cycles))
    lut_bcast_total = int(sum(lut_bcast_cycles))
    device_cycles = cycles + lut_build_total + lut_bcast_total
    runtime_bytes = (
        height * args.serial_probes * residual_words
        + pes * args.serial_probes * 4
    ) * 4
    codebook_runtime_bytes = height * args.serial_probes * ((args.ks + chunk_len - 1) // chunk_len) * (codebook_words + 1) * 4
    resident_bytes = pes * (args.codes_per_pe * code_words + args.codes_per_pe * 2 + 1) * 4
    print(f"[CASE] {case.meta}", flush=True)
    print(
        f"[PASS_WSE3_DEVICE_LUT] simulator={args.simulator} width={width} height={height} pes={pes} "
        f"m={args.m} ks={args.ks} dsub={args.dsub} nprobe={args.serial_probes} "
        f"codes_per_pe={args.codes_per_pe} lut_distribution={args.lut_distribution} "
        f"top_id={int(merged_ids[0])} top_dist={float(merged_dists[0]):.6f} "
        f"top_ids={merged_ids.tolist()} cycles={cycles} device_cycles={device_cycles} "
        f"lut_build_cycles={lut_build_cycles} lut_bcast_cycles={lut_bcast_cycles} "
        f"probe_cycles={probe_cycles} runtime_h2d_bytes={runtime_bytes} "
        f"codebook_runtime_bytes={codebook_runtime_bytes} resident_bytes={resident_bytes}",
        flush=True,
    )


def list_scan_window_with_scan_rect(args, case, list_id):
    scan_args = copy.copy(args)
    scan_args.width = args.scan_width
    scan_args.height = args.height
    return list_scan_window(scan_args, case, list_id)


def merge_lane_topk(merged_dists, merged_ids, top, scan_col, height, topk):
    for y in range(height):
        cand_dists = top[y, scan_col, :, 0].astype(np.float32)
        cand_ids = np.rint(top[y, scan_col, :, 1]).astype(np.int64)
        merged_dists, merged_ids = merge_host_topk(
            merged_dists, merged_ids, cand_dists, cand_ids, topk
        )
    return merged_dists, merged_ids


def merge_top_spans(merged_dists, merged_ids, top_spans, topk):
    for top in top_spans:
        span_h = top.shape[0]
        for y in range(span_h):
            cand_dists = top[y, 0, :, 0].astype(np.float32)
            cand_ids = np.rint(top[y, 0, :, 1]).astype(np.int64)
            merged_dists, merged_ids = merge_host_topk(
                merged_dists, merged_ids, cand_dists, cand_ids, topk
            )
    return merged_dists, merged_ids


def active_row_spans(scan_len, height):
    rows = np.nonzero(np.asarray(scan_len).reshape(height, -1)[:, 0] != 0)[0]
    if rows.size == 0:
        return []
    spans = []
    start = int(rows[0])
    prev = int(rows[0])
    for row in rows[1:]:
        row = int(row)
        if row == prev + 1:
            prev = row
        else:
            spans.append((start, prev + 1))
            start = prev = row
    spans.append((start, prev + 1))
    return spans


def bounding_row_span(spans):
    if not spans:
        return []
    return [(min(s[0] for s in spans), max(s[1] for s in spans))]


def make_row_parallel_payload(args, case, code_words):
    if args.scan_width != 1 or args.parallel_probe_lanes != 1:
        raise ValueError("--row-parallel-probes requires --scan-width 1 and --parallel-probe-lanes 1")

    if case.meta.get("selected_windows") is not None:
        local_lens = case.meta.get("local_lens")
        if local_lens is None:
            valid = np.full(args.height * args.scan_width, args.codes_per_pe, dtype=np.uint32)
        else:
            valid = np.array(local_lens, dtype=np.uint32)
        windows = case.meta["selected_windows"]
        if args.row_parallel_compact_selected:
            if args.serial_probes > args.height:
                raise ValueError("--row-parallel-compact-selected requires serial_probes <= height")
            packed_grid = np.zeros((args.height, args.scan_width, args.codes_per_pe * code_words), dtype=np.uint32)
            code_list_grid = np.zeros((args.height, args.scan_width, args.codes_per_pe), dtype=np.uint32)
            ids_grid = np.zeros((args.height, args.scan_width, args.codes_per_pe), dtype=np.uint32)
            compact_valid = np.zeros(args.height * args.scan_width, dtype=np.uint32)
            scan_start = np.zeros(args.height * args.scan_width, dtype=np.uint32)
            scan_len = np.zeros(args.height * args.scan_width, dtype=np.uint32)
            scan_filter = np.ones(args.height * args.scan_width, dtype=np.uint32)
            selected_rows = np.zeros(args.height * args.scan_width, dtype=np.uint32)
            row_probe = np.zeros(args.height, dtype=np.int32)
            source_packed = case.packed_codes.reshape(args.height, args.codes_per_pe, code_words)
            source_ids = case.ids.reshape(args.height, args.codes_per_pe)
            source_code_list = case.code_list.reshape(args.height, args.codes_per_pe)
            y_out = 0
            for p, list_id in enumerate(case.selected.astype(int).tolist()):
                window = windows[int(list_id)]
                starts = np.array(window["starts"], dtype=np.uint32)
                lens = np.array(window["lens"], dtype=np.uint32)
                for y in np.nonzero(lens != 0)[0]:
                    if y_out >= args.height:
                        raise ValueError(
                            f"cannot compact selected chunks into one pass: need more than {args.height} scan rows"
                        )
                    start = int(starts[y])
                    length = int(lens[y])
                    if length > args.codes_per_pe:
                        raise ValueError(
                            f"cannot compact selected chunk for list {list_id}: "
                            f"{length} codes exceed codes_per_pe={args.codes_per_pe}"
                        )
                    end = start + length
                    row_probe[y_out] = p
                    selected_rows[y_out] = np.uint32(list_id)
                    packed_grid[y_out, 0, : length * code_words] = (
                        source_packed[y, start:end, :].reshape(-1)
                    )
                    ids_grid[y_out, 0, :length] = source_ids[y, start:end]
                    code_list_grid[y_out, 0, :length] = source_code_list[y, start:end]
                    compact_valid[y_out] = np.uint32(length)
                    scan_len[y_out] = np.uint32(length)
                    y_out += 1
            return (
                packed_grid.ravel(),
                code_list_grid.ravel(),
                ids_grid.ravel(),
                compact_valid,
                scan_start,
                scan_len,
                scan_filter,
                selected_rows,
                row_probe,
            )

        packed = case.packed_codes.reshape(args.height, args.scan_width, args.codes_per_pe * code_words).ravel()
        code_list = case.code_list.reshape(args.height, args.scan_width, args.codes_per_pe).ravel()
        ids = case.ids.reshape(args.height, args.scan_width, args.codes_per_pe).ravel()
        passes = []
        for p, list_id in enumerate(case.selected.astype(int).tolist()):
            window = windows[int(list_id)]
            starts = np.array(window["starts"], dtype=np.uint32)
            lens = np.array(window["lens"], dtype=np.uint32)
            rows = lens != 0
            pass_idx = None
            for idx, state in enumerate(passes):
                if not np.any(state["used"] & rows):
                    pass_idx = idx
                    break
            if pass_idx is None:
                passes.append(
                    {
                        "used": np.zeros(args.height, dtype=bool),
                        "scan_start": np.zeros(args.height * args.scan_width, dtype=np.uint32),
                        "scan_len": np.zeros(args.height * args.scan_width, dtype=np.uint32),
                        "scan_filter": np.ones(args.height * args.scan_width, dtype=np.uint32),
                        "selected_rows": np.zeros(args.height * args.scan_width, dtype=np.uint32),
                        "row_probe": np.zeros(args.height, dtype=np.int32),
                    }
                )
                pass_idx = len(passes) - 1
            state = passes[pass_idx]
            state["used"] |= rows
            for y in np.nonzero(rows)[0]:
                state["row_probe"][y] = p
                state["selected_rows"][y] = np.uint32(list_id)
                state["scan_start"][y] = starts[y]
                state["scan_len"][y] = lens[y]

        return [
            (
                packed,
                code_list,
                ids,
                valid,
                state["scan_start"],
                state["scan_len"],
                state["scan_filter"],
                state["selected_rows"],
                state["row_probe"],
            )
            for state in passes
        ]

    if args.resident_mode != "selected":
        raise ValueError("--row-parallel-probes requires selected_windows or --resident-mode selected")
    if args.height < args.serial_probes or args.height % args.serial_probes != 0:
        raise ValueError("--row-parallel-probes selected mode requires height to be a multiple of --serial-probes")
    if not case.meta.get("list_offsets"):
        raise ValueError("--row-parallel-probes requires list_offsets from a selected FAISS case")

    rows_per_probe = args.height // args.serial_probes
    packed = np.zeros((args.height, args.scan_width, args.codes_per_pe * code_words), dtype=np.uint32)
    code_list = np.zeros((args.height, args.scan_width, args.codes_per_pe), dtype=np.uint32)
    ids = np.zeros((args.height, args.scan_width, args.codes_per_pe), dtype=np.uint32)
    valid = np.zeros(args.height * args.scan_width, dtype=np.uint32)
    scan_start = np.zeros(args.height * args.scan_width, dtype=np.uint32)
    scan_len = np.zeros(args.height * args.scan_width, dtype=np.uint32)
    scan_filter = np.ones(args.height * args.scan_width, dtype=np.uint32)
    selected_rows = np.zeros(args.height * args.scan_width, dtype=np.uint32)
    row_probe = np.zeros(args.height, dtype=np.int32)

    offsets = {int(k): tuple(v) for k, v in case.meta["list_offsets"].items()}
    for p, list_id in enumerate(case.selected.astype(int).tolist()):
        start, end = offsets[list_id]
        list_codes = case.codes[start:end]
        list_ids = case.ids[start:end]
        list_len = int(end - start)
        chunk = (list_len + rows_per_probe - 1) // rows_per_probe
        if chunk > args.codes_per_pe:
            raise ValueError(
                f"--codes-per-pe {args.codes_per_pe} too small for row-parallel list {list_id}; need >= {chunk}"
            )
        for r in range(rows_per_probe):
            y = p * rows_per_probe + r
            lo = r * chunk
            hi = min(list_len, lo + chunk)
            n = max(0, hi - lo)
            row_probe[y] = p
            selected_rows[y] = np.uint32(list_id)
            valid[y] = np.uint32(n)
            scan_len[y] = np.uint32(n)
            if n:
                packed[y, 0, : n * code_words] = pack_codes_u8_to_u32(list_codes[lo:hi], args.m).reshape(-1)
                ids[y, 0, :n] = list_ids[lo:hi].astype(np.uint32)
                code_list[y, 0, :n] = np.uint32(list_id)

    return (
        packed.ravel(),
        code_list.ravel(),
        ids.ravel(),
        valid,
        scan_start,
        scan_len,
        scan_filter,
        selected_rows,
        row_probe,
    )


def run_case_device_lut_chunked_subspace(args, case):
    if args.serial_probes <= 0:
        raise ValueError("--device-lut-mode chunked-subspace requires --serial-probes > 0")
    if case.codebooks is None or case.residuals is None:
        raise ValueError("chunked-subspace device LUT requires case.codebooks and case.residuals")
    if args.m != 8 or args.scan_width != 1:
        raise ValueError("chunked-subspace currently supports M=8 and scan_width=1")
    if args.dsub % args.dsub_chunks != 0:
        raise ValueError("--dsub must be divisible by --dsub-chunks")

    width = args.width
    height = args.height
    dchunk = args.dsub // args.dsub_chunks
    expected_producers = 4 * args.dsub_chunks
    if args.producer_width != expected_producers:
        raise ValueError(f"chunked-subspace requires producer_width={expected_producers}")
    lane_width = args.producer_width + args.scan_width
    lanes = args.parallel_probe_lanes
    if width != lanes * lane_width:
        raise ValueError("chunked-subspace runtime requires width == parallel_probe_lanes * (producer_width + scan_width)")
    if args.fabric_selected_lists:
        if lanes != 1 and not args.unified_sharded_residual:
            raise ValueError("--fabric-selected-lists currently requires --parallel-probe-lanes 1")
        if args.row_parallel_probes:
            raise ValueError("--fabric-selected-lists is not compatible with --row-parallel-probes yet")
        if args.packed_scan_config:
            raise ValueError("--fabric-selected-lists currently requires non-packed scan control")
    if args.scan_all_valid_filter and not args.fabric_selected_lists:
        raise ValueError("--scan-all-valid-filter requires --fabric-selected-lists")
    if args.scan_single_list_chunk_filter and not args.scan_all_valid_filter:
        raise ValueError("--scan-single-list-chunk-filter requires --scan-all-valid-filter")
    if args.unified_device_coarse:
        if not args.fabric_selected_lists:
            raise ValueError("--unified-device-coarse requires --fabric-selected-lists")
        if lanes != 1 and not args.unified_sharded_residual:
            raise ValueError("--unified-device-coarse currently requires --parallel-probe-lanes 1")
        if args.row_parallel_probes:
            raise ValueError("--unified-device-coarse is not compatible with --row-parallel-probes yet")
        if args.serial_probes <= 0:
            raise ValueError("--unified-device-coarse requires --serial-probes > 0")
        if args.serial_probes > args.nprobe:
            raise ValueError("--serial-probes cannot exceed --nprobe")
        if args.device_residual_bcast and not args.residual_bcast_cache_selected_centroids:
            raise ValueError(
                "--unified-device-coarse with full device residual centroid cache exceeds PE memory in the "
                "current layout; use the validated host-residual unified baseline or implement centroid sharding"
            )
        active_width = args.coarse_dim_chunks * args.coarse_groups_per_row
        if args.coarse_root_x != active_width - 1:
            raise ValueError("--unified-device-coarse requires coarse_root_x == coarse active width - 1")
        if active_width > width:
            raise ValueError(f"coarse active width {active_width} exceeds layout width {width}")
    if args.unified_sharded_residual:
        if not args.unified_device_coarse:
            raise ValueError("--unified-sharded-residual requires --unified-device-coarse")
        if args.device_residual_bcast:
            raise ValueError("--unified-sharded-residual replaces --device-residual-bcast; do not set both")
        if args.row_parallel_probes:
            raise ValueError("--unified-sharded-residual is not compatible with --row-parallel-probes")
        if lanes != 1:
            raise ValueError(
                "--unified-sharded-residual currently requires --parallel-probe-lanes 1; "
                "the attempted collectives_2d lane-local reduce compiled but produced incorrect LUTs"
            )
        if dchunk != 1:
            raise ValueError("--unified-sharded-residual currently requires dsub_chunks == dsub")
        if args.coarse_dim_chunks != args.producer_width or args.coarse_chunk_dim != 2:
            raise ValueError("--unified-sharded-residual requires coarse_dim_chunks=producer_width and coarse_chunk_dim=2")
        if args.coarse_groups_per_row != 1 or args.coarse_centroids_per_row != args.producer_width:
            raise ValueError("--unified-sharded-residual requires one group per row and centroids_per_row=producer_width")

    scan_width = args.scan_width
    scan_pes_per_lane = height * scan_width
    scan_pes = scan_pes_per_lane * lanes
    code_words = code_words_per_vec(args.m)
    codebook_words = 2 * args.ks * dchunk
    residual_words = 2 * dchunk
    artifact_path = load_artifact_path(args)
    query = load_query(args) if (args.device_residual_bcast or args.unified_device_coarse) else None
    centroids = np.load(args.centroids_path, mmap_mode="r").astype(np.float32) if args.device_residual_bcast else None
    centroid_count = args.serial_probes if args.residual_bcast_cache_selected_centroids else args.nlist
    if args.device_residual_bcast and not args.residual_bcast_cache_selected_centroids and centroids.shape[0] < args.nlist:
        raise ValueError(f"--nlist {args.nlist} exceeds centroid rows {centroids.shape[0]}")
    if args.device_residual_bcast and args.residual_bcast_cache_selected_centroids:
        centroid_subspaces = centroids[case.selected.astype(np.int64)].reshape(centroid_count, args.m, args.dsub)
    elif args.device_residual_bcast:
        centroid_subspaces = centroids[: args.nlist].reshape(centroid_count, args.m, args.dsub)
    else:
        centroid_subspaces = None
    print(f"[run_resident_pq_wse3] artifact_json={args.artifact_json}", flush=True)
    print(f"[run_resident_pq_wse3] artifact_path={artifact_path}", flush=True)
    wall = {
        "preload_h2d_ms": 0.0,
        "host_prepare_ms": 0.0,
        "runtime_prepare_ms": 0.0,
        "runtime_h2d_ms": 0.0,
        "runtime_d2h_ms": 0.0,
        "device_launch_wall_ms": 0.0,
        "query_wall_ms": 0.0,
        "passes": 0,
    }
    unified_coarse_cycles = 0

    with SdkRuntime(artifact_path, simulator=args.simulator, disable_version_check=True) as runner:
        sym_names = [
                "codebook",
                "residual",
                "active_subspace",
                "selected_lists",
                "codes",
                "code_list_id",
                "id_map",
                "valid_len",
                "scan_start",
                "scan_len",
                "scan_filter",
                "top",
                "done",
                "time_buf",
        ]
        if args.device_residual_bcast or args.unified_sharded_residual:
            sym_names.extend(["query_chunk", "centroids", "residual_selected"])
        if args.unified_device_coarse:
            sym_names.extend(
                [
                    "coarse_query_chunk",
                    "coarse_centroid_chunks",
                    "coarse_final_topk",
                    "coarse_selected_all",
                    "coarse_probe_idx",
                ]
            )
        sym = {name: runner.get_id(name) for name in sym_names}
        if args.packed_scan_config:
            sym["scan_cfg"] = runner.get_id("scan_cfg")

        coarse_query_payload = None
        coarse_centroid_payload = None
        if args.unified_device_coarse:
            t_payload = time.perf_counter()
            coarse_query_payload, coarse_centroid_payload = make_unified_coarse_payload(args, query)
            wall["host_prepare_ms"] += ms_since(t_payload)

        row_payloads = None
        if args.row_parallel_probes:
            t_payload = time.perf_counter()
            payload = make_row_parallel_payload(args, case, code_words)
            wall["host_prepare_ms"] += ms_since(t_payload)
            row_payloads = payload if isinstance(payload, list) else [payload]
            (
                packed_codes,
                code_list,
                ids,
                valid,
                _row_scan_start,
                _row_scan_len,
                _row_scan_filter,
                _row_selected,
                _row_probe,
            ) = row_payloads[0]
        else:
            packed_codes = case.packed_codes.reshape(height, scan_width, args.codes_per_pe * code_words).ravel()
            code_list = case.code_list.reshape(height, scan_width, args.codes_per_pe).ravel()
            ids = case.ids.reshape(height, scan_width, args.codes_per_pe).ravel()

            logical_codes = int(case.meta.get("logical_codes", scan_pes_per_lane * args.codes_per_pe))
            valid = np.zeros(scan_pes_per_lane, dtype=np.uint32)
            local_lens = case.meta.get("local_lens")
            if local_lens is not None:
                valid[:] = np.array(local_lens, dtype=np.uint32)
            else:
                for pe in range(scan_pes_per_lane):
                    start = pe * args.codes_per_pe
                    valid[pe] = max(0, min(args.codes_per_pe, logical_codes - start))
            if args.scan_single_list_chunk_filter:
                code_list_by_pe = code_list.reshape(scan_pes_per_lane, args.codes_per_pe)
                bad = []
                for pe in range(scan_pes_per_lane):
                    n = int(valid[pe])
                    if n <= 1:
                        continue
                    if np.unique(code_list_by_pe[pe, :n]).size > 1:
                        bad.append(pe)
                        if len(bad) >= 8:
                            break
                if bad:
                    raise ValueError(
                        "--scan-single-list-chunk-filter requires each scan PE to hold at most one list id; "
                        f"bad scan PE examples: {bad}"
                    )

        for lane in range(lanes):
            lane_base = lane * lane_width
            scan_x = lane_base + args.producer_width
            t_preload = time.perf_counter()
            h2d_rect(
                runner,
                sym["codes"],
                packed_codes,
                scan_x,
                0,
                scan_width,
                height,
                args.codes_per_pe * code_words,
                MemcpyDataType.MEMCPY_32BIT,
            )
            wall["preload_h2d_ms"] += ms_since(t_preload)
            t_preload = time.perf_counter()
            h2d_rect(
                runner,
                sym["code_list_id"],
                code_list,
                scan_x,
                0,
                scan_width,
                height,
                args.codes_per_pe,
                MemcpyDataType.MEMCPY_32BIT,
            )
            wall["preload_h2d_ms"] += ms_since(t_preload)
            t_preload = time.perf_counter()
            h2d_rect(
                runner,
                sym["id_map"],
                ids,
                scan_x,
                0,
                scan_width,
                height,
                args.codes_per_pe,
                MemcpyDataType.MEMCPY_32BIT,
            )
            wall["preload_h2d_ms"] += ms_since(t_preload)
            t_preload = time.perf_counter()
            h2d_rect(runner, sym["valid_len"], valid, scan_x, 0, scan_width, height, 1, MemcpyDataType.MEMCPY_32BIT)
            wall["preload_h2d_ms"] += ms_since(t_preload)
            if args.scan_all_valid_filter:
                zero_scan = np.zeros(scan_pes_per_lane, dtype=np.uint32)
                scan_filter_preload = (
                    np.full(scan_pes_per_lane, np.uint32(0xFFFFFFFF), dtype=np.uint32)
                    if args.scan_single_list_chunk_filter
                    else zero_scan
                )
                t_preload = time.perf_counter()
                h2d_rect(runner, sym["scan_start"], zero_scan, scan_x, 0, scan_width, height, 1, MemcpyDataType.MEMCPY_32BIT)
                wall["preload_h2d_ms"] += ms_since(t_preload)
                t_preload = time.perf_counter()
                h2d_rect(runner, sym["scan_len"], valid, scan_x, 0, scan_width, height, 1, MemcpyDataType.MEMCPY_32BIT)
                wall["preload_h2d_ms"] += ms_since(t_preload)
                t_preload = time.perf_counter()
                h2d_rect(runner, sym["scan_filter"], scan_filter_preload, scan_x, 0, scan_width, height, 1, MemcpyDataType.MEMCPY_32BIT)
                wall["preload_h2d_ms"] += ms_since(t_preload)

            for slot in range(4):
                for chunk in range(args.dsub_chunks):
                    lo = chunk * dchunk
                    hi = lo + dchunk
                    prod_x = lane_base + slot * args.dsub_chunks + chunk
                    sub0 = slot
                    sub1 = slot + 4
                    codebook_rows = (
                        case.codebooks[[sub0, sub1], :, lo:hi]
                        .astype("float32")
                        .reshape(1, codebook_words)
                        .repeat(height, axis=0)
                        .ravel()
                    )
                    t_preload = time.perf_counter()
                    h2d_rect(
                        runner,
                        sym["codebook"],
                        codebook_rows,
                        prod_x,
                        0,
                        1,
                        height,
                        codebook_words,
                        MemcpyDataType.MEMCPY_32BIT,
                    )
                    wall["preload_h2d_ms"] += ms_since(t_preload)
                    if args.device_residual_bcast and not args.residual_bcast_cache_selected_centroids:
                        centroid_rows = (
                            centroid_subspaces[:, [sub0, sub1], lo:hi]
                            .astype("float32")
                            .reshape(1, centroid_count * residual_words)
                            .repeat(height, axis=0)
                            .ravel()
                        )
                        t_preload = time.perf_counter()
                        h2d_rect(
                            runner,
                            sym["centroids"],
                            centroid_rows,
                            prod_x,
                            0,
                            1,
                            height,
                            centroid_count * residual_words,
                            MemcpyDataType.MEMCPY_32BIT,
                        )
                        wall["preload_h2d_ms"] += ms_since(t_preload)

        if args.unified_device_coarse:
            coarse_centroid_words = args.coarse_centroids_per_row * args.coarse_chunk_dim
            t_preload = time.perf_counter()
            h2d_rect(
                runner,
                sym["coarse_centroid_chunks"],
                coarse_centroid_payload,
                0,
                0,
                width,
                height,
                coarse_centroid_words,
                MemcpyDataType.MEMCPY_32BIT,
            )
            wall["preload_h2d_ms"] += ms_since(t_preload)
            t_h2d = time.perf_counter()
            h2d_rect_runtime(
                runner,
                sym["coarse_query_chunk"],
                coarse_query_payload,
                0,
                0,
                width,
                1,
                args.coarse_chunk_dim,
                MemcpyDataType.MEMCPY_32BIT,
                nonblock=args.nonblock_runtime_h2d,
            )
            wall["runtime_h2d_ms"] += ms_since(t_h2d)
            t_launch = time.perf_counter()
            runner.launch("run_unified_coarse", nonblock=False)
            wall["device_launch_wall_ms"] += ms_since(t_launch)
            t_d2h = time.perf_counter()
            coarse_time_raw = d2h(runner, sym["time_buf"], width, height, 6, MemcpyDataType.MEMCPY_32BIT, np.float32)
            wall["runtime_d2h_ms"] += ms_since(t_d2h)
            coarse_times = coarse_time_raw.reshape(height * width, 6)[:, 0:3]
            coarse_starts, coarse_ends = decode_time(coarse_times, coarse_times.shape[0])
            unified_coarse_cycles = int(np.max(coarse_ends - coarse_starts))
            t_d2h = time.perf_counter()
            device_selected = d2h_rect(
                runner,
                sym["coarse_selected_all"],
                args.coarse_root_x,
                0,
                1,
                1,
                args.serial_probes,
                MemcpyDataType.MEMCPY_32BIT,
                np.uint32,
            )
            wall["runtime_d2h_ms"] += ms_since(t_d2h)
            expected_selected = case.selected[: args.serial_probes].astype(np.uint32, copy=False)
            if not np.array_equal(device_selected[: args.serial_probes], expected_selected):
                raise AssertionError(
                    "device coarse selected ids mismatch: "
                    f"device={device_selected[: args.serial_probes].tolist()} host={expected_selected.tolist()}"
                )
            print(
                f"[run_resident_pq_wse3] unified_device_coarse_selected={device_selected[: args.serial_probes].tolist()} "
                f"coarse_cycles={unified_coarse_cycles}",
                flush=True,
            )

        query_chunks_by_lane = []
        centroid_chunks_by_lane = []
        if args.device_residual_bcast or args.unified_sharded_residual:
            for _lane in range(lanes):
                query_grid = np.zeros((1, args.producer_width, residual_words), dtype=np.float32)
                centroid_grid = np.zeros((1, args.producer_width, centroid_count * residual_words), dtype=np.float32)
                for slot in range(4):
                    for chunk in range(args.dsub_chunks):
                        lo = chunk * dchunk
                        hi = lo + dchunk
                        prod_x = slot * args.dsub_chunks + chunk
                        sub0 = slot
                        sub1 = slot + 4
                        q0 = sub0 * args.dsub + lo
                        q1 = sub0 * args.dsub + hi
                        q2 = sub1 * args.dsub + lo
                        q3 = sub1 * args.dsub + hi
                        query_grid[0, prod_x, :] = np.concatenate([query[q0:q1], query[q2:q3]]).astype(np.float32)
                        if args.device_residual_bcast:
                            centroid_grid[0, prod_x, :] = (
                                centroid_subspaces[:, [sub0, sub1], lo:hi]
                                .astype("float32")
                                .reshape(centroid_count * residual_words)
                            )
                query_chunks_by_lane.append(query_grid.ravel())
                centroid_chunks_by_lane.append(centroid_grid.ravel())

        if args.unified_sharded_residual:
            for lane in range(lanes):
                lane_base = lane * lane_width
                t_h2d = time.perf_counter()
                h2d_rect_runtime(
                    runner,
                    sym["query_chunk"],
                    query_chunks_by_lane[lane],
                    lane_base,
                    0,
                    args.producer_width,
                    1,
                    residual_words,
                    MemcpyDataType.MEMCPY_32BIT,
                    nonblock=args.nonblock_runtime_h2d,
                )
                wall["runtime_h2d_ms"] += ms_since(t_h2d)

        merged_dists = np.full(args.topk, np.float32(1.0e9), dtype=np.float32)
        merged_ids = np.full(args.topk, -1, dtype=np.int64)
        lut_build_cycles = []
        probe_cycles = []

        def configure_lane(lane, p):
            lane_base = lane * lane_width
            scan_x = lane_base + args.producer_width
            if p >= args.serial_probes:
                zero_u32 = np.zeros(scan_pes_per_lane, dtype=np.uint32)
                if not args.scan_all_valid_filter:
                    t_h2d = time.perf_counter()
                    h2d_rect(runner, sym["scan_len"], zero_u32, scan_x, 0, scan_width, height, 1, MemcpyDataType.MEMCPY_32BIT)
                    wall["runtime_h2d_ms"] += ms_since(t_h2d)
                return []
            selected_tiled = np.full(scan_pes_per_lane, case.selected[p], dtype=np.uint32)
            if args.scan_all_valid_filter:
                scan_start = np.zeros(scan_pes_per_lane, dtype=np.uint32)
                scan_len = valid.astype(np.uint32, copy=False)
                scan_filter = np.zeros(scan_pes_per_lane, dtype=np.uint32)
            else:
                scan_start, scan_len, scan_filter = list_scan_window_with_scan_rect(args, case, int(case.selected[p]))
            spans = active_row_spans(scan_len, height) if args.active_row_residual_h2d else [(0, height)]
            if args.bbox_residual_h2d:
                spans = bounding_row_span(spans)
            full_residual_grid = None
            if not args.span_local_residual_prepare and not args.device_residual_bcast and not args.unified_sharded_residual:
                t_prepare = time.perf_counter()
                full_residual_grid = np.zeros((height, args.producer_width, residual_words), dtype=np.float32)
                for slot in range(4):
                    for chunk in range(args.dsub_chunks):
                        lo = chunk * dchunk
                        hi = lo + dchunk
                        prod_rel_x = slot * args.dsub_chunks + chunk
                        sub0 = slot
                        sub1 = slot + 4
                        full_residual_grid[:, prod_rel_x, :] = case.residuals[p, [sub0, sub1], lo:hi].astype("float32").reshape(residual_words)
                wall["runtime_prepare_ms"] += ms_since(t_prepare)
            for y0, y1 in spans:
                if args.device_residual_bcast or args.unified_sharded_residual:
                    continue
                if args.span_local_residual_prepare:
                    t_prepare = time.perf_counter()
                    residual_grid = np.zeros((y1 - y0, args.producer_width, residual_words), dtype=np.float32)
                    for slot in range(4):
                        for chunk in range(args.dsub_chunks):
                            lo = chunk * dchunk
                            hi = lo + dchunk
                            prod_rel_x = slot * args.dsub_chunks + chunk
                            sub0 = slot
                            sub1 = slot + 4
                            residual_grid[:, prod_rel_x, :] = case.residuals[p, [sub0, sub1], lo:hi].astype("float32").reshape(residual_words)
                    wall["runtime_prepare_ms"] += ms_since(t_prepare)
                else:
                    residual_grid = full_residual_grid[y0:y1]
                t_h2d = time.perf_counter()
                h2d_rect_runtime(
                    runner,
                    sym["residual"],
                    residual_grid.ravel(),
                    lane_base,
                    y0,
                    args.producer_width,
                    y1 - y0,
                    residual_words,
                    MemcpyDataType.MEMCPY_32BIT,
                    nonblock=args.nonblock_runtime_h2d,
                )
                wall["runtime_h2d_ms"] += ms_since(t_h2d)
            if args.device_residual_bcast:
                if not args.unified_device_coarse:
                    residual_sel = np.full(height, p if args.residual_bcast_cache_selected_centroids else int(case.selected[p]), dtype=np.uint32)
                    selected_scan = residual_sel.astype(np.uint32)
                    for y0, y1 in spans:
                        t_h2d = time.perf_counter()
                        h2d_rect_runtime(
                            runner,
                            sym["residual_selected"],
                            selected_scan[y0:y1].ravel(),
                            scan_x,
                            y0,
                            scan_width,
                            y1 - y0,
                            1,
                            MemcpyDataType.MEMCPY_32BIT,
                            nonblock=args.nonblock_runtime_h2d,
                        )
                        wall["runtime_h2d_ms"] += ms_since(t_h2d)
            if args.packed_scan_config:
                scan_cfg = np.stack([selected_tiled, scan_start, scan_len, scan_filter], axis=1).astype(np.uint32).ravel()
                t_h2d = time.perf_counter()
                h2d_rect_runtime(
                    runner,
                    sym["scan_cfg"],
                    scan_cfg,
                    scan_x,
                    0,
                    scan_width,
                    height,
                    4,
                    MemcpyDataType.MEMCPY_32BIT,
                    nonblock=args.nonblock_runtime_h2d,
                )
                wall["runtime_h2d_ms"] += ms_since(t_h2d)
            else:
                if args.fabric_selected_lists:
                    if not args.unified_device_coarse:
                        selected_root = np.array([case.selected[p]], dtype=np.uint32)
                        t_h2d = time.perf_counter()
                        h2d_rect_runtime(
                            runner,
                            sym["selected_lists"],
                            selected_root,
                            width - 1,
                            0,
                            1,
                            1,
                            1,
                            MemcpyDataType.MEMCPY_32BIT,
                            nonblock=args.nonblock_runtime_h2d,
                        )
                        wall["runtime_h2d_ms"] += ms_since(t_h2d)
                else:
                    t_h2d = time.perf_counter()
                    h2d_rect(runner, sym["selected_lists"], selected_tiled, scan_x, 0, scan_width, height, 1, MemcpyDataType.MEMCPY_32BIT)
                    wall["runtime_h2d_ms"] += ms_since(t_h2d)
                if not args.scan_all_valid_filter:
                    t_h2d = time.perf_counter()
                    h2d_rect(runner, sym["scan_start"], scan_start, scan_x, 0, scan_width, height, 1, MemcpyDataType.MEMCPY_32BIT)
                    wall["runtime_h2d_ms"] += ms_since(t_h2d)
                    t_h2d = time.perf_counter()
                    h2d_rect(runner, sym["scan_len"], scan_len, scan_x, 0, scan_width, height, 1, MemcpyDataType.MEMCPY_32BIT)
                    wall["runtime_h2d_ms"] += ms_since(t_h2d)
                    t_h2d = time.perf_counter()
                    h2d_rect(runner, sym["scan_filter"], scan_filter, scan_x, 0, scan_width, height, 1, MemcpyDataType.MEMCPY_32BIT)
                    wall["runtime_h2d_ms"] += ms_since(t_h2d)
            return spans

        def configure_rows_parallel(row_payload):
            (
                _packed_codes,
                _code_list,
                _ids,
                _valid,
                row_scan_start,
                row_scan_len,
                row_scan_filter,
                row_selected,
                row_probe,
            ) = row_payload
            scan_x = args.producer_width
            row_probe_i = row_probe.astype(np.int64, copy=False)
            spans = active_row_spans(row_scan_len, height) if args.active_row_residual_h2d else [(0, height)]
            if args.bbox_residual_h2d:
                spans = bounding_row_span(spans)
            full_residual_grid = None
            if not args.span_local_residual_prepare and not args.device_residual_bcast and not args.unified_sharded_residual:
                t_prepare = time.perf_counter()
                full_residual_grid = np.zeros((height, args.producer_width, residual_words), dtype=np.float32)
                row_residuals = case.residuals[row_probe_i]
                for slot in range(4):
                    for chunk in range(args.dsub_chunks):
                        lo = chunk * dchunk
                        hi = lo + dchunk
                        prod_x = slot * args.dsub_chunks + chunk
                        sub0 = slot
                        sub1 = slot + 4
                        full_residual_grid[:, prod_x, :] = row_residuals[:, [sub0, sub1], lo:hi].astype("float32").reshape(height, residual_words)
                wall["runtime_prepare_ms"] += ms_since(t_prepare)
            for y0, y1 in spans:
                if args.device_residual_bcast or args.unified_sharded_residual:
                    continue
                if args.span_local_residual_prepare:
                    t_prepare = time.perf_counter()
                    span_h = y1 - y0
                    residual_grid = np.zeros((span_h, args.producer_width, residual_words), dtype=np.float32)
                    row_residuals = case.residuals[row_probe_i[y0:y1]]
                    for slot in range(4):
                        for chunk in range(args.dsub_chunks):
                            lo = chunk * dchunk
                            hi = lo + dchunk
                            prod_x = slot * args.dsub_chunks + chunk
                            sub0 = slot
                            sub1 = slot + 4
                            residual_grid[:, prod_x, :] = row_residuals[:, [sub0, sub1], lo:hi].astype("float32").reshape(span_h, residual_words)
                    wall["runtime_prepare_ms"] += ms_since(t_prepare)
                else:
                    residual_grid = full_residual_grid[y0:y1]
                t_h2d = time.perf_counter()
                h2d_rect_runtime(
                    runner,
                    sym["residual"],
                    residual_grid.ravel(),
                    0,
                    y0,
                    args.producer_width,
                    y1 - y0,
                    residual_words,
                    MemcpyDataType.MEMCPY_32BIT,
                    nonblock=args.nonblock_runtime_h2d,
                )
                wall["runtime_h2d_ms"] += ms_since(t_h2d)
            if args.device_residual_bcast:
                residual_sel = row_probe.astype(np.uint32) if args.residual_bcast_cache_selected_centroids else row_selected
                selected_scan = residual_sel.astype(np.uint32)
                for y0, y1 in spans:
                    t_h2d = time.perf_counter()
                    h2d_rect_runtime(
                        runner,
                        sym["residual_selected"],
                        selected_scan[y0:y1].ravel(),
                        scan_x,
                        y0,
                        scan_width,
                        y1 - y0,
                        1,
                        MemcpyDataType.MEMCPY_32BIT,
                        nonblock=args.nonblock_runtime_h2d,
                    )
                    wall["runtime_h2d_ms"] += ms_since(t_h2d)
            if args.packed_scan_config:
                t_prepare = time.perf_counter()
                scan_cfg = np.stack([row_selected, row_scan_start, row_scan_len, row_scan_filter], axis=1).astype(np.uint32).ravel()
                wall["runtime_prepare_ms"] += ms_since(t_prepare)
                t_h2d = time.perf_counter()
                h2d_rect_runtime(
                    runner,
                    sym["scan_cfg"],
                    scan_cfg,
                    scan_x,
                    0,
                    scan_width,
                    height,
                    4,
                    MemcpyDataType.MEMCPY_32BIT,
                    nonblock=args.nonblock_runtime_h2d,
                )
                wall["runtime_h2d_ms"] += ms_since(t_h2d)
            else:
                t_h2d = time.perf_counter()
                h2d_rect(runner, sym["selected_lists"], row_selected, scan_x, 0, scan_width, height, 1, MemcpyDataType.MEMCPY_32BIT)
                wall["runtime_h2d_ms"] += ms_since(t_h2d)
                t_h2d = time.perf_counter()
                h2d_rect(runner, sym["scan_start"], row_scan_start, scan_x, 0, scan_width, height, 1, MemcpyDataType.MEMCPY_32BIT)
                wall["runtime_h2d_ms"] += ms_since(t_h2d)
                t_h2d = time.perf_counter()
                h2d_rect(runner, sym["scan_len"], row_scan_len, scan_x, 0, scan_width, height, 1, MemcpyDataType.MEMCPY_32BIT)
                wall["runtime_h2d_ms"] += ms_since(t_h2d)
                t_h2d = time.perf_counter()
                h2d_rect(runner, sym["scan_filter"], row_scan_filter, scan_x, 0, scan_width, height, 1, MemcpyDataType.MEMCPY_32BIT)
                wall["runtime_h2d_ms"] += ms_since(t_h2d)
            return spans

        def run_probe_batch(batch_start, collect_result, row_payload=None):
            query_t0 = time.perf_counter()
            fast_io = args.e2e_fast_io and not args.trace_build_stages
            active_fast_io = fast_io and args.active_row_fast_io and scan_width == 1
            production_io = fast_io and args.e2e_production_io
            wall["passes"] += 1
            t_launch = time.perf_counter()
            runner.launch("init", nonblock=False)
            wall["device_launch_wall_ms"] += ms_since(t_launch)
            active_spans_by_lane = []
            if args.row_parallel_probes:
                active_spans_by_lane.append(configure_rows_parallel(row_payload))
            else:
                for lane in range(lanes):
                    active_spans_by_lane.append(configure_lane(lane, batch_start + lane))
            io_spans_by_lane = []
            for spans in active_spans_by_lane:
                if not active_fast_io:
                    io_spans_by_lane.append([(0, height)])
                elif args.span_active_fast_io:
                    io_spans_by_lane.append(spans)
                else:
                    io_spans_by_lane.append(bounding_row_span(spans))

            if args.unified_device_coarse:
                probe_idx = np.array([batch_start], dtype=np.uint32)
                t_h2d = time.perf_counter()
                h2d_rect_runtime(
                    runner,
                    sym["coarse_probe_idx"],
                    probe_idx,
                    args.coarse_root_x,
                    0,
                    1,
                    1,
                    1,
                    MemcpyDataType.MEMCPY_32BIT,
                    nonblock=args.nonblock_runtime_h2d,
                )
                wall["runtime_h2d_ms"] += ms_since(t_h2d)

            if args.fabric_selected_lists and args.unified_sharded_residual:
                t_launch = time.perf_counter()
                runner.launch("broadcast_coarse_probe_selected", nonblock=False)
                wall["device_launch_wall_ms"] += ms_since(t_launch)

            if args.device_residual_bcast:
                for lane in range(lanes):
                    lane_base = lane * lane_width
                    t_h2d = time.perf_counter()
                    h2d_rect_runtime(
                        runner,
                        sym["query_chunk"],
                        query_chunks_by_lane[lane],
                        lane_base,
                        0,
                        args.producer_width,
                        1,
                        residual_words,
                        MemcpyDataType.MEMCPY_32BIT,
                        nonblock=args.nonblock_runtime_h2d,
                    )
                    wall["runtime_h2d_ms"] += ms_since(t_h2d)
                    if args.residual_bcast_cache_selected_centroids:
                        t_h2d = time.perf_counter()
                        h2d_rect_runtime(
                            runner,
                            sym["centroids"],
                            centroid_chunks_by_lane[lane],
                            lane_base,
                            0,
                            args.producer_width,
                            1,
                            centroid_count * residual_words,
                            MemcpyDataType.MEMCPY_32BIT,
                            nonblock=args.nonblock_runtime_h2d,
                        )
                        wall["runtime_h2d_ms"] += ms_since(t_h2d)
                t_launch = time.perf_counter()
                if args.unified_device_coarse:
                    runner.launch("broadcast_coarse_query_residual", nonblock=False)
                else:
                    runner.launch("broadcast_query_residual", nonblock=False)
                wall["device_launch_wall_ms"] += ms_since(t_launch)

            if args.unified_sharded_residual:
                t_launch = time.perf_counter()
                runner.launch("broadcast_sharded_query_residual", nonblock=False)
                wall["device_launch_wall_ms"] += ms_since(t_launch)

            if args.fabric_selected_lists and not args.unified_sharded_residual:
                t_launch = time.perf_counter()
                if args.unified_device_coarse:
                    runner.launch("broadcast_coarse_probe_selected", nonblock=False)
                else:
                    runner.launch("broadcast_selected_lists", nonblock=False)
                wall["device_launch_wall_ms"] += ms_since(t_launch)

            build_total = 0
            for group in range(2):
                if not args.static_lut_groups:
                    active = np.full(width * height, group, dtype=np.uint32)
                    t_h2d = time.perf_counter()
                    h2d(runner, sym["active_subspace"], active, width, height, 1, MemcpyDataType.MEMCPY_32BIT)
                    wall["runtime_h2d_ms"] += ms_since(t_h2d)
                t_launch = time.perf_counter()
                if args.static_lut_groups:
                    runner.launch(f"build_lut_chunked_group{group}", nonblock=False)
                else:
                    runner.launch("build_lut_chunked", nonblock=False)
                wall["device_launch_wall_ms"] += ms_since(t_launch)
                time_words = 6
                if production_io:
                    time_parts = [np.zeros((0, time_words), dtype=np.float32) for _ in range(lanes)]
                    time_grid = None
                    group_total = 0
                else:
                    if fast_io:
                        time_parts = []
                        t_d2h = time.perf_counter()
                        for lane in range(lanes):
                            lane_base = lane * lane_width
                            scan_x = lane_base + args.producer_width
                            lane_parts = []
                            spans = io_spans_by_lane[lane]
                            for y0, y1 in spans:
                                lane_parts.append(
                                    d2h_rect(
                                        runner,
                                        sym["time_buf"],
                                        scan_x,
                                        y0,
                                        scan_width,
                                        y1 - y0,
                                        time_words,
                                        MemcpyDataType.MEMCPY_32BIT,
                                        np.float32,
                                    ).reshape((y1 - y0) * scan_width, time_words)
                                )
                            if lane_parts:
                                time_parts.append(np.concatenate(lane_parts, axis=0))
                            else:
                                time_parts.append(np.zeros((0, time_words), dtype=np.float32))
                        time_grid = None
                        wall["runtime_d2h_ms"] += ms_since(t_d2h)
                    else:
                        t_d2h = time.perf_counter()
                        time_raw = d2h(runner, sym["time_buf"], width, height, time_words, MemcpyDataType.MEMCPY_32BIT, np.float32)
                        wall["runtime_d2h_ms"] += ms_since(t_d2h)
                        time_grid = time_raw.reshape(height, width, time_words)
                    slices = []
                    prep_slices = []
                    for lane in range(lanes):
                        lane_base = lane * lane_width
                        scan_x = lane_base + args.producer_width
                        if fast_io:
                            slices.append(time_parts[lane][:, 0:3])
                        else:
                            slices.append(time_grid[:, lane_base : lane_base + args.producer_width, 0:3].reshape(height * args.producer_width, 3))
                            slices.append(time_grid[:, scan_x : scan_x + scan_width, 0:3].reshape(height * scan_width, 3))
                        if args.trace_build_stages and not fast_io:
                            prep_slices.append(time_grid[:, lane_base : lane_base + args.producer_width, 3:6].reshape(height * args.producer_width, 3))
                    build_times = np.concatenate(slices, axis=0)
                    starts, ends = decode_time(build_times, build_times.shape[0])
                    group_total = int(np.max(ends - starts))
                build_total += group_total
                if args.trace_build_stages and not fast_io:
                    prep_times = np.concatenate(prep_slices, axis=0)
                    prep_starts, prep_ends = decode_time(prep_times, prep_times.shape[0])
                    prep_total = int(np.max(prep_ends - prep_starts))
                    print(
                        f"[retrieval_resident_pq_trace] group={group} build_total_cycles={group_total} "
                        f"prepare_cycles={prep_total} reduce_and_finish_cycles={group_total - prep_total}",
                        flush=True,
                    )

            t_launch = time.perf_counter()
            runner.launch("run_scan", nonblock=False)
            wall["device_launch_wall_ms"] += ms_since(t_launch)
            t_d2h = time.perf_counter()
            if fast_io:
                top_by_lane = []
                for lane in range(lanes):
                    scan_x = lane * lane_width + args.producer_width
                    lane_top_spans = []
                    spans = io_spans_by_lane[lane]
                    for y0, y1 in spans:
                        lane_top_spans.append(
                            d2h_rect(
                                runner,
                                sym["top"],
                                scan_x,
                                y0,
                                scan_width,
                                y1 - y0,
                                2 * args.topk,
                                MemcpyDataType.MEMCPY_32BIT,
                                np.float32,
                            ).reshape(y1 - y0, scan_width, args.topk, 2)
                        )
                    top_by_lane.append(lane_top_spans)
                top = None
            else:
                top = d2h(
                    runner,
                    sym["top"],
                    width,
                    height,
                    2 * args.topk,
                    MemcpyDataType.MEMCPY_32BIT,
                    np.float32,
                ).reshape(height, width, args.topk, 2)
            wall["runtime_d2h_ms"] += ms_since(t_d2h)
            if fast_io and args.e2e_production_io:
                done = np.ones(1, dtype=np.uint32)
                scan_time_parts = [np.zeros((0, 6), dtype=np.float32) for _ in range(lanes)]
                time_raw = None
            else:
                t_d2h = time.perf_counter()
                if fast_io:
                    done_parts = []
                    for lane in range(lanes):
                        scan_x = lane * lane_width + args.producer_width
                        spans = io_spans_by_lane[lane]
                        for y0, y1 in spans:
                            done_parts.append(
                                d2h_rect(
                                    runner,
                                    sym["done"],
                                    scan_x,
                                    y0,
                                    scan_width,
                                    y1 - y0,
                                    1,
                                    MemcpyDataType.MEMCPY_32BIT,
                                    np.uint32,
                                )
                            )
                    done = np.concatenate(done_parts)
                else:
                    done = d2h(runner, sym["done"], width, height, 1, MemcpyDataType.MEMCPY_32BIT, np.uint32)
                wall["runtime_d2h_ms"] += ms_since(t_d2h)
                t_d2h = time.perf_counter()
                if fast_io:
                    scan_time_parts = []
                    for lane in range(lanes):
                        scan_x = lane * lane_width + args.producer_width
                        lane_time_parts = []
                        spans = io_spans_by_lane[lane]
                        for y0, y1 in spans:
                            lane_time_parts.append(
                                d2h_rect(
                                    runner,
                                    sym["time_buf"],
                                    scan_x,
                                    y0,
                                    scan_width,
                                    y1 - y0,
                                    6,
                                    MemcpyDataType.MEMCPY_32BIT,
                                    np.float32,
                                ).reshape((y1 - y0) * scan_width, 6)
                            )
                        if lane_time_parts:
                            scan_time_parts.append(np.concatenate(lane_time_parts, axis=0))
                        else:
                            scan_time_parts.append(np.zeros((0, 6), dtype=np.float32))
                    time_raw = None
                else:
                    time_raw = d2h(runner, sym["time_buf"], width, height, 6, MemcpyDataType.MEMCPY_32BIT, np.float32)
                wall["runtime_d2h_ms"] += ms_since(t_d2h)
            if not np.all(done == 1):
                raise RuntimeError(f"probe batch {batch_start}: not all PEs done: {done.tolist()}")
            scan_slices = []
            for lane in range(lanes):
                if fast_io:
                    scan_slices.append(scan_time_parts[lane][:, 0:3])
                else:
                    scan_time_grid = time_raw.reshape(height, width, 6)
                    scan_x = lane * lane_width + args.producer_width
                    scan_slices.append(scan_time_grid[:, scan_x : scan_x + scan_width, 0:3].reshape(scan_pes_per_lane, 3))
            scan_times = np.concatenate(scan_slices, axis=0)
            if scan_times.shape[0]:
                starts, ends = decode_time(scan_times, scan_times.shape[0])
                scan_cycles = int(np.max(ends - starts))
            else:
                scan_cycles = 0
            if collect_result:
                lut_build_cycles.append(build_total)
                probe_cycles.append(scan_cycles)
                for lane in range(lanes):
                    if batch_start + lane < args.serial_probes:
                        if fast_io:
                            nonlocal_merged[0], nonlocal_merged[1] = merge_top_spans(
                                nonlocal_merged[0], nonlocal_merged[1], top_by_lane[lane], args.topk
                            )
                        else:
                            scan_col = lane * lane_width + args.producer_width
                            nonlocal_merged[0], nonlocal_merged[1] = merge_lane_topk(
                                nonlocal_merged[0], nonlocal_merged[1], top, scan_col, height, args.topk
                            )
            wall["query_wall_ms"] += ms_since(query_t0)
            return build_total, scan_cycles

        nonlocal_merged = [merged_dists, merged_ids]
        warmup_lut_build_cycles = []
        warmup_probe_cycles = []
        for w in range(args.warmup_probes):
            warm_payload = None
            if args.row_parallel_probes:
                warm_payload = row_payloads[w % len(row_payloads)]
            build_cycles, scan_cycles = run_probe_batch((w * lanes) % args.serial_probes, False, warm_payload)
            warmup_lut_build_cycles.append(build_cycles)
            warmup_probe_cycles.append(scan_cycles)

        if args.row_parallel_probes:
            for row_payload in row_payloads:
                run_probe_batch(0, True, row_payload)
        else:
            for p in range(0, args.serial_probes, lanes):
                run_probe_batch(p, True)

        merged_dists, merged_ids = nonlocal_merged

    if (
        not np.array_equal(merged_ids, case.ref_ids)
        or np.max(np.abs(merged_dists.astype(np.float32) - case.ref_dists.astype(np.float32))) > args.tolerance
    ):
        raise RuntimeError(
            f"mismatch got ids={merged_ids.tolist()} dists={merged_dists.tolist()}, "
            f"ref ids={case.ref_ids.tolist()} dists={case.ref_dists.tolist()}"
        )

    cycles = int(sum(probe_cycles))
    lut_build_total = int(sum(lut_build_cycles))
    device_cycles = unified_coarse_cycles + cycles + lut_build_total
    runtime_passes = len(row_payloads) if args.row_parallel_probes and row_payloads is not None else (args.serial_probes + lanes - 1) // lanes
    if args.unified_sharded_residual:
        residual_runtime_words = lanes * args.producer_width * residual_words
    elif args.device_residual_bcast:
        residual_runtime_words = lanes * args.producer_width * residual_words * runtime_passes
        if args.residual_bcast_cache_selected_centroids:
            residual_runtime_words += lanes * args.producer_width * centroid_count * residual_words * runtime_passes
    else:
        residual_runtime_words = height * lanes * args.m * args.dsub * runtime_passes
    active_subspace_words = 0 if args.static_lut_groups else width * height * 2 * runtime_passes
    if args.packed_scan_config:
        scan_control_words = scan_pes_per_lane * runtime_passes * 4
    elif args.fabric_selected_lists:
        scan_control_words = runtime_passes
        if not args.scan_all_valid_filter:
            scan_control_words += scan_pes_per_lane * runtime_passes * 3
    else:
        scan_control_words = scan_pes_per_lane * runtime_passes * 4
    coarse_runtime_words = width * args.coarse_chunk_dim if args.unified_device_coarse else 0
    runtime_h2d_bytes = (coarse_runtime_words + residual_runtime_words + active_subspace_words + scan_control_words) * 4
    codebook_preload_bytes = height * lanes * args.m * args.ks * args.dsub * 4
    resident_bytes = scan_pes * (args.codes_per_pe * code_words + args.codes_per_pe * 2 + 1) * 4
    warmup_cycles = int(sum(warmup_lut_build_cycles) + sum(warmup_probe_cycles))
    print(f"[CASE] {case.meta}", flush=True)
    print(
        f"[PASS_WSE3_DEVICE_LUT_CHUNKED_SUBSPACE] simulator={args.simulator} width={width} height={height} "
        f"producer_width={args.producer_width} scan_width={scan_width} parallel_probe_lanes={lanes} scan_pes={scan_pes} "
        f"m={args.m} ks={args.ks} dsub={args.dsub} dsub_chunks={args.dsub_chunks} nprobe={args.serial_probes} "
        f"row_parallel_probes={args.row_parallel_probes} chunked_reduce_mode={args.chunked_reduce_mode} "
        f"fabric_selected_lists={args.fabric_selected_lists} scan_all_valid_filter={args.scan_all_valid_filter} "
        f"scan_single_list_chunk_filter={args.scan_single_list_chunk_filter} "
        f"codes_per_pe={args.codes_per_pe} top_id={int(merged_ids[0])} "
        f"top_dist={float(merged_dists[0]):.6f} top_ids={merged_ids.tolist()} "
        f"cycles={cycles} device_cycles={device_cycles} lut_build_cycles={lut_build_cycles} "
        f"probe_cycles={probe_cycles} warmup_cycles={warmup_cycles} "
        f"unified_coarse_cycles={unified_coarse_cycles} "
        f"warmup_lut_build_cycles={warmup_lut_build_cycles} warmup_probe_cycles={warmup_probe_cycles} "
        f"runtime_h2d_bytes={runtime_h2d_bytes} codebook_preload_bytes={codebook_preload_bytes} "
        f"resident_bytes={resident_bytes}",
        flush=True,
    )
    if args.e2e_timing:
        device_ms = device_cycles / (args.clock_mhz * 1000.0)
        cpu_coarse = getattr(args, "_cpu_coarse_timing", {}) or {}
        cpu_faiss = getattr(args, "_cpu_faiss_timing", {}) or {}
        host_case_ms = float(getattr(args, "_host_case_make_ms", 0.0))
        coarse_ms = 0.0 if args.unified_device_coarse else float(cpu_coarse.get("cpu_coarse_ms", 0.0))
        model_query_ms = (
            coarse_ms
            + wall["host_prepare_ms"]
            + wall["runtime_prepare_ms"]
            + wall["runtime_h2d_ms"]
            + device_ms
            + wall["runtime_d2h_ms"]
        )
        wall_query_ms = coarse_ms + wall["host_prepare_ms"] + wall["query_wall_ms"]
        print(
            "[E2E_TIMING] "
            f"dataset={case.meta.get('dataset')} nprobe={args.serial_probes} passes={runtime_passes} "
            f"cpu_threads={args.cpu_threads} cpu_coarse_ms={coarse_ms:.6f} "
            f"host_case_make_ms={host_case_ms:.6f} host_prepare_ms={wall['host_prepare_ms']:.6f} "
            f"runtime_prepare_ms={wall['runtime_prepare_ms']:.6f} "
            f"preload_h2d_ms={wall['preload_h2d_ms']:.6f} runtime_h2d_ms={wall['runtime_h2d_ms']:.6f} "
            f"wse_device_ms={device_ms:.6f} device_launch_wall_ms={wall['device_launch_wall_ms']:.6f} "
            f"runtime_d2h_ms={wall['runtime_d2h_ms']:.6f} "
            f"query_model_e2e_ms={model_query_ms:.6f} query_wall_e2e_ms={wall_query_ms:.6f} "
            f"wse_query_wall_no_coarse_ms={wall['query_wall_ms'] + wall['host_prepare_ms']:.6f} "
            f"cpu_faiss_ms={float(cpu_faiss.get('cpu_faiss_ms', 0.0)):.6f} "
            f"cpu_faiss_top_ids={cpu_faiss.get('cpu_faiss_top_ids', [])} "
            f"cpu_coarse_selected={cpu_coarse.get('cpu_coarse_selected', [])}",
            flush=True,
        )


def run_case_device_lut_subspace(args, case):
    if args.serial_probes <= 0:
        raise ValueError("--device-lut-mode subspace requires --serial-probes > 0")
    if case.codebooks is None or case.residuals is None:
        raise ValueError("subspace device LUT requires case.codebooks and case.residuals")
    if args.m != 8 or args.producer_width != 4 or args.scan_width != 1:
        raise ValueError("subspace device LUT currently supports M=8, producer_width=4, scan_width=1")

    width = args.width
    height = args.height
    lane_width = args.producer_width + args.scan_width
    lanes = args.parallel_probe_lanes
    if width != lanes * lane_width:
        raise ValueError("subspace runtime requires width == parallel_probe_lanes * (producer_width + scan_width)")
    scan_width = args.scan_width
    scan_pes_per_lane = height * scan_width
    scan_pes = scan_pes_per_lane * lanes
    physical_pes = width * height
    code_words = code_words_per_vec(args.m)
    codebook_words = 2 * args.ks * args.dsub
    residual_words = 2 * args.dsub
    artifact_path = load_artifact_path(args)
    print(f"[run_resident_pq_wse3] artifact_json={args.artifact_json}", flush=True)
    print(f"[run_resident_pq_wse3] artifact_path={artifact_path}", flush=True)

    with SdkRuntime(artifact_path, simulator=args.simulator, disable_version_check=True) as runner:
        sym = {
            name: runner.get_id(name)
            for name in (
                "codebook",
                "residual",
                "selected_lists",
                "codes",
                "code_list_id",
                "id_map",
                "valid_len",
                "scan_start",
                "scan_len",
                "scan_filter",
                "top",
                "done",
                "time_buf",
            )
        }

        packed_codes = case.packed_codes.reshape(height, scan_width, args.codes_per_pe * code_words).ravel()
        code_list = case.code_list.reshape(height, scan_width, args.codes_per_pe).ravel()
        ids = case.ids.reshape(height, scan_width, args.codes_per_pe).ravel()

        logical_codes = int(case.meta.get("logical_codes", scan_pes_per_lane * args.codes_per_pe))
        valid = np.zeros(scan_pes_per_lane, dtype=np.uint32)
        local_lens = case.meta.get("local_lens")
        if local_lens is not None:
            valid[:] = np.array(local_lens, dtype=np.uint32)
        else:
            for pe in range(scan_pes_per_lane):
                start = pe * args.codes_per_pe
                valid[pe] = max(0, min(args.codes_per_pe, logical_codes - start))

        for lane in range(lanes):
            lane_base = lane * lane_width
            scan_x = lane_base + args.producer_width
            h2d_rect(
                runner,
                sym["codes"],
                packed_codes,
                scan_x,
                0,
                scan_width,
                height,
                args.codes_per_pe * code_words,
                MemcpyDataType.MEMCPY_32BIT,
            )
            h2d_rect(
                runner,
                sym["code_list_id"],
                code_list,
                scan_x,
                0,
                scan_width,
                height,
                args.codes_per_pe,
                MemcpyDataType.MEMCPY_32BIT,
            )
            h2d_rect(
                runner,
                sym["id_map"],
                ids,
                scan_x,
                0,
                scan_width,
                height,
                args.codes_per_pe,
                MemcpyDataType.MEMCPY_32BIT,
            )
            h2d_rect(runner, sym["valid_len"], valid, scan_x, 0, scan_width, height, 1, MemcpyDataType.MEMCPY_32BIT)

            for pair in range(args.producer_width):
                sub0 = pair * 2
                sub1 = sub0 + 2
                codebook_rows = (
                    case.codebooks[sub0:sub1].astype("float32").reshape(1, codebook_words).repeat(height, axis=0).ravel()
                )
                h2d_rect(
                    runner,
                    sym["codebook"],
                    codebook_rows,
                    lane_base + pair,
                    0,
                    1,
                    height,
                    codebook_words,
                    MemcpyDataType.MEMCPY_32BIT,
                )

        merged_dists = np.full(args.topk, np.float32(1.0e9), dtype=np.float32)
        merged_ids = np.full(args.topk, -1, dtype=np.int64)
        lut_build_cycles = []
        probe_cycles = []

        def configure_lane(lane, p):
            lane_base = lane * lane_width
            scan_x = lane_base + args.producer_width
            if p >= args.serial_probes:
                zero_u32 = np.zeros(scan_pes_per_lane, dtype=np.uint32)
                h2d_rect(runner, sym["scan_len"], zero_u32, scan_x, 0, scan_width, height, 1, MemcpyDataType.MEMCPY_32BIT)
                return
            for pair in range(args.producer_width):
                sub0 = pair * 2
                sub1 = sub0 + 2
                residual_rows = (
                    case.residuals[p, sub0:sub1].astype("float32").reshape(1, residual_words).repeat(height, axis=0).ravel()
                )
                h2d_rect(
                    runner,
                    sym["residual"],
                    residual_rows,
                    lane_base + pair,
                    0,
                    1,
                    height,
                    residual_words,
                    MemcpyDataType.MEMCPY_32BIT,
                )

            selected_tiled = np.full(scan_pes_per_lane, case.selected[p], dtype=np.uint32)
            scan_start, scan_len, scan_filter = list_scan_window_with_scan_rect(args, case, int(case.selected[p]))
            h2d_rect(runner, sym["selected_lists"], selected_tiled, scan_x, 0, scan_width, height, 1, MemcpyDataType.MEMCPY_32BIT)
            h2d_rect(runner, sym["scan_start"], scan_start, scan_x, 0, scan_width, height, 1, MemcpyDataType.MEMCPY_32BIT)
            h2d_rect(runner, sym["scan_len"], scan_len, scan_x, 0, scan_width, height, 1, MemcpyDataType.MEMCPY_32BIT)
            h2d_rect(runner, sym["scan_filter"], scan_filter, scan_x, 0, scan_width, height, 1, MemcpyDataType.MEMCPY_32BIT)

        def run_probe_batch(batch_start, collect_result):
            runner.launch("init", nonblock=False)
            for lane in range(lanes):
                configure_lane(lane, batch_start + lane)

            runner.launch("build_lut_subspace", nonblock=False)
            time_raw = d2h(runner, sym["time_buf"], width, height, 3, MemcpyDataType.MEMCPY_32BIT, np.float32)
            time_grid = time_raw.reshape(height, width, 3)
            build_slices = []
            for lane in range(lanes):
                lane_base = lane * lane_width
                scan_x = lane_base + args.producer_width
                build_slices.append(time_grid[:, lane_base : lane_base + args.producer_width, :].reshape(height * args.producer_width, 3))
                build_slices.append(time_grid[:, scan_x : scan_x + scan_width, :].reshape(height * scan_width, 3))
            build_times = np.concatenate(build_slices, axis=0)
            starts, ends = decode_time(build_times, build_times.shape[0])
            build_cycles = int(np.max(ends - starts))

            runner.launch("run_scan", nonblock=False)
            top = d2h(
                runner,
                sym["top"],
                width,
                height,
                2 * args.topk,
                MemcpyDataType.MEMCPY_32BIT,
                np.float32,
            ).reshape(height, width, args.topk, 2)
            done = d2h(runner, sym["done"], width, height, 1, MemcpyDataType.MEMCPY_32BIT, np.uint32)
            time_raw = d2h(runner, sym["time_buf"], width, height, 3, MemcpyDataType.MEMCPY_32BIT, np.float32)
            if not np.all(done == 1):
                raise RuntimeError(f"probe batch {batch_start}: not all PEs done: {done.tolist()}")
            scan_time_grid = time_raw.reshape(height, width, 3)
            scan_slices = []
            for lane in range(lanes):
                scan_x = lane * lane_width + args.producer_width
                scan_slices.append(scan_time_grid[:, scan_x : scan_x + scan_width, :].reshape(scan_pes_per_lane, 3))
            scan_times = np.concatenate(scan_slices, axis=0)
            starts, ends = decode_time(scan_times, scan_pes)
            scan_cycles = int(np.max(ends - starts))
            if collect_result:
                lut_build_cycles.append(build_cycles)
                probe_cycles.append(scan_cycles)
                for lane in range(lanes):
                    if batch_start + lane < args.serial_probes:
                        scan_col = lane * lane_width + args.producer_width + scan_width - 1
                        nonlocal_merged[0], nonlocal_merged[1] = merge_lane_topk(
                            nonlocal_merged[0], nonlocal_merged[1], top, scan_col, height, args.topk
                        )
            return build_cycles, scan_cycles

        nonlocal_merged = [merged_dists, merged_ids]
        warmup_lut_build_cycles = []
        warmup_probe_cycles = []
        for w in range(args.warmup_probes):
            build_cycles, scan_cycles = run_probe_batch((w * lanes) % args.serial_probes, False)
            warmup_lut_build_cycles.append(build_cycles)
            warmup_probe_cycles.append(scan_cycles)

        for p in range(0, args.serial_probes, lanes):
            run_probe_batch(p, True)

        merged_dists, merged_ids = nonlocal_merged

    if (
        not np.array_equal(merged_ids, case.ref_ids)
        or np.max(np.abs(merged_dists.astype(np.float32) - case.ref_dists.astype(np.float32))) > args.tolerance
    ):
        raise RuntimeError(
            f"mismatch got ids={merged_ids.tolist()} dists={merged_dists.tolist()}, "
            f"ref ids={case.ref_ids.tolist()} dists={case.ref_dists.tolist()}"
        )

    cycles = int(sum(probe_cycles))
    lut_build_total = int(sum(lut_build_cycles))
    device_cycles = cycles + lut_build_total
    runtime_h2d_bytes = (
        height * args.producer_width * args.serial_probes * residual_words
        + scan_pes_per_lane * args.serial_probes * 4
    ) * 4
    codebook_preload_bytes = height * lanes * args.producer_width * codebook_words * 4
    resident_bytes = scan_pes * (args.codes_per_pe * code_words + args.codes_per_pe * 2 + 1) * 4
    warmup_cycles = int(sum(warmup_lut_build_cycles) + sum(warmup_probe_cycles))
    warmup_probe_equiv = args.warmup_probes * min(lanes, args.serial_probes)
    warmup_h2d_bytes = (
        height * args.producer_width * warmup_probe_equiv * residual_words
        + scan_pes_per_lane * warmup_probe_equiv * 4
    ) * 4
    print(f"[CASE] {case.meta}", flush=True)
    print(
        f"[PASS_WSE3_DEVICE_LUT_SUBSPACE] simulator={args.simulator} width={width} height={height} "
        f"producer_width={args.producer_width} scan_width={scan_width} parallel_probe_lanes={lanes} scan_pes={scan_pes} "
        f"m={args.m} ks={args.ks} dsub={args.dsub} nprobe={args.serial_probes} warmup_probes={args.warmup_probes} "
        f"subspace_lut_kernel={args.subspace_lut_kernel} subspace_recv_mode={args.subspace_recv_mode} "
        f"codes_per_pe={args.codes_per_pe} top_id={int(merged_ids[0])} "
        f"top_dist={float(merged_dists[0]):.6f} top_ids={merged_ids.tolist()} "
        f"cycles={cycles} device_cycles={device_cycles} lut_build_cycles={lut_build_cycles} "
        f"probe_cycles={probe_cycles} warmup_cycles={warmup_cycles} "
        f"warmup_lut_build_cycles={warmup_lut_build_cycles} warmup_probe_cycles={warmup_probe_cycles} "
        f"runtime_h2d_bytes={runtime_h2d_bytes} warmup_h2d_bytes={warmup_h2d_bytes} "
        f"codebook_preload_bytes={codebook_preload_bytes} resident_bytes={resident_bytes}",
        flush=True,
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Run retrieval resident PQ scan backend on WSE-3")
    add_common_args(parser)
    parser.set_defaults(
        index_path=os.path.join(REPO_ROOT, "data/ivf_pq_index.faiss"),
        centroids_path=os.path.join(REPO_ROOT, "data/ivf_centroids.npy"),
        query_path=os.path.join(REPO_ROOT, "data/sift_queries.npy"),
        groundtruth_path=os.path.join(REPO_ROOT, "data/sift_groundtruth.npy"),
    )
    parser.add_argument("--simulator", action="store_true", help="run on appliance simulator")
    parser.add_argument("--compile", action="store_true", help="compile before running, after case sizing")
    parser.add_argument("--artifact-json", default="")
    parser.add_argument("--compile-out", default=os.path.join(SCRIPT_DIR, "compile_out"))
    parser.add_argument("--fabric-dims", default="762,1172")
    parser.add_argument("--fabric-offsets", default="4,1")
    parser.add_argument("--channels", type=int, default=4)
    parser.add_argument("--resource-cpu", type=int, default=48000)
    parser.add_argument("--resource-mem-gb", type=int, default=64)
    parser.add_argument("--lut-source", choices=["host", "device"], default="host")
    parser.add_argument("--device-lut-mode", choices=["rowhead", "subspace", "chunked-subspace"], default="rowhead")
    parser.add_argument("--codebook-chunk-len", type=int, default=16)
    parser.add_argument("--producer-width", type=int, default=4)
    parser.add_argument("--scan-width", type=int, default=1)
    parser.add_argument("--dsub-chunks", type=int, default=8)
    parser.add_argument("--warmup-probes", type=int, default=0)
    parser.add_argument("--subspace-lut-kernel", choices=["scalar", "dsd"], default="dsd")
    parser.add_argument("--subspace-recv-mode", choices=["buffered", "direct"], default="direct")
    parser.add_argument("--parallel-probe-lanes", type=int, default=1)
    parser.add_argument("--row-parallel-probes", action="store_true")
    parser.add_argument("--row-parallel-compact-selected", action="store_true", help="compact selected striped-list chunks into disjoint scan rows before row-parallel scan")
    parser.add_argument("--trace-build-stages", action="store_true")
    parser.add_argument("--chunked-reduce-mode", choices=["collective", "packed"], default="collective")
    parser.add_argument("--static-lut-groups", action="store_true", help="use group-specific LUT build entrypoints instead of H2D active_subspace")
    parser.add_argument("--packed-scan-config", action="store_true", help="H2D selected list, scan start, length, and filter as one scan_cfg symbol")
    parser.add_argument("--nonblock-runtime-h2d", action="store_true", help="submit runtime residual/scan_cfg H2D as nonblocking command-stream copies")
    parser.add_argument("--active-row-residual-h2d", action="store_true", help="send residuals only to scan rows with nonzero selected-list chunks")
    parser.add_argument("--bbox-residual-h2d", action="store_true", help="with active-row residual H2D, send one bounding-box row span instead of multiple active spans")
    parser.add_argument("--span-local-residual-prepare", action="store_true", help="experimental: build residual payload per active span instead of one full-height vectorized buffer")
    parser.add_argument("--active-row-fast-io", action="store_true", help="in fast e2e mode, D2H top/time/done only for active scan row spans")
    parser.add_argument("--span-active-fast-io", action="store_true", help="with active-row fast io, read each active span instead of one bounding box")
    parser.add_argument("--e2e-production-io", action="store_true", help="in e2e fast mode, read only top-k and skip debug done/time D2H")
    parser.add_argument("--device-residual-bcast", action="store_true", help="experimental: preload centroids, H2D query only to top producer row, and build residuals with fabric column broadcast")
    parser.add_argument("--residual-bcast-cache-selected-centroids", action="store_true", help="with device residual broadcast, cache only the selected nprobe centroids per query instead of all nlist centroids")
    parser.add_argument("--fabric-selected-lists", action="store_true", help="experimental: H2D selected list only to top-row root and broadcast selected_lists over fabric before resident scan")
    parser.add_argument("--scan-all-valid-filter", action="store_true", help="with fabric selected lists, preload scan_start=0 scan_len=valid_len scan_filter=0 and avoid query-time scan window H2D")
    parser.add_argument("--scan-single-list-chunk-filter", action="store_true", help="with scan-all-valid-filter, assume each scan PE owns one list chunk and skip the whole PE if its chunk list is not selected")
    parser.add_argument("--unified-device-coarse", action="store_true", help="run device-side coarse selection in the same chunked-subspace resident PQ layout")
    parser.add_argument("--unified-sharded-residual", action="store_true", help="derive residuals from unified coarse centroid shards and broadcast them down producer columns")
    parser.add_argument("--coarse-dim-chunks", type=int, default=16, help="number of x chunks used for each coarse centroid group")
    parser.add_argument("--coarse-chunk-dim", type=int, default=8, help="coarse dimensions per x chunk")
    parser.add_argument("--coarse-groups-per-row", type=int, default=4, help="coarse centroid groups per PE row")
    parser.add_argument("--coarse-centroids-per-row", type=int, default=16, help="coarse centroids per group per PE row")
    parser.add_argument("--coarse-root-x", type=int, default=-1, help="x coordinate of the coarse reduction root; default is coarse_dim_chunks*coarse_groups_per_row-1")
    parser.add_argument("--nlist", type=int, default=4096)
    parser.add_argument("--e2e-timing", action="store_true", help="print CPU coarse, CPU FAISS, H2D/D2H, and query wall timing")
    parser.add_argument("--e2e-fast-io", action="store_true", help="in e2e timing, read back only scan columns instead of full debug grids")
    parser.add_argument("--clock-mhz", type=float, default=850.0)
    parser.add_argument("--cpu-threads", type=int, default=16)
    parser.add_argument("--cpu-warmup", type=int, default=20)
    parser.add_argument("--cpu-iters", type=int, default=300)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.coarse_root_x < 0:
        args.coarse_root_x = args.coarse_dim_chunks * args.coarse_groups_per_row - 1
    args._cpu_coarse_timing = measure_cpu_coarse(args)
    args._cpu_faiss_timing = measure_cpu_faiss_search(args)
    t_case = time.perf_counter()
    case = make_runtime_case(args)
    args._host_case_make_ms = ms_since(t_case)
    if args.compile:
        args.artifact_json = compile_layout(args)
    elif not args.artifact_json:
        args.artifact_json = artifact_json_path(args)
    if args.lut_source == "device" and args.device_lut_mode == "chunked-subspace":
        run_case_device_lut_chunked_subspace(args, case)
    elif args.lut_source == "device" and args.device_lut_mode == "subspace":
        run_case_device_lut_subspace(args, case)
    elif args.lut_source == "device":
        run_case_device_lut(args, case)
    else:
        run_case(args, case)


if __name__ == "__main__":
    main()
