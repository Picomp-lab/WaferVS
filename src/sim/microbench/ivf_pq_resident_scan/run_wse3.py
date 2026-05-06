#!/usr/bin/env python
import argparse
import json
import os

import numpy as np
from cerebras.appliance.pb.sdk.sdk_common_pb2 import MemcpyDataType, MemcpyOrder
from cerebras.sdk.client import SdkRuntime

from case_data import (
    SCRIPT_DIR,
    add_common_args,
    code_words_per_vec,
    decode_time,
    full_scan_window,
    list_scan_window,
    make_case,
    merge_host_topk,
    select_topk,
    total_pes,
)
from compile_wse3 import artifact_json_path, compile_layout


def h2d(runner, sym, data, width, height, words, dtype):
    runner.memcpy_h2d(
        sym,
        data,
        0,
        0,
        width,
        height,
        words,
        streaming=False,
        data_type=dtype,
        order=MemcpyOrder.ROW_MAJOR,
        nonblock=False,
    )


def h2d_rect(runner, sym, data, x, y, width, height, words, dtype):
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
        nonblock=False,
    )


def d2h(runner, sym, width, height, words, dtype, np_dtype):
    out = np.zeros(width * height * words, dtype=np_dtype)
    runner.memcpy_d2h(
        out,
        sym,
        0,
        0,
        width,
        height,
        words,
        streaming=False,
        data_type=dtype,
        order=MemcpyOrder.ROW_MAJOR,
        nonblock=False,
    )
    return out


def load_artifact_path(args):
    artifact_json = args.artifact_json or artifact_json_path(args)
    with open(artifact_json, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return payload["artifact_id"], artifact_json


def compact_case_meta(meta):
    keep = (
        "dataset",
        "query_index",
        "selected",
        "resident_mode",
        "resident_list_count",
        "resident_total_codes",
        "selected_list_sizes",
        "local_len_minmax",
        "logical_codes",
        "by_residual",
        "groundtruth_top1",
        "faiss_top1",
        "faiss_dist_top1",
        "adc_ref_top_ids",
        "coarse_dist_selected",
    )
    return {k: meta[k] for k in keep if k in meta}


def run_case(args, case):
    width = args.width
    height = args.height
    pes = total_pes(args)
    code_words = code_words_per_vec(args.m)

    artifact_path, artifact_json = load_artifact_path(args)
    print(f"[run_wse3] artifact_json={artifact_json}", flush=True)
    print(f"[run_wse3] artifact_path={artifact_path}", flush=True)

    with SdkRuntime(artifact_path, simulator=args.simulator, disable_version_check=True) as runner:
        sym = {
            name: runner.get_id(name)
            for name in (
                "lut",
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

        probe_cycles = []
        lut_bcast_cycles = []
        if args.serial_probes > 0:
            merged_dists = np.full(args.topk, np.float32(1.0e9), dtype=np.float32)
            merged_ids = np.full(args.topk, -1, dtype=np.int64)
            for p in range(args.serial_probes):
                runner.launch("init", nonblock=False)
                lut_rows = np.tile(case.lut[p].reshape(1, -1), (height, 1)).astype(np.float32).ravel()
                lut_tiled = np.tile(case.lut[p].reshape(1, -1), (pes, 1)).astype(np.float32).ravel()
                selected_tiled = np.full(pes, case.selected[p], dtype=np.uint32)
                scan_start, scan_len, scan_filter = list_scan_window(args, case, int(case.selected[p]))
                if args.lut_distribution == "row-bcast":
                    h2d_rect(
                        runner,
                        sym["lut"],
                        lut_rows,
                        0,
                        0,
                        1,
                        height,
                        args.m * args.ks,
                        MemcpyDataType.MEMCPY_32BIT,
                    )
                else:
                    h2d(runner, sym["lut"], lut_tiled, width, height, args.m * args.ks, MemcpyDataType.MEMCPY_32BIT)
                h2d(runner, sym["selected_lists"], selected_tiled, width, height, 1, MemcpyDataType.MEMCPY_32BIT)
                h2d(runner, sym["scan_start"], scan_start, width, height, 1, MemcpyDataType.MEMCPY_32BIT)
                h2d(runner, sym["scan_len"], scan_len, width, height, 1, MemcpyDataType.MEMCPY_32BIT)
                h2d(runner, sym["scan_filter"], scan_filter, width, height, 1, MemcpyDataType.MEMCPY_32BIT)
                if args.lut_distribution == "row-bcast":
                    runner.launch("distribute_lut_row", nonblock=False)
                    time_raw = d2h(runner, sym["time_buf"], width, height, 3, MemcpyDataType.MEMCPY_32BIT, np.float32)
                    starts, ends = decode_time(time_raw, pes)
                    lut_bcast_cycles.append(int(ends.max() - starts.min()))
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
                probe_cycles.append(int(ends.max() - starts.min()))
                for y in range(height):
                    cand_dists = top[y, width - 1, :, 0].astype(np.float32)
                    cand_ids = np.rint(top[y, width - 1, :, 1]).astype(np.int64)
                    merged_dists, merged_ids = merge_host_topk(
                        merged_dists, merged_ids, cand_dists, cand_ids, args.topk
                    )
            got_dists = merged_dists
            got_ids = merged_ids
        else:
            runner.launch("init", nonblock=False)
            lut_rows = np.tile(case.lut.reshape(1, -1), (height, 1)).astype(np.float32).ravel()
            lut_tiled = np.tile(case.lut.reshape(1, -1), (pes, 1)).astype(np.float32).ravel()
            selected_tiled = np.tile(case.selected.reshape(1, -1), (pes, 1)).astype(np.uint32).ravel()
            if args.lut_distribution == "row-bcast":
                h2d_rect(
                    runner,
                    sym["lut"],
                    lut_rows,
                    0,
                    0,
                    1,
                    height,
                    args.nprobe * args.m * args.ks,
                    MemcpyDataType.MEMCPY_32BIT,
                )
            else:
                h2d(
                    runner,
                    sym["lut"],
                    lut_tiled,
                    width,
                    height,
                    args.nprobe * args.m * args.ks,
                    MemcpyDataType.MEMCPY_32BIT,
                )
            h2d(runner, sym["selected_lists"], selected_tiled, width, height, args.nprobe, MemcpyDataType.MEMCPY_32BIT)
            if args.lut_distribution == "row-bcast":
                runner.launch("distribute_lut_row", nonblock=False)
                time_raw = d2h(runner, sym["time_buf"], width, height, 3, MemcpyDataType.MEMCPY_32BIT, np.float32)
                starts, ends = decode_time(time_raw, pes)
                lut_bcast_cycles.append(int(ends.max() - starts.min()))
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
                raise RuntimeError(f"not all PEs done: {done.tolist()}")
            starts, ends = decode_time(time_raw, pes)
            probe_cycles.append(int(ends.max() - starts.min()))
            candidates = []
            for y in range(height):
                root_dists = top[y, width - 1, :, 0].astype(np.float32)
                root_ids = np.rint(top[y, width - 1, :, 1]).astype(np.int64)
                candidates.extend((root_dists[i], int(root_ids[i])) for i in range(args.topk))
            got_dists, got_ids = select_topk(candidates, args.topk)

    if (
        not np.array_equal(got_ids, case.ref_ids)
        or np.max(np.abs(got_dists.astype(np.float32) - case.ref_dists.astype(np.float32))) > args.tolerance
    ):
        raise RuntimeError(
            f"mismatch got ids={got_ids.tolist()} dists={got_dists.tolist()}, "
            f"ref ids={case.ref_ids.tolist()} dists={case.ref_dists.tolist()}"
        )

    cycles = int(sum(probe_cycles))
    device_cycles = cycles + int(sum(lut_bcast_cycles))
    runtime_nprobe = args.serial_probes if args.serial_probes > 0 else args.nprobe
    runtime_lut_slots = 1 if args.serial_probes > 0 else args.nprobe
    lut_targets = height if args.lut_distribution == "row-bcast" else pes
    if args.serial_probes > 0:
        runtime_bytes = (lut_targets * runtime_nprobe * args.m * args.ks + pes * runtime_nprobe * 4) * 4
    else:
        runtime_bytes = (lut_targets * args.nprobe * args.m * args.ks + pes * (args.nprobe + 3)) * 4
    resident_bytes = pes * (args.codes_per_pe * code_words + args.codes_per_pe * 2 + 1) * 4
    mode = f"serial{args.serial_probes}" if args.serial_probes > 0 else "full_lut"
    best_id = int(got_ids[0])
    best_dist = float(got_dists[0])
    print(f"[CASE] {compact_case_meta(case.meta)}", flush=True)
    print(
        f"[PASS_WSE3] mode={mode} simulator={args.simulator} width={width} height={height} pes={pes} "
        f"m={args.m} ks={args.ks} nprobe={runtime_nprobe} compiled_lut_slots={runtime_lut_slots} "
        f"codes_per_pe={args.codes_per_pe} lut_distribution={args.lut_distribution} "
        f"top_id={best_id} top_dist={best_dist:.6f} top_ids={got_ids.tolist()} "
        f"cycles={cycles} device_cycles={device_cycles} probe_cycles={probe_cycles} "
        f"lut_bcast_cycles={lut_bcast_cycles} runtime_h2d_bytes={runtime_bytes} "
        f"resident_bytes={resident_bytes}",
        flush=True,
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Run IVF-PQ resident scan on WSE-3 appliance runtime")
    add_common_args(parser)
    parser.add_argument("--simulator", action="store_true", help="run on appliance simulator")
    parser.add_argument("--compile", action="store_true", help="compile before running, after case sizing")
    parser.add_argument("--artifact-json", default="")
    parser.add_argument("--compile-out", default=os.path.join(SCRIPT_DIR, "compile_out"))
    parser.add_argument("--fabric-dims", default="762,1172")
    parser.add_argument("--fabric-offsets", default="4,1")
    parser.add_argument("--channels", type=int, default=4)
    parser.add_argument("--resource-cpu", type=int, default=48000)
    parser.add_argument("--resource-mem-gb", type=int, default=64)
    return parser.parse_args()


def main():
    args = parse_args()
    case = make_case(args)
    if args.compile:
        args.artifact_json = compile_layout(args)
    run_case(args, case)


if __name__ == "__main__":
    main()
