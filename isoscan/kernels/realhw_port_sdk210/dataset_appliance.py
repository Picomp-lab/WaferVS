#!/usr/bin/env python
"""Run the dimension-parameterized IsoScan kernel on real ANN datasets."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from cerebras.appliance.pb.sdk.sdk_common_pb2 import (
    MemcpyDataType,
    MemcpyOrder,
)
from cerebras.sdk.client import SdkCompiler, SdkRuntime
from cerebras.sdk.client.sdk_utils import memcpy_view


RM = MemcpyOrder.ROW_MAJOR
U16 = MemcpyDataType.MEMCPY_16BIT
U32 = MemcpyDataType.MEMCPY_32BIT
CLOCK_HZ = 850_000_000.0
SEED_ROT = 1234
ROT_SCALE = np.float32(1.0 / 32.0)
T = 8
S = 2
A_AFF = np.float32(1.0 / 64.0)
C_AFF = np.float32(-1.0)
SRC = Path(__file__).resolve().parent / "kernel_opt_dim" / "src"
ROOT = Path("/home/caesar/workspace/MAESTRO-CS")

DATASETS = {
    "deep": {
        "dimension": 96,
        "base": ROOT / "src/sim/retrieval/baselines/ivf_rabitq_cpu/deep1m/deep_base_nb1000000.fvecs",
        "query": ROOT / "src/sim/retrieval/baselines/ivf_rabitq_cpu/deep1m/deep_query_nq200.fvecs",
        "groundtruth": ROOT / "src/sim/retrieval/baselines/ivf_rabitq_cpu/deep1m/deep_gt_nb1000000_nq200_l2.ivecs",
        "format": "fvecs",
        "vectors": 1_000_000,
    },
    "sift": {
        "dimension": 128,
        "base": ROOT / "data/sift1m/sift/sift_base.fvecs",
        "query": Path("/home/caesar/.tmp/sift_jitter_eval/query.npy"),
        "groundtruth": ROOT / "data/sift1m/sift/sift_groundtruth.ivecs",
        "format": "fvecs_npy_query",
        "vectors": 1_000_000,
    },
    "gist": {
        "dimension": 960,
        "base": ROOT / "data/gist/gist_base.npy",
        "query": ROOT / "data/gist/gist_query.npy",
        "groundtruth": ROOT / "data/gist/gist_groundtruth.npy",
        "format": "npy",
        "vectors": 1_000_000,
    },
    "wiki": {
        "dimension": 1024,
        "base": Path("/home/caesar/.tmp/wiki_eval/wiki1m/wiki_base.npy"),
        "query": Path("/home/caesar/.tmp/wiki_eval/wiki1m/wiki_query.npy"),
        "groundtruth": Path("/home/caesar/.tmp/wiki_eval/wiki1m/wiki_gt.npy"),
        "format": "npy",
        "vectors": 1_000_000,
    },
}

POPCOUNT8 = np.unpackbits(
    np.arange(256, dtype=np.uint8)[:, None], axis=1
).sum(axis=1).astype(np.uint16)


def next_power_of_two(value):
    return 1 << (value - 1).bit_length()


def u48(words):
    return int(words[0]) + (int(words[1]) << 16) + (int(words[2]) << 32)


def fvecs(path, dimension):
    path = Path(path)
    rows = path.stat().st_size // (4 * (dimension + 1))
    raw = np.memmap(path, dtype=np.int32, mode="r", shape=(rows, dimension + 1))
    if not np.all(raw[: min(rows, 128), 0] == dimension):
        raise ValueError(f"invalid fvecs dimension in {path}")
    return raw[:, 1:].view(np.float32)


def ivec_row(path, row):
    with Path(path).open("rb") as stream:
        width = int(np.fromfile(stream, dtype=np.int32, count=1)[0])
        stream.seek(row * 4 * (width + 1))
        record = np.fromfile(stream, dtype=np.int32, count=width + 1)
    if record.size != width + 1 or int(record[0]) != width:
        raise ValueError(f"invalid ivecs row {row} in {path}")
    return record[1:].astype(np.int64, copy=False)


def load_dataset(name):
    config = DATASETS[name]
    dimension = config["dimension"]
    if config["format"].startswith("fvecs"):
        base = fvecs(config["base"], dimension)
    else:
        base = np.load(config["base"], mmap_mode="r")
    if config["format"] == "fvecs":
        query = fvecs(config["query"], dimension)
    else:
        query = np.load(config["query"], mmap_mode="r")
    return config, base, query


def groundtruth_row(config, query_index):
    if str(config["groundtruth"]).endswith(".ivecs"):
        return ivec_row(config["groundtruth"], query_index)
    return np.asarray(
        np.load(config["groundtruth"], mmap_mode="r")[query_index],
        dtype=np.int64,
    )


def rotation(dimension):
    rng = np.random.default_rng(SEED_ROT)
    matrix = rng.standard_normal((dimension, dimension)).astype(np.float64)
    qmat, rmat = np.linalg.qr(matrix)
    qmat *= np.sign(np.diag(rmat))
    return qmat.astype(np.float32)


def pack_bits(values, chunks):
    padded_dimension = chunks * 128
    bits = np.zeros((len(values), padded_dimension), dtype=np.uint8)
    bits[:, : values.shape[1]] = values
    packed = np.packbits(bits, axis=1, bitorder="little")
    return packed.view(np.uint16)


def pack_sign(values, chunks):
    return pack_bits(values >= 0, chunks)


def query_state(query, qidx, rmat, chunks):
    rotated = (np.asarray(query[qidx], np.float32) @ rmat) * ROT_SCALE
    lo = rotated.min()
    step = (rotated.max() - lo) / np.float32(15.0)
    quantized = np.clip(
        np.rint((rotated - lo) / (step + np.float32(1e-30))),
        0,
        15,
    ).astype(np.uint16)
    qp = []
    for plane in range(4):
        plane_bits = (((quantized >> plane) & 1) != 0)[None, :]
        qp.append(pack_bits(plane_bits, chunks)[0])
    qnorm = np.float32(np.linalg.norm(rotated))
    return {
        "qp": np.stack(qp),
        "qrot": rotated.astype(np.float16).astype(np.float32),
        "scal": np.array(
            [2.0 * qnorm, 1.0, qnorm * qnorm, 0.0],
            dtype=np.float32,
        ),
        "q_sq_norm": np.float32(qnorm * qnorm),
    }


def make_qpkt(state):
    return np.concatenate(
        [
            state["qp"].reshape(-1).astype(np.float32),
            state["scal"],
            state["qrot"],
        ]
    )


def preprocess(base, valid, slots, dimension, chunks, rmat, block_rows):
    sign_words = chunks * 8
    pack = dimension // 4
    data = {
        "sign": np.zeros((slots, sign_words), np.uint16),
        "int4": np.zeros((slots, pack), np.uint16),
        "gvec": np.zeros(slots, np.float32),
        "norm2": np.full(slots, np.float32(1e30), np.float32),
        "sq_norm": np.full(slots, np.float16(60000.0), np.float16),
        "scale": np.zeros(slots, np.float16),
    }
    for start in range(0, valid, block_rows):
        end = min(valid, start + block_rows)
        rotated = np.asarray(base[start:end], np.float32) @ rmat
        rotated *= ROT_SCALE
        data["sign"][start:end] = pack_sign(rotated, chunks)
        norm = np.linalg.norm(rotated, axis=1).astype(np.float32)
        l1 = np.abs(rotated).sum(axis=1).astype(np.float32)
        cvec = norm * norm / (l1 + np.float32(1e-30))
        inv_ip = cvec / (norm + np.float32(1e-30))
        data["gvec"][start:end] = (
            norm.astype(np.float16).astype(np.float32)
            * inv_ip.astype(np.float16).astype(np.float32)
        )
        data["norm2"][start:end] = (
            norm.astype(np.float16).astype(np.float32) ** 2
        )
        lo = rotated.min(axis=1, keepdims=True)
        step = (rotated.max(axis=1, keepdims=True) - lo) / np.float32(15.0)
        codes = np.clip(
            np.rint((rotated - lo) / (step + np.float32(1e-30))),
            0,
            15,
        ).astype(np.uint16)
        packed = np.zeros((end - start, pack), np.uint16)
        for nibble in range(4):
            packed |= codes[:, nibble::4] << (4 * nibble)
        data["int4"][start:end] = packed
        reconstructed = lo + codes.astype(np.float32) * step
        data["sq_norm"][start:end] = np.einsum(
            "ij,ij->i", reconstructed, reconstructed
        ).astype(np.float16)
        data["scale"][start:end] = step[:, 0].astype(np.float16)
    data["valid_vectors"] = valid
    return data


def popcount16(values):
    return POPCOUNT8[values & 0xFF] + POPCOUNT8[values >> 8]


def algorithm_reference(data, state, p, n, planes, m):
    raw = np.zeros(p * p * n, np.int32)
    for plane in range(planes):
        raw += popcount16(
            data["sign"] & state["qp"][plane][None, :]
        ).sum(axis=1).astype(np.int32) << plane
    ip = A_AFF * raw.astype(np.float32) + C_AFF
    d0 = data["norm2"] - state["scal"][0] * data["gvec"] * ip
    local = np.argsort(d0.reshape(p * p, n), axis=1, kind="stable")[:, :T]
    selected = (
        np.arange(p * p, dtype=np.int64)[:, None] * n + local
    ).reshape(-1)
    selected_d = np.empty(len(selected), np.float32)
    qrot = state["qrot"].astype(np.float32)
    pack = data["int4"].shape[1]
    for start in range(0, len(selected), 4096):
        ids = selected[start:start + 4096]
        words = data["int4"][ids]
        dot = np.zeros(len(ids), np.float32)
        for nibble in range(4):
            qsub = qrot[nibble::4]
            codes = ((words >> (4 * nibble)) & 0xF).astype(np.float32)
            dot += codes @ qsub
        selected_d[start:start + len(ids)] = (
            data["sq_norm"][ids].astype(np.float32)
            + state["q_sq_norm"]
            - np.float32(2.0)
            * data["scale"][ids].astype(np.float32)
            * dot
        )
    selected_d = selected_d.reshape(p * p, T)
    selected = selected.reshape(p * p, T)
    local_order = np.argsort(selected_d, axis=1, kind="stable")[:, :S]
    pool_d = np.take_along_axis(selected_d, local_order, axis=1).reshape(-1)
    pool_id = np.take_along_axis(selected, local_order, axis=1).reshape(-1)
    order = np.argsort(pool_d, kind="stable")[:m]
    return pool_d[order], pool_id[order]


def h2d(runtime, name, values, p, elements_per_pe, data_type):
    if data_type == U32:
        payload = values.astype(np.float32).view(np.uint32).reshape(-1)
    else:
        payload = values.astype(np.uint16).astype(np.uint32).reshape(-1)
    runtime.memcpy_h2d(
        runtime.get_id(name),
        payload,
        0,
        0,
        p,
        p,
        elements_per_pe,
        streaming=False,
        data_type=data_type,
        order=RM,
        nonblock=False,
    )


def d2h(runtime, name, x, y, count, data_type, dtype):
    out = np.zeros((1, 1, count), np.uint32)
    runtime.memcpy_d2h(
        out,
        runtime.get_id(name),
        x,
        y,
        1,
        1,
        count,
        streaming=False,
        data_type=data_type,
        order=RM,
        nonblock=False,
    )
    return memcpy_view(out.reshape(-1), np.dtype(dtype))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    parser.add_argument("--P", type=int, required=True)
    parser.add_argument("--N", type=int, required=True)
    parser.add_argument("--M", type=int, default=100)
    parser.add_argument("--planes", type=int, default=3)
    parser.add_argument("--qidx", type=int, default=0)
    parser.add_argument("--valid-vectors", type=int, default=0)
    parser.add_argument("--block-rows", type=int, default=8192)
    parser.add_argument("--resident-cache")
    parser.add_argument("--reference-cache")
    parser.add_argument("--name")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--compile-out", default="appliance_compile")
    parser.add_argument("--simulator", action="store_true")
    parser.add_argument("--out")
    args = parser.parse_args()
    if args.N % 4:
        parser.error("N must be divisible by four for the unrolled top-t scan")

    config = DATASETS[args.dataset]
    dimension = config["dimension"]
    dpad = next_power_of_two(dimension)
    chunks = (dimension + 127) // 128
    artifact = args.name
    if args.compile:
        compile_out = Path(args.compile_out).resolve()
        compile_out.mkdir(parents=True, exist_ok=True)
        fabric = (
            (args.P + 7, args.P + 2)
            if args.simulator
            else (762, 1172)
        )
        options = (
            f"--arch=wse3 --fabric-dims={fabric[0]},{fabric[1]} "
            f"--fabric-offsets=4,1 "
            f"--params=P:{args.P},N:{args.N},M:{args.M},D:{dimension},"
            f"DPAD:{dpad},CHUNKS:{chunks},PLANES:{args.planes},"
            "TOPT_MODE:4,BLK:4 -o out --memcpy --channels=1 "
            "--width-west-buf=0 --width-east-buf=0"
        )
        with SdkCompiler(
            resource_cpu=48000,
            resource_mem=64 << 30,
            disable_version_check=True,
        ) as compiler:
            artifact = compiler.compile(
                app_path=str(SRC),
                csl_main="layout.csl",
                options=options,
                out_path=str(compile_out),
            )
        print(f"COMPILED artifact={artifact}", flush=True)
    if args.compile_only:
        result = {
            "mode": "compile_only",
            "dataset": args.dataset,
            "artifact": artifact,
            "P": args.P,
            "N_pe": args.N,
            "M": args.M,
            "D": dimension,
        }
        print("RESULT " + json.dumps(result), flush=True)
        if args.out:
            Path(args.out).write_text(json.dumps(result, indent=2))
        return
    if not artifact:
        parser.error("provide --name or --compile")

    prep_start = time.time()
    _, base, queries = load_dataset(args.dataset)
    slots = args.P * args.P * args.N
    valid = (
        min(config["vectors"], slots)
        if args.valid_vectors <= 0
        else args.valid_vectors
    )
    if valid > slots:
        parser.error("--valid-vectors exceeds PE slots")
    rmat = rotation(dimension)
    resident_cache = Path(args.resident_cache) if args.resident_cache else None
    if resident_cache and resident_cache.exists():
        cached = np.load(resident_cache, allow_pickle=False)
        if (
            int(cached["slots"]) != slots
            or int(cached["valid_vectors"]) != valid
            or int(cached["dimension"]) != dimension
        ):
            raise ValueError(f"resident cache metadata mismatch: {resident_cache}")
        data = {
            key: cached[key]
            for key in ("sign", "int4", "gvec", "norm2", "sq_norm", "scale")
        }
        data["valid_vectors"] = valid
    else:
        data = preprocess(
            base,
            valid,
            slots,
            dimension,
            chunks,
            rmat,
            args.block_rows,
        )
        if resident_cache:
            resident_cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                resident_cache,
                slots=np.int64(slots),
                valid_vectors=np.int64(valid),
                dimension=np.int64(dimension),
                **{
                    key: data[key]
                    for key in (
                        "sign",
                        "int4",
                        "gvec",
                        "norm2",
                        "sq_norm",
                        "scale",
                    )
                },
            )
    state = query_state(queries, args.qidx, rmat, chunks)
    reference_cache = Path(args.reference_cache) if args.reference_cache else None
    if reference_cache and reference_cache.exists():
        cached = np.load(reference_cache, allow_pickle=False)
        if (
            int(cached["query_index"]) != args.qidx
            or int(cached["P"]) != args.P
            or int(cached["N_pe"]) != args.N
            or int(cached["M"]) != args.M
            or int(cached["planes"]) != args.planes
        ):
            raise ValueError(f"reference cache metadata mismatch: {reference_cache}")
        ref_d, ref_id = cached["dist"], cached["ids"]
    else:
        ref_d, ref_id = algorithm_reference(
            data, state, args.P, args.N, args.planes, args.M
        )
        if reference_cache:
            reference_cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                reference_cache,
                query_index=np.int64(args.qidx),
                P=np.int64(args.P),
                N_pe=np.int64(args.N),
                M=np.int64(args.M),
                planes=np.int64(args.planes),
                dist=ref_d,
                ids=ref_id,
            )
    prep_seconds = time.time() - prep_start
    if args.prepare_only:
        result = {
            "mode": "prepare_only",
            "dataset": args.dataset,
            "P": args.P,
            "N_pe": args.N,
            "M": args.M,
            "valid_vectors": valid,
            "prep_seconds": prep_seconds,
        }
        print("RESULT " + json.dumps(result), flush=True)
        if args.out:
            Path(args.out).write_text(json.dumps(result, indent=2))
        return

    pe_count = args.P * args.P
    sign = (
        data["sign"]
        .reshape(pe_count, args.N, chunks, 8)
        .transpose(0, 2, 3, 1)
        .reshape(pe_count, -1)
    )
    int4 = data["int4"].reshape(pe_count, -1)
    qpkt = np.tile(make_qpkt(state), (args.P, 1))
    runtime_start = time.time()
    with SdkRuntime(
        artifact,
        simulator=args.simulator,
        disable_version_check=True,
    ) as runtime:
        h2d(runtime, "sign", sign, args.P, args.N * chunks * 8, U16)
        h2d(runtime, "int4", int4, args.P, args.N * (dimension // 4), U16)
        h2d(runtime, "gvec", data["gvec"].reshape(pe_count, args.N), args.P, args.N, U32)
        h2d(runtime, "norm2", data["norm2"].reshape(pe_count, args.N), args.P, args.N, U32)
        h2d(
            runtime,
            "sq_norm",
            data["sq_norm"].view(np.uint16).reshape(pe_count, args.N),
            args.P,
            args.N,
            U16,
        )
        h2d(
            runtime,
            "scale",
            data["scale"].view(np.uint16).reshape(pe_count, args.N),
            args.P,
            args.N,
            U16,
        )
        runtime.memcpy_h2d(
            runtime.get_id("qpkt"),
            qpkt.astype(np.float32).view(np.uint32).reshape(-1),
            0,
            0,
            1,
            args.P,
            qpkt.shape[1],
            streaming=False,
            data_type=U32,
            order=RM,
            nonblock=False,
        )
        runtime.call("compute", [], nonblock=False)
        x = y = args.P - 1
        merged = d2h(runtime, "cmbuf", x, y, 2 * args.M, U32, np.float32)
        stamps = [
            u48(d2h(runtime, name, x, y, 3, U16, np.uint16))
            for name in ("ts0", "ts_q", "ts_casc", "ts_row", "ts_col")
        ]
        mid = args.P // 2
        cascade_stamps = [
            u48(d2h(runtime, name, mid, mid, 3, U16, np.uint16))
            for name in (
                "ts_q",
                "ts_unp",
                "ts_l0s",
                "ts_l0",
                "ts_aff",
                "ts_tt",
                "ts_casc",
            )
        ]
    runtime_seconds = time.time() - runtime_start

    dev_d = merged[:args.M].astype(np.float64)
    dev_id = np.rint(merged[args.M:2 * args.M]).astype(np.int64)
    order = np.argsort(dev_d, kind="stable")
    dev_d = dev_d[order]
    dev_id = dev_id[order]
    ids_ok = dev_id.tolist() == ref_id.tolist()
    dists_ok = np.allclose(dev_d, ref_d, rtol=2e-3, atol=1e-2)
    gt = groundtruth_row(config, args.qidx) if valid == config["vectors"] else None
    recall = (
        len(set(dev_id.tolist()) & set(gt[: args.M].tolist())) / args.M
        if gt is not None
        else None
    )
    deltas = [stamps[i + 1] - stamps[i] for i in range(4)]
    cascade_deltas = [
        cascade_stamps[i + 1] - cascade_stamps[i]
        for i in range(len(cascade_stamps) - 1)
    ]
    total_cycles = stamps[-1] - stamps[0]
    result = {
        "mode": "simulator" if args.simulator else "REAL_CS3",
        "kernel": "optimized_dimension_cascade_serial_merge",
        "dataset": args.dataset,
        "D": dimension,
        "P": args.P,
        "N_pe": args.N,
        "M": args.M,
        "planes": args.planes,
        "slots": slots,
        "valid_vectors": valid,
        "PASS": bool(ids_ok and dists_ok),
        "id_sequence_ok": bool(ids_ok),
        "dists_close": bool(dists_ok),
        "exact_recall_at_M": recall,
        "total_cycles": total_cycles,
        "total_us_at_850MHz": total_cycles / CLOCK_HZ * 1e6,
        "stage_cycles": dict(
            zip(
                (
                    "multicast_fill",
                    "per_PE_cascade",
                    "row_merge",
                    "col_merge_plus_drain",
                ),
                deltas,
            )
        ),
        "cascade_stage_cycles": dict(
            zip(
                (
                    "query_unpack",
                    "zero_init_and_tail",
                    "screen_and_reduce",
                    "affine_rescale",
                    "top_t_select",
                    "int4_refine",
                ),
                cascade_deltas,
            )
        ),
        "dev_top_ids": dev_id.tolist(),
        "dev_top_dists": dev_d.tolist(),
        "algorithm_ref_top_ids": ref_id.tolist(),
        "wall_clock_s": {
            "preprocess_and_reference": prep_seconds,
            "runtime": runtime_seconds,
        },
    }
    print("RESULT " + json.dumps(result), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
