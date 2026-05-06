#!/usr/bin/env python
import argparse
import json
import os
import time

from cerebras.sdk.client import SdkCompiler

from case_data import SCRIPT_DIR, add_common_args, code_words_per_vec


def artifact_json_path(args):
    compiled_nprobe = 1 if args.serial_probes > 0 else args.nprobe
    name = (
        f"artifact_ivfpq_w{args.width}_h{args.height}_m{args.m}_ks{args.ks}"
        f"_cpp{args.codes_per_pe}_np{compiled_nprobe}_tk{args.topk}.json"
    )
    return os.path.join(args.compile_out, name)


def compile_layout(args):
    compiled_nprobe = 1 if args.serial_probes > 0 else args.nprobe
    os.makedirs(args.compile_out, exist_ok=True)
    if args.simulator:
        fabric_dims = f"{args.width + 7},{args.height + 2}"
        channels = max(1, min(args.channels, args.height))
    else:
        fabric_dims = args.fabric_dims
        channels = args.channels

    params = ",".join(
        [
            f"WIDTH:{args.width}",
            f"HEIGHT:{args.height}",
            f"M:{args.m}",
            f"KS:{args.ks}",
            f"CODES_PER_PE:{args.codes_per_pe}",
            f"CODE_WORDS_PER_VEC:{code_words_per_vec(args.m)}",
            f"NPROBE:{compiled_nprobe}",
            f"TOPK:{args.topk}",
            "ROW_COLOR_ID:3",
            "ROW_QID:4",
        ]
    )
    options = (
        f"--arch=wse3 --fabric-dims={fabric_dims} --fabric-offsets={args.fabric_offsets} "
        f"-o out --memcpy --channels={channels} --width-west-buf=0 --width-east-buf=0 "
        f"--params={params}"
    )
    print("Start compiling: " + time.strftime("%Y-%m-%d %H:%M:%S"), flush=True)
    print(f"[compile_wse3] {options}", flush=True)
    with SdkCompiler(
        resource_cpu=args.resource_cpu,
        resource_mem=args.resource_mem_gb << 30,
        disable_version_check=True,
    ) as compiler:
        artifact_id = compiler.compile(
            app_path=SCRIPT_DIR,
            csl_main="layout.csl",
            options=options,
            out_path=args.compile_out,
        )
    payload = {
        "artifact_id": artifact_id,
        "width": args.width,
        "height": args.height,
        "m": args.m,
        "ks": args.ks,
        "codes_per_pe": args.codes_per_pe,
        "compiled_nprobe": compiled_nprobe,
        "topk": args.topk,
        "simulator": bool(args.simulator),
        "fabric_dims": fabric_dims,
        "fabric_offsets": args.fabric_offsets,
        "channels": channels,
    }
    path = artifact_json_path(args)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")
    print(f"[compile_wse3] artifact_json={path}", flush=True)
    print("End compiling: " + time.strftime("%Y-%m-%d %H:%M:%S"), flush=True)
    return path


def parse_args():
    parser = argparse.ArgumentParser(description="Compile IVF-PQ resident scan for WSE-3 appliance runtime")
    add_common_args(parser)
    parser.add_argument("--simulator", action="store_true", help="compile for appliance simulator dimensions")
    parser.add_argument("--compile-out", default=os.path.join(SCRIPT_DIR, "compile_out"))
    parser.add_argument("--fabric-dims", default="762,1172")
    parser.add_argument("--fabric-offsets", default="4,1")
    parser.add_argument("--channels", type=int, default=4)
    parser.add_argument("--resource-cpu", type=int, default=48000)
    parser.add_argument("--resource-mem-gb", type=int, default=64)
    return parser.parse_args()


def main():
    compile_layout(parse_args())


if __name__ == "__main__":
    main()
