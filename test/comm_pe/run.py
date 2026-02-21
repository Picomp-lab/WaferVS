#!/usr/bin/env cs_python

import argparse
import json
import numpy as np

from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType  # pylint: disable=no-name-in-module
from cerebras.sdk.runtime.sdkruntimepybind import MemcpyOrder  # pylint: disable=no-name-in-module

parser = argparse.ArgumentParser()
parser.add_argument('--name', required=True, help='compile output dir')
parser.add_argument("--cmaddr", help="IP:port for CS system")
args = parser.parse_args()

with open(f"{args.name}/out.json", encoding="utf-8") as json_file:
    compile_data = json.load(json_file)
params = compile_data.get("params", {})
width = int(params.get("width", 2))
height = int(params.get("height", 1))
payload_len = int(params.get("payload_len", 4))
rounds = int(params.get("rounds", 3))

print(f"width = {width}")
print(f"height = {height}")
print(f"payload_len = {payload_len}")
print(f"rounds = {rounds}")

runner = SdkRuntime(args.name, cmaddr=args.cmaddr)
runner.load()
runner.run()

print("launch start")
runner.launch("start", nonblock=False)

recv = np.zeros(payload_len * rounds, dtype=np.float32)
sym_recv = runner.get_id("recv_buf")
if sym_recv is None:
    raise RuntimeError("Symbol recv_buf not found in out.json; check @export_symbol/@export_name")
runner.memcpy_d2h(
    recv,
    sym_recv,
    width - 1,
    0,
    1,
    1,
    payload_len * rounds,
    streaming=False,
    data_type=MemcpyDataType.MEMCPY_32BIT,
    order=MemcpyOrder.ROW_MAJOR,
    nonblock=False,
)

runner.stop()

print("recv_buf[0:4]:", recv[: min(4, payload_len * rounds)])
expected = np.arange(1, payload_len * rounds + 1, dtype=np.float32)
np.testing.assert_allclose(recv, expected)
print("SUCCESS!")
