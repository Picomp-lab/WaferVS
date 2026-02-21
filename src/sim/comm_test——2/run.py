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

dirname = args.name

with open(f"{dirname}/out.json", encoding="utf-8") as json_file:
    compile_data = json.load(json_file)
params = compile_data["params"]
num_elems = int(params["num_elems"])
width = int(params["width"])
print(f"width = {width}")
print(f"num_elems = {num_elems}")

memcpy_dtype = MemcpyDataType.MEMCPY_32BIT
runner = SdkRuntime(dirname, cmaddr=args.cmaddr)

sym_send = runner.get_id("send_buf")
sym_recv = runner.get_id("recv_buf")

runner.load()
runner.run()

print("step 1: launch main_fn")
runner.launch('main_fn', nonblock=False)

print("step 2: D2H copy send/recv buffers from all PEs")
out_send = np.zeros(width * num_elems, dtype=np.uint32)
out_recv = np.zeros(width * num_elems, dtype=np.uint32)

runner.memcpy_d2h(
    out_send,
    sym_send,
    0,
    0,
    width,
    1,
    num_elems,
    streaming=False,
    data_type=memcpy_dtype,
    order=MemcpyOrder.ROW_MAJOR,
    nonblock=False,
)

runner.memcpy_d2h(
    out_recv,
    sym_recv,
    0,
    0,
    width,
    1,
    num_elems,
    streaming=False,
    data_type=memcpy_dtype,
    order=MemcpyOrder.ROW_MAJOR,
    nonblock=False,
)

runner.stop()

send = out_send.reshape(width, num_elems)
recv = out_recv.reshape(width, num_elems)

def expected_send(pe_x):
    return np.array([pe_x * 100 + i + 1 for i in range(num_elems)], dtype=np.uint32)

def expected_recv(pe_x):
    if pe_x % 2 == 0:
        src = pe_x + 1
    else:
        src = pe_x - 1
    if src < 0 or src >= width:
        return np.zeros(num_elems, dtype=np.uint32)
    return expected_send(src)

for x in range(width):
    np.testing.assert_equal(send[x], expected_send(x))
    np.testing.assert_equal(recv[x], expected_recv(x))

print("SUCCESS!")
